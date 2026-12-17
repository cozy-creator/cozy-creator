//! Unified Strassen v1 MiniMax-H3 joint audio-video DiT model, chunked/streamed forward pass,
//! transparent Ulysses Sequence Parallelism, `strassen::model::Pipeline`, and CPU/CUDA runner.
//!
//! Collapses the legacy `runner.rs`, `chunked.rs`, and `ptx_ops.rs` into a single `#![forbid(unsafe_code)]`
//! implementation using `WeightLoader::sub_phase("adaln" | "attn" | "ffn")`, `StepCtx::chunked()`,
//! `StepGraph`, and transparent multi-GPU Ulysses SP inside `nn::Attention`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, LoraSet, QuantPolicy, has_outlier_key_gain,
};
use strassen::ctx::StepCtx;
use strassen::internal::dist::UlyssesPlan;
use strassen::engine::{Engine, ProcessGroup};
use strassen::QuantLane;
use strassen::model::{GenerateOutput, GenerateRequest, Pipeline, RunCallbacks, TaskKind};
use strassen::nn::{
    AttnSpec, Attention, Linear, RMSNorm, RopeLayout, RopeTable, UlyssesMode, add_in_place, cat,
    copy_into, euler_step_in_place, gate_residual_in_place, silu, to_dtype,
};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::graph::{GraphStats, StepGraph, geometry_hash};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PhasedWeight, PinnedModule, StreamedBlocks, WeightLoader};
use strassen_components::fixture::{bf16_bytes_to_f32, convert_bytes_to_bf16};
pub use strassen_components::fixture::deterministic_bf16_vec;

use crate::pdd::{AdalnPrunedHostTables, PddOutputHeads};
use crate::ref2va::{ClipRows, Ref2VaPackedPlan, StepTimestepPlan, f32_slice_to_bf16_bytes};
use crate::{
    H3_AUDIO_TAG, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_KEYFRAME_NOISE_AUG, H3_TEXT_TAG,
    H3_TURBO_EVALUATIONS, H3_VIDEO_TAG, H3DualSchedule, H3SequenceGeometry, KeyframeAnchor,
    MinimaxH3Config, MinimaxH3Error, MinimaxH3Model, MinimaxH3Modulation, MinimaxH3Variant,
    Result, TensorStats, align_num_frames, build_h3_position_ids, build_h3_rope_tables,
    summarize_f32, timestep_sinusoidal_f32,
};

// ============================================================================
// Precision Policy & Ulysses Topology Helpers
// ============================================================================

/// Parse `--lane auto|bf16|int8|fp8|nvfp4` into a standard `strassen::adapter::QuantPolicy`.
pub fn parse_quant_policy(raw: &str) -> Result<QuantPolicy> {
    strassen_components::manifest::parse_quant_policy(raw)
        .map_err(|e| MinimaxH3Error::Config(e.to_string()))
}

/// Data-ward Euler step scale `(1 - sigma_next / sigma) * (1 - t)`, safely returning `0.0`
/// for clean fixed modalities (`sigma <= 0.0`, such as Regenerate-2K silent audio) so `0.0 / 0.0`
/// can never produce `NaN`.
#[inline]
fn euler_dt(sigma: f32, sigma_next: f32, t: f32) -> f32 {
    if sigma <= 0.0 {
        0.0
    } else {
        (1.0 - sigma_next / sigma) * (1.0 - t)
    }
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
        _ => lane.scheme_name().unwrap_or("bf16"),
    }
}

/// Contiguous slice of one modality tensor owned by a single Ulysses rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3RankRange {
    pub modality_offset: usize,
    pub local_offset: usize,
    pub len: usize,
}

/// Exact sequence, head, and modality slice assignment for one GPU rank in Ulysses SP.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3RankShard {
    pub rank: usize,
    pub seq_offset: usize,
    pub seq_len: usize,
    pub head_offset: usize,
    pub head_count: usize,
    pub text: H3RankRange,
    pub cond_video: H3RankRange,
    pub audio: H3RankRange,
    pub target_video: H3RankRange,
}

/// Full multi-GPU Ulysses Sequence Parallelism plan + per-rank modality intersections for MiniMax-H3.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3UlyssesTopology {
    pub plan: UlyssesPlan,
    pub shards: Vec<H3RankShard>,
}

fn intersect_modality_range(
    mod_start: usize,
    mod_len: usize,
    s_start: usize,
    s_end: usize,
) -> H3RankRange {
    let lo = mod_start.max(s_start);
    let hi = mod_start.saturating_add(mod_len).min(s_end);
    if lo < hi {
        H3RankRange {
            modality_offset: lo - mod_start,
            local_offset: lo - s_start,
            len: hi - lo,
        }
    } else {
        H3RankRange {
            modality_offset: 0,
            local_offset: 0,
            len: 0,
        }
    }
}

impl H3UlyssesTopology {
    pub fn build(gpus: usize, geom: &H3SequenceGeometry, cfg: &MinimaxH3Config) -> Result<Self> {
        let plan = UlyssesPlan::new(
            gpus,
            geom.total_tokens,
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
        )?;
        let mut shards = Vec::with_capacity(gpus);
        for rank in 0..gpus {
            let s_start = plan.seq_offset(rank);
            let s_len = plan.seq_count(rank);
            let s_end = s_start + s_len;
            shards.push(H3RankShard {
                rank,
                seq_offset: s_start,
                seq_len: s_len,
                head_offset: plan.head_offset(rank),
                head_count: plan.head_count(rank),
                text: intersect_modality_range(0, geom.text_tokens, s_start, s_end),
                cond_video: intersect_modality_range(
                    geom.condition_start,
                    geom.condition_video_tokens,
                    s_start,
                    s_end,
                ),
                audio: intersect_modality_range(
                    geom.audio_start,
                    geom.audio_tokens,
                    s_start,
                    s_end,
                ),
                target_video: intersect_modality_range(
                    geom.video_start,
                    geom.target_video_tokens,
                    s_start,
                    s_end,
                ),
            });
        }
        Ok(Self { plan, shards })
    }
}

#[derive(Clone, Copy)]
struct PackedSegment {
    start: usize,
    len: usize,
    t_slot: usize,
    tag: u8,
}

fn local_packed_segments(shard: &H3RankShard) -> Vec<PackedSegment> {
    let mut segs = Vec::with_capacity(4);
    if shard.text.len > 0 {
        segs.push(PackedSegment {
            start: shard.text.local_offset,
            len: shard.text.len,
            t_slot: 0,
            tag: H3_TEXT_TAG,
        });
    }
    if shard.cond_video.len > 0 {
        segs.push(PackedSegment {
            start: shard.cond_video.local_offset,
            len: shard.cond_video.len,
            t_slot: 2,
            tag: H3_VIDEO_TAG,
        });
    }
    if shard.audio.len > 0 {
        segs.push(PackedSegment {
            start: shard.audio.local_offset,
            len: shard.audio.len,
            t_slot: 1,
            tag: H3_AUDIO_TAG,
        });
    }
    if shard.target_video.len > 0 {
        segs.push(PackedSegment {
            start: shard.target_video.local_offset,
            len: shard.target_video.len,
            t_slot: 0,
            tag: H3_VIDEO_TAG,
        });
    }
    segs
}

// ============================================================================
// Declarative v1 Model Weights (3-Phase Streamed Blocks: adaln / attn / ffn)
// ============================================================================

/// One plain pre-norm text token refiner block (`token_refiner.refiner_blocks.{0,1}`, 10 tensors).
#[derive(Debug, Clone)]
pub struct MinimaxH3RefinerBlock {
    pub norm1: RMSNorm,
    pub norm2: RMSNorm,
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub ff_in: Linear,
    pub ff_out: Linear,
    pub attn: Attention,
    pub inner_dim: usize,
}

impl MinimaxH3RefinerBlock {
    fn forward(&self, ctx: &StepCtx, x: &mut Tensor) -> strassen::Result<()> {
        let s_len = x.dim(0)?;
        let (heads, hd) = (self.attn.heads, self.attn.head_dim);
        ctx.scope(|s| {
            let n1 = self.norm1.forward(s, x)?;
            let prep_qkv =
                Linear::prepare_int8_input(s, &n1, &[&self.to_q, &self.to_k, &self.to_v])?;
            let q = self.norm_q.forward(
                s,
                &self
                    .to_q
                    .forward_prepared(s, &prep_qkv)?
                    .view([1, s_len, heads, hd])?,
            )?;
            let k = self.norm_k.forward(
                s,
                &self
                    .to_k
                    .forward_prepared(s, &prep_qkv)?
                    .view([1, s_len, heads, hd])?,
            )?;
            let v = self
                .to_v
                .forward_prepared(s, &prep_qkv)?
                .view([1, s_len, heads, hd])?;
            let ao = self
                .attn
                .forward(
                    s,
                    &q,
                    &k,
                    &v,
                    AttnSpec::new()
                        .with_ulysses(UlyssesMode::Disabled)
                        .with_exact_layer(true),
                )?
                .view([s_len, self.inner_dim])?;
            let o = self.to_out.forward(s, &ao)?;
            add_in_place(s, x, &o)?;

            let n2 = self.norm2.forward(s, x)?;
            let ff0 = self.ff_in.forward(s, &n2)?;
            let ff_out = self.ff_out.forward_with_swiglu_prologue(s, &ff0, false)?;
            add_in_place(s, x, &ff_out)
        })
    }
}

/// Pinned shared projections, `time_embedder`, `norm_out`, and 2 text token refiner blocks.
#[derive(Debug, Clone)]
pub struct MinimaxH3Pinned {
    pub audio_proj_in: Linear,
    pub audio_proj_out: Linear,
    pub context_embedder: Linear,
    pub norm_out_norm: RMSNorm,
    pub proj_in: Linear,
    pub proj_out: Linear,
    pub refiner_final_norm: RMSNorm,
    pub norm_out_linear: Option<Linear>,
    pub time_linear_1: Option<Linear>,
    pub time_linear_2: Option<Linear>,
    pub refiner_blocks: Vec<MinimaxH3RefinerBlock>,
}

/// Sub-phase 1 of a main MiniMax-H3 block (`adaln`).
#[derive(Debug, Clone)]
pub struct H3AdalnPhase {
    pub linear: Option<Linear>,
}

/// Sub-phase 2 of a main MiniMax-H3 block (`attn`).
#[derive(Debug, Clone)]
pub struct H3AttnPhase {
    pub norm1: RMSNorm,
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub attn: Attention,
    /// Automatically detected at load time via `has_outlier_key_gain(&norm_k.weight)`
    /// (`KEY_GAIN_CREST = 3.0`, catching H3 blocks `45, 48, 49` automatically so they always
    /// stay on exact dense attention).
    pub has_outlier_keys: bool,
}

/// Sub-phase 3 of a main MiniMax-H3 block (`ffn`).
#[derive(Debug, Clone)]
pub struct H3FfnPhase {
    pub norm2: RMSNorm,
    pub ff_in: Linear,
    pub ff_out: Linear,
}

/// One of the 50 main MiniMax-H3 blocks (`transformer_blocks.{i}`, 12 tensors in 3 sub-phases).
#[derive(Debug, Clone)]
pub struct MinimaxH3Block {
    pub adaln: PhasedWeight<H3AdalnPhase>,
    pub attn: PhasedWeight<H3AttnPhase>,
    pub ffn: PhasedWeight<H3FfnPhase>,
    pub hidden_size: usize,
    pub inner_dim: usize,
}

/// Helper: extract 1D `[H]` modulation slice for `(t_slot, tag, param_slot)` from `[num_t_slots*3, 6, H]`.
fn adaln_param(adaln_mod: &Tensor, t_slot: usize, tag: u8, slot: usize) -> strassen::Result<Tensor> {
    let row = t_slot * 3 + usize::from(tag);
    adaln_mod
        .narrow(0, row, 1)?
        .squeeze(0)?
        .narrow(0, slot, 1)?
        .squeeze(0)
}

/// Populate persistent `norm_out_mod` (`[num_slots, 2 * h]`) and `adaln_block_backing`
/// (`[num_layers, max_block_rows, 6, h]`) in-place from `AdalnPrunedHostTables` outside
/// `for_each_with_geometry` so captured CUDA graphs keep 100% step-invariant device VAs.
#[allow(clippy::too_many_arguments)]
fn populate_adaln_tables_for_step(
    ctx: &StepCtx,
    tbls: &AdalnPrunedHostTables,
    unique_timesteps: &[f32],
    segments: &[PackedSegment],
    max_block_rows: usize,
    num_layers: usize,
    h: usize,
    norm_out_mod: &mut Tensor,
    adaln_block_backing: &mut Tensor,
    adaln_host_bf16: &mut [u8],
) -> strassen::Result<()> {
    let mut norm_out_host = vec![0.0f32; unique_timesteps.len() * 2 * h];
    for (slot_idx, &tv) in unique_timesteps.iter().enumerate() {
        let row = tbls
            .lookup_norm_out_row(tv)
            .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
        norm_out_host[slot_idx * 2 * h..(slot_idx + 1) * 2 * h].copy_from_slice(row);
    }
    ctx.upload_f32_as_bf16_into(norm_out_mod, &norm_out_host)?;

    let mut active_pairs: Vec<(usize, u8)> = segments
        .iter()
        .map(|seg| (seg.t_slot, seg.tag))
        .collect();
    active_pairs.sort_unstable();
    active_pairs.dedup();

    let row_elems = 6 * h;
    let layer_elems = max_block_rows * row_elems;
    for &(t_slot, tag) in &active_pairs {
        let tv = *unique_timesteps.get(t_slot).ok_or_else(|| {
            strassen::Error::Schedule(format!(
                "segment t_slot {t_slot} out of bounds for {} unique timesteps",
                unique_timesteps.len()
            ))
        })?;
        let row_idx = t_slot * 3 + usize::from(tag);
        if row_idx >= max_block_rows {
            return Err(strassen::Error::Schedule(format!(
                "AdaLN block row index {row_idx} >= backing capacity {max_block_rows}"
            )));
        }
        for layer_idx in 0..num_layers {
            let src = tbls
                .lookup_block_row(layer_idx, tv, tag)
                .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
            let byte_off = (layer_idx * layer_elems + row_idx * row_elems) * 2;
            for (i, &v) in src.iter().enumerate() {
                adaln_host_bf16[byte_off + i * 2..byte_off + i * 2 + 2]
                    .copy_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
    }
    ctx.upload_bf16_into(adaln_block_backing, adaln_host_bf16)
}

/// Normalize `packed_hidden[range]` with `norm` + optional per-segment AdaLN `(shift, scale)`.
#[allow(clippy::too_many_arguments)]
fn norm_adaln_chunk(
    ctx: &StepCtx,
    packed_hidden: &Tensor,
    norm: &RMSNorm,
    adaln_mod: Option<&Tensor>,
    segments: &[PackedSegment],
    range: std::ops::Range<usize>,
    shift_slot: usize,
    scale_slot: usize,
) -> strassen::Result<Tensor> {
    let Some(am) = adaln_mod else {
        let sub = packed_hidden.narrow(0, range.start, range.end - range.start)?;
        return norm.forward(ctx, &sub);
    };
    let mut parts = Vec::with_capacity(4);
    for seg in segments {
        let lo = seg.start.max(range.start);
        let hi = (seg.start + seg.len).min(range.end);
        if lo >= hi {
            continue;
        }
        let h_sub = packed_hidden.narrow(0, lo, hi - lo)?;
        let sh = adaln_param(am, seg.t_slot, seg.tag, shift_slot)?;
        let sc = adaln_param(am, seg.t_slot, seg.tag, scale_slot)?;
        parts.push(norm.forward_adaln(ctx, &h_sub, &sh, &sc)?);
    }
    if parts.len() == 1 {
        Ok(parts.pop().unwrap())
    } else {
        let refs: Vec<&Tensor> = parts.iter().collect();
        cat(ctx, &refs, 0)
    }
}

/// Apply per-segment gated residual `packed_hidden[lo..hi] += gate * delta[lo-start..hi-start]`.
fn gate_residual_chunk(
    ctx: &StepCtx,
    packed_hidden: &mut Tensor,
    delta_chunk: &Tensor,
    adaln_mod: Option<&Tensor>,
    segments: &[PackedSegment],
    range: std::ops::Range<usize>,
    gate_slot: usize,
) -> strassen::Result<()> {
    let Some(am) = adaln_mod else {
        let mut h_sub = packed_hidden.narrow(0, range.start, range.end - range.start)?;
        return add_in_place(ctx, &mut h_sub, delta_chunk);
    };
    for seg in segments {
        let lo = seg.start.max(range.start);
        let hi = (seg.start + seg.len).min(range.end);
        if lo >= hi {
            continue;
        }
        let mut h_sub = packed_hidden.narrow(0, lo, hi - lo)?;
        let d_sub = delta_chunk.narrow(0, lo - range.start, hi - lo)?;
        let gt = adaln_param(am, seg.t_slot, seg.tag, gate_slot)?;
        gate_residual_in_place(ctx, &mut h_sub, &d_sub, Some(&gt))?;
    }
    Ok(())
}

/// Persistent Q/K/V/O buffers allocated ONLY for multi-GPU CUDA Ulysses (`world_size > 1`) so
/// `StepCtx::no_graph(...)` can execute NCCL All-to-All between captured CUDA graph segments
/// with fixed step-invariant VAs (0 extra VRAM on single-GPU 6 GiB runs).
struct UlyssesAttnBuffers {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
}

impl MinimaxH3Block {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &mut StepCtx,
        idx: usize,
        step_idx: usize,
        total_steps: usize,
        global_seq_len: usize,
        protected_prefix: usize,
        packed_hidden: &mut Tensor,
        temb_silu: &Tensor,
        adaln_table_row: Option<&Tensor>,
        rope: &RopeTable,
        segments: &[PackedSegment],
        chunk_rows: usize,
        ulysses_bufs: Option<&UlyssesAttnBuffers>,
    ) -> strassen::Result<()> {
        let s_r = packed_hidden.dim(0)?;
        if s_r == 0 {
            return Ok(());
        }
        let eff_chunk = chunk_rows.clamp(1, s_r);
        let (heads, hd) = (self.attn.attn.heads, self.attn.attn.head_dim);

        ctx.scope_mut(|s| {
            // Phase 1 (`adaln`): [num_t_slots, te_dim] -> [num_t_slots * 3, 6, H]
            let adaln_mod = match &self.adaln.linear {
                Some(lin) => {
                    let num_slots = temb_silu.dim(0)?;
                    Some(
                        lin.forward(s, temb_silu)?
                            .view([num_slots * 3, 6, self.hidden_size])?,
                    )
                }
                None => adaln_table_row.cloned(),
            };

            // Phase 2 (`attn`): chunked norm1 + QKV + partial RoPE -> full/Ulysses SDPA -> chunked to_out + residual.
            // Scoped so Q/K/V/attn_out rewind BEFORE Phase 3 (FFN) begins!
            s.scope_mut(|s_attn| {
                let (q_full, k_full, v_full) = match ulysses_bufs {
                    Some(ub) => (ub.q.clone(), ub.k.clone(), ub.v.clone()),
                    None => (
                        s_attn.alloc([1, s_r, heads, hd], DType::Bf16)?,
                        s_attn.alloc([1, s_r, heads, hd], DType::Bf16)?,
                        s_attn.alloc([1, s_r, heads, hd], DType::Bf16)?,
                    ),
                };

                s_attn.chunked(s_r, eff_chunk, |cs, range| {
                    let len = range.end - range.start;
                    let n1 = norm_adaln_chunk(
                        cs,
                        packed_hidden,
                        &self.attn.norm1,
                        adaln_mod.as_ref(),
                        segments,
                        range.clone(),
                        0,
                        1,
                    )?;
                    let mut q_c = q_full.narrow(1, range.start, len)?.view([len, self.inner_dim])?;
                    let mut k_c = k_full.narrow(1, range.start, len)?.view([len, self.inner_dim])?;
                    let mut v_c = v_full.narrow(1, range.start, len)?.view([len, self.inner_dim])?;
                    let prep_qkv = Linear::prepare_int8_input(
                        cs,
                        &n1,
                        &[&self.attn.to_q, &self.attn.to_k, &self.attn.to_v],
                    )?;
                    self.attn.to_q.forward_prepared_into(cs, &prep_qkv, &mut q_c)?;
                    self.attn.to_k.forward_prepared_into(cs, &prep_qkv, &mut k_c)?;
                    self.attn.to_v.forward_prepared_into(cs, &prep_qkv, &mut v_c)?;

                    let mut q4 = q_c.view([1, len, heads, hd])?;
                    let mut k4 = k_c.view([1, len, heads, hd])?;
                    rope.slice(range)?.apply_qk_in_place(
                        cs,
                        &mut q4,
                        &mut k4,
                        Some(&self.attn.norm_q),
                        Some(&self.attn.norm_k),
                    )
                })?;

                // Always-dense/exact paths: blocks 0, 1 + auto-detected outlier-key blocks (45/48/49).
                let is_exact_layer = idx <= 1 || self.attn.has_outlier_keys;
                // Transparent 1x-8x Ulysses SP on CUDA (via breakable CUDA graph `no_graph` when
                // world_size > 1); on single-GPU or CPU simulated ranks run inline inside graph!
                let attn_out = if let Some(ub) = ulysses_bufs {
                    let attn_mod = self.attn.attn;
                    let q_u = ub.q.clone();
                    let k_u = ub.k.clone();
                    let v_u = ub.v.clone();
                    let out_u = ub.out.clone();
                    s_attn.no_graph(move |ec| {
                        let live_step = ec.step_index().saturating_sub(1) as usize;
                        let mut dst = out_u.clone();
                        ec.scope(|sc| {
                            attn_mod.forward_into(
                                sc,
                                &q_u,
                                &k_u,
                                &v_u,
                                AttnSpec::new()
                                    .with_layer(idx)
                                    .with_step(live_step)
                                    .with_total_steps(total_steps)
                                    .with_global_seq(global_seq_len)
                                    .with_protected_prefix(protected_prefix)
                                    .with_exact_layer(is_exact_layer)
                                    .with_ulysses(UlyssesMode::Auto),
                                &mut dst,
                            )
                        })
                    })?;
                    ub.out.view([s_r, self.inner_dim])?
                } else {
                    self.attn
                        .attn
                        .forward(
                            s_attn,
                            &q_full,
                            &k_full,
                            &v_full,
                            AttnSpec::new()
                                .with_layer(idx)
                                .with_step(step_idx)
                                .with_total_steps(total_steps)
                                .with_global_seq(global_seq_len)
                                .with_protected_prefix(protected_prefix)
                                .with_exact_layer(is_exact_layer)
                                .with_ulysses(UlyssesMode::Disabled),
                        )?
                        .view([s_r, self.inner_dim])?
                };

                s_attn.chunked(s_r, eff_chunk, |cs, range| {
                    let a_sub = attn_out.narrow(0, range.start, range.end - range.start)?;
                    let o_sub = self.attn.to_out.forward(cs, &a_sub)?;
                    gate_residual_chunk(
                        cs,
                        packed_hidden,
                        &o_sub,
                        adaln_mod.as_ref(),
                        segments,
                        range,
                        2,
                    )
                })
            })?;

            // Phase 3 (`ffn`): chunked norm2 + SwiGLU (value-first `[up | gate]`, gate_first=false) + residual.
            // Cap FFN chunking at `8192` tokens (matching `MinimaxH3Model::estimate_activation_bytes_chunked`)
            // so `ff_in` (`[chunk, 2*ffn_dim]`) never spikes 4-8 GiB of transient VRAM on long sequences!
            let ffn_chunk = eff_chunk.min(8192);
            s.chunked(s_r, ffn_chunk, |cs, range| {
                let n2 = norm_adaln_chunk(
                    cs,
                    packed_hidden,
                    &self.ffn.norm2,
                    adaln_mod.as_ref(),
                    segments,
                    range.clone(),
                    3,
                    4,
                )?;
                let ff0 = self.ffn.ff_in.forward(cs, &n2)?;
                let ff_out = self
                    .ffn
                    .ff_out
                    .forward_with_swiglu_prologue(cs, &ff0, false)?;
                gate_residual_chunk(
                    cs,
                    packed_hidden,
                    &ff_out,
                    adaln_mod.as_ref(),
                    segments,
                    range,
                    5,
                )
            })
        })
    }
}

/// Complete declarative MiniMax-H3 model weights — single source of truth for both
/// `WeightLoader::manifest()` (all 638 tensors, 313 quantizable linears, 3 sub-phases/block)
/// and live CPU/CUDA runs.
#[derive(Debug)]
pub struct MinimaxH3Weights {
    pub config: MinimaxH3Config,
    pub pinned: PinnedModule<MinimaxH3Pinned>,
    pub blocks: StreamedBlocks<MinimaxH3Block>,
}

impl MinimaxH3Weights {
    /// Load MiniMax-H3 DiT weights and validate an optional stacked [`LoraSet`] (PDD-8 Turbo,
    /// Plate LoRAs, `orb360`, and user LoRAs) for runtime application via `StepCtx::with_loras`.
    pub fn load_with_loras(
        cfg: &MinimaxH3Config,
        loader: &WeightLoader,
        loras: Option<Arc<LoraSet>>,
    ) -> strassen::Result<(Self, Option<Arc<LoraSet>>)> {
        if let Some(ref set) = loras {
            for adapter in set.adapters() {
                for target in adapter.target_modules() {
                    if let Some(layer) = adapter.get(target)
                        && layer.dora_magnitude.is_some()
                    {
                        return Err(strassen::Error::Unsupported(format!(
                            "runtime MiniMax-H3 adapter {:?} target {target:?} contains DoRA magnitude requiring offline weight baking",
                            adapter.name
                        )));
                    }
                }
            }
        }
        let weights = Self::load(cfg, loader)?;
        Ok((weights, loras))
    }

    pub fn load(cfg: &MinimaxH3Config, loader: &WeightLoader) -> strassen::Result<Self> {
        let h = cfg.hidden_size as usize;
        let inner = cfg.attn_inner_dim() as usize;
        let heads = cfg.num_attention_heads as usize;
        let hd = cfg.attention_head_dim as usize;
        let ff = cfg.ffn_dim as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let t_dim = cfg.text_dim as usize;
        let f_dim = cfg.freq_dim as usize;
        let th_dim = cfg.time_embed_hidden_dim as usize;
        let te_dim = cfg.time_embed_dim as usize;
        let adaln_out = cfg.adaln_out_dim() as usize;

        let pinned = loader.pinned_group("pinned_shared", |l| {
            let audio_proj_in = l.linear_bias_no_quant("audio_proj_in", a_dim, h)?;
            let audio_proj_out = l.linear_bias_no_quant("audio_proj_out", h, a_dim)?;
            let context_embedder = l.linear_bias("context_embedder", t_dim, h)?;
            let norm_out_norm = l.pp("norm_out").rms_norm("norm", h, cfg.final_norm_eps)?;
            let proj_in = l.linear_bias_no_quant("proj_in", v_dim, h)?;
            let proj_out = l.linear_bias_no_quant("proj_out", h, v_dim)?;
            let refiner_final_norm = l
                .pp("token_refiner")
                .rms_norm("final_norm", h, cfg.final_norm_eps)?;

            let (norm_out_linear, time_linear_1, time_linear_2) =
                if cfg.modulation == MinimaxH3Modulation::Full {
                    (
                        Some(l.pp("norm_out").linear_bias_no_quant("linear", te_dim, 2 * h)?),
                        Some(
                            l.pp("time_embedder")
                                .linear_bias_no_quant("linear_1", f_dim, th_dim)?,
                        ),
                        Some(
                            l.pp("time_embedder")
                                .linear_bias_no_quant("linear_2", th_dim, te_dim)?,
                        ),
                    )
                } else {
                    (None, None, None)
                };

            let mut refiner_blocks = Vec::with_capacity(cfg.num_refiner_layers);
            for r_idx in 0..cfg.num_refiner_layers {
                let rb = l.pp(format!("token_refiner.refiner_blocks.{r_idx}"));
                let ra = rb.pp("attn");
                let rf = rb.pp("ff.net");
                refiner_blocks.push(MinimaxH3RefinerBlock {
                    norm1: rb.rms_norm("norm1", h, cfg.norm_eps)?,
                    norm2: rb.rms_norm("norm2", h, cfg.norm_eps)?,
                    norm_q: ra.rms_norm("norm_q", hd, cfg.qk_norm_eps)?,
                    norm_k: ra.rms_norm("norm_k", hd, cfg.qk_norm_eps)?,
                    to_q: ra.linear("to_q", h, inner)?,
                    to_k: ra.linear("to_k", h, inner)?,
                    to_v: ra.linear("to_v", h, inner)?,
                    to_out: ra.linear("to_out.0", inner, h)?,
                    ff_in: rf.linear("0.proj", h, 2 * ff)?,
                    ff_out: rf.linear("2", ff, h)?,
                    attn: Attention::new(heads, hd),
                    inner_dim: inner,
                });
            }

            Ok(MinimaxH3Pinned {
                audio_proj_in,
                audio_proj_out,
                context_embedder,
                norm_out_norm,
                proj_in,
                proj_out,
                refiner_final_norm,
                norm_out_linear,
                time_linear_1,
                time_linear_2,
                refiner_blocks,
            })
        })?;

        let blocks = loader.streamed_blocks(
            cfg.num_layers,
            |i| format!("transformer_blocks.{i}"),
            |i, g| {
                let b = g.pp(format!("transformer_blocks.{i}"));
                let adaln = b.sub_phase("adaln", |p| {
                    let linear = if cfg.modulation == MinimaxH3Modulation::Full {
                        Some(p.pp("adaln_proj").linear_bias_no_quant("linear", te_dim, adaln_out)?)
                    } else {
                        None
                    };
                    Ok(H3AdalnPhase { linear })
                })?;
                let attn = b.sub_phase("attn", |p| {
                    let a = p.pp("attn");
                    let norm_k = a.rms_norm("norm_k", hd, cfg.qk_norm_eps)?;
                    let has_outlier_keys = norm_k
                        .weight
                        .as_ref()
                        .and_then(|w| p.read_weight_f32(w))
                        .is_some_and(|vals| has_outlier_key_gain(&vals));
                    Ok(H3AttnPhase {
                        norm1: p.rms_norm("norm1", h, cfg.norm_eps)?,
                        norm_q: a.rms_norm("norm_q", hd, cfg.qk_norm_eps)?,
                        norm_k,
                        to_q: a.linear("to_q", h, inner)?,
                        to_k: a.linear("to_k", h, inner)?,
                        to_v: a.linear("to_v", h, inner)?,
                        to_out: a.linear("to_out.0", inner, h)?,
                        attn: Attention::new(heads, hd),
                        has_outlier_keys,
                    })
                })?;
                let ffn = b.sub_phase("ffn", |p| {
                    let f = p.pp("ff.net");
                    Ok(H3FfnPhase {
                        norm2: p.rms_norm("norm2", h, cfg.norm_eps)?,
                        ff_in: f.linear("0.proj", h, 2 * ff)?,
                        ff_out: f.linear("2", ff, h)?,
                    })
                })?;
                Ok(MinimaxH3Block {
                    adaln,
                    attn,
                    ffn,
                    hidden_size: h,
                    inner_dim: inner,
                })
            },
        )?;

        Ok(Self {
            config: cfg.clone(),
            pinned,
            blocks,
        })
    }
}

// ============================================================================
// Standard `strassen::model::Pipeline` Implementation (`MinimaxH3Pipeline`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct AttentionPolicyKey {
    profile: InferenceProfile,
    backend: AttentionBackend,
    dense_step_backend: AttentionBackend,
    exact_backend: AttentionBackend,
    dense_first_steps: usize,
    dense_last_steps: usize,
    outlier_layers: Vec<usize>,
    protected_prefix: usize,
    tau_bits: u32,
    sol_block_size: usize,
    min_seq_len: usize,
    explicit_backend: bool,
}

impl From<&AttentionPolicy> for AttentionPolicyKey {
    fn from(p: &AttentionPolicy) -> Self {
        Self {
            profile: p.profile,
            backend: p.backend,
            dense_step_backend: p.dense_step_backend,
            exact_backend: p.exact_backend,
            dense_first_steps: p.dense_first_steps,
            dense_last_steps: p.dense_last_steps,
            outlier_layers: p.outlier_layers.clone(),
            protected_prefix: p.protected_prefix,
            tau_bits: p.tau.to_bits(),
            sol_block_size: p.sol_block_size,
            min_seq_len: p.min_seq_len,
            explicit_backend: p.explicit_backend,
        }
    }
}

/// Geometry & execution key guarding reuse of [`Ref2VaWarmGraphState`] across warm requests.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Ref2VaWarmGraphKey {
    scratch_arena_id: u64,
    latent_height: u32,
    latent_width: u32,
    total_tokens: usize,
    protected_prefix: usize,
    s_start: usize,
    s_len: usize,
    eff_chunk: usize,
    world_size: usize,
    rank: usize,
    has_adaln_tables: bool,
    has_ulysses_bufs: bool,
    ulysses_num_steps: Option<usize>,
    use_graphs: bool,
    quant_policy: QuantPolicy,
    attn_policy: AttentionPolicyKey,
    lora_ptr: usize,
}

/// Fixed-VA persistent buffers and captured [`StepGraph`] cached across identical-shape
/// `denoise_ref2va` requests so warm invokes replay from step 0 with zero warmup/recapture.
///
/// Field declaration order is safety-critical: `graph` MUST drop before all persistent tensors so
/// `cuGraphExecDestroy` always runs before freeing any device VAs baked into the captured graph.
struct Ref2VaWarmGraphState {
    graph: StepGraph,
    key: Ref2VaWarmGraphKey,
    captured_scratch_capacity: usize,
    packed_hidden: Tensor,
    temb_silu_backing: Tensor,
    norm_out_mod_backing: Tensor,
    adaln_block_backing: Option<Tensor>,
    adaln_host_bf16: Option<Vec<u8>>,
    rope_cos: Tensor,
    rope_sin: Tensor,
    rope_local: RopeTable,
    last_position_ids: Vec<[f64; 3]>,
    ulysses_bufs: Option<UlyssesAttnBuffers>,
}

fn position_ids_bits_eq(a: &[[f64; 3]], b: &[[f64; 3]]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x[0].to_bits() == y[0].to_bits()
                && x[1].to_bits() == y[1].to_bits()
                && x[2].to_bits() == y[2].to_bits()
        })
}

/// End-to-end MiniMax-H3 joint Audio+Video pipeline on `strassen::v1` (supports unchunked,
/// tight-VRAM chunked via `StepCtx::chunked()`, and 1x-8x Ulysses SP via `ProcessGroup`).
///
/// Field declaration order is safety-critical: `warm_ref2va_graph` MUST drop before `cached_ctx`,
/// `weights`, and `engine` so every captured `StepGraph` releases before persistent buffers or
/// scratch arenas.
pub struct MinimaxH3Pipeline {
    warm_ref2va_graph: Option<Ref2VaWarmGraphState>,
    cached_ctx: Option<StepCtx>,
    engine: Arc<Engine>,
    weights: MinimaxH3Weights,
    dist: Option<Arc<ProcessGroup>>,
    loras: Option<Arc<LoraSet>>,
    pdd8_heads: Option<Arc<PddOutputHeads>>,
    adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    variant_label: String,
    use_graphs: bool,
    chunk_tokens: Option<usize>,
    scratch_bytes: usize,
    last_ref2va_graph_stats: GraphStats,
    ref2va_graph_cache_hits: u64,
    ref2va_graph_cache_misses: u64,
}

impl MinimaxH3Pipeline {
    pub fn new(engine: Arc<Engine>, weights: MinimaxH3Weights, use_graphs: bool) -> Self {
        let variant_label = MinimaxH3Model::new(weights.config.clone()).variant_name();
        Self {
            warm_ref2va_graph: None,
            cached_ctx: None,
            engine,
            weights,
            dist: None,
            loras: None,
            pdd8_heads: None,
            adaln_tables: None,
            variant_label,
            use_graphs,
            chunk_tokens: None,
            scratch_bytes: 128 * 1024 * 1024,
            last_ref2va_graph_stats: GraphStats::default(),
            ref2va_graph_cache_hits: 0,
            ref2va_graph_cache_misses: 0,
        }
    }

    fn clear_warm_ref2va_graph(&mut self) {
        if let Some(mut st) = self.warm_ref2va_graph.take() {
            if self.engine.is_cuda() {
                let _ = self.engine.sync_compute();
            }
            st.graph.invalidate_all();
            drop(st);
        }
    }

    /// Release any cached ephemeral `StepCtx` scratch slab and captured warm `StepGraph` state
    /// (e.g. when offloading to host RAM or reclaiming VMM weights).
    pub fn clear_cached_ctx(&mut self) {
        self.clear_warm_ref2va_graph();
        self.cached_ctx = None;
    }

    /// Whether a warm fixed-VA `StepGraph` state is currently cached for `denoise_ref2va`.
    pub fn has_cached_ref2va_graph(&self) -> bool {
        self.warm_ref2va_graph.is_some()
    }

    /// Total warm `StepGraph` cache hits across `denoise_ref2va` calls.
    pub fn ref2va_graph_cache_hits(&self) -> u64 {
        self.ref2va_graph_cache_hits
    }

    /// Total warm `StepGraph` cache misses across `denoise_ref2va` calls.
    pub fn ref2va_graph_cache_misses(&self) -> u64 {
        self.ref2va_graph_cache_misses
    }

    /// Aggregate `StepGraph` statistics from the most recent `denoise_ref2va` call.
    pub fn last_ref2va_graph_stats(&self) -> GraphStats {
        self.last_ref2va_graph_stats
    }

    pub fn synthetic(
        engine: Arc<Engine>,
        config: MinimaxH3Config,
        lane: QuantLane,
        seed: u64,
        use_graphs: bool,
    ) -> strassen::Result<Self> {
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), lane, seed);
        let weights = MinimaxH3Weights::load(&config, &loader)?;
        Ok(Self::new(engine, weights, use_graphs))
    }

    pub fn with_dist(mut self, dist: Arc<ProcessGroup>) -> Self {
        self.dist = Some(dist);
        self
    }

    /// Attach a stacked runtime [`LoraSet`] (PDD-8 Turbo, Plate LoRAs, `orb360`, user LoRAs)
    /// applied across every DiT linear projection during `denoise` / `denoise_ref2va`.
    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = Some(loras);
        self
    }

    /// Replace or clear the active runtime [`LoraSet`] on this pipeline.
    pub fn set_loras(&mut self, loras: Option<Arc<LoraSet>>) {
        self.clear_cached_ctx();
        self.loras = loras;
    }

    /// Replace or clear the active multi-GPU [`ProcessGroup`] without reloading DiT weights,
    /// invalidating cached `StepCtx` / `StepGraph` state whenever topology changes.
    pub fn set_dist(&mut self, dist: Option<Arc<ProcessGroup>>) {
        let changed = match (&self.dist, &dist) {
            (None, None) => false,
            (Some(a), Some(b)) => {
                !Arc::ptr_eq(a, b) || a.world_size() != b.world_size() || a.rank() != b.rank()
            }
            _ => true,
        };
        if changed {
            self.clear_cached_ctx();
            self.dist = dist;
        }
    }

    /// Gather uneven per-rank `Ref2VaDenoiseOutput` (`target_video` & `target_audio`) onto rank 0
    /// via `StepCtx::gather_sequence_ragged` and download to host F32.
    ///
    /// Returns `Ok(Some((target_video_f32, target_audio_f32, audio_rows, audio_cols)))` on rank 0
    /// (and in single-GPU mode) and `Ok(None)` on follower ranks `1..P-1` (zero wasted VRAM).
    pub fn gather_ref2va_targets_to_rank0(
        &self,
        plan: &Ref2VaPackedPlan,
        denoise: &Ref2VaDenoiseOutput,
    ) -> strassen::Result<Option<(Vec<f32>, Vec<f32>, usize, usize)>> {
        let ctx = self.cached_ctx.as_ref().ok_or_else(|| {
            strassen::Error::Schedule(
                "gather_ref2va_targets_to_rank0 requires an active cached StepCtx from denoise_ref2va".into(),
            )
        })?;
        let world_size = ctx.world_size();
        let cfg = &self.weights.config;
        let heads = cfg.num_attention_heads as usize;
        let hd = cfg.attention_head_dim as usize;
        let total_tokens = plan.total_tokens();
        let uplan = UlyssesPlan::new(world_size, total_tokens, heads, hd)?;

        let target_v_indices = &plan.video_indices[plan.num_condition_video_rows..];
        let target_a_indices = &plan.audio_indices[plan.num_condition_audio_rows..];
        let mut v_counts = Vec::with_capacity(world_size);
        let mut a_counts = Vec::with_capacity(world_size);
        for r in 0..world_size {
            let s_start = uplan.seq_offset(r);
            let s_end = s_start + uplan.seq_count(r);
            let (_, v_len) = build_local_runs(target_v_indices, s_start, s_end);
            let (_, a_len) = build_local_runs(target_a_indices, s_start, s_end);
            v_counts.push(v_len);
            a_counts.push(a_len);
        }

        let gathered = ctx.scope(|s| {
            let v_opt = s.gather_sequence_ragged(&denoise.target_video, &v_counts, 0)?;
            let a_opt = s.gather_sequence_ragged(&denoise.target_audio, &a_counts, 0)?;
            match (v_opt, a_opt) {
                (Some(v_full), Some(a_full)) => {
                    let v_f32 = s.to_host_f32(&v_full)?;
                    let a_f32 = s.to_host_f32(&a_full)?;
                    let a_rows = a_full.dim(0)?;
                    let a_cols = a_full.dim(1)?;
                    Ok(Some((v_f32, a_f32, a_rows, a_cols)))
                }
                _ => Ok(None),
            }
        })?;
        self.engine.sync_compute()?;
        Ok(gathered)
    }

    /// Attach PDD-8 Turbo's 8 collapsed FP32 video + audio output heads for `denoise_ref2va`.
    pub fn with_pdd8_heads(mut self, heads: Arc<PddOutputHeads>) -> Self {
        self.pdd8_heads = Some(heads);
        self
    }

    /// Replace or clear the active [`PddOutputHeads`] on this pipeline.
    pub fn set_pdd8_heads(&mut self, heads: Option<Arc<PddOutputHeads>>) {
        self.pdd8_heads = heads;
    }

    /// Attach baked `AdalnPruned` host modulation tables (`transformer_blocks.{i}.adaln_proj.table`
    /// + `norm_out.table`) for pruned base checkpoints and PDD-8 Turbo overlays.
    pub fn with_adaln_tables(mut self, tables: Arc<AdalnPrunedHostTables>) -> Self {
        self.adaln_tables = Some(tables);
        self
    }

    /// Replace or clear the active [`AdalnPrunedHostTables`] on this pipeline.
    pub fn set_adaln_tables(&mut self, tables: Option<Arc<AdalnPrunedHostTables>>) {
        self.clear_warm_ref2va_graph();
        self.adaln_tables = tables;
    }

    pub fn with_chunk_tokens(mut self, chunk_tokens: Option<usize>) -> Self {
        self.chunk_tokens = chunk_tokens;
        self
    }

    pub fn with_scratch_bytes(mut self, bytes: usize) -> Self {
        self.scratch_bytes = bytes;
        self
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    pub fn config(&self) -> &MinimaxH3Config {
        &self.weights.config
    }

    /// Execute a full multi-step joint Audio+Video denoising pass (unchunked or chunked, 1x-8x SP).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &mut self,
        geom: &H3SequenceGeometry,
        schedule: &H3DualSchedule,
        video_latent_bf16: &[u8],
        audio_latent_bf16: &[u8],
        prompt_embeds_bf16: &[u8],
        cond_video_bf16: Option<&[u8]>,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<(Tensor, Tensor, Vec<f64>, strassen::ctx::StepTelemetry, usize)> {
        let cfg = self.weights.config.clone();
        let h = cfg.hidden_size as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let t_dim = cfg.text_dim as usize;
        let f_dim = cfg.freq_dim as usize;
        let te_dim = cfg.time_embed_dim as usize;
        let rotary_dim = cfg.rotary_dim();

        // Clear any cached ref2va StepGraph BEFORE taking `cached_ctx` so an early error/cancel
        // in `denoise` can never orphan a StepGraph referencing a freed scratch arena.
        self.clear_warm_ref2va_graph();

        let mut ctx = match self.cached_ctx.take() {
            Some(c) => c,
            None => StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?,
        }
        .with_quant_policy(quant_policy)
        .with_attn_policy(attn_policy)
        .with_loras(self.loras.clone().unwrap_or_else(LoraSet::empty_arc))
        .with_cancel(cb.cancel_token());
        if let Some(ref pg) = self.dist {
            ctx = ctx.with_dist(Arc::clone(pg));
        }
        ctx.begin_step();

        let world_size = ctx.world_size();
        let rank = ctx.rank();
        let topo = H3UlyssesTopology::build(world_size, geom, &cfg)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let shard = &topo.shards[rank];
        let s_r = shard.seq_len;
        let segments = local_packed_segments(shard);
        let eff_chunk = self
            .chunk_tokens
            .or_else(|| {
                MinimaxH3Model::recommended_chunk_tokens(
                    Some(self.engine.vram_budget_bytes()),
                    geom.total_tokens,
                )
            })
            .unwrap_or(s_r)
            .clamp(1, s_r.max(1));

        // Precompute full 3D/1D partial split-half RoPE table and shard cleanly to this rank.
        let pos_ids = build_h3_position_ids(geom);
        let (cos_vec, sin_vec) = build_h3_rope_tables(&pos_ids, cfg.rope_freq_dim, cfg.rope_theta);
        let cos_full = ctx.from_host_f32(&cos_vec, [geom.total_tokens, rotary_dim / 2])?;
        let sin_full = ctx.from_host_f32(&sin_vec, [geom.total_tokens, rotary_dim / 2])?;
        let rope_local = RopeTable::from_cos_sin(
            ctx.shard_sequence(&cos_full)?,
            ctx.shard_sequence(&sin_full)?,
            rotary_dim,
            RopeLayout::SplitHalf,
        )?;

        // Slice per-rank owned video, audio, and optional keyframe conditioning latents.
        let mut video_lat = if shard.target_video.len > 0 {
            let start = shard.target_video.modality_offset * v_dim * 2;
            let len = shard.target_video.len * v_dim * 2;
            Some(ctx.from_host_bf16(&video_latent_bf16[start..start + len], [shard.target_video.len, v_dim])?)
        } else {
            None
        };
        let mut audio_lat = if shard.audio.len > 0 {
            let start = shard.audio.modality_offset * a_dim * 2;
            let len = shard.audio.len * a_dim * 2;
            Some(ctx.from_host_bf16(&audio_latent_bf16[start..start + len], [shard.audio.len, a_dim])?)
        } else {
            None
        };
        let cond_lat = if shard.cond_video.len > 0 {
            let raw = cond_video_bf16.ok_or_else(|| {
                strassen::Error::Config("geometry has keyframes but cond_video_bf16 is None".into())
            })?;
            let start = shard.cond_video.modality_offset * v_dim * 2;
            let len = shard.cond_video.len * v_dim * 2;
            Some(ctx.from_host_bf16(&raw[start..start + len], [shard.cond_video.len, v_dim])?)
        } else {
            None
        };

        // Run text refiner ONCE per request (`context_embedder -> 2 refiner blocks`; `final_norm` applied per-step).
        let num_t_slots = if geom.condition_video_tokens > 0 { 3 } else { 2 };
        let packed_hidden = ctx.alloc_persistent([s_r.max(1), h], DType::Bf16)?;
        let refined_text = if shard.text.len > 0 {
            #[cfg(feature = "cuda")]
            let _pin = self.weights.pinned.acquire_pin(&ctx)?;
            let prompt_t = ctx.from_host_bf16(prompt_embeds_bf16, [geom.text_tokens, t_dim])?;
            let mut rt = ctx.alloc_persistent([geom.text_tokens, h], DType::Bf16)?;
            self.weights
                .pinned
                .context_embedder
                .forward_into(&ctx, &prompt_t, &mut rt)?;
            for rb in &self.weights.pinned.refiner_blocks {
                rb.forward(&ctx, &mut rt)?;
            }
            Some(rt.narrow(0, shard.text.modality_offset, shard.text.len)?)
        } else {
            None
        };
        let mut temb_silu = ctx.from_host_bf16(
            &vec![0u8; num_t_slots * te_dim * 2],
            [num_t_slots, te_dim],
        )?;
        let mut norm_out_mod = ctx.alloc_persistent([num_t_slots, 2 * h], DType::Bf16)?;
        if cfg.modulation == MinimaxH3Modulation::AdalnPruned && self.adaln_tables.is_none() {
            return Err(strassen::Error::Config(
                "MinimaxH3Pipeline::denoise requires AdalnPrunedHostTables when modulation is AdalnPruned; attach tables via with_adaln_tables() or set_adaln_tables() before denoising"
                    .into(),
            ));
        }
        let (mut adaln_block_backing, mut adaln_host_bf16) =
            if let Some(ref tbls) = self.adaln_tables {
                if tbls.block_tables.len() != cfg.num_layers || tbls.hidden_size != h {
                    return Err(strassen::Error::Config(format!(
                        "AdalnPrunedHostTables ({} layers, hidden={}) do not match model ({} layers, hidden={h})",
                        tbls.block_tables.len(),
                        tbls.hidden_size,
                        cfg.num_layers,
                    )));
                }
                let backing = ctx.alloc_persistent([cfg.num_layers, num_t_slots * 3, 6, h], DType::Bf16)?;
                let host = vec![0u8; cfg.num_layers * num_t_slots * 3 * 6 * h * 2];
                (Some(backing), Some(host))
            } else {
                (None, None)
            };

        let ulysses_bufs = if world_size > 1 && self.engine.is_cuda() && s_r > 0 {
            let heads = cfg.num_attention_heads as usize;
            let hd = cfg.attention_head_dim as usize;
            Some(UlyssesAttnBuffers {
                q: ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                k: ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                v: ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                out: ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
            })
        } else {
            None
        };

        let mut step_graph = StepGraph::new(self.use_graphs);
        let _plan_guard = self.engine.denoise_plan_guard();
        let num_steps = schedule.num_evaluations();
        let protected_prefix =
            geom.text_tokens + geom.condition_video_tokens + geom.audio_tokens;
        let mut per_step_ms = Vec::with_capacity(num_steps);

        for step_idx in 0..num_steps {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.begin_step();
            let (sparse_regime, dense_step) = h3_step_attention_regime(
                ctx.attn_policy(),
                step_idx,
                num_steps,
                geom.total_tokens,
                protected_prefix,
                self.engine.has_sol_attn(),
            );
            let gh = h3_denoise_step_geometry_hash(
                geom.total_tokens,
                s_r,
                h,
                eff_chunk,
                world_size,
                sparse_regime,
                dense_step,
            );

            let t_video = schedule.video.timesteps[step_idx];
            let t_audio = schedule.audio.timesteps[step_idx];

            // 1-2. Timestep MLP (`silu(time_embedder(t))`) + local modality packing into `packed_hidden[0..s_r]`.
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                let mut t_slots = vec![t_video, t_audio];
                if num_t_slots == 3 {
                    t_slots.push(t_video.max(H3_KEYFRAME_NOISE_AUG));
                }

                if let (Some(tl1), Some(tl2)) = (
                    &self.weights.pinned.time_linear_1,
                    &self.weights.pinned.time_linear_2,
                ) {
                    let mut sin_bf16 = Vec::with_capacity(num_t_slots * f_dim * 2);
                    for &tv in &t_slots {
                        for v in timestep_sinusoidal_f32(tv, f_dim) {
                            sin_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                        }
                    }
                    let t_sin = ctx.from_host_bf16(&sin_bf16, [num_t_slots, f_dim])?;
                    ctx.scope(|s| {
                        let h1 = silu(s, &tl1.forward(s, &t_sin)?)?;
                        let act = silu(s, &tl2.forward(s, &h1)?)?;
                        copy_into(s, &act, &mut temb_silu)
                    })?;
                }

                if let (Some(tbls), Some(backing), Some(host_bf16)) = (
                    &self.adaln_tables,
                    &mut adaln_block_backing,
                    &mut adaln_host_bf16,
                ) {
                    populate_adaln_tables_for_step(
                        &ctx,
                        tbls,
                        &t_slots,
                        &segments,
                        num_t_slots * 3,
                        cfg.num_layers,
                        h,
                        &mut norm_out_mod,
                        backing,
                        host_bf16,
                    )?;
                }

                if s_r > 0 {
                    if let Some(ref rt_slice) = refined_text {
                        ctx.scope(|s| {
                            let normed = self.weights.pinned.refiner_final_norm.forward(s, rt_slice)?;
                            let mut dst =
                                packed_hidden.narrow(0, shard.text.local_offset, shard.text.len)?;
                            copy_into(s, &normed, &mut dst)
                        })?;
                    }
                    if let Some(ref cl) = cond_lat {
                        let mut dst = packed_hidden.narrow(
                            0,
                            shard.cond_video.local_offset,
                            shard.cond_video.len,
                        )?;
                        self.weights.pinned.proj_in.forward_into(&ctx, cl, &mut dst)?;
                    }
                    if let Some(ref al) = audio_lat {
                        let mut dst =
                            packed_hidden.narrow(0, shard.audio.local_offset, shard.audio.len)?;
                        self.weights
                            .pinned
                            .audio_proj_in
                            .forward_into(&ctx, al, &mut dst)?;
                    }
                    if let Some(ref vl) = video_lat {
                        let mut dst = packed_hidden.narrow(
                            0,
                            shard.target_video.local_offset,
                            shard.target_video.len,
                        )?;
                        self.weights.pinned.proj_in.forward_into(&ctx, vl, &mut dst)?;
                    }
                }
            }

            // 3. Execute all 50 main DiT blocks via StreamedBlocks + StepGraph + StepCtx::chunked!
            let mut active_hidden = packed_hidden.narrow(0, 0, s_r)?;
            self.weights.blocks.for_each_with_geometry(
                &mut ctx,
                gh,
                Some(&mut step_graph),
                |c, idx, blk| {
                    let adaln_row = match &adaln_block_backing {
                        Some(backing) => Some(backing.narrow(0, idx, 1)?.squeeze(0)?),
                        None => None,
                    };
                    blk.forward(
                        c,
                        idx,
                        step_idx,
                        num_steps,
                        geom.total_tokens,
                        protected_prefix,
                        &mut active_hidden,
                        &temb_silu,
                        adaln_row.as_ref(),
                        &rope_local,
                        &segments,
                        eff_chunk,
                        ulysses_bufs.as_ref(),
                    )
                },
            )?;

            // 4. Final `norm_out` + `proj_out` / `audio_proj_out` + exact data-ward Euler step.
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                if let Some(ref nol) = self.weights.pinned.norm_out_linear {
                    nol.forward_into(&ctx, &temb_silu, &mut norm_out_mod)?;
                }
                let has_norm_out_mod =
                    self.weights.pinned.norm_out_linear.is_some() || self.adaln_tables.is_some();
                let v_dt = euler_dt(
                    schedule.video.sigmas[step_idx],
                    schedule.video.sigmas[step_idx + 1],
                    t_video,
                );
                let a_dt = euler_dt(
                    schedule.audio.sigmas[step_idx],
                    schedule.audio.sigmas[step_idx + 1],
                    t_audio,
                );

                if v_dt != 0.0
                    && let Some(ref mut vl) = video_lat
                {
                    let v_hid = packed_hidden.narrow(
                        0,
                        shard.target_video.local_offset,
                        shard.target_video.len,
                    )?;
                    let v_mod = norm_out_mod.narrow(0, 0, 1)?.squeeze(0)?;
                    let (v_sh, v_sc) = (v_mod.narrow(0, 0, h)?, v_mod.narrow(0, h, h)?);
                    ctx.chunked(shard.target_video.len, eff_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let h_sub = v_hid.narrow(0, range.start, len)?;
                        let normed = if has_norm_out_mod {
                            self.weights
                                .pinned
                                .norm_out_norm
                                .forward_adaln(cs, &h_sub, &v_sh, &v_sc)?
                        } else {
                            self.weights.pinned.norm_out_norm.forward(cs, &h_sub)?
                        };
                        let pred = self.weights.pinned.proj_out.forward(cs, &normed)?;
                        let mut vl_sub = vl.narrow(0, range.start, len)?;
                        euler_step_in_place(cs, &mut vl_sub, &pred, v_dt)
                    })?;
                }

                if a_dt != 0.0
                    && let Some(ref mut al) = audio_lat
                {
                    let a_hid = packed_hidden.narrow(0, shard.audio.local_offset, shard.audio.len)?;
                    let a_mod = norm_out_mod.narrow(0, 1, 1)?.squeeze(0)?;
                    let (a_sh, a_sc) = (a_mod.narrow(0, 0, h)?, a_mod.narrow(0, h, h)?);
                    ctx.chunked(shard.audio.len, eff_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let h_sub = a_hid.narrow(0, range.start, len)?;
                        let normed = if has_norm_out_mod {
                            self.weights
                                .pinned
                                .norm_out_norm
                                .forward_adaln(cs, &h_sub, &a_sh, &a_sc)?
                        } else {
                            self.weights.pinned.norm_out_norm.forward(cs, &h_sub)?
                        };
                        let pred = self.weights.pinned.audio_proj_out.forward(cs, &normed)?;
                        let mut al_sub = al.narrow(0, range.start, len)?;
                        euler_step_in_place(cs, &mut al_sub, &pred, a_dt)
                    })?;
                }
            }

            self.engine.sync_compute()?;
            if ctx.scratch().cursor() != 0 {
                return Err(strassen::Error::Schedule(format!(
                    "MiniMax-H3 scratch arena leaked {} bytes at end of step {step_idx}",
                    ctx.scratch().cursor()
                )));
            }
            per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
            cb.on_progress(step_idx, num_steps, f64::from(schedule.video.sigmas[step_idx]));
        }

        let v_out = match video_lat {
            Some(v) => v,
            None => ctx.from_host_bf16(&[], [0, v_dim])?,
        };
        let a_out = match audio_lat {
            Some(a) => a,
            None => ctx.from_host_bf16(&[], [0, a_dim])?,
        };
        Ok((v_out, a_out, per_step_ms, ctx.telemetry(), eff_chunk))
    }

    /// Execute the generalized 4-slot MiniMax-H3 `Ref2VA` / plate (`guide_rows`) / keyframe
    /// (`anchor_rows`) / continuation (`AVContext` v3) / `retake` denoising loop on `strassen::v1`:
    /// - Deduplicated sorted unique timesteps (`t_video`, `t_audio`, `max(t_video, 0.999)`, `1.0`),
    ///   with AdaLN row index `timestep_idx * 3 + token_tag`.
    /// - Hard-locked conditioning: ONLY target video rows update by the video scheduler (`shift = 12.0`)
    ///   and target audio rows update by the audio scheduler (`shift = 3.0`); all condition rows
    ///   (refs, plates, anchors, carry, suffix) stay bit-exact frozen across every step.
    /// - `ClipRows::release()` step hook at `step_idx == schedule.sol_dense_steps`: contracts the
    ///   packed sequence cleanly and rebuilds `StepGraph` / `RopeTable` / `packed_hidden` mid-loop.
    /// - Compatible with both single-GPU and multi-GPU Ulysses SP (`ProcessGroup` + `ctx.no_graph`)
    ///   and both trunks (`transformer` and `transformer_ref`).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_ref2va(
        &mut self,
        plan: &mut Ref2VaPackedPlan,
        mut clips: Option<&mut ClipRows>,
        schedule: &H3DualSchedule,
        prompt_embeds_bf16: &[u8],
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<Ref2VaDenoiseOutput> {
        let cfg = self.weights.config.clone();
        let h = cfg.hidden_size as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let t_dim = cfg.text_dim as usize;
        let f_dim = cfg.freq_dim as usize;
        let te_dim = cfg.time_embed_dim as usize;
        let rotary_dim = cfg.rotary_dim();

        if plan.video_patch_dim != v_dim {
            return Err(strassen::Error::Config(format!(
                "plan video_patch_dim ({}) != model video_patch_dim ({v_dim})",
                plan.video_patch_dim
            )));
        }
        if plan.audio_in_channels != a_dim {
            return Err(strassen::Error::Config(format!(
                "plan audio_in_channels ({}) != model audio_in_channels ({a_dim})",
                plan.audio_in_channels
            )));
        }

        let num_steps = schedule.num_evaluations();
        if let Some(ref heads) = self.pdd8_heads
            && heads.evaluations() < num_steps
        {
            return Err(strassen::Error::Config(format!(
                "PDD-8 output heads evaluations ({}) < schedule evaluations ({num_steps})",
                heads.evaluations()
            )));
        }
        if plan.row_timestep_plan.is_empty() {
            plan.build_timestep_plan(schedule)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
        }
        if plan.row_timestep_plan.len() < num_steps {
            return Err(strassen::Error::Config(format!(
                "plan row_timestep_plan len ({}) < schedule evaluations ({num_steps})",
                plan.row_timestep_plan.len()
            )));
        }

        // Pre-upload PDD-8 Turbo FP32 output heads onto CUDA once so Steps 0..N execute via
        // `cuBLASLt` `CUBLAS_COMPUTE_32F` (`~1.5 ms/step`) instead of 1-core CPU f32 FMAs!
        if self.engine.is_cuda()
            && let Some(ref heads) = self.pdd8_heads
        {
            heads
                .video
                .preupload_on_engine(Arc::clone(&self.engine))
                .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
            heads
                .audio
                .preupload_on_engine(Arc::clone(&self.engine))
                .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
        }

        let mut ctx = match self.cached_ctx.take() {
            Some(c) => c,
            None => StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?,
        }
        .with_quant_policy(quant_policy)
        .with_attn_policy(attn_policy)
        .with_loras(self.loras.clone().unwrap_or_else(LoraSet::empty_arc))
        .with_cancel(cb.cancel_token());
        // Take `warm_ref2va_graph` immediately after `ctx` so Rust's reverse-declaration drop order
        // always destroys any cached StepGraph BEFORE `ctx`'s scratch arena on any early `?` exit.
        let prev_warm = self.warm_ref2va_graph.take();
        if let Some(ref pg) = self.dist {
            ctx = ctx.with_dist(Arc::clone(pg));
        }
        ctx.begin_step();

        let world_size = ctx.world_size();
        let rank = ctx.rank();
        let heads = cfg.num_attention_heads as usize;
        let hd = cfg.attention_head_dim as usize;

        // Refine text embeddings ONCE per request (`context_embedder -> refiner_blocks`;
        // `refiner_final_norm` is applied per-step onto active text runs).
        let text_tokens = plan.text_indices.len();
        let expected_prompt_bytes = text_tokens * t_dim * 2;
        if prompt_embeds_bf16.len() != expected_prompt_bytes {
            return Err(strassen::Error::Config(format!(
                "prompt_embeds_bf16 bytes ({}) != expected ({expected_prompt_bytes})",
                prompt_embeds_bf16.len()
            )));
        }
        let refined_text_full = if text_tokens > 0 {
            #[cfg(feature = "cuda")]
            let _pin = self.weights.pinned.acquire_pin(&ctx)?;
            let prompt_t = ctx.from_host_bf16(prompt_embeds_bf16, [text_tokens, t_dim])?;
            let mut rt = ctx.alloc_persistent([text_tokens, h], DType::Bf16)?;
            self.weights
                .pinned
                .context_embedder
                .forward_into(&ctx, &prompt_t, &mut rt)?;
            for rb in &self.weights.pinned.refiner_blocks {
                rb.forward(&ctx, &mut rt)?;
            }
            Some(rt)
        } else {
            None
        };

        if cfg.modulation == MinimaxH3Modulation::AdalnPruned && self.adaln_tables.is_none() {
            return Err(strassen::Error::Config(
                "MinimaxH3Pipeline::denoise_ref2va requires AdalnPrunedHostTables when modulation is AdalnPruned; attach tables via with_adaln_tables() or set_adaln_tables() before denoising"
                    .into(),
            ));
        }
        if let Some(ref tbls) = self.adaln_tables
            && (tbls.block_tables.len() != cfg.num_layers || tbls.hidden_size != h)
        {
            return Err(strassen::Error::Config(format!(
                "AdalnPrunedHostTables ({} layers, hidden={}) do not match model ({} layers, hidden={h})",
                tbls.block_tables.len(),
                tbls.hidden_size,
                cfg.num_layers,
            )));
        }

        // Build stage-0 sharded run maps and resolve (or allocate) the cached fixed-VA
        // `StepGraph` + staging buffer state keyed on `(H, W, seq_len, chunk, policies, loras)`.
        let mut stage = build_ref2va_runs(
            &self.engine,
            plan,
            self.chunk_tokens,
            world_size,
            rank,
            heads,
            hd,
        )?;
        let lora_ptr = self.loras.as_ref().map_or(0, |a| Arc::as_ptr(a) as usize);
        let has_ulysses_bufs = world_size > 1 && self.engine.is_cuda() && stage.s_len > 0;
        let target_key = Ref2VaWarmGraphKey {
            scratch_arena_id: ctx.scratch().arena_id(),
            latent_height: plan.latent_height,
            latent_width: plan.latent_width,
            total_tokens: plan.total_tokens(),
            protected_prefix: plan.protected_prefix(),
            s_start: stage.s_start,
            s_len: stage.s_len,
            eff_chunk: stage.eff_chunk,
            world_size,
            rank,
            has_adaln_tables: self.adaln_tables.is_some(),
            has_ulysses_bufs,
            ulysses_num_steps: has_ulysses_bufs.then_some(num_steps),
            use_graphs: self.use_graphs,
            quant_policy: ctx.quant_policy().clone(),
            attn_policy: AttentionPolicyKey::from(ctx.attn_policy()),
            lora_ptr,
        };
        let cur_scratch_cap = ctx.scratch().capacity_bytes();
        let warm = match prev_warm {
            Some(mut cached)
                if cached.key == target_key
                    && cached.captured_scratch_capacity == cur_scratch_cap
                    && cached.graph.is_enabled() == self.use_graphs =>
            {
                self.ref2va_graph_cache_hits += 1;
                cached.refresh_rope(&ctx, plan, &cfg, rotary_dim)?;
                cached
            }
            other => {
                self.ref2va_graph_cache_misses += 1;
                if let Some(mut stale) = other {
                    if self.engine.is_cuda() {
                        let _ = self.engine.sync_compute();
                    }
                    stale.graph.invalidate_all();
                    drop(stale);
                }
                Ref2VaWarmGraphState::allocate(
                    &ctx,
                    plan,
                    &cfg,
                    target_key,
                    cur_scratch_cap,
                    h,
                    heads,
                    hd,
                    te_dim,
                    rotary_dim,
                )?
            }
        };
        let stats_before = warm.graph.stats();
        let mut warm_slot = Some(warm);

        let mut cond_video = upload_runs_bf16(
            &ctx,
            plan.condition_video_slice(),
            &stage.cond_video_runs,
            stage.cond_video_len,
            v_dim,
        )?;
        let mut target_video = upload_runs_bf16(
            &ctx,
            plan.target_video_slice(),
            &stage.target_video_runs,
            stage.target_video_len,
            v_dim,
        )?;
        let mut cond_audio = upload_runs_bf16(
            &ctx,
            plan.condition_audio_slice(),
            &stage.cond_audio_runs,
            stage.cond_audio_len,
            a_dim,
        )?;
        let mut target_audio = upload_runs_bf16(
            &ctx,
            plan.target_audio_slice(),
            &stage.target_audio_runs,
            stage.target_audio_len,
            a_dim,
        )?;

        let _plan_guard = self.engine.denoise_plan_guard();
        let mut graph_rebuilds = 0usize;
        let mut per_step_ms = Vec::with_capacity(num_steps);
        let mut seq_len_per_step = Vec::with_capacity(num_steps);
        let mut unique_slots_per_step = Vec::with_capacity(num_steps);

        let loop_res: strassen::Result<()> = (|| {
            for step_idx in 0..num_steps {
                ctx.check_cancelled()?;

                // Mid-loop `ClipRows::release()` hook before the first sparse step (`step == sol_dense_steps`):
                // drops remaining public video-ref rows and rebuilds `StepGraph` / `RopeTable` cleanly!
                if step_idx == schedule.sol_dense_steps
                    && clips.as_ref().is_some_and(|c| c.releases())
                {
                    // Snapshot pre-release per-rank target runs across ALL ranks before mutating
                    // `plan`, so every rank deterministically agrees on whether mid-loop
                    // multi-GPU all-gather + re-sharding is required.
                    let prev_uplan =
                        UlyssesPlan::new(world_size, plan.total_tokens(), heads, hd)?;
                    let prev_tv_idx = &plan.video_indices[plan.num_condition_video_rows..];
                    let prev_ta_idx = &plan.audio_indices[plan.num_condition_audio_rows..];
                    let mut prev_v_runs_all = Vec::with_capacity(world_size);
                    let mut prev_v_counts = Vec::with_capacity(world_size);
                    let mut prev_a_runs_all = Vec::with_capacity(world_size);
                    let mut prev_a_counts = Vec::with_capacity(world_size);
                    for r in 0..world_size {
                        let rs = prev_uplan.seq_offset(r);
                        let re = rs + prev_uplan.seq_count(r);
                        let (vr, vl) = build_local_runs(prev_tv_idx, rs, re);
                        let (ar, al) = build_local_runs(prev_ta_idx, rs, re);
                        prev_v_runs_all.push(vr);
                        prev_v_counts.push(vl);
                        prev_a_runs_all.push(ar);
                        prev_a_counts.push(al);
                    }

                    let dropped = clips
                        .as_mut()
                        .unwrap()
                        .release(plan)
                        .map_err(|e| strassen::Error::Config(e.to_string()))?;
                    if dropped > 0 {
                        stage = build_ref2va_runs(
                            &self.engine,
                            plan,
                            self.chunk_tokens,
                            world_size,
                            rank,
                            heads,
                            hd,
                        )?;
                        let rebuild_ulysses =
                            world_size > 1 && self.engine.is_cuda() && stage.s_len > 0;
                        let rebuild_key = Ref2VaWarmGraphKey {
                            scratch_arena_id: ctx.scratch().arena_id(),
                            latent_height: plan.latent_height,
                            latent_width: plan.latent_width,
                            total_tokens: plan.total_tokens(),
                            protected_prefix: plan.protected_prefix(),
                            s_start: stage.s_start,
                            s_len: stage.s_len,
                            eff_chunk: stage.eff_chunk,
                            world_size,
                            rank,
                            has_adaln_tables: self.adaln_tables.is_some(),
                            has_ulysses_bufs: rebuild_ulysses,
                            ulysses_num_steps: rebuild_ulysses.then_some(num_steps),
                            use_graphs: self.use_graphs,
                            quant_policy: ctx.quant_policy().clone(),
                            attn_policy: AttentionPolicyKey::from(ctx.attn_policy()),
                            lora_ptr,
                        };
                        if let Some(mut old_warm) = warm_slot.take() {
                            if self.engine.is_cuda() {
                                let _ = self.engine.sync_compute();
                            }
                            old_warm.graph.invalidate_all();
                            drop(old_warm);
                        }
                        warm_slot = Some(Ref2VaWarmGraphState::allocate(
                            &ctx,
                            plan,
                            &cfg,
                            rebuild_key,
                            ctx.scratch().capacity_bytes(),
                            h,
                            heads,
                            hd,
                            te_dim,
                            rotary_dim,
                        )?);
                        // Re-upload updated condition streams (dropped public video-ref rows are gone).
                        cond_video = upload_runs_bf16(
                            &ctx,
                            plan.condition_video_slice(),
                            &stage.cond_video_runs,
                            stage.cond_video_len,
                            v_dim,
                        )?;
                        cond_audio = upload_runs_bf16(
                            &ctx,
                            plan.condition_audio_slice(),
                            &stage.cond_audio_runs,
                            stage.cond_audio_len,
                            a_dim,
                        )?;
                        // Preserve already-evolved target video & audio latents across the release
                        // boundary! Check coverage across ALL ranks so every rank enters any
                        // NCCL all-gather in lockstep.
                        let new_uplan =
                            UlyssesPlan::new(world_size, plan.total_tokens(), heads, hd)?;
                        let new_tv_idx = &plan.video_indices[plan.num_condition_video_rows..];
                        let new_ta_idx = &plan.audio_indices[plan.num_condition_audio_rows..];
                        let mut any_v_shifted = false;
                        let mut any_a_shifted = false;
                        for r in 0..world_size {
                            let rs = new_uplan.seq_offset(r);
                            let re = rs + new_uplan.seq_count(r);
                            let (vr, _) = build_local_runs(new_tv_idx, rs, re);
                            let (ar, _) = build_local_runs(new_ta_idx, rs, re);
                            if !same_modality_coverage(&prev_v_runs_all[r], &vr) {
                                any_v_shifted = true;
                            }
                            if !same_modality_coverage(&prev_a_runs_all[r], &ar) {
                                any_a_shifted = true;
                            }
                        }
                        if any_v_shifted {
                            if step_idx == 0 {
                                target_video = upload_runs_bf16(
                                    &ctx,
                                    plan.target_video_slice(),
                                    &stage.target_video_runs,
                                    stage.target_video_len,
                                    v_dim,
                                )?;
                            } else if world_size > 1 {
                                target_video = reshard_ref2va_target_stream(
                                    &ctx,
                                    &self.engine,
                                    target_video.as_ref(),
                                    &prev_v_counts,
                                    &stage.target_video_runs,
                                    stage.target_video_len,
                                    v_dim,
                                )?;
                            } else {
                                return Err(strassen::Error::Schedule(
                                    "ClipRows::release() unexpectedly shifted single-GPU target video coverage mid-loop".into(),
                                ));
                            }
                        }
                        if any_a_shifted {
                            if step_idx == 0 {
                                target_audio = upload_runs_bf16(
                                    &ctx,
                                    plan.target_audio_slice(),
                                    &stage.target_audio_runs,
                                    stage.target_audio_len,
                                    a_dim,
                                )?;
                            } else if world_size > 1 {
                                target_audio = reshard_ref2va_target_stream(
                                    &ctx,
                                    &self.engine,
                                    target_audio.as_ref(),
                                    &prev_a_counts,
                                    &stage.target_audio_runs,
                                    stage.target_audio_len,
                                    a_dim,
                                )?;
                            } else {
                                return Err(strassen::Error::Schedule(
                                    "ClipRows::release() unexpectedly shifted single-GPU target audio coverage mid-loop".into(),
                                ));
                            }
                        }
                        graph_rebuilds += 1;
                    }
                }

                let step_t0 = Instant::now();
                ctx.begin_step();

                let t_video = schedule.video.timesteps[step_idx];
                let t_audio = schedule.audio.timesteps[step_idx];
                let step_plan = &plan.row_timestep_plan[step_idx];
                let num_slots = step_plan.unique_timesteps.len();
                if num_slots == 0 || num_slots > 4 {
                    return Err(strassen::Error::Schedule(format!(
                        "expected 1..=4 unique timesteps per step, got {num_slots}"
                    )));
                }
                seq_len_per_step.push(plan.total_tokens());
                unique_slots_per_step.push(num_slots);

                let segments = build_step_segments(
                    step_plan,
                    &plan.token_tags,
                    stage.s_start,
                    stage.s_len,
                );
                // Keep fixed 4-slot AdaLN/timestep tensor shapes across all steps (`temb_silu [4, te_dim]`
                // and `adaln_row [12, 6, h]`) so CUDA Graph geometry only varies if segment boundaries
                // or the dense↔sparse attention regime actually shift, enabling StepGraph replay cleanly
                // across steps within the same regime and fresh capture at the Sol dense↔sparse boundary!
                const FIXED_TIMESTEP_SLOTS: usize = 4;
                let global_seq = plan.total_tokens();
                let protected_prefix = plan.protected_prefix();
                let (sparse_regime, dense_step) = h3_step_attention_regime(
                    ctx.attn_policy(),
                    step_idx,
                    num_steps,
                    global_seq,
                    protected_prefix,
                    self.engine.has_sol_attn(),
                );
                let gh = ref2va_step_geometry_hash(
                    global_seq,
                    stage.s_len,
                    h,
                    stage.eff_chunk,
                    world_size,
                    FIXED_TIMESTEP_SLOTS,
                    protected_prefix,
                    &segments,
                    sparse_regime,
                    dense_step,
                );

                let warm = warm_slot
                    .as_mut()
                    .expect("warm Ref2VaWarmGraphState always populated during step loop");
                let mut temb_silu = warm.temb_silu_backing.clone();
                let mut norm_out_mod = warm.norm_out_mod_backing.clone();

                // 1-2. Timestep MLP (`silu(time_embedder(t))` over sorted unique timesteps, padded to
                //      4 fixed slots) + pack text, locked cond video/audio, and live target video/audio
                //      into `packed_hidden`.
                {
                    #[cfg(feature = "cuda")]
                    let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                    if let (Some(tl1), Some(tl2)) = (
                        &self.weights.pinned.time_linear_1,
                        &self.weights.pinned.time_linear_2,
                    ) {
                        let mut sin_bf16 = Vec::with_capacity(FIXED_TIMESTEP_SLOTS * f_dim * 2);
                        for slot in 0..FIXED_TIMESTEP_SLOTS {
                            let tv = step_plan
                                .unique_timesteps
                                .get(slot)
                                .copied()
                                .unwrap_or(0.0);
                            for v in timestep_sinusoidal_f32(tv, f_dim) {
                                sin_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                            }
                        }
                        let t_sin = ctx.from_host_bf16(&sin_bf16, [FIXED_TIMESTEP_SLOTS, f_dim])?;
                        ctx.scope(|s| {
                            let h1 = silu(s, &tl1.forward(s, &t_sin)?)?;
                            let act = silu(s, &tl2.forward(s, &h1)?)?;
                            copy_into(s, &act, &mut temb_silu)
                        })?;
                    }

                    if let (Some(tbls), Some(backing), Some(host_bf16)) = (
                        &self.adaln_tables,
                        &mut warm.adaln_block_backing,
                        &mut warm.adaln_host_bf16,
                    ) {
                        let mut norm_out_active = norm_out_mod.narrow(0, 0, num_slots)?;
                        populate_adaln_tables_for_step(
                            &ctx,
                            tbls,
                            &step_plan.unique_timesteps,
                            &segments,
                            12,
                            cfg.num_layers,
                            h,
                            &mut norm_out_active,
                            backing,
                            host_bf16,
                        )?;
                    }

                    if stage.s_len > 0 {
                        if let Some(ref rt_full) = refined_text_full {
                            for run in &stage.text_runs {
                                ctx.scope(|s| {
                                    let src = rt_full.narrow(0, run.modality_offset, run.len)?;
                                    let normed =
                                        self.weights.pinned.refiner_final_norm.forward(s, &src)?;
                                    let mut dst = warm
                                        .packed_hidden
                                        .narrow(0, run.local_packed_offset, run.len)?;
                                    copy_into(s, &normed, &mut dst)
                                })?;
                            }
                        }
                        if let Some(ref cl) = cond_video {
                            for run in &stage.cond_video_runs {
                                let src = cl.narrow(0, run.rank_buf_offset, run.len)?;
                                let mut dst = warm
                                    .packed_hidden
                                    .narrow(0, run.local_packed_offset, run.len)?;
                                self.weights.pinned.proj_in.forward_into(&ctx, &src, &mut dst)?;
                            }
                        }
                        if let Some(ref vl) = target_video {
                            for run in &stage.target_video_runs {
                                let src = vl.narrow(0, run.rank_buf_offset, run.len)?;
                                let mut dst = warm
                                    .packed_hidden
                                    .narrow(0, run.local_packed_offset, run.len)?;
                                self.weights.pinned.proj_in.forward_into(&ctx, &src, &mut dst)?;
                            }
                        }
                        if let Some(ref ca) = cond_audio {
                            for run in &stage.cond_audio_runs {
                                let src = ca.narrow(0, run.rank_buf_offset, run.len)?;
                                let mut dst = warm
                                    .packed_hidden
                                    .narrow(0, run.local_packed_offset, run.len)?;
                                self.weights
                                    .pinned
                                    .audio_proj_in
                                    .forward_into(&ctx, &src, &mut dst)?;
                            }
                        }
                        if let Some(ref al) = target_audio {
                            for run in &stage.target_audio_runs {
                                let src = al.narrow(0, run.rank_buf_offset, run.len)?;
                                let mut dst = warm
                                    .packed_hidden
                                    .narrow(0, run.local_packed_offset, run.len)?;
                                self.weights
                                    .pinned
                                    .audio_proj_in
                                    .forward_into(&ctx, &src, &mut dst)?;
                            }
                        }
                    }
                }

                // 3. Execute all 50 main DiT blocks via StreamedBlocks + cached StepGraph + StepCtx::chunked!
                let mut active_hidden = warm.packed_hidden.narrow(0, 0, stage.s_len)?;
                let adaln_backing_ref = warm.adaln_block_backing.as_ref();
                let rope_local_ref = &warm.rope_local;
                let ulysses_bufs_ref = warm.ulysses_bufs.as_ref();
                self.weights.blocks.for_each_with_geometry(
                    &mut ctx,
                    gh,
                    Some(&mut warm.graph),
                    |c, idx, blk| {
                        let adaln_row = match adaln_backing_ref {
                            Some(backing) => Some(backing.narrow(0, idx, 1)?.squeeze(0)?),
                            None => None,
                        };
                        blk.forward(
                            c,
                            idx,
                            step_idx,
                            num_steps,
                            global_seq,
                            protected_prefix,
                            &mut active_hidden,
                            &temb_silu,
                            adaln_row.as_ref(),
                            rope_local_ref,
                            &segments,
                            stage.eff_chunk,
                            ulysses_bufs_ref,
                        )
                    },
                )?;

                // 4. Hard-locked final `norm_out` + `proj_out` / `audio_proj_out` + Euler step:
                //    ONLY target video and target audio rows are updated; ALL condition rows stay frozen!
                {
                    #[cfg(feature = "cuda")]
                    let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                    if let Some(ref nol) = self.weights.pinned.norm_out_linear {
                        nol.forward_into(&ctx, &temb_silu, &mut norm_out_mod)?;
                    }
                    let has_norm_out_mod = self.weights.pinned.norm_out_linear.is_some()
                        || self.adaln_tables.is_some();
                    let v_dt = euler_dt(
                        schedule.video.sigmas[step_idx],
                        schedule.video.sigmas[step_idx + 1],
                        t_video,
                    );
                    let a_dt = euler_dt(
                        schedule.audio.sigmas[step_idx],
                        schedule.audio.sigmas[step_idx + 1],
                        t_audio,
                    );

                    let v_slot = step_plan.slot_for(t_video).ok_or_else(|| {
                        strassen::Error::Schedule(format!(
                            "t_video ({t_video}) missing from step {step_idx} unique_timesteps"
                        ))
                    })?;
                    let a_slot = step_plan.slot_for(t_audio).ok_or_else(|| {
                        strassen::Error::Schedule(format!(
                            "t_audio ({t_audio}) missing from step {step_idx} unique_timesteps"
                        ))
                    })?;

                    if v_dt != 0.0
                        && let Some(ref mut vl) = target_video
                    {
                        let v_mod = norm_out_mod.narrow(0, v_slot, 1)?.squeeze(0)?;
                        let (v_sh, v_sc) = (v_mod.narrow(0, 0, h)?, v_mod.narrow(0, h, h)?);
                        for run in &stage.target_video_runs {
                            let v_hid = warm
                                .packed_hidden
                                .narrow(0, run.local_packed_offset, run.len)?;
                            let vl_run = vl.narrow(0, run.rank_buf_offset, run.len)?;
                            ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                                let len = range.end - range.start;
                                let h_sub = v_hid.narrow(0, range.start, len)?;
                                let normed = if has_norm_out_mod {
                                    self.weights
                                        .pinned
                                        .norm_out_norm
                                        .forward_adaln(cs, &h_sub, &v_sh, &v_sc)?
                                } else {
                                    self.weights.pinned.norm_out_norm.forward(cs, &h_sub)?
                                };
                                let pred = if let Some(ref heads) = self.pdd8_heads {
                                    let pred_f32 = heads
                                        .forward_video(cs, step_idx, &normed)
                                        .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
                                    to_dtype(cs, &pred_f32, DType::Bf16)?
                                } else {
                                    self.weights.pinned.proj_out.forward(cs, &normed)?
                                };
                                let mut vl_sub = vl_run.narrow(0, range.start, len)?;
                                euler_step_in_place(cs, &mut vl_sub, &pred, v_dt)
                            })?;
                        }
                    }

                    if a_dt != 0.0
                        && let Some(ref mut al) = target_audio
                    {
                        let a_mod = norm_out_mod.narrow(0, a_slot, 1)?.squeeze(0)?;
                        let (a_sh, a_sc) = (a_mod.narrow(0, 0, h)?, a_mod.narrow(0, h, h)?);
                        for run in &stage.target_audio_runs {
                            let a_hid = warm
                                .packed_hidden
                                .narrow(0, run.local_packed_offset, run.len)?;
                            let al_run = al.narrow(0, run.rank_buf_offset, run.len)?;
                            ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                                let len = range.end - range.start;
                                let h_sub = a_hid.narrow(0, range.start, len)?;
                                let normed = if has_norm_out_mod {
                                    self.weights
                                        .pinned
                                        .norm_out_norm
                                        .forward_adaln(cs, &h_sub, &a_sh, &a_sc)?
                                } else {
                                    self.weights.pinned.norm_out_norm.forward(cs, &h_sub)?
                                };
                                let pred = if let Some(ref heads) = self.pdd8_heads {
                                    let pred_f32 = heads
                                        .forward_audio(cs, step_idx, &normed)
                                        .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
                                    to_dtype(cs, &pred_f32, DType::Bf16)?
                                } else {
                                    self.weights.pinned.audio_proj_out.forward(cs, &normed)?
                                };
                                let mut al_sub = al_run.narrow(0, range.start, len)?;
                                euler_step_in_place(cs, &mut al_sub, &pred, a_dt)
                            })?;
                        }
                    }
                }

                self.engine.sync_compute()?;
                if ctx.scratch().cursor() != 0 {
                    return Err(strassen::Error::Schedule(format!(
                        "MiniMax-H3 Ref2VA scratch arena leaked {} bytes at end of step {step_idx}",
                        ctx.scratch().cursor()
                    )));
                }
                per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
                cb.on_progress(step_idx, num_steps, f64::from(schedule.video.sigmas[step_idx]));
            }
            Ok(())
        })();

        if let Err(err) = loop_res {
            if let Some(mut warm) = warm_slot.take() {
                if self.engine.is_cuda() {
                    let _ = self.engine.sync_compute();
                }
                warm.graph.invalidate_all();
                drop(warm);
            }
            return Err(err);
        }

        let mut warm = warm_slot
            .take()
            .expect("warm Ref2VaWarmGraphState populated after loop");
        let stats_after = warm.graph.stats();
        self.last_ref2va_graph_stats = if graph_rebuilds == 0 {
            let mut delta = GraphStats::default();
            delta.warmups = stats_after.warmups.saturating_sub(stats_before.warmups);
            delta.captures = stats_after.captures.saturating_sub(stats_before.captures);
            delta.replays = stats_after.replays.saturating_sub(stats_before.replays);
            delta.invalidations = stats_after
                .invalidations
                .saturating_sub(stats_before.invalidations);
            delta.eager_runs = stats_after
                .eager_runs
                .saturating_sub(stats_before.eager_runs);
            delta.capture_fallbacks = stats_after
                .capture_fallbacks
                .saturating_sub(stats_before.capture_fallbacks);
            delta
        } else {
            stats_after
        };

        let out_v = match target_video {
            Some(t) => t,
            None => ctx.from_host_bf16(&[], [0, v_dim])?,
        };
        let out_a = match target_audio {
            Some(t) => t,
            None => ctx.from_host_bf16(&[], [0, a_dim])?,
        };
        let out_cv = match cond_video {
            Some(t) => t,
            None => ctx.from_host_bf16(&[], [0, v_dim])?,
        };
        let out_ca = match cond_audio {
            Some(t) => t,
            None => ctx.from_host_bf16(&[], [0, a_dim])?,
        };
        let telemetry = ctx.telemetry();
        // Refresh `captured_scratch_capacity` after the loop so any cold Step-0 scratch auto-grow
        // matches `ctx.scratch().capacity_bytes()` on Request #2!
        warm.captured_scratch_capacity = ctx.scratch().capacity_bytes();
        self.cached_ctx = Some(ctx);
        if graph_rebuilds == 0 {
            self.warm_ref2va_graph = Some(warm);
        } else {
            if self.engine.is_cuda() {
                let _ = self.engine.sync_compute();
            }
            warm.graph.invalidate_all();
            drop(warm);
        }

        Ok(Ref2VaDenoiseOutput {
            target_video: out_v,
            target_audio: out_a,
            condition_video: out_cv,
            condition_audio: out_ca,
            per_step_ms,
            telemetry,
            eff_chunk: stage.eff_chunk,
            seq_len_per_step,
            unique_slots_per_step,
            graph_rebuilds,
        })
    }
}

/// Output of [`MinimaxH3Pipeline::denoise_ref2va`].
pub struct Ref2VaDenoiseOutput {
    /// Denoised target video rows owned by this rank (`[target_video_rows, video_patch_dim]`).
    pub target_video: Tensor,
    /// Denoised target audio rows owned by this rank (`[target_audio_rows, audio_in_channels]`).
    pub target_audio: Tensor,
    /// Hard-locked visual condition rows owned by this rank (bit-exact unchanged).
    pub condition_video: Tensor,
    /// Hard-locked clean audio condition rows owned by this rank (bit-exact unchanged).
    pub condition_audio: Tensor,
    pub per_step_ms: Vec<f64>,
    pub telemetry: strassen::ctx::StepTelemetry,
    pub eff_chunk: usize,
    /// Global sequence length executed on each step (contracts when `ClipRows::release()` fires).
    pub seq_len_per_step: Vec<usize>,
    /// Number of deduplicated unique timestep slots (`1..=4`) executed on each step.
    pub unique_slots_per_step: Vec<usize>,
    /// Number of `StepGraph` rebuilds triggered by mid-loop `ClipRows::release()`.
    pub graph_rebuilds: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackedRun {
    /// Offset in the global modality stream (e.g., `0..num_condition_video_rows`).
    modality_offset: usize,
    /// Offset in this rank's local compacted stream tensor (`0..rank_owned_len`).
    rank_buf_offset: usize,
    /// Offset in this rank's local `packed_hidden[0..s_len]`.
    local_packed_offset: usize,
    len: usize,
}

fn build_local_runs(indices: &[usize], s_start: usize, s_end: usize) -> (Vec<PackedRun>, usize) {
    let mut runs: Vec<PackedRun> = Vec::new();
    let mut rank_cursor = 0usize;
    for (mod_idx, &global_pos) in indices.iter().enumerate() {
        if global_pos < s_start || global_pos >= s_end {
            continue;
        }
        let local_pos = global_pos - s_start;
        if let Some(last) = runs.last_mut()
            && last.modality_offset + last.len == mod_idx
            && last.local_packed_offset + last.len == local_pos
        {
            last.len += 1;
        } else {
            runs.push(PackedRun {
                modality_offset: mod_idx,
                rank_buf_offset: rank_cursor,
                local_packed_offset: local_pos,
                len: 1,
            });
        }
        rank_cursor += 1;
    }
    (runs, rank_cursor)
}

fn same_modality_coverage(a: &[PackedRun], b: &[PackedRun]) -> bool {
    let total_a: usize = a.iter().map(|r| r.len).sum();
    let total_b: usize = b.iter().map(|r| r.len).sum();
    if total_a != total_b {
        return false;
    }
    if total_a == 0 {
        return true;
    }
    // Verify identical global modality offsets covered in identical order.
    let mut flat_a = Vec::with_capacity(total_a);
    for r in a {
        flat_a.extend(r.modality_offset..r.modality_offset + r.len);
    }
    let mut flat_b = Vec::with_capacity(total_b);
    for r in b {
        flat_b.extend(r.modality_offset..r.modality_offset + r.len);
    }
    flat_a == flat_b
}

/// Evaluate the per-step dense vs. sparse attention regime for `StepGraph` cache keying using a
/// representative non-outlier main DiT block (`layer = 2`). Including both `sparse_regime` and
/// `dense_step` in the geometry hash guarantees `StepGraph` invalidates and captures a fresh CUDA
/// Graph at the Sol dense↔sparse boundary (e.g. Step 3 -> Step 4 under `4+4` Turbo) instead of
/// replaying a dense Step-1 graph across sparse steps.
fn h3_step_attention_regime(
    policy: &AttentionPolicy,
    step_idx: usize,
    num_steps: usize,
    global_seq: usize,
    protected_prefix: usize,
    has_sol_attn: bool,
) -> (usize, usize) {
    let is_sparse = has_sol_attn
        && policy.is_sparse_call(
            2,
            step_idx,
            num_steps,
            global_seq,
            protected_prefix,
            false,
        );
    let sparse_regime = usize::from(is_sparse);
    // For sparse Sol policies, every non-sparse step (dense-first steps, prefix-heavy clips, or
    // `< min_seq_len` clips) executes the exact same dense fallback backend regardless of
    // `step_idx`, so `dense_step` tracks `!is_sparse` to avoid spurious StepGraph recapture.
    let dense_step = if policy.backend.is_sparse() {
        usize::from(!is_sparse)
    } else {
        usize::from(policy.should_use_dense(2, step_idx, num_steps))
    };
    (sparse_regime, dense_step)
}

fn h3_denoise_step_geometry_hash(
    total_tokens: usize,
    s_r: usize,
    h: usize,
    eff_chunk: usize,
    world_size: usize,
    sparse_regime: usize,
    dense_step: usize,
) -> u64 {
    geometry_hash(&[
        total_tokens,
        s_r,
        h,
        eff_chunk,
        world_size,
        sparse_regime,
        dense_step,
    ])
}

#[allow(clippy::too_many_arguments)]
fn ref2va_step_geometry_hash(
    total_tokens: usize,
    s_len: usize,
    h: usize,
    eff_chunk: usize,
    world_size: usize,
    num_slots: usize,
    protected_prefix: usize,
    segments: &[PackedSegment],
    sparse_regime: usize,
    dense_step: usize,
) -> u64 {
    let mut dims = Vec::with_capacity(10 + segments.len() * 4);
    dims.extend_from_slice(&[
        total_tokens,
        s_len,
        h,
        eff_chunk,
        world_size,
        num_slots,
        protected_prefix,
        segments.len(),
        sparse_regime,
        dense_step,
    ]);
    for seg in segments {
        dims.push(seg.start);
        dims.push(seg.len);
        dims.push(seg.t_slot);
        dims.push(usize::from(seg.tag));
    }
    geometry_hash(&dims)
}

fn build_step_segments(
    step_plan: &StepTimestepPlan,
    token_tags: &[u8],
    s_start: usize,
    s_len: usize,
) -> Vec<PackedSegment> {
    let mut segs: Vec<PackedSegment> = Vec::new();
    for r in 0..s_len {
        let g = s_start + r;
        let t_slot = step_plan.timestep_indices[g];
        let tag = token_tags[g];
        if let Some(last) = segs.last_mut()
            && last.t_slot == t_slot
            && last.tag == tag
        {
            last.len += 1;
        } else {
            segs.push(PackedSegment {
                start: r,
                len: 1,
                t_slot,
                tag,
            });
        }
    }
    segs
}

fn upload_runs_bf16(
    ctx: &StepCtx,
    stream_f32: &[f32],
    runs: &[PackedRun],
    total_rows: usize,
    row_width: usize,
) -> strassen::Result<Option<Tensor>> {
    if total_rows == 0 {
        return Ok(None);
    }
    let mut raw = Vec::with_capacity(total_rows * row_width * 2);
    for run in runs {
        let src_start = run.modality_offset * row_width;
        let src_end = (run.modality_offset + run.len) * row_width;
        raw.extend_from_slice(&f32_slice_to_bf16_bytes(&stream_f32[src_start..src_end]));
    }
    Ok(Some(ctx.from_host_bf16(&raw, [total_rows, row_width])?))
}

/// All-gather a mid-loop denoised target stream (`target_video` or `target_audio`) across all
/// Ulysses ranks after `ClipRows::release()` shifts sequence partition boundaries, then narrow
/// out this rank's new owned [`PackedRun`] slices into a fresh persistent tensor.
fn reshard_ref2va_target_stream(
    ctx: &StepCtx,
    engine: &Engine,
    prev_local: Option<&Tensor>,
    prev_rank_counts: &[usize],
    new_runs: &[PackedRun],
    new_total_rows: usize,
    row_width: usize,
) -> strassen::Result<Option<Tensor>> {
    ctx.scope(|s| {
        let local_t = match prev_local {
            Some(t) => t.clone(),
            None => s.from_host_bf16(&[], [0, row_width])?,
        };
        let full = s.all_gather_sequence_ragged_dim(&local_t, 0, prev_rank_counts)?;
        let out = if new_total_rows > 0 {
            let new_buf = s.alloc_persistent([new_total_rows, row_width], DType::Bf16)?;
            for run in new_runs {
                let src = full.narrow(0, run.modality_offset, run.len)?;
                let mut dst = new_buf.narrow(0, run.rank_buf_offset, run.len)?;
                copy_into(s, &src, &mut dst)?;
            }
            Some(new_buf)
        } else {
            None
        };
        // Synchronize compute stream before releasing scratch `full` and previous `target_*`
        // buffers so in-flight NCCL P2P sends/recvs and D2D copies drain cleanly.
        engine.sync_compute()?;
        Ok(out)
    })
}

struct Ref2VaStageRuns {
    s_start: usize,
    s_len: usize,
    eff_chunk: usize,
    text_runs: Vec<PackedRun>,
    cond_video_runs: Vec<PackedRun>,
    cond_video_len: usize,
    target_video_runs: Vec<PackedRun>,
    target_video_len: usize,
    cond_audio_runs: Vec<PackedRun>,
    cond_audio_len: usize,
    target_audio_runs: Vec<PackedRun>,
    target_audio_len: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_ref2va_runs(
    engine: &Engine,
    plan: &Ref2VaPackedPlan,
    chunk_tokens: Option<usize>,
    world_size: usize,
    rank: usize,
    heads: usize,
    hd: usize,
) -> strassen::Result<Ref2VaStageRuns> {
    let total_tokens = plan.total_tokens();
    let uplan = UlyssesPlan::new(world_size, total_tokens, heads, hd)?;
    let s_start = uplan.seq_offset(rank);
    let s_len = uplan.seq_count(rank);
    let s_end = s_start + s_len;

    let eff_chunk = chunk_tokens
        .or_else(|| {
            MinimaxH3Model::recommended_chunk_tokens(
                Some(engine.vram_budget_bytes()),
                total_tokens,
            )
        })
        .unwrap_or(s_len)
        .clamp(1, s_len.max(1));

    let (text_runs, _) = build_local_runs(&plan.text_indices, s_start, s_end);
    let (cond_video_runs, cond_video_len) = build_local_runs(
        &plan.video_indices[..plan.num_condition_video_rows],
        s_start,
        s_end,
    );
    let (target_video_runs, target_video_len) = build_local_runs(
        &plan.video_indices[plan.num_condition_video_rows..],
        s_start,
        s_end,
    );
    let (cond_audio_runs, cond_audio_len) = build_local_runs(
        &plan.audio_indices[..plan.num_condition_audio_rows],
        s_start,
        s_end,
    );
    let (target_audio_runs, target_audio_len) = build_local_runs(
        &plan.audio_indices[plan.num_condition_audio_rows..],
        s_start,
        s_end,
    );

    Ok(Ref2VaStageRuns {
        s_start,
        s_len,
        eff_chunk,
        text_runs,
        cond_video_runs,
        cond_video_len,
        target_video_runs,
        target_video_len,
        cond_audio_runs,
        cond_audio_len,
        target_audio_runs,
        target_audio_len,
    })
}

impl Ref2VaWarmGraphState {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        ctx: &StepCtx,
        plan: &Ref2VaPackedPlan,
        cfg: &MinimaxH3Config,
        key: Ref2VaWarmGraphKey,
        captured_scratch_capacity: usize,
        h: usize,
        heads: usize,
        hd: usize,
        te_dim: usize,
        rotary_dim: usize,
    ) -> strassen::Result<Self> {
        let half_rotary = rotary_dim / 2;
        let (cos_vec, sin_vec) =
            build_h3_rope_tables(&plan.position_ids, cfg.rope_freq_dim, cfg.rope_theta);
        let row_start = key.s_start * half_rotary;
        let row_end = (key.s_start + key.s_len) * half_rotary;
        let rope_cos = ctx.from_host_f32(&cos_vec[row_start..row_end], [key.s_len, half_rotary])?;
        let rope_sin = ctx.from_host_f32(&sin_vec[row_start..row_end], [key.s_len, half_rotary])?;
        let rope_local = RopeTable::from_cos_sin(
            rope_cos.clone(),
            rope_sin.clone(),
            rotary_dim,
            RopeLayout::SplitHalf,
        )?;

        let packed_hidden = ctx.alloc_persistent([key.s_len.max(1), h], DType::Bf16)?;
        let temb_silu_backing = ctx.from_host_bf16(&vec![0u8; 4 * te_dim * 2], [4, te_dim])?;
        let norm_out_mod_backing = ctx.alloc_persistent([4, 2 * h], DType::Bf16)?;
        let (adaln_block_backing, adaln_host_bf16) = if key.has_adaln_tables {
            let backing = ctx.alloc_persistent([cfg.num_layers, 12, 6, h], DType::Bf16)?;
            let host = vec![0u8; cfg.num_layers * 12 * 6 * h * 2];
            (Some(backing), Some(host))
        } else {
            (None, None)
        };
        let ulysses_bufs = if key.has_ulysses_bufs {
            Some(UlyssesAttnBuffers {
                q: ctx.alloc_persistent([1, key.s_len, heads, hd], DType::Bf16)?,
                k: ctx.alloc_persistent([1, key.s_len, heads, hd], DType::Bf16)?,
                v: ctx.alloc_persistent([1, key.s_len, heads, hd], DType::Bf16)?,
                out: ctx.alloc_persistent([1, key.s_len, heads, hd], DType::Bf16)?,
            })
        } else {
            None
        };

        Ok(Self {
            graph: StepGraph::new(key.use_graphs),
            key,
            captured_scratch_capacity,
            packed_hidden,
            temb_silu_backing,
            norm_out_mod_backing,
            adaln_block_backing,
            adaln_host_bf16,
            rope_cos,
            rope_sin,
            rope_local,
            last_position_ids: plan.position_ids.clone(),
            ulysses_bufs,
        })
    }

    fn refresh_rope(
        &mut self,
        ctx: &StepCtx,
        plan: &Ref2VaPackedPlan,
        cfg: &MinimaxH3Config,
        rotary_dim: usize,
    ) -> strassen::Result<()> {
        if position_ids_bits_eq(&self.last_position_ids, &plan.position_ids) {
            return Ok(());
        }
        if self.key.s_len > 0 {
            let half_rotary = rotary_dim / 2;
            let (cos_vec, sin_vec) =
                build_h3_rope_tables(&plan.position_ids, cfg.rope_freq_dim, cfg.rope_theta);
            let row_start = self.key.s_start * half_rotary;
            let row_end = (self.key.s_start + self.key.s_len) * half_rotary;
            let new_cos =
                ctx.from_host_f32(&cos_vec[row_start..row_end], [self.key.s_len, half_rotary])?;
            let new_sin =
                ctx.from_host_f32(&sin_vec[row_start..row_end], [self.key.s_len, half_rotary])?;
            copy_into(ctx, &new_cos, &mut self.rope_cos)?;
            copy_into(ctx, &new_sin, &mut self.rope_sin)?;
        }
        self.last_position_ids = plan.position_ids.clone();
        Ok(())
    }
}

impl Pipeline for MinimaxH3Pipeline {
    fn family(&self) -> &'static str {
        "minimax-h3"
    }

    fn variant(&self) -> &str {
        &self.variant_label
    }

    fn supported_tasks(&self) -> &[TaskKind] {
        &[
            TaskKind::TextToVideo,
            TaskKind::ImageToVideo,
            TaskKind::AudioVideo,
            TaskKind::VideoContinue,
            TaskKind::VideoRetake,
        ]
    }

    fn generate(
        &mut self,
        req: &GenerateRequest,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<GenerateOutput> {
        if !self.supports_task(req.task) {
            return Err(strassen::Error::Unsupported(format!(
                "MinimaxH3Pipeline does not support task {:?}",
                req.task
            )));
        }
        let aligned_frames = align_num_frames(req.frames)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let text_tokens = 4usize;
        let anchors = if matches!(req.task, TaskKind::ImageToVideo) {
            vec![KeyframeAnchor::First]
        } else {
            Vec::new()
        };
        let geom = H3SequenceGeometry::build(
            req.width,
            req.height,
            aligned_frames,
            text_tokens,
            anchors,
        )
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let schedule = H3DualSchedule::build(req.steps.max(1), req.turbo)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let cfg = &self.weights.config;
        let v_in = deterministic_bf16_vec(
            req.seed,
            geom.target_video_tokens * cfg.video_patch_dim() as usize,
            1.0,
        );
        let a_in = deterministic_bf16_vec(
            req.seed ^ 0x1111,
            geom.audio_tokens * cfg.audio_in_channels as usize,
            1.0,
        );
        let p_in = deterministic_bf16_vec(
            req.seed ^ 0x2222,
            geom.text_tokens * cfg.text_dim as usize,
            0.25,
        );
        let c_in = if geom.condition_video_tokens > 0 {
            Some(deterministic_bf16_vec(
                req.seed ^ 0x3333,
                geom.condition_video_tokens * cfg.video_patch_dim() as usize,
                0.5,
            ))
        } else {
            None
        };
        let (v_out, a_out, _, telemetry, _) = self.denoise(
            &geom,
            &schedule,
            &v_in,
            &a_in,
            &p_in,
            c_in.as_deref(),
            req.quant_policy.clone(),
            req.attn_policy.clone(),
            cb,
        )?;
        Ok(GenerateOutput::new(telemetry)
            .with_latents(v_out)
            .with_audio(a_out))
    }
}

// ============================================================================
// Benchmark & Parity Config, Helpers, HostTimeEmbedder, and CUDA Entry Point
// ============================================================================

#[derive(Debug, Clone)]
pub struct H3BenchConfig {
    pub variant: MinimaxH3Variant,
    pub store_path: Option<PathBuf>,
    pub synthetic: bool,
    pub sidecar_path: PathBuf,
    pub device: i32,
    pub gpus: usize,
    pub world_size: Option<usize>,
    pub rank: usize,
    pub quant_policy: QuantPolicy,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub text_tokens: usize,
    pub keyframe_anchors: Vec<KeyframeAnchor>,
    pub steps: usize,
    pub turbo: bool,
    pub seed: u64,
    pub vram_limit_bytes: Option<u64>,
    pub chunk_tokens: Option<usize>,
    pub use_vmm: bool,
    pub use_graphs: bool,
    pub load_inputs: Option<PathBuf>,
    pub dump_latent: Option<PathBuf>,
}

impl Default for H3BenchConfig {
    fn default() -> Self {
        Self {
            variant: MinimaxH3Variant::Fl2va,
            store_path: None,
            synthetic: true,
            sidecar_path: PathBuf::from("libstrassen_kernels_sm89.so"),
            device: 0,
            gpus: 1,
            world_size: None,
            rank: 0,
            quant_policy: QuantPolicy::auto(),
            width: H3_DEFAULT_WIDTH,
            height: H3_DEFAULT_HEIGHT,
            num_frames: 124,
            text_tokens: 128,
            keyframe_anchors: Vec::new(),
            steps: H3_TURBO_EVALUATIONS,
            turbo: true,
            seed: 42,
            vram_limit_bytes: None,
            chunk_tokens: None,
            use_vmm: true,
            use_graphs: true,
            load_inputs: None,
            dump_latent: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H3BenchReport {
    pub model: String,
    pub variant: String,
    pub sm_code: u32,
    pub gpus: usize,
    pub devices: Vec<i32>,
    pub nccl_version: Option<i32>,
    pub lane: String,
    pub sdpa_backend: String,
    pub head_shards: Vec<usize>,
    pub seq_shards: Vec<usize>,
    pub synthetic_weights: bool,
    pub use_vmm: bool,
    pub use_graphs: bool,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub num_latent_frames: u32,
    pub video_tokens: usize,
    pub audio_tokens: usize,
    pub text_tokens: usize,
    pub total_tokens: usize,
    pub chunk_tokens: usize,
    pub steps: usize,
    pub turbo: bool,
    pub num_layers: usize,
    pub num_refiner_layers: usize,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub vram_limit_gib: Option<f64>,
    pub process_init_ms: f64,
    pub disk_load_ms: f64,
    pub disk_bytes_read: u64,
    pub disk_gbps: f64,
    pub initial_upload_ms: f64,
    pub graph_capture_ms: f64,
    pub per_step_ms: Vec<f64>,
    pub step0_ms: f64,
    pub steady_step_ms: f64,
    pub mean_block_ms: f64,
    pub all_to_all_comm_ms: f64,
    pub sdpa_ms: f64,
    pub p2p_total_bytes_per_step: usize,
    pub nvlink_effective_gbps_per_gpu: f64,
    pub nvlink_agg_gbps: f64,
    pub total_denoise_ms: f64,
    pub h2d_bytes_moved: u64,
    pub h2d_bytes_per_step: Vec<u64>,
    pub evictions: u64,
    pub prefetch_stall_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_vram_gib: f64,
    pub peak_vram_gib_per_gpu: f64,
    pub peak_vram_gib_by_rank: Vec<f64>,
    pub total_vram_bytes: u64,
    pub peak_host_rss_bytes: u64,
    pub non_finite_count: usize,
    pub latent_l2_norm: f64,
    pub video_latent_stats: TensorStats,
    pub audio_latent_stats: TensorStats,
    pub dumped_video_latent_path: Option<String>,
    pub dumped_audio_latent_path: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParityInputMeta {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub num_frames: Option<u32>,
    pub text_tokens: Option<usize>,
    pub steps: Option<usize>,
    pub turbo: Option<bool>,
}

pub fn read_peak_host_rss_bytes() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest
                .split_whitespace()
                .next()
                .and_then(|tok| tok.parse::<u64>().ok())
                .unwrap_or(0)
                .saturating_mul(1024);
        }
    }
    0
}

pub fn summarize_bf16_bytes(raw: &[u8]) -> (Vec<f32>, TensorStats) {
    let values = bf16_bytes_to_f32(raw);
    let stats = summarize_f32(&values);
    (values, stats)
}

pub fn f32_bytes_to_bf16_bytes(raw_f32: &[u8]) -> Result<Vec<u8>> {
    convert_bytes_to_bf16("F32", raw_f32).map_err(|e| MinimaxH3Error::Config(e.to_string()))
}

pub fn load_input_tensor_bf16(dir: &Path, stem: &str, expected_elems: usize) -> Result<Vec<u8>> {
    let bf16_path = dir.join(format!("{stem}.bf16"));
    if bf16_path.exists() {
        let bytes = std::fs::read(&bf16_path)?;
        if bytes.len() != expected_elems * 2 {
            return Err(MinimaxH3Error::Config(format!(
                "{} has {} bytes, expected {}",
                bf16_path.display(),
                bytes.len(),
                expected_elems * 2
            )));
        }
        return Ok(bytes);
    }
    let f32_path = dir.join(format!("{stem}.f32"));
    if f32_path.exists() {
        let bytes = std::fs::read(&f32_path)?;
        if bytes.len() != expected_elems * 4 {
            return Err(MinimaxH3Error::Config(format!(
                "{} has {} bytes, expected {}",
                f32_path.display(),
                bytes.len(),
                expected_elems * 4
            )));
        }
        return f32_bytes_to_bf16_bytes(&bytes);
    }
    Err(MinimaxH3Error::Config(format!(
        "missing parity input tensor {stem}.bf16 or {stem}.f32 in {}",
        dir.display()
    )))
}

/// Exact FP32 host `time_embedder` helper matching Diffusers `_keep_in_fp32_modules`.
#[derive(Debug, Clone)]
pub struct HostTimeEmbedder {
    pub freq_dim: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl HostTimeEmbedder {
    pub fn synthetic(freq_dim: usize, hidden_dim: usize, out_dim: usize, seed: u64) -> Self {
        let mut state = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        let mut next_f32 = |scale: f32| -> f32 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let sample = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            (((sample >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0) * scale
        };
        Self {
            freq_dim,
            hidden_dim,
            out_dim,
            w1: (0..(hidden_dim * freq_dim)).map(|_| next_f32(0.01)).collect(),
            b1: vec![0.0; hidden_dim],
            w2: (0..(out_dim * hidden_dim)).map(|_| next_f32(0.01)).collect(),
            b2: vec![0.0; out_dim],
        }
    }

    pub fn embed_silu_bf16(&self, t: f32) -> Vec<u8> {
        let sin_in = timestep_sinusoidal_f32(t, self.freq_dim);
        let mut h = vec![0.0_f32; self.hidden_dim];
        for (r, h_out) in h.iter_mut().enumerate() {
            let row = &self.w1[r * self.freq_dim..(r + 1) * self.freq_dim];
            let acc: f32 = self.b1[r] + row.iter().zip(sin_in.iter()).map(|(&w, &x)| w * x).sum::<f32>();
            *h_out = acc / (1.0_f32 + (-acc).exp());
        }
        let mut out_bf16 = Vec::with_capacity(self.out_dim * 2);
        for r in 0..self.out_dim {
            let row = &self.w2[r * self.hidden_dim..(r + 1) * self.hidden_dim];
            let acc: f32 = self.b2[r] + row.iter().zip(h.iter()).map(|(&w, &x)| w * x).sum::<f32>();
            let act = acc / (1.0_f32 + (-acc).exp());
            out_bf16.extend_from_slice(&f32_to_bf16_bits(act).to_le_bytes());
        }
        out_bf16
    }
}

/// Run MiniMax-H3 benchmark on CUDA via `strassen::v1` (single-GPU or with injected `ProcessGroup`).
#[cfg(feature = "cuda")]
pub fn run_cuda_benchmark(
    cfg: &H3BenchConfig,
    dist: Option<Arc<ProcessGroup>>,
) -> Result<H3BenchReport> {
    use std::fs::File;
    use std::io::Write;

    use strassen::engine::EngineConfig;
    use strassen::model::NoopCallbacks;
    use tensorfs::store::Checkpoint;

    let init_t0 = Instant::now();
    let world_size = cfg.world_size.unwrap_or(cfg.gpus).max(1);
    if !cfg.synthetic && cfg.store_path.is_none() {
        return Err(MinimaxH3Error::Config(
            "specify either --store <PATH> or --synthetic".into(),
        ));
    }

    // Multi-GPU Ulysses entry point: initialize a safe `ProcessGroup::init_all(&devices)` clique
    // natively through `strassen::v1` and execute one OS thread per GPU rank.
    if world_size > 1 && dist.is_none() {
        let devices: Vec<i32> = (0..world_size).map(|i| cfg.device + i as i32).collect();
        let groups = ProcessGroup::init_all(&devices)?;
        let nccl_version = groups[0].nccl_version();
        let rank_reports: Vec<Result<H3BenchReport>> = std::thread::scope(|scope| {
            let handles: Vec<_> = groups
                .iter()
                .enumerate()
                .map(|(rank, pg)| {
                    let mut rank_cfg = cfg.clone();
                    rank_cfg.device = devices[rank];
                    rank_cfg.rank = rank;
                    if rank > 0 {
                        rank_cfg.dump_latent = None;
                    }
                    let pg_rank = Arc::clone(pg);
                    scope.spawn(move || {
                        struct RevokeOnUnwind {
                            pg: Arc<ProcessGroup>,
                            armed: bool,
                        }
                        impl Drop for RevokeOnUnwind {
                            fn drop(&mut self) {
                                if self.armed {
                                    let _ = self
                                        .pg
                                        .revoke_on_cancel(std::time::Duration::from_secs(5));
                                }
                            }
                        }

                        // RAII guard ensures BOTH `Err` returns AND panics revoke the NCCL clique
                        // cleanly so peer rank threads never deadlock.
                        let mut guard = RevokeOnUnwind {
                            pg: Arc::clone(&pg_rank),
                            armed: true,
                        };
                        let res = run_cuda_benchmark(&rank_cfg, Some(pg_rank));
                        if res.is_ok() {
                            guard.armed = false;
                        }
                        res
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(MinimaxH3Error::Config(
                            "MiniMax-H3 Ulysses rank worker thread panicked".into(),
                        ))
                    })
                })
                .collect()
        });
        let mut reports = Vec::with_capacity(world_size);
        for res in rank_reports {
            reports.push(res?);
        }
        let peak_by_rank: Vec<f64> = reports.iter().map(|r| r.peak_vram_gib).collect();
        let max_peak = peak_by_rank.iter().copied().fold(0.0_f64, f64::max);
        let mut primary = reports.into_iter().next().expect("world_size >= 2");
        primary.devices = devices;
        primary.nccl_version = nccl_version;
        primary.peak_vram_gib_by_rank = peak_by_rank;
        primary.peak_vram_gib_per_gpu = max_peak;
        primary.peak_vram_gib = max_peak;
        return Ok(primary);
    }

    let mut eng_cfg = EngineConfig::new()
        .with_device(cfg.device)
        .with_sidecar_path(cfg.sidecar_path.clone());
    if let Some(lim) = cfg.vram_limit_bytes {
        eng_cfg = eng_cfg.with_vram_budget_bytes(lim);
    }
    let engine = Engine::cuda(eng_cfg)?;
    let process_init_ms = init_t0.elapsed().as_secs_f64() * 1000.0;

    let load_t0 = Instant::now();
    let base_cfg = match cfg.variant {
        MinimaxH3Variant::Ref2va => MinimaxH3Config::ref2va(),
        _ => MinimaxH3Config::fl2va(),
    };
    let (model_cfg, loader) = if let Some(ref store) = cfg.store_path {
        let ck = Arc::new(Checkpoint::folder(store, None).map_err(strassen::Error::from)?);
        let comp_name = cfg.variant.component_name();
        let comp = ck.component(comp_name).map_err(strassen::Error::from)?;
        let mcfg = MinimaxH3Config::from_component(comp)?;
        let ldr = WeightLoader::from_checkpoint_live(
            Arc::clone(&engine),
            ck,
            comp_name,
            cfg.quant_policy.clone(),
        )?;
        (mcfg, ldr)
    } else {
        let lane = cfg.quant_policy.resolve_lane(
            "transformer_blocks.0.attn.to_q.weight",
            QuantLane::Bf16,
            engine.arch(),
        );
        (
            base_cfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), lane, cfg.seed),
        )
    };
    let weights = MinimaxH3Weights::load(&model_cfg, &loader)?;
    let manifest = loader.finish_manifest();
    let initial_upload_ms = load_t0.elapsed().as_secs_f64() * 1000.0;

    let geom = H3SequenceGeometry::build(
        cfg.width,
        cfg.height,
        cfg.num_frames,
        cfg.text_tokens,
        cfg.keyframe_anchors.clone(),
    )?;
    let topo = H3UlyssesTopology::build(world_size, &geom, &model_cfg)?;
    let schedule = H3DualSchedule::build(cfg.steps, cfg.turbo)?;

    let v_elems = geom.target_video_tokens * model_cfg.video_patch_dim() as usize;
    let a_elems = geom.audio_tokens * model_cfg.audio_in_channels as usize;
    let p_elems = geom.text_tokens * model_cfg.text_dim as usize;
    let (v_in, a_in, p_in) = if let Some(ref dir) = cfg.load_inputs {
        (
            load_input_tensor_bf16(dir, "video_latent", v_elems)?,
            load_input_tensor_bf16(dir, "audio_latent", a_elems)?,
            load_input_tensor_bf16(dir, "prompt_embeds", p_elems)?,
        )
    } else {
        (
            deterministic_bf16_vec(cfg.seed, v_elems, 1.0),
            deterministic_bf16_vec(cfg.seed ^ 0x1111, a_elems, 1.0),
            deterministic_bf16_vec(cfg.seed ^ 0x2222, p_elems, 0.25),
        )
    };
    let c_in = if geom.condition_video_tokens > 0 {
        let c_elems = geom.condition_video_tokens * model_cfg.video_patch_dim() as usize;
        if let Some(ref dir) = cfg.load_inputs {
            Some(load_input_tensor_bf16(dir, "cond_video_latent", c_elems)?)
        } else {
            Some(deterministic_bf16_vec(cfg.seed ^ 0x3333, c_elems, 0.5))
        }
    } else {
        None
    };

    let nccl_version = dist.as_ref().and_then(|pg| pg.nccl_version());
    let mut pipe = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, cfg.use_graphs)
        .with_chunk_tokens(cfg.chunk_tokens);
    if let Some(pg) = dist {
        pipe = pipe.with_dist(pg);
    }
    let mut cb = NoopCallbacks::new();
    let (v_lat, a_lat, per_step_ms, telemetry, eff_chunk) = pipe.denoise(
        &geom,
        &schedule,
        &v_in,
        &a_in,
        &p_in,
        c_in.as_deref(),
        cfg.quant_policy.clone(),
        AttentionPolicy::auto(),
        &mut cb,
    )?;

    let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 4096)?;
    let (v_f32, video_latent_stats) = summarize_bf16_bytes(&v_lat.to_host_bytes(&dl_ctx)?);
    let (a_f32, audio_latent_stats) = summarize_bf16_bytes(&a_lat.to_host_bytes(&dl_ctx)?);

    let (dumped_video_latent_path, dumped_audio_latent_path) = if let Some(ref p) = cfg.dump_latent {
        let mut vf = File::create(p)?;
        for &v in &v_f32 {
            vf.write_all(&v.to_le_bytes())?;
        }
        let ap = p.with_extension("audio.f32");
        let mut af = File::create(&ap)?;
        for &v in &a_f32 {
            af.write_all(&v.to_le_bytes())?;
        }
        (Some(p.display().to_string()), Some(ap.display().to_string()))
    } else {
        (None, None)
    };

    let total_denoise_ms: f64 = per_step_ms.iter().sum();
    let step0_ms = per_step_ms.first().copied().unwrap_or(0.0);
    let steady_step_ms = if per_step_ms.len() > 1 {
        per_step_ms[1..].iter().sum::<f64>() / ((per_step_ms.len() - 1) as f64)
    } else {
        step0_ms
    };
    let mean_block_ms = steady_step_ms / (model_cfg.num_layers.max(1) as f64);
    let gib = (1u64 << 30) as f64;
    let peak_vram_bytes = telemetry.scratch_high_water_bytes as u64 + manifest.pinned_bytes();
    let peak_gib = peak_vram_bytes as f64 / gib;
    let resolved_lane = cfg.quant_policy.resolve_lane(
        "transformer_blocks.0.attn.to_q.weight",
        QuantLane::Bf16,
        engine.arch(),
    );

    Ok(H3BenchReport {
        model: pipe.variant().to_owned(),
        variant: cfg.variant.component_name().to_owned(),
        sm_code: engine.arch().sm_code(),
        gpus: world_size,
        devices: (0..world_size).map(|i| cfg.device + i as i32).collect(),
        nccl_version,
        lane: lane_report_name(resolved_lane).to_owned(),
        sdpa_backend: "strassen-v1".into(),
        head_shards: topo.plan.head_counts().to_vec(),
        seq_shards: topo.plan.seq_counts().to_vec(),
        synthetic_weights: cfg.synthetic,
        use_vmm: cfg.use_vmm,
        use_graphs: cfg.use_graphs,
        width: geom.width,
        height: geom.height,
        num_frames: geom.num_frames,
        num_latent_frames: geom.num_latent_frames,
        video_tokens: geom.target_video_tokens,
        audio_tokens: geom.audio_tokens,
        text_tokens: geom.text_tokens,
        total_tokens: geom.total_tokens,
        chunk_tokens: eff_chunk,
        steps: per_step_ms.len(),
        turbo: cfg.turbo,
        num_layers: model_cfg.num_layers,
        num_refiner_layers: model_cfg.num_refiner_layers,
        weight_bytes: manifest.total_logical_bytes(),
        activation_bytes: telemetry.scratch_high_water_bytes as u64,
        vram_limit_gib: cfg.vram_limit_bytes.map(|b| b as f64 / gib),
        process_init_ms,
        disk_load_ms: 0.0,
        disk_bytes_read: 0,
        disk_gbps: 0.0,
        initial_upload_ms,
        graph_capture_ms: 0.0,
        per_step_ms,
        step0_ms,
        steady_step_ms,
        mean_block_ms,
        all_to_all_comm_ms: 0.0,
        sdpa_ms: 0.0,
        p2p_total_bytes_per_step: topo.plan.total_attention_p2p_bytes(2) * model_cfg.num_layers,
        nvlink_effective_gbps_per_gpu: 0.0,
        nvlink_agg_gbps: 0.0,
        total_denoise_ms,
        h2d_bytes_moved: 0,
        h2d_bytes_per_step: Vec::new(),
        evictions: 0,
        prefetch_stall_ms: 0.0,
        peak_vram_bytes,
        peak_vram_gib: peak_gib,
        peak_vram_gib_per_gpu: peak_gib,
        peak_vram_gib_by_rank: vec![peak_gib; world_size],
        total_vram_bytes: engine.vram_budget_bytes(),
        peak_host_rss_bytes: read_peak_host_rss_bytes(),
        non_finite_count: video_latent_stats.non_finite + audio_latent_stats.non_finite,
        latent_l2_norm: video_latent_stats.l2_norm,
        video_latent_stats,
        audio_latent_stats,
        dumped_video_latent_path,
        dumped_audio_latent_path,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use strassen::SmArch;
    use strassen::model::NoopCallbacks;

    use super::*;
    use crate::{H3_CANONICAL_TENSOR_COUNT, H3_QUANTIZABLE_LINEAR_COUNT, frames_for_duration};

    fn mini_h3_config() -> MinimaxH3Config {
        MinimaxH3Config {
            variant: MinimaxH3Variant::Custom,
            hidden_size: 16,
            num_attention_heads: 4,
            attention_head_dim: 8,
            num_layers: 2,
            num_refiner_layers: 1,
            ffn_dim: 32,
            in_channels: 2,
            patch_size: [1, 2, 2],
            audio_in_channels: 4,
            text_dim: 12,
            freq_dim: 8,
            time_embed_hidden_dim: 16,
            time_embed_dim: 16,
            rope_freq_dim: 1, // rotary_dim = 2 * 3 * 1 = 6 <= head_dim (8) -> partial RoPE!
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
            final_norm_eps: 1e-6,
            modulation: MinimaxH3Modulation::Full,
        }
    }

    #[test]
    fn manifest_dry_run_packs_all_638_tensors_and_three_sub_phases_per_block() {
        let model = MinimaxH3Model::fl2va();
        let manifest = model.manifest();
        assert_eq!(manifest.weights.len(), H3_CANONICAL_TENSOR_COUNT);
        assert_eq!(
            manifest.weights.iter().filter(|w| w.quantizable).count(),
            H3_QUANTIZABLE_LINEAR_COUNT
        );
        assert_eq!(manifest.groups.len(), 1 + 50);
        for g in &manifest.groups {
            assert_eq!(g.aligned_bytes % 256, 0);
        }
        // Verify each of the 50 main blocks declares the 3 streaming sub-phases: adaln, attn, ffn.
        let main_blocks: Vec<_> = manifest
            .groups
            .iter()
            .filter(|g| g.kind == strassen::internal::models::BlockGroupKind::StreamedBlock)
            .collect();
        assert_eq!(main_blocks.len(), 50);
        for b in main_blocks {
            assert_eq!(b.sub_phases, vec!["adaln", "attn", "ffn"]);
        }
    }

    #[test]
    fn ulysses_plan_minimax_h3_15s_56_heads_109190_tokens_all_world_sizes() {
        let cfg = MinimaxH3Config::fl2va();
        assert_eq!(cfg.num_attention_heads, 56);
        assert_eq!(cfg.attention_head_dim, 128);

        let frames_15s = frames_for_duration(15).unwrap();
        assert_eq!(frames_15s, 362);
        let geom = H3SequenceGeometry::build(
            H3_DEFAULT_WIDTH,
            H3_DEFAULT_HEIGHT,
            frames_15s,
            128,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(geom.total_tokens, 109_190);

        let expected_heads: &[(usize, &[usize])] = &[
            (1, &[56]),
            (2, &[28, 28]),
            (3, &[19, 19, 18]),
            (4, &[14, 14, 14, 14]),
            (7, &[8, 8, 8, 8, 8, 8, 8]),
            (8, &[7, 7, 7, 7, 7, 7, 7, 7]),
        ];

        for &(gpus, want_heads) in expected_heads {
            let topo = H3UlyssesTopology::build(gpus, &geom, &cfg).unwrap();
            assert_eq!(topo.plan.world_size(), gpus);
            assert_eq!(topo.plan.seq_len(), 109_190);
            assert_eq!(topo.plan.num_heads(), 56);
            assert_eq!(topo.plan.head_dim(), 128);
            assert_eq!(topo.plan.head_counts(), want_heads);
            assert_eq!(topo.plan.head_counts().iter().sum::<usize>(), 56);
            assert_eq!(topo.plan.seq_counts().iter().sum::<usize>(), 109_190);

            let s_min = *topo.plan.seq_counts().iter().min().unwrap();
            let s_max = *topo.plan.seq_counts().iter().max().unwrap();
            assert!(s_max - s_min <= 1);

            let (mut text_cursor, mut audio_cursor, mut video_cursor) = (0, 0, 0);
            for shard in &topo.shards {
                assert_eq!(
                    shard.text.len
                        + shard.cond_video.len
                        + shard.audio.len
                        + shard.target_video.len,
                    shard.seq_len
                );
                if shard.text.len > 0 {
                    assert_eq!(shard.text.modality_offset, text_cursor);
                    text_cursor += shard.text.len;
                }
                if shard.audio.len > 0 {
                    assert_eq!(shard.audio.modality_offset, audio_cursor);
                    audio_cursor += shard.audio.len;
                }
                if shard.target_video.len > 0 {
                    assert_eq!(shard.target_video.modality_offset, video_cursor);
                    video_cursor += shard.target_video.len;
                }
            }
            assert_eq!(text_cursor, geom.text_tokens);
            assert_eq!(audio_cursor, geom.audio_tokens);
            assert_eq!(video_cursor, geom.target_video_tokens);
        }
    }

    #[test]
    fn ulysses_modality_boundary_split_across_ranks_is_exact() {
        let cfg = MinimaxH3Config::fl2va();
        let geom = H3SequenceGeometry::build(
            512,
            256,
            124,
            1024,
            vec![KeyframeAnchor::First, KeyframeAnchor::Last],
        )
        .unwrap();
        let topo = H3UlyssesTopology::build(8, &geom, &cfg).unwrap();
        assert_eq!(topo.shards.iter().map(|s| s.text.len).sum::<usize>(), geom.text_tokens);
        assert_eq!(
            topo.shards.iter().map(|s| s.cond_video.len).sum::<usize>(),
            geom.condition_video_tokens
        );
        assert_eq!(topo.shards.iter().map(|s| s.audio.len).sum::<usize>(), geom.audio_tokens);
        assert_eq!(
            topo.shards.iter().map(|s| s.target_video.len).sum::<usize>(),
            geom.target_video_tokens
        );
        for shard in &topo.shards {
            let mut local_cursor = 0usize;
            for range in [shard.text, shard.cond_video, shard.audio, shard.target_video] {
                if range.len > 0 {
                    assert_eq!(range.local_offset, local_cursor);
                    local_cursor += range.len;
                }
            }
            assert_eq!(local_cursor, shard.seq_len);
        }
    }

    #[test]
    fn quant_policy_auto_and_explicit_resolution_matches_gpu_tiers() {
        let key = "transformer_blocks.0.attn.to_q.weight";
        let auto = parse_quant_policy("auto").unwrap();
        for arch in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm90,
            SmArch::Sm100,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            assert_eq!(
                auto.resolve_lane(key, QuantLane::Int8ConvRot, arch),
                QuantLane::Int8ConvRot,
                "expected auto policy to preserve Int8ConvRot on {arch:?}"
            );
        }
        assert_eq!(
            auto.resolve_lane(key, QuantLane::Int8ConvRot, SmArch::Sm103),
            QuantLane::Bf16
        );
        assert_eq!(
            auto.resolve_lane(key, QuantLane::Bf16, SmArch::Sm89),
            QuantLane::Bf16
        );
        assert_eq!(
            parse_quant_policy("bf16")
                .unwrap()
                .resolve_lane(key, QuantLane::Int8ConvRot, SmArch::Sm89),
            QuantLane::Bf16
        );
        assert_eq!(
            parse_quant_policy("int8")
                .unwrap()
                .resolve_lane(key, QuantLane::Bf16, SmArch::Sm89),
            QuantLane::Int8ConvRot
        );
    }

    #[test]
    fn host_time_embedder_produces_finite_bf16_embedding() {
        let sin0 = timestep_sinusoidal_f32(0.0, 256);
        assert_eq!(sin0.len(), 256);
        assert_eq!(sin0[0], 1.0);
        assert_eq!(sin0[128], 0.0);

        let te = HostTimeEmbedder::synthetic(256, 64, 32, 7);
        let bytes = te.embed_silu_bf16(0.5);
        assert_eq!(bytes.len(), 64);
        let (_, stats) = summarize_bf16_bytes(&bytes);
        assert_eq!(stats.non_finite, 0);
        assert!(stats.l2_norm > 0.0);
    }

    #[test]
    fn f32_to_bf16_conversion_round_trips_cleanly() {
        let src = [0.0_f32, 1.0, -2.5, 42.25];
        let mut raw = Vec::new();
        for v in src {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let bf16 = f32_bytes_to_bf16_bytes(&raw).unwrap();
        let (restored, stats) = summarize_bf16_bytes(&bf16);
        assert_eq!(stats.non_finite, 0);
        for (a, b) in src.iter().zip(restored.iter()) {
            assert!((a - b).abs() < 0.2, "{a} vs {b}");
        }
    }

    #[test]
    fn cpu_e2e_mini_h3_unchunked_chunked_parity_ulysses_and_cancellation() {
        let cfg = mini_h3_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let geom = H3SequenceGeometry::build(64, 64, 5, 4, vec![KeyframeAnchor::First]).unwrap();
        let schedule = H3DualSchedule::build(3, false).unwrap();

        let v_in = deterministic_bf16_vec(11, geom.target_video_tokens * cfg.video_patch_dim() as usize, 1.0);
        let a_in = deterministic_bf16_vec(22, geom.audio_tokens * cfg.audio_in_channels as usize, 1.0);
        let p_in = deterministic_bf16_vec(33, geom.text_tokens * cfg.text_dim as usize, 0.25);
        let c_in = deterministic_bf16_vec(44, geom.condition_video_tokens * cfg.video_patch_dim() as usize, 0.5);

        // 1. Unchunked run via Pipeline + denoise (Step 0 warmup, Step 1 capture, Step 2 replay).
        let mut p_full = MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, true)
            .unwrap()
            .with_scratch_bytes(8 * 1024 * 1024);
        assert_eq!(p_full.family(), "minimax-h3");
        assert!(p_full.supports_task(TaskKind::TextToVideo));
        assert!(p_full.supports_task(TaskKind::AudioVideo));

        let mut cb1 = NoopCallbacks::new();
        let (v_full, a_full, steps_full, tel_full, chunk_full) = p_full
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                Some(&c_in),
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb1,
            )
            .unwrap();
        assert_eq!(steps_full.len(), 3);
        assert_eq!(chunk_full, geom.total_tokens);
        assert_eq!(tel_full.graph_captures, 2);
        assert_eq!(tel_full.graph_replays, 2);
        assert_eq!(tel_full.blocks_executed, 6);

        // 2. Chunked run (`chunk_tokens = Some(4)`) must match unchunked outputs AND use strictly less peak scratch!
        let mut p_chunk = MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, true)
            .unwrap()
            .with_chunk_tokens(Some(4))
            .with_scratch_bytes(8 * 1024 * 1024);
        let mut cb2 = NoopCallbacks::new();
        let (v_chk, a_chk, _, tel_chk, chunk_used) = p_chunk
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                Some(&c_in),
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb2,
            )
            .unwrap();
        assert_eq!(chunk_used, 4);
        assert!(
            tel_chk.scratch_high_water_bytes <= tel_full.scratch_high_water_bytes,
            "chunked scratch ({}) must not exceed unchunked ({})",
            tel_chk.scratch_high_water_bytes,
            tel_full.scratch_high_water_bytes
        );

        let ctx_read = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let vf = v_full.to_host_f32(&ctx_read).unwrap();
        let vc = v_chk.to_host_f32(&ctx_read).unwrap();
        let af = a_full.to_host_f32(&ctx_read).unwrap();
        let ac = a_chk.to_host_f32(&ctx_read).unwrap();
        assert!(vf.iter().all(|v| v.is_finite()));
        assert!(af.iter().all(|v| v.is_finite()));
        assert_eq!(vf, vc, "chunked video output must be bit-identical to unchunked");
        assert_eq!(af, ac, "chunked audio output must be bit-identical to unchunked");

        // 3. Simulated 2-rank Ulysses SP (`ProcessGroup::simulated_cpu(2, rank)`) exercises sharding cleanly.
        let topo = H3UlyssesTopology::build(2, &geom, &cfg).unwrap();
        for rank in 0..2 {
            let pg = ProcessGroup::simulated_cpu(2, rank).unwrap();
            let mut p_rank =
                MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, false)
                    .unwrap()
                    .with_dist(pg)
                    .with_scratch_bytes(8 * 1024 * 1024);
            let mut cb_r = NoopCallbacks::new();
            let (vr, ar, _, _, _) = p_rank
                .denoise(
                    &geom,
                    &schedule,
                    &v_in,
                    &a_in,
                    &p_in,
                    Some(&c_in),
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cb_r,
                )
                .unwrap();
            assert_eq!(vr.dim(0).unwrap(), topo.shards[rank].target_video.len);
            assert_eq!(ar.dim(0).unwrap(), topo.shards[rank].audio.len);
            assert!(vr.to_host_f32(&ctx_read).unwrap().iter().all(|v| v.is_finite()));
            assert!(ar.to_host_f32(&ctx_read).unwrap().iter().all(|v| v.is_finite()));
        }

        // 4. Pipeline::generate + cooperative cancellation.
        let req = GenerateRequest::text_to_video(64, 64, 5, 24.0, 2).with_seed(55);
        let cancel = Arc::new(AtomicBool::new(true));
        let mut cb_cancel = NoopCallbacks::with_cancel(cancel);
        assert!(p_full.generate(&req, &mut cb_cancel).is_err());
    }

    #[test]
    fn cpu_e2e_ref2va_four_slot_hard_locked_and_clip_release_mid_loop() {
        use crate::ref2va::{
            AnchorLatentInput, DeterministicNormalRng, GuideLatentInput, RefLayoutEntry,
            VisualConditionLatent, pack_ref2va_noised_latents,
        };
        use crate::H3_PATCH_SIZE;

        let mut cfg = mini_h3_config();
        cfg.variant = MinimaxH3Variant::Ref2va;
        let engine = Engine::cpu(SmArch::Sm89);

        // Build a rich Ref2VA layout combining:
        // - 4 text tokens (2 text tag=1 + 2 vision tag=0)
        // - 1 image ref (4x4 lat -> 4 rows)
        // - 1 public video ref (7 latent frames, 4x4 lat -> 28 video rows + 8 audio rows)
        // - 1 standalone audio ref (4 audio rows)
        // - 1 guide plate (2 latent frames -> 8 video rows + 4 audio rows, unprotected before target)
        // - 1 first-frame keyframe anchor (4 video rows)
        // Target: 64x64, 22 frames (7 latent frames -> 28 target video rows, 74 target audio rows).
        let text_tags = vec![1, 1, 0, 0];
        let refs = vec![
            RefLayoutEntry::image(4, 4),
            RefLayoutEntry::video(7, 4, 4, 8),
            RefLayoutEntry::audio(4),
        ];
        let mut plan = Ref2VaPackedPlan::build(
            &text_tags,
            &refs,
            64,
            64,
            22,
            H3_PATCH_SIZE,
            cfg.video_patch_dim() as usize,
            cfg.audio_in_channels as usize,
        )
        .unwrap();

        let img_cond = vec![0.4_f32; 2 * 4 * 4];
        let vid_cond = vec![-0.3_f32; 2 * 7 * 4 * 4];
        let vid_aud = vec![0.2_f32; 8 * 4];
        let sa_aud = vec![-0.5_f32; 4 * 4];
        let guide_vid = vec![0.6_f32; 2 * 2 * 4 * 4];
        let guide_aud = vec![0.15_f32; 4 * 4];
        let anchor_vid = vec![0.8_f32; 2 * 4 * 4];

        let mut rng = DeterministicNormalRng::new(999);
        let (guide_rows, anchor_rows) = pack_ref2va_noised_latents(
            &mut plan,
            &mut rng,
            &[
                VisualConditionLatent {
                    shape: [1, 2, 1, 4, 4],
                    data: &img_cond,
                },
                VisualConditionLatent {
                    shape: [1, 2, 7, 4, 4],
                    data: &vid_cond,
                },
            ],
            &[&vid_aud, &sa_aud],
            Some(GuideLatentInput {
                video: VisualConditionLatent {
                    shape: [1, 2, 2, 4, 4],
                    data: &guide_vid,
                },
                audio_rows: Some(&guide_aud),
            }),
            &[AnchorLatentInput {
                video: VisualConditionLatent {
                    shape: [1, 2, 1, 4, 4],
                    data: &anchor_vid,
                },
                anchor: KeyframeAnchor::First,
            }],
            2,
        )
        .unwrap();

        // 4 steps with `sol_dense_steps = 2` so steps 0..2 run dense with thinned public video ref,
        // and right before step 2 `ClipRows::release()` drops the remaining public video-ref rows!
        let mut schedule = H3DualSchedule::build(4, false).unwrap();
        schedule.sol_dense_steps = 2;
        plan.build_timestep_plan(&schedule).unwrap();

        let mut clips = ClipRows::new(&plan, &refs, guide_rows + anchor_rows).unwrap();
        let dropped_thin = clips.thin(&mut plan).unwrap();
        assert_eq!(dropped_thin, 12); // 3 odd frames * 4 rows
        assert!(clips.releases());

        // Move guide rows out of protected_prefix right before target video.
        let moved_guide = plan.unprotect_guide(anchor_rows, guide_rows).unwrap();
        assert_eq!(moved_guide, guide_rows);

        let tokens_before_release = plan.total_tokens();
        let initial_target_video = plan.target_video_slice().to_vec();
        let initial_target_audio = plan.target_audio_slice().to_vec();
        let initial_cond_audio_bf16 = f32_slice_to_bf16_bytes(plan.condition_audio_slice());

        let prompt_embeds =
            deterministic_bf16_vec(42, plan.text_indices.len() * cfg.text_dim as usize, 0.25);

        let mut pipe =
            MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, true)
                .unwrap()
                .with_scratch_bytes(8 * 1024 * 1024);

        let mut cb = NoopCallbacks::new();
        let out = pipe
            .denoise_ref2va(
                &mut plan,
                Some(&mut clips),
                &schedule,
                &prompt_embeds,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();

        // 1. Mid-loop `ClipRows::release()` contracted sequence cleanly at `step == sol_dense_steps (2)`
        //    and rebuilt `StepGraph` exactly once!
        assert!(!clips.releases());
        assert_eq!(out.graph_rebuilds, 1);
        assert_eq!(out.seq_len_per_step.len(), 4);
        assert_eq!(out.seq_len_per_step[0], tokens_before_release);
        assert_eq!(out.seq_len_per_step[1], tokens_before_release);
        assert_eq!(out.seq_len_per_step[2], tokens_before_release - 16); // 4 remaining even frames * 4 rows
        assert_eq!(out.seq_len_per_step[3], tokens_before_release - 16);

        // 2. Step 0 had 3 unique timesteps (t_v==t_a==0.0, 0.999, 1.0); steps 1..3 had all 4 unique slots!
        assert_eq!(out.unique_slots_per_step, vec![3, 4, 4, 4]);

        let ctx_read = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let final_tv = out.target_video.to_host_f32(&ctx_read).unwrap();
        let final_ta = out.target_audio.to_host_f32(&ctx_read).unwrap();
        let final_cv_bytes = out.condition_video.to_host_bytes(&ctx_read).unwrap();
        let final_ca_bytes = out.condition_audio.to_host_bytes(&ctx_read).unwrap();

        assert!(final_tv.iter().all(|v| v.is_finite()));
        assert!(final_ta.iter().all(|v| v.is_finite()));

        // 3. Target video & target audio evolved meaningfully away from initial noise!
        let v_diff: f32 = final_tv
            .iter()
            .zip(initial_target_video.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        let a_diff: f32 = final_ta
            .iter()
            .zip(initial_target_audio.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(v_diff > 1e-3, "target video must evolve, diff={v_diff}");
        assert!(a_diff > 1e-3, "target audio must evolve, diff={a_diff}");

        // 4. Visual & audio condition rows stayed BIT-EXACT LOCKED (identical BF16 bytes)!
        let expected_cond_video_bf16 = f32_slice_to_bf16_bytes(plan.condition_video_slice());
        assert_eq!(
            final_cv_bytes, expected_cond_video_bf16,
            "visual condition rows must stay bit-exact locked"
        );
        assert_eq!(
            final_ca_bytes, initial_cond_audio_bf16,
            "audio condition rows must stay bit-exact locked"
        );

        // 5. Simulated 2-rank Ulysses SP on the `transformer` (FL2VA) trunk exercises sharded
        //    4-slot Ref2VA/plate/continuation execution cleanly across ranks!
        let mut cfg_fl2va = cfg.clone();
        cfg_fl2va.variant = MinimaxH3Variant::Fl2va;
        for rank in 0..2 {
            let pg = ProcessGroup::simulated_cpu(2, rank).unwrap();
            let mut p_rank = MinimaxH3Pipeline::synthetic(
                Arc::clone(&engine),
                cfg_fl2va.clone(),
                QuantLane::Bf16,
                77,
                false,
            )
            .unwrap()
            .with_dist(pg)
            .with_scratch_bytes(8 * 1024 * 1024);
            let mut plan_rank = plan.clone();
            let mut cb_r = NoopCallbacks::new();
            let out_r = p_rank
                .denoise_ref2va(
                    &mut plan_rank,
                    None,
                    &schedule,
                    &prompt_embeds,
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cb_r,
                )
                .unwrap();
            assert_eq!(out_r.unique_slots_per_step, vec![3, 4, 4, 4]);
            assert!(
                out_r
                    .target_video
                    .to_host_f32(&ctx_read)
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite())
            );
            assert!(
                out_r
                    .target_audio
                    .to_host_f32(&ctx_read)
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite())
            );
        }

        // 6. Verify `ref2va_step_geometry_hash` distinguishes swapped `t_slot` assignments even
        //    when `segments.len()` and all `(start, len, tag)` match (e.g. `t_audio` crossing `0.999`).
        let segs_before = [
            PackedSegment { start: 0, len: 4, t_slot: 0, tag: H3_TEXT_TAG },
            PackedSegment { start: 4, len: 8, t_slot: 2, tag: H3_VIDEO_TAG },
            PackedSegment { start: 12, len: 10, t_slot: 1, tag: H3_AUDIO_TAG },
            PackedSegment { start: 22, len: 28, t_slot: 0, tag: H3_VIDEO_TAG },
        ];
        let segs_swapped = [
            PackedSegment { start: 0, len: 4, t_slot: 0, tag: H3_TEXT_TAG },
            PackedSegment { start: 4, len: 8, t_slot: 1, tag: H3_VIDEO_TAG },
            PackedSegment { start: 12, len: 10, t_slot: 2, tag: H3_AUDIO_TAG },
            PackedSegment { start: 22, len: 28, t_slot: 0, tag: H3_VIDEO_TAG },
        ];
        assert_eq!(segs_before.len(), segs_swapped.len());
        let gh_before = ref2va_step_geometry_hash(50, 50, 16, 50, 1, 4, 22, &segs_before, 0, 1);
        let gh_swapped = ref2va_step_geometry_hash(50, 50, 16, 50, 1, 4, 22, &segs_swapped, 0, 1);
        assert_ne!(
            gh_before, gh_swapped,
            "StepGraph geometry_hash must invalidate when segment t_slot ordering changes"
        );

        // 7. Verify mid-loop `ClipRows::release()` at `step_idx > 0` on multi-rank Ulysses
        //    refuses loudly instead of silently resetting denoised latents on CPU!
        let mut plan_ulysses_release = Ref2VaPackedPlan::build(
            &text_tags,
            &refs,
            64,
            64,
            22,
            H3_PATCH_SIZE,
            cfg.video_patch_dim() as usize,
            cfg.audio_in_channels as usize,
        )
        .unwrap();
        let mut rng_u = DeterministicNormalRng::new(101);
        pack_ref2va_noised_latents(
            &mut plan_ulysses_release,
            &mut rng_u,
            &[
                VisualConditionLatent { shape: [1, 2, 1, 4, 4], data: &img_cond },
                VisualConditionLatent { shape: [1, 2, 7, 4, 4], data: &vid_cond },
            ],
            &[&vid_aud, &sa_aud],
            None,
            &[],
            2,
        )
        .unwrap();
        plan_ulysses_release.build_timestep_plan(&schedule).unwrap();
        let mut clips_u = ClipRows::new(&plan_ulysses_release, &refs, 0).unwrap();
        let pg0 = ProcessGroup::simulated_cpu(2, 0).unwrap();
        let mut pipe_u =
            MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, false)
                .unwrap()
                .with_dist(pg0)
                .with_scratch_bytes(8 * 1024 * 1024);
        let mut cb_u = NoopCallbacks::new();
        let err_u = pipe_u
            .denoise_ref2va(
                &mut plan_ulysses_release,
                Some(&mut clips_u),
                &schedule,
                &prompt_embeds,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb_u,
            )
            .err()
            .expect("mid-loop ClipRows::release shifting multi-rank shards must fail loudly on CPU");
        assert!(matches!(err_u, strassen::Error::Unsupported(_)), "got {err_u:?}");
    }

    #[test]
    fn denoise_ref2va_with_adaln_pruned_host_tables_modulates_blocks_and_norm_out() {
        use crate::pdd::AdalnTableLayout;
        use crate::ref2va::{DeterministicNormalRng, RefLayoutEntry, pack_ref2va_noised_latents};
        use crate::H3_PATCH_SIZE;

        let mut cfg = mini_h3_config();
        cfg.variant = MinimaxH3Variant::Ref2va;
        cfg.modulation = MinimaxH3Modulation::AdalnPruned;
        let h = cfg.hidden_size as usize;

        let schedule = H3DualSchedule::build(2, false).unwrap();
        let layout = AdalnTableLayout::from_schedule(
            &schedule.video.timesteps,
            &schedule.audio.timesteps,
            false,
            false,
        )
        .unwrap();

        let make_plan = || {
            let text_tags = vec![1, 1, 0, 0];
            let refs: Vec<RefLayoutEntry> = vec![];
            let mut plan = Ref2VaPackedPlan::build(
                &text_tags,
                &refs,
                64,
                64,
                5,
                H3_PATCH_SIZE,
                cfg.video_patch_dim() as usize,
                cfg.audio_in_channels as usize,
            )
            .unwrap();
            let mut rng = DeterministicNormalRng::new(2026);
            pack_ref2va_noised_latents(&mut plan, &mut rng, &[], &[], None, &[], 2).unwrap();
            plan.build_timestep_plan(&schedule).unwrap();
            plan
        };

        let prompt_embeds = f32_slice_to_bf16_bytes(&vec![0.15f32; 4 * cfg.text_dim as usize]);
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx_read = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

        // 1. AdalnPruned without AdalnPrunedHostTables MUST fail loudly (never silently unmodulated).
        let mut pipe_missing =
            MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 88, false)
                .unwrap()
                .with_scratch_bytes(8 * 1024 * 1024);
        let mut plan_missing = make_plan();
        let mut cb = NoopCallbacks::new();
        let err_ref2va = pipe_missing
            .denoise_ref2va(
                &mut plan_missing,
                None,
                &schedule,
                &prompt_embeds,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .err()
            .expect("AdalnPruned denoise_ref2va without adaln_tables must fail loudly");
        assert!(
            matches!(err_ref2va, strassen::Error::Config(_)),
            "expected Config error, got {err_ref2va:?}"
        );

        let mut cfg_fl2va = mini_h3_config();
        cfg_fl2va.modulation = MinimaxH3Modulation::AdalnPruned;
        let mut pipe_fl2va_missing = MinimaxH3Pipeline::synthetic(
            Arc::clone(&engine),
            cfg_fl2va.clone(),
            QuantLane::Bf16,
            88,
            false,
        )
        .unwrap()
        .with_scratch_bytes(8 * 1024 * 1024);
        let geom = H3SequenceGeometry::build(64, 64, 5, 4, vec![]).unwrap();
        let v_lat = f32_slice_to_bf16_bytes(&vec![0.1f32; geom.target_video_tokens * cfg_fl2va.video_patch_dim() as usize]);
        let a_lat = f32_slice_to_bf16_bytes(&vec![0.1f32; geom.audio_tokens * cfg_fl2va.audio_in_channels as usize]);
        let err_fl2va = pipe_fl2va_missing
            .denoise(
                &geom,
                &schedule,
                &v_lat,
                &a_lat,
                &prompt_embeds,
                None,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .expect_err("AdalnPruned denoise (FL2VA) without adaln_tables must fail loudly");
        assert!(
            matches!(err_fl2va, strassen::Error::Config(_)),
            "expected Config error, got {err_fl2va:?}"
        );

        // 2. Baseline with zero-valued AdalnPrunedHostTables vs active non-zero tables.
        let block_rows = layout.num_block_rows();
        let zero_tables = Arc::new(AdalnPrunedHostTables {
            layout: layout.clone(),
            hidden_size: h,
            block_tables: vec![vec![0.0f32; block_rows * 6 * h]; cfg.num_layers],
            norm_out_table: vec![0.0f32; layout.num_timesteps() * 2 * h],
        });
        let mut pipe_zero =
            MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 88, false)
                .unwrap()
                .with_adaln_tables(zero_tables)
                .with_scratch_bytes(8 * 1024 * 1024);
        let mut plan_zero = make_plan();
        let out_none = pipe_zero
            .denoise_ref2va(
                &mut plan_zero,
                None,
                &schedule,
                &prompt_embeds,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();

        // 3. Active non-zero AdalnPrunedHostTables modulating both blocks and `norm_out`.
        let block_tables: Vec<Vec<f32>> = (0..cfg.num_layers)
            .map(|l| {
                (0..block_rows * 6 * h)
                    .map(|i| 0.35 * ((((l + 1) * (i + 3)) as f32) * 0.13).sin() + 0.25)
                    .collect()
            })
            .collect();
        let norm_out_table: Vec<f32> = (0..layout.num_timesteps() * 2 * h)
            .map(|i| 0.4 * ((i as f32) * 0.19).cos() + 0.3)
            .collect();
        let tables = Arc::new(AdalnPrunedHostTables {
            layout,
            hidden_size: h,
            block_tables,
            norm_out_table,
        });

        let mut pipe_tbl =
            MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 88, false)
                .unwrap()
                .with_adaln_tables(tables)
                .with_scratch_bytes(8 * 1024 * 1024);
        let mut plan_tbl = make_plan();
        let out_tbl = pipe_tbl
            .denoise_ref2va(
                &mut plan_tbl,
                None,
                &schedule,
                &prompt_embeds,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();

        let v_none = out_none.target_video.to_host_f32(&ctx_read).unwrap();
        let v_tbl = out_tbl.target_video.to_host_f32(&ctx_read).unwrap();
        let a_none = out_none.target_audio.to_host_f32(&ctx_read).unwrap();
        let a_tbl = out_tbl.target_audio.to_host_f32(&ctx_read).unwrap();
        assert!(v_tbl.iter().all(|v| v.is_finite()));
        assert!(a_tbl.iter().all(|v| v.is_finite()));

        let v_diff = v_none
            .iter()
            .zip(v_tbl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let a_diff = a_none
            .iter()
            .zip(a_tbl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            v_diff > 1e-4,
            "AdalnPrunedHostTables must measurably modulate target video output (max_diff={v_diff})"
        );
        assert!(
            a_diff > 1e-4,
            "AdalnPrunedHostTables must measurably modulate target audio output (max_diff={a_diff})"
        );
    }

    #[test]
    fn denoise_ref2va_regenerate_2k_zero_audio_sigma_stays_finite_and_preserves_audio() {
        use crate::regenerate::{Regenerate2kPlan, RegeneratePreset, RegenerateResolution};

        let engine = Engine::cpu(SmArch::Sm120);
        let mut cfg = mini_h3_config();
        cfg.variant = MinimaxH3Variant::Fl2va;
        let mut pipe = MinimaxH3Pipeline::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            QuantLane::Bf16,
            91,
            false,
        )
        .unwrap()
        .with_scratch_bytes(8 * 1024 * 1024);

        // 2-step Regenerate-2K schedule (`strength = 0.7`, `audio.sigmas == [0.0, 0.0, 0.0]`).
        let regen_plan = Regenerate2kPlan::build(
            2,
            (64, 64),
            RegenerateResolution::R768p,
            0.7,
            RegeneratePreset::Standard,
        )
        .unwrap();
        let schedule = H3DualSchedule::regenerate_2k(&regen_plan).unwrap();
        assert_eq!(schedule.video.num_evaluations(), 2);
        assert_eq!(schedule.audio.sigmas, vec![0.0_f32, 0.0, 0.0]);

        let patch_u32 = [
            cfg.patch_size[0] as u32,
            cfg.patch_size[1] as u32,
            cfg.patch_size[2] as u32,
        ];
        let mut packed_plan = Ref2VaPackedPlan::build(
            &[H3_TEXT_TAG; 4],
            &[],
            64,
            64,
            5,
            patch_u32,
            cfg.video_patch_dim() as usize,
            cfg.audio_in_channels as usize,
        )
        .unwrap();
        packed_plan.video_latents = (0..packed_plan.video_latents.len())
            .map(|i| 0.3 * ((i as f32) * 0.11).sin())
            .collect();
        // Use exact BF16-representable values so we can assert bit-exact audio preservation!
        let init_audio_bf16 = f32_slice_to_bf16_bytes(
            &(0..packed_plan.audio_latents.len())
                .map(|i| 0.25 * ((i as f32) * 0.07).cos())
                .collect::<Vec<f32>>(),
        );
        let init_audio_f32 = bf16_bytes_to_f32(&init_audio_bf16);
        packed_plan.audio_latents = init_audio_f32.clone();
        packed_plan.build_timestep_plan(&schedule).unwrap();

        let prompt_embeds = deterministic_bf16_vec(41, 4 * cfg.text_dim as usize, 0.2);
        let mut cb = NoopCallbacks::new();
        let out = pipe
            .denoise_ref2va(
                &mut packed_plan,
                None,
                &schedule,
                &prompt_embeds,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();

        let ctx_read = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();
        let out_video = out.target_video.to_host_f32(&ctx_read).unwrap();
        let out_audio = out.target_audio.to_host_f32(&ctx_read).unwrap();

        assert!(
            !out_video.is_empty() && out_video.iter().all(|v| v.is_finite()),
            "Regenerate-2K target_video must be 100% finite (zero NaNs from audio 0.0/0.0)"
        );
        assert_eq!(
            out_audio, init_audio_f32,
            "Regenerate-2K target_audio (sigma=0.0) must remain bit-exact unchanged"
        );
    }

    #[test]
    fn minimax_h3_load_auto_detects_outlier_key_blocks_via_norm_k_crest() {
        let mut cfg = mini_h3_config();
        cfg.num_layers = 4;
        cfg.attention_head_dim = 16;
        cfg.num_attention_heads = 2;
        let hd = cfg.attention_head_dim as usize;

        // Build a synthetic HostMap where ONLY block 2's `norm_k.weight` has an H3-style
        // outlier channel spike (6.5x vs 1.0x -> crest ~ 4.1 >= KEY_GAIN_CREST = 3.0).
        let mut host_map = std::collections::BTreeMap::new();
        for blk in 0..cfg.num_layers {
            let mut nk = vec![1.0f32; hd];
            if blk == 2 {
                nk[5] = 6.5;
            }
            host_map.insert(
                format!("transformer_blocks.{blk}.attn.norm_k.weight"),
                f32_slice_to_bf16_bytes(&nk),
            );
        }

        let loader = WeightLoader::from_host_bytes_map(host_map, 123);
        let weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();
        assert_eq!(weights.blocks.len(), 4);
        assert!(!weights.blocks.get(0).unwrap().attn.has_outlier_keys);
        assert!(!weights.blocks.get(1).unwrap().attn.has_outlier_keys);
        assert!(
            weights.blocks.get(2).unwrap().attn.has_outlier_keys,
            "block 2 with 6.5x norm_k outlier spike must be automatically flagged"
        );
        assert!(!weights.blocks.get(3).unwrap().attn.has_outlier_keys);
    }

    #[test]
    fn step_graph_geometry_hash_invalidates_at_sol_dense_to_sparse_boundary() {
        use strassen::adapter::{InferenceProfile, ModelWorkload};
        use strassen::SmArch;

        // 4+4 Turbo Fast policy on RTX 4090: Steps 0..3 dense, Steps 4..7 Sol sparse.
        let policy =
            AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm89);
        let total_tokens = 20_000usize;
        let protected_prefix = 2_000usize; // 10% < 29.29% prefix-heavy cutoff
        let num_steps = 8usize;

        let gh_for = |step_idx: usize| {
            let (sparse_regime, dense_step) = h3_step_attention_regime(
                &policy,
                step_idx,
                num_steps,
                total_tokens,
                protected_prefix,
                true,
            );
            h3_denoise_step_geometry_hash(
                total_tokens,
                total_tokens,
                3072,
                total_tokens,
                1,
                sparse_regime,
                dense_step,
            )
        };

        // Steps 0..=3 share the dense CUDA Graph hash.
        let gh_step0 = gh_for(0);
        for s in 1..=3 {
            assert_eq!(
                gh_for(s),
                gh_step0,
                "dense steps 0..=3 must share one StepGraph hash for replay"
            );
        }
        // Step 3 (dense) -> Step 4 (Sol sparse) MUST produce a distinct geometry hash!
        let gh_step3 = gh_for(3);
        let gh_step4 = gh_for(4);
        assert_ne!(
            gh_step3, gh_step4,
            "StepGraph geometry hash MUST invalidate between Step 3 (dense) and Step 4 (Sol sparse)"
        );
        // Steps 4..=7 share the sparse CUDA Graph hash.
        for s in 5..=7 {
            assert_eq!(
                gh_for(s),
                gh_step4,
                "Sol sparse steps 4..=7 must share one StepGraph hash for replay"
            );
        }

        // Same invariant for `ref2va_step_geometry_hash`.
        let segs = [PackedSegment {
            start: 0,
            len: total_tokens,
            t_slot: 0,
            tag: H3_VIDEO_TAG,
        }];
        let (sp3, dn3) = h3_step_attention_regime(
            &policy,
            3,
            num_steps,
            total_tokens,
            protected_prefix,
            true,
        );
        let (sp4, dn4) = h3_step_attention_regime(
            &policy,
            4,
            num_steps,
            total_tokens,
            protected_prefix,
            true,
        );
        let ref_gh3 = ref2va_step_geometry_hash(
            total_tokens,
            total_tokens,
            3072,
            total_tokens,
            1,
            4,
            protected_prefix,
            &segs,
            sp3,
            dn3,
        );
        let ref_gh4 = ref2va_step_geometry_hash(
            total_tokens,
            total_tokens,
            3072,
            total_tokens,
            1,
            4,
            protected_prefix,
            &segs,
            sp4,
            dn4,
        );
        assert_ne!(
            ref_gh3, ref_gh4,
            "ref2va StepGraph geometry hash MUST invalidate between Step 3 (dense) and Step 4 (Sol sparse)"
        );

        // Legacy sidecars lacking `has_sol_attn` must NOT flip `sparse_regime` at Step 4 (avoiding
        // a wasted StepGraph recapture when all 8 steps will execute dense attention).
        let legacy_gh = |step_idx: usize| {
            let (sparse_regime, dense_step) = h3_step_attention_regime(
                &policy,
                step_idx,
                num_steps,
                total_tokens,
                protected_prefix,
                false,
            );
            assert_eq!((sparse_regime, dense_step), (0, 1));
            h3_denoise_step_geometry_hash(
                total_tokens,
                total_tokens,
                3072,
                total_tokens,
                1,
                sparse_regime,
                dense_step,
            )
        };
        let legacy_step0 = legacy_gh(0);
        for s in 1..num_steps {
            assert_eq!(
                legacy_gh(s),
                legacy_step0,
                "legacy sidecar without Sol must share one dense StepGraph hash across all steps"
            );
        }

        // On Sm90 (H100), native Hopper WGMMA `SolWgmma` engages at `seq >= 16_384`
        // (`H3_DATACENTER_MIN_SOL_SEQ_LEN`): short sequences (`< 16_384`) stay on dense
        // `Sage2Fp8` (one StepGraph hash), while 5s–15s clips (`33k–99k`) invalidate StepGraph
        // at the Step 3 (dense `Sage2Fp8`) -> Step 4 (sparse `SolWgmma`) boundary.
        let h100_policy =
            AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm90);
        let h100_gh = |pol: &AttentionPolicy, seq: usize, step_idx: usize| {
            let (sparse_regime, dense_step) = h3_step_attention_regime(
                pol,
                step_idx,
                num_steps,
                seq,
                protected_prefix,
                true,
            );
            h3_denoise_step_geometry_hash(seq, seq, 3072, seq, 1, sparse_regime, dense_step)
        };
        let short_step0 = h100_gh(&h100_policy, 8_192, 0);
        for s in 1..8 {
            assert_eq!(
                h100_gh(&h100_policy, 8_192, s),
                short_step0,
                "H100 below-crossover (< 16k) steps 0..8 must share one dense StepGraph hash"
            );
        }
        for seq_len in [33_000usize, 70_000, 99_000] {
            assert_ne!(
                h100_gh(&h100_policy, seq_len, 3),
                h100_gh(&h100_policy, seq_len, 4),
                "H100 native SolWgmma at seq={seq_len} must invalidate StepGraph at dense -> Sol boundary"
            );
        }
        let h100_pinned = h100_policy
            .with_validated_backend(AttentionBackend::SolWgmma, SmArch::Sm90)
            .unwrap();
        assert_ne!(
            h100_gh(&h100_pinned, 8_192, 3),
            h100_gh(&h100_pinned, 8_192, 4),
            "H100 explicitly Sol-pinned clip must invalidate StepGraph at dense -> Sol boundary even below 16k"
        );
    }

    #[test]
    fn denoise_ref2va_caches_step_graph_across_requests_and_invalidates_on_shape_and_clear() {
        use crate::p_h3_image::{
            PH3_IMAGE_AUDIO_LATENTS, PH3_IMAGE_PATCH_SIZE, PH3_IMAGE_SHIFT, PH3_IMAGE_STEPS,
            build_ph3_image_packed_layout, ph3_image_sigmas_f32, ph3_image_step_timesteps,
            ph3_image_timesteps,
        };
        use crate::MinimaxH3Scheduler;

        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = mini_h3_config();
        let mut pipe = MinimaxH3Pipeline::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            QuantLane::Bf16,
            107,
            true,
        )
        .unwrap()
        .with_scratch_bytes(8 * 1024 * 1024);

        let sched_part = MinimaxH3Scheduler {
            shift: PH3_IMAGE_SHIFT,
            sigmas: ph3_image_sigmas_f32().to_vec(),
            timesteps: ph3_image_timesteps().to_vec(),
        };
        let num_steps = sched_part.num_evaluations();
        let schedule = H3DualSchedule {
            turbo: true,
            video: sched_part.clone(),
            audio: sched_part,
            sol_dense_steps: num_steps,
        };
        let num_layers = cfg.num_layers as u64;
        let build_ph3_plan = |text_len: usize, lat_h: u32, lat_w: u32| {
            let text_tags = vec![H3_TEXT_TAG; text_len];
            let layout = build_ph3_image_packed_layout(&text_tags, &[], lat_h, lat_w).unwrap();
            let mut row_timestep_plan = Vec::with_capacity(PH3_IMAGE_STEPS);
            for step_idx in 0..PH3_IMAGE_STEPS {
                row_timestep_plan.push(ph3_image_step_timesteps(&layout, step_idx).unwrap());
            }
            let target_video_rows = layout.video_indices.len();
            let target_audio_rows = layout.audio_indices.len();
            Ref2VaPackedPlan {
                width: lat_w * 16,
                height: lat_h * 16,
                num_frames: 1,
                num_latent_frames: 1,
                latent_height: lat_h,
                latent_width: lat_w,
                num_audio_latents: PH3_IMAGE_AUDIO_LATENTS,
                patch_size: PH3_IMAGE_PATCH_SIZE,
                video_patch_dim: cfg.video_patch_dim() as usize,
                audio_in_channels: cfg.audio_in_channels as usize,
                position_ids: layout.position_ids,
                token_tags: layout.token_tags,
                text_indices: layout.text_indices.collect(),
                video_indices: layout.video_indices,
                audio_indices: layout.audio_indices.collect(),
                num_condition_video_rows: 0,
                num_condition_audio_rows: 0,
                carried_video_rows: 0,
                guide_video_rows: 0,
                video_latents: vec![0.1f32; target_video_rows * (cfg.video_patch_dim() as usize)],
                audio_latents: vec![0.1f32; target_audio_rows * (cfg.audio_in_channels as usize)],
                row_timestep_plan,
            }
        };

        assert!(!pipe.has_cached_ref2va_graph());

        // 1. First P-H3-Image request (cold cache): cache miss -> step 0 warmup, step 1 capture, steps 2..N replay.
        let mut plan1 = build_ph3_plan(4, 4, 4);
        let prompt1 = deterministic_bf16_vec(11, 4 * cfg.text_dim as usize, 0.2);
        let mut cb = NoopCallbacks::new();
        pipe.denoise_ref2va(
            &mut plan1,
            None,
            &schedule,
            &prompt1,
            QuantPolicy::auto(),
            AttentionPolicy::auto(),
            &mut cb,
        )
        .unwrap();
        assert!(pipe.has_cached_ref2va_graph());
        assert_eq!(pipe.ref2va_graph_cache_misses(), 1);
        assert_eq!(pipe.ref2va_graph_cache_hits(), 0);
        let stats1 = pipe.last_ref2va_graph_stats();
        assert_eq!(stats1.warmups, num_layers);
        assert_eq!(stats1.captures, num_layers);
        assert_eq!(stats1.replays, (num_steps as u64 - 2) * num_layers);

        // 2. Second request with identical `(H, W, seq_len)`: cache HIT -> ALL 8 steps replay from step 0!
        let mut plan2 = build_ph3_plan(4, 4, 4);
        let prompt2 = deterministic_bf16_vec(22, 4 * cfg.text_dim as usize, 0.2);
        pipe.denoise_ref2va(
            &mut plan2,
            None,
            &schedule,
            &prompt2,
            QuantPolicy::auto(),
            AttentionPolicy::auto(),
            &mut cb,
        )
        .unwrap();
        assert!(pipe.has_cached_ref2va_graph());
        assert_eq!(pipe.ref2va_graph_cache_misses(), 1);
        assert_eq!(pipe.ref2va_graph_cache_hits(), 1);
        let stats2 = pipe.last_ref2va_graph_stats();
        assert_eq!(stats2.warmups, 0, "warm cache hit must skip step-0 warmup");
        assert_eq!(stats2.captures, 0, "warm cache hit must skip graph capture");
        assert_eq!(
            stats2.replays,
            (num_steps as u64) * num_layers,
            "warm cache hit must replay every step from step 0"
        );

        // 3. Shape change (`seq_len` changes from 4 -> 6 text tokens): invalidates & recaptures cleanly.
        let mut plan3 = build_ph3_plan(6, 4, 4);
        let prompt3 = deterministic_bf16_vec(33, 6 * cfg.text_dim as usize, 0.2);
        pipe.denoise_ref2va(
            &mut plan3,
            None,
            &schedule,
            &prompt3,
            QuantPolicy::auto(),
            AttentionPolicy::auto(),
            &mut cb,
        )
        .unwrap();
        assert_eq!(pipe.ref2va_graph_cache_misses(), 2);
        assert_eq!(pipe.ref2va_graph_cache_hits(), 1);
        let stats3 = pipe.last_ref2va_graph_stats();
        assert_eq!(stats3.warmups, num_layers);
        assert_eq!(stats3.captures, num_layers);

        // 4. Explicit `clear_cached_ctx()` drops cached StepGraph & staging buffers -> next request misses.
        pipe.clear_cached_ctx();
        assert!(
            !pipe.has_cached_ref2va_graph(),
            "clear_cached_ctx must drop cached StepGraph"
        );
        let mut plan4 = build_ph3_plan(6, 4, 4);
        pipe.denoise_ref2va(
            &mut plan4,
            None,
            &schedule,
            &prompt3,
            QuantPolicy::auto(),
            AttentionPolicy::auto(),
            &mut cb,
        )
        .unwrap();
        assert_eq!(pipe.ref2va_graph_cache_misses(), 3);
        assert_eq!(pipe.ref2va_graph_cache_hits(), 1);

        // 5. Early error in `denoise_ref2va` (invalid `prompt_embeds_bf16` length) MUST drop both
        //    `warm_ref2va_graph` and `cached_ctx` so the subsequent call allocates a new
        //    `scratch_arena_id` and recaptures cleanly (zero UAF against a freed scratch arena!).
        let prev_arena_id = pipe.warm_ref2va_graph.as_ref().unwrap().key.scratch_arena_id;
        let mut bad_plan = build_ph3_plan(6, 4, 4);
        let err = pipe.denoise_ref2va(
            &mut bad_plan,
            None,
            &schedule,
            &[0u8; 2], // deliberately wrong byte length
            QuantPolicy::auto(),
            AttentionPolicy::auto(),
            &mut cb,
        );
        assert!(err.is_err(), "invalid prompt_embeds_bf16 length must fail");
        assert!(
            !pipe.has_cached_ref2va_graph(),
            "early error in denoise_ref2va must drop warm_ref2va_graph before cached_ctx"
        );
        let mut plan5 = build_ph3_plan(6, 4, 4);
        pipe.denoise_ref2va(
            &mut plan5,
            None,
            &schedule,
            &prompt3,
            QuantPolicy::auto(),
            AttentionPolicy::auto(),
            &mut cb,
        )
        .unwrap();
        let new_arena_id = pipe.warm_ref2va_graph.as_ref().unwrap().key.scratch_arena_id;
        assert_ne!(
            new_arena_id, prev_arena_id,
            "post-error recovery must allocate a fresh scratch_arena_id"
        );
        assert_eq!(pipe.ref2va_graph_cache_misses(), 4);
        assert_eq!(pipe.ref2va_graph_cache_hits(), 1);
        let stats5 = pipe.last_ref2va_graph_stats();
        assert_eq!(stats5.warmups, num_layers);
        assert_eq!(stats5.captures, num_layers);

        // 6. Different `protected_prefix` MUST invalidate both `ref2va_step_geometry_hash` and
        //    `Ref2VaWarmGraphKey` (preventing Sol sparse attention from replaying stale prefix bounds).
        let segs = [PackedSegment {
            start: 0,
            len: 64,
            t_slot: 0,
            tag: H3_VIDEO_TAG,
        }];
        let gh_pref_a = ref2va_step_geometry_hash(64, 64, 3072, 64, 1, 4, 16, &segs, 1, 0);
        let gh_pref_b = ref2va_step_geometry_hash(64, 64, 3072, 64, 1, 4, 24, &segs, 1, 0);
        assert_ne!(
            gh_pref_a, gh_pref_b,
            "ref2va_step_geometry_hash must invalidate when protected_prefix changes"
        );
        let mut key_a = pipe.warm_ref2va_graph.as_ref().unwrap().key.clone();
        let mut key_b = key_a.clone();
        key_a.protected_prefix = 16;
        key_b.protected_prefix = 24;
        assert_ne!(
            key_a, key_b,
            "Ref2VaWarmGraphKey must invalidate when protected_prefix changes"
        );

        // 7. Different `explicit_backend` MUST invalidate `AttentionPolicyKey`.
        let mut ap_auto = AttentionPolicy::auto();
        ap_auto.explicit_backend = false;
        let mut ap_explicit = ap_auto.clone();
        ap_explicit.explicit_backend = true;
        assert_ne!(
            AttentionPolicyKey::from(&ap_auto),
            AttentionPolicyKey::from(&ap_explicit),
            "AttentionPolicyKey must distinguish explicit_backend=false vs true"
        );
    }
}
