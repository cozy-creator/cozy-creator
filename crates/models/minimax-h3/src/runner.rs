//! Unified Strassen v1 MiniMax-H3 joint audio-video DiT model, chunked/streamed forward pass,
//! transparent Ulysses Sequence Parallelism, `strassen::model::Pipeline`, and CPU/CUDA runner.
//!
//! Collapses the legacy `runner.rs`, `chunked.rs`, and `ptx_ops.rs` into a single `#![forbid(unsafe_code)]`
//! implementation using `WeightLoader::sub_phase("attn" | "ffn")` with hoisted on-demand
//! `adaln_proj` stage groups, `StepCtx::chunked()`, `StepGraph`, and transparent multi-GPU
//! Ulysses SP inside `nn::Attention`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, LoraSet, QuantPolicy, has_outlier_key_gain,
};
use strassen::ctx::StepCtx;
use strassen::dist::UlyssesPlan;
use strassen::weights::{
    GlobalPinnedHostBudget, PinnedHostReservation, global_pinned_host_budget,
};
use strassen::engine::{Engine, ProcessGroup};
use strassen::QuantLane;
use strassen::model::RunCallbacks;
use strassen::nn::{
    AttnSpec, Attention, GateMode, Linear, LinearPrologue, PreparedW4a8Weight, RMSNorm, RopeLayout,
    RopeTable, UlyssesMode, add_in_place, cat, contiguous, copy_into, euler_step_in_place,
    gate_residual_in_place, silu, to_dtype,
};
use strassen::diffusion::f32_to_bf16_bits;
use strassen::graph::{GraphState, GraphStats, StepGraph, geometry_hash};
use strassen::plan::{
    DevicePrepPlan, DryRunTape, DynamicBound, MapWorkspaceResolver, StepVerificationMode,
    StepVerificationReport, StepVerifier, WorkspaceResolver,
};
#[cfg(feature = "cuda")]
use strassen::plan::CudaWorkspaceResolver;
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PhasedWeight, PinnedModule, StreamedBlocks, WeightLoader};
use strassen::yield_gate::StepYieldGate;
use strassen_components::fixture::{bf16_bytes_to_f32, convert_bytes_to_bf16};
pub use strassen_components::fixture::deterministic_bf16_vec;

use crate::pdd::{AdalnPrunedHostTables, PddOutputHeads};
use crate::ref2va::{ClipRows, Ref2VaPackedPlan, StepTimestepPlan};
#[cfg(test)]
use crate::ref2va::f32_slice_to_bf16_bytes;
use crate::{
    H3_AUDIO_TAG, H3_KEYFRAME_NOISE_AUG, H3_TEXT_TAG, H3_VIDEO_TAG, H3ActivationStripeConfig,
    H3DualSchedule, H3SequenceGeometry, MinimaxH3Config, MinimaxH3Error, MinimaxH3Model,
    MinimaxH3Modulation, Result, TensorStats, build_h3_position_ids, build_h3_rope_tables,
    summarize_f32, timestep_sinusoidal_f32,
};
#[cfg(test)]
use crate::{H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, KeyframeAnchor, MinimaxH3Variant};

// ============================================================================
// Precision Policy & Ulysses Topology Helpers
// ============================================================================

/// Maximum elapsed wall time inside a single slow low-VRAM striped DiT block before emitting an
/// early mid-block liveness heartbeat (`GV-82`). Fast blocks emit once on block completion.
const H3_STRIPED_MID_BLOCK_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(10);

/// Chosen host-RAM staging mode for MiniMax-H3 striped attention after host-budget admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H3HostStagingPlan {
    /// Fast single-pass Q/K/V staging (`3 * B * S * inner * 2` B coexisting before first release).
    FullQkv { reserved_bytes: usize },
    /// Rechunked fallback staging ONLY attention output (`1 * B * S * inner * 2` B).
    OutputOnlyRechunked { reserved_bytes: usize },
}

/// Reserve host-RAM budget BEFORE allocating MiniMax-H3 striped host staging buffers: charges
/// 3× Q/K/V first, falls back to 1× output-only per-group rechunking when 3× exceeds budget, or
/// refuses with `Error::OutOfMemory` before allocating when even 1× does not fit.
pub fn admit_h3_striped_host_staging(
    budget: &Arc<GlobalPinnedHostBudget>,
    admission_bytes: Option<i64>,
    batch: usize,
    seq_len: usize,
    inner_dim: usize,
) -> strassen::Result<(H3HostStagingPlan, PinnedHostReservation)> {
    let one_buf = batch
        .checked_mul(seq_len)
        .and_then(|n| n.checked_mul(inner_dim))
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| strassen::Error::OutOfMemory("MiniMax-H3 host staging size overflow".into()))?;
    let qkv = one_buf.checked_mul(3);
    let reserve = |bytes: usize| match admission_bytes {
        Some(adm) => budget.try_reserve_admitted(bytes, adm),
        None => budget.try_reserve_live(bytes),
    };
    if let Some(full) = qkv
        && let Some(res) = reserve(full)
    {
        return Ok((H3HostStagingPlan::FullQkv { reserved_bytes: full }, res));
    }
    if let Some(res) = reserve(one_buf) {
        tracing::warn!(
            requested_qkv_bytes = qkv.unwrap_or(usize::MAX),
            fallback_output_only_bytes = one_buf,
            remaining_budget_bytes = budget.remaining_bytes(),
            "MiniMax-H3 striped 3x Q/K/V host staging exceeds host-RAM budget; rechunking to 1x output-only staging"
        );
        return Ok((H3HostStagingPlan::OutputOnlyRechunked { reserved_bytes: one_buf }, res));
    }
    Err(strassen::Error::OutOfMemory(format!(
        "MiniMax-H3 striped host staging refused before allocation: needs {} B (3x Q/K/V) or {} B (1x fallback), host budget remaining={} B (limit={} B)",
        qkv.unwrap_or(usize::MAX),
        one_buf,
        budget.remaining_bytes(),
        budget.limit_bytes(),
    )))
}

/// Sub-step DiT block progress metadata emitted during low-VRAM activation striping
/// (`forward_striped`) so hosts can emit liveness heartbeats well inside the 30 s
/// `busy_without_progress` window without altering completed-step counts or `step_ms` ETA math.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H3BlockProgress {
    /// Zero-based diffusion step index (`0..total_steps`).
    pub step_idx: usize,
    /// Total diffusion steps in this denoising pass.
    pub total_steps: usize,
    /// Zero-based DiT block index (`0..total_blocks`).
    pub block_idx: usize,
    /// Total DiT blocks in the model (typically 50).
    pub total_blocks: usize,
}

/// Extended MiniMax-H3 progress callback adding per-block liveness heartbeats during slow
/// low-VRAM striped execution (`forward_striped`, `GV-82`).
pub trait H3ProgressCallback: RunCallbacks {
    /// Called during `forward_striped` (never during CUDA Graph capture) after each DiT block
    /// completes (and mid-block if a single block runs longer than 10 s).
    fn on_block_progress(&mut self, _progress: H3BlockProgress) {}
}

struct RunCallbacksAdapter<'a>(&'a mut dyn RunCallbacks);

impl RunCallbacks for RunCallbacksAdapter<'_> {
    fn on_progress(&mut self, step: usize, total_steps: usize, sigma: f64) {
        self.0.on_progress(step, total_steps, sigma);
    }

    fn on_preview(&mut self, step: usize, preview: &Tensor) {
        self.0.on_preview(step, preview);
    }

    fn cancel_token(&self) -> Arc<AtomicBool> {
        self.0.cancel_token()
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.0.yield_gate()
    }
}

impl H3ProgressCallback for RunCallbacksAdapter<'_> {}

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
// Declarative v1 Model Weights (2-Phase Streamed Blocks: attn / ffn + Hoisted AdaLN)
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
            let q = self.norm_q.forward(
                s,
                &self
                    .to_q
                    .forward(s, &n1)?
                    .view([1, s_len, heads, hd])?,
            )?;
            let k = self.norm_k.forward(
                s,
                &self
                    .to_k
                    .forward(s, &n1)?
                    .view([1, s_len, heads, hd])?,
            )?;
            let v = self
                .to_v
                .forward(s, &n1)?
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
            // Fused attention residual + norm2 (`cr-370`) in a single HBM pass.
            let n2 = self.norm2.forward_residual_adaln(
                s,
                x,
                &o,
                None,
                GateMode::Linear,
                None,
                None,
            )?;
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

/// Sub-phase 1 of a main MiniMax-H3 streamed block (`attn`).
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

/// Sub-phase 2 of a main MiniMax-H3 streamed block (`ffn`).
#[derive(Debug, Clone)]
pub struct H3FfnPhase {
    pub norm2: RMSNorm,
    pub ff_in: Linear,
    pub ff_out: Linear,
}

/// One of the 50 main MiniMax-H3 streamed blocks (`transformer_blocks.{i}`, 10 tensors in 2
/// sub-phases: `attn` and `ffn`).
///
/// The 520 MB BF16 `adaln_proj` linear (`[96768, 2688]`) depends solely on the timestep and is
/// hoisted out of streamed blocks onto [`MinimaxH3Weights::adaln_projs`] as lazy stage groups,
/// cutting streamed transformer weights from 45.3 GB -> 19.3 GB on INT8.
#[derive(Debug, Clone)]
pub struct MinimaxH3Block {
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

/// Normalize `-0.0` to `+0.0` and return exact IEEE-754 binary32 bits for timestep lookup keys.
#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() }
}

/// Schedule-scoped BF16 modulation tables computed ONCE before the denoising loop from the
/// hoisted `adaln_proj` stage groups + `time_embedder` + `norm_out.linear`, then uploaded into
/// fixed-VA device backing per step so 26.0 GB of BF16 `adaln_proj` weights never enter streamed
/// VMM blocks and are evicted from VRAM before step 0 starts.
struct PrecomputedAdalnHostBf16 {
    hidden_size: usize,
    timestep_to_idx: std::collections::BTreeMap<u32, usize>,
    norm_out_bf16: Vec<u8>,
    pair_to_row: std::collections::BTreeMap<(usize, u8), usize>,
    block_rows_bf16: Vec<Vec<u8>>,
}

impl PrecomputedAdalnHostBf16 {
    fn compute(
        ctx: &StepCtx,
        weights: &MinimaxH3Weights,
        required_timesteps: &[f32],
        required_pairs: &[(f32, u8)],
    ) -> strassen::Result<Self> {
        let cfg = &weights.config;
        let h = cfg.hidden_size as usize;
        let f_dim = cfg.freq_dim as usize;
        let te_dim = cfg.time_embed_dim as usize;

        let mut timestep_to_idx = std::collections::BTreeMap::new();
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
                return Err(strassen::Error::Schedule(format!(
                    "invalid MiniMax-H3 modality tag {tag} (expected 0, 1, or 2)"
                )));
            }
            let t_idx = timestep_to_idx[&canonical_f32_bits(tv)];
            active_pairs.push((t_idx, tag));
        }
        active_pairs.sort_unstable();
        active_pairs.dedup();
        let mut pair_to_row = std::collections::BTreeMap::new();
        for (compact_idx, &pair) in active_pairs.iter().enumerate() {
            pair_to_row.insert(pair, compact_idx);
        }

        let num_t = unique_t.len();
        if num_t == 0 {
            return Ok(Self {
                hidden_size: h,
                timestep_to_idx,
                norm_out_bf16: Vec::new(),
                pair_to_row,
                block_rows_bf16: vec![Vec::new(); cfg.num_layers],
            });
        }

        let (tl1, tl2, nol) = match (
            &weights.pinned.time_linear_1,
            &weights.pinned.time_linear_2,
            &weights.pinned.norm_out_linear,
        ) {
            (Some(tl1), Some(tl2), Some(nol)) => (tl1, tl2, nol),
            _ => {
                return Err(strassen::Error::Config(
                    "MiniMax-H3 hoisted AdaLN precompute requires time_embedder and norm_out.linear weights"
                        .into(),
                ));
            }
        };
        let projs = weights.adaln_projs.as_ref().ok_or_else(|| {
            strassen::Error::Config(
                "MiniMax-H3 hoisted AdaLN precompute requires adaln_proj weights when adaln_tables are not attached"
                    .into(),
            )
        })?;
        if projs.len() != cfg.num_layers {
            return Err(strassen::Error::Config(format!(
                "MiniMax-H3 adaln_projs count ({}) != num_layers ({})",
                projs.len(),
                cfg.num_layers
            )));
        }

        // 1. Evaluate `time_embedder` + `norm_out.linear` ONCE for all `U` unique timesteps.
        let mut sin_bf16 = Vec::with_capacity(num_t * f_dim * 2);
        for &tv in &unique_t {
            for v in timestep_sinusoidal_f32(tv, f_dim) {
                sin_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        let t_sin = ctx.from_host_bf16(&sin_bf16, [num_t, f_dim])?;
        let mut all_temb_silu = ctx.alloc_persistent([num_t, te_dim], DType::Bf16)?;
        let norm_out_bf16 = {
            #[cfg(feature = "cuda")]
            let _pin = weights.pinned.acquire_pin(ctx)?;
            ctx.scope(|s| {
                let h1 = silu(s, &tl1.forward(s, &t_sin)?)?;
                let act = silu(s, &tl2.forward(s, &h1)?)?;
                copy_into(s, &act, &mut all_temb_silu)?;
                let nm = nol.forward(s, &all_temb_silu)?;
                s.to_host_bytes(&nm)
            })?
        };

        // 2. Evaluate each block's hoisted `adaln_proj` ONCE in chunks of up to 64 timesteps
        //    (<= 12.4 MiB scratch output), retaining ONLY active `(t_idx, tag)` BF16 rows (~230 MB
        //    for 30 steps) and immediately evicting each 520 MB BF16 `adaln_proj` region from VRAM
        //    so denoising begins with 0 bytes of `adaln_proj` resident!
        const MAX_TIMESTEP_CHUNK: usize = 64;
        let row_bytes = 6 * h * 2;
        let num_active = active_pairs.len();
        let mut block_rows_bf16 = Vec::with_capacity(cfg.num_layers);

        for proj_mod in projs {
            ctx.check_cancelled()?;
            let mut layer_buf = vec![0u8; num_active * row_bytes];
            if num_active > 0 {
                proj_mod.with_pinned(ctx, |lin| {
                    let mut t_start = 0usize;
                    while t_start < num_t {
                        let t_len = (num_t - t_start).min(MAX_TIMESTEP_CHUNK);
                        let t_end = t_start + t_len;
                        let chunk_has_active = active_pairs
                            .iter()
                            .any(|&(ti, _)| ti >= t_start && ti < t_end);
                        if chunk_has_active {
                            let temb_chunk = all_temb_silu.narrow(0, t_start, t_len)?;
                            let host_chunk = ctx.scope(|s| {
                                let out = lin.forward(s, &temb_chunk)?;
                                s.to_host_bytes(&out)
                            })?;
                            for (compact_idx, &(ti, tag)) in active_pairs.iter().enumerate() {
                                if ti >= t_start && ti < t_end {
                                    let src_row = (ti - t_start) * 3 + usize::from(tag);
                                    let src_off = src_row * row_bytes;
                                    let dst_off = compact_idx * row_bytes;
                                    layer_buf[dst_off..dst_off + row_bytes]
                                        .copy_from_slice(&host_chunk[src_off..src_off + row_bytes]);
                                }
                            }
                        }
                        t_start = t_end;
                    }
                    Ok(())
                })?;
                let _ = proj_mod.evict_vram();
            }
            block_rows_bf16.push(layer_buf);
        }

        Ok(Self {
            hidden_size: h,
            timestep_to_idx,
            norm_out_bf16,
            pair_to_row,
            block_rows_bf16,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_step(
        &self,
        ctx: &StepCtx,
        norm_out_timesteps: &[f32],
        slot_timesteps: &[f32],
        segments: &[PackedSegment],
        max_block_rows: usize,
        norm_out_mod: &mut Tensor,
        adaln_block_backing: &mut Tensor,
        adaln_host_bf16: &mut [u8],
    ) -> strassen::Result<()> {
        let h = self.hidden_size;
        let norm_row_bytes = 2 * h * 2;
        let mut norm_out_host = vec![0u8; norm_out_timesteps.len() * norm_row_bytes];
        for (slot_idx, &tv) in norm_out_timesteps.iter().enumerate() {
            let t_idx = *self
                .timestep_to_idx
                .get(&canonical_f32_bits(tv))
                .ok_or_else(|| {
                    strassen::Error::Schedule(format!(
                        "precomputed AdaLN table missing timestep {tv}"
                    ))
                })?;
            let src_off = t_idx * norm_row_bytes;
            let dst_off = slot_idx * norm_row_bytes;
            norm_out_host[dst_off..dst_off + norm_row_bytes]
                .copy_from_slice(&self.norm_out_bf16[src_off..src_off + norm_row_bytes]);
        }
        ctx.upload_bf16_into(norm_out_mod, &norm_out_host)?;

        let mut active_pairs: Vec<(usize, u8)> = segments
            .iter()
            .map(|seg| (seg.t_slot, seg.tag))
            .collect();
        active_pairs.sort_unstable();
        active_pairs.dedup();

        let row_bytes = 6 * h * 2;
        let layer_bytes = max_block_rows * row_bytes;
        for &(t_slot, tag) in &active_pairs {
            let tv = *slot_timesteps.get(t_slot).ok_or_else(|| {
                strassen::Error::Schedule(format!(
                    "segment t_slot {t_slot} out of bounds for {} slot timesteps",
                    slot_timesteps.len()
                ))
            })?;
            let t_idx = *self
                .timestep_to_idx
                .get(&canonical_f32_bits(tv))
                .ok_or_else(|| {
                    strassen::Error::Schedule(format!(
                        "precomputed AdaLN table missing timestep {tv}"
                    ))
                })?;
            let compact_idx = *self.pair_to_row.get(&(t_idx, tag)).ok_or_else(|| {
                strassen::Error::Schedule(format!(
                    "precomputed AdaLN table missing (timestep={tv}, tag={tag})"
                ))
            })?;
            let row_idx = t_slot * 3 + usize::from(tag);
            if row_idx >= max_block_rows {
                return Err(strassen::Error::Schedule(format!(
                    "AdaLN block row index {row_idx} >= backing capacity {max_block_rows}"
                )));
            }
            let src_off = compact_idx * row_bytes;
            for (layer_idx, layer_buf) in self.block_rows_bf16.iter().enumerate() {
                let dst_off = layer_idx * layer_bytes + row_idx * row_bytes;
                adaln_host_bf16[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&layer_buf[src_off..src_off + row_bytes]);
            }
        }
        ctx.upload_bf16_into(adaln_block_backing, adaln_host_bf16)
    }
}

/// Populate persistent `norm_out_mod` (`[norm_out_timesteps.len(), 2 * h]`) and
/// `adaln_block_backing` (`[num_layers, max_block_rows, 6, h]`) in-place from
/// `AdalnPrunedHostTables` outside `for_each_with_geometry` so captured CUDA graphs keep 100%
/// step-invariant device VAs.
#[allow(clippy::too_many_arguments)]
fn populate_adaln_tables_for_step(
    ctx: &StepCtx,
    tbls: &AdalnPrunedHostTables,
    norm_out_timesteps: &[f32],
    slot_timesteps: &[f32],
    segments: &[PackedSegment],
    max_block_rows: usize,
    num_layers: usize,
    h: usize,
    norm_out_mod: &mut Tensor,
    adaln_block_backing: &mut Tensor,
    adaln_host_bf16: &mut [u8],
) -> strassen::Result<()> {
    let mut norm_out_host = vec![0.0f32; norm_out_timesteps.len() * 2 * h];
    for (slot_idx, &tv) in norm_out_timesteps.iter().enumerate() {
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
        let tv = *slot_timesteps.get(t_slot).ok_or_else(|| {
            strassen::Error::Schedule(format!(
                "segment t_slot {t_slot} out of bounds for {} slot timesteps",
                slot_timesteps.len()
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

/// Apply per-segment gated residual `packed_hidden[lo..hi] += gate * delta[lo-start..hi-start]`
/// fused with `norm` + per-segment AdaLN `(shift, scale)` (`cr-370`) directly into a contiguous
/// `[range.len(), H]` output buffer — eliminating the intermediate HBM read/write of
/// `packed_hidden` and all multi-segment `cat` copies between attention and FFN.
#[allow(clippy::too_many_arguments)]
fn gate_residual_norm_adaln_chunk(
    ctx: &StepCtx,
    packed_hidden: &mut Tensor,
    delta_chunk: &Tensor,
    norm: &RMSNorm,
    adaln_mod: Option<&Tensor>,
    segments: &[PackedSegment],
    range: std::ops::Range<usize>,
    gate_slot: usize,
    shift_slot: usize,
    scale_slot: usize,
) -> strassen::Result<Tensor> {
    let chunk_len = range.end - range.start;
    let Some(am) = adaln_mod else {
        let mut h_sub = packed_hidden.narrow(0, range.start, chunk_len)?;
        return norm.forward_residual_adaln(
            ctx,
            &mut h_sub,
            delta_chunk,
            None,
            GateMode::Linear,
            None,
            None,
        );
    };
    let cols = packed_hidden.dim(1)?;
    let out = ctx.alloc([chunk_len, cols], packed_hidden.dtype())?;
    for seg in segments {
        let lo = seg.start.max(range.start);
        let hi = (seg.start + seg.len).min(range.end);
        if lo >= hi {
            continue;
        }
        let seg_len = hi - lo;
        let rel = lo - range.start;
        let mut h_sub = packed_hidden.narrow(0, lo, seg_len)?;
        let d_sub = delta_chunk.narrow(0, rel, seg_len)?;
        let mut out_sub = out.narrow(0, rel, seg_len)?;
        let gt = adaln_param(am, seg.t_slot, seg.tag, gate_slot)?;
        let sh = adaln_param(am, seg.t_slot, seg.tag, shift_slot)?;
        let sc = adaln_param(am, seg.t_slot, seg.tag, scale_slot)?;
        norm.forward_residual_adaln_into(
            ctx,
            &mut h_sub,
            &d_sub,
            Some(&gt),
            GateMode::Linear,
            Some(&sh),
            Some(&sc),
            &mut out_sub,
        )?;
    }
    Ok(out)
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

/// Fused per-segment `packed_hidden[lo..hi] += gate * linear(prologue(x_chunk[lo-start..hi-start]))`
/// using the `sm_120a` CUTLASS FP8 EVT epilogue when every overlapping segment is EVT-eligible,
/// falling back to `linear.forward_with_prologue` + [`gate_residual_chunk`] otherwise.
#[allow(clippy::too_many_arguments)]
fn linear_gate_residual_chunk(
    ctx: &StepCtx,
    linear: &Linear,
    x_chunk: &Tensor,
    prologue: LinearPrologue<'_>,
    w4a8: Option<&PreparedW4a8Weight>,
    packed_hidden: &mut Tensor,
    adaln_mod: Option<&Tensor>,
    segments: &[PackedSegment],
    range: std::ops::Range<usize>,
    gate_slot: usize,
) -> strassen::Result<()> {
    let chunk_len = range.end - range.start;
    if linear.can_use_cutlass_evt_sm120(ctx, chunk_len, packed_hidden.dtype()) {
        let Some(am) = adaln_mod else {
            let mut h_sub = packed_hidden.narrow(0, range.start, chunk_len)?;
            return linear.forward_with_prologue_residual_gate_into(
                ctx,
                x_chunk,
                prologue,
                None,
                GateMode::Linear,
                &mut h_sub,
            );
        };
        let mut any_overlap = false;
        let mut all_evt_ok = true;
        for seg in segments {
            let lo = seg.start.max(range.start);
            let hi = (seg.start + seg.len).min(range.end);
            if lo < hi {
                any_overlap = true;
                if hi - lo < 16 {
                    all_evt_ok = false;
                    break;
                }
            }
        }
        if any_overlap && all_evt_ok {
            for seg in segments {
                let lo = seg.start.max(range.start);
                let hi = (seg.start + seg.len).min(range.end);
                if lo >= hi {
                    continue;
                }
                let x_sub = x_chunk.narrow(0, lo - range.start, hi - lo)?;
                let mut h_sub = packed_hidden.narrow(0, lo, hi - lo)?;
                let gt = adaln_param(am, seg.t_slot, seg.tag, gate_slot)?;
                linear.forward_with_prologue_residual_gate_into(
                    ctx,
                    &x_sub,
                    prologue.clone(),
                    Some(&gt),
                    GateMode::Linear,
                    &mut h_sub,
                )?;
            }
            return Ok(());
        }
    }
    let delta = linear.forward_with_prologue_w4a8(ctx, x_chunk, prologue, w4a8)?;
    gate_residual_chunk(
        ctx,
        packed_hidden,
        &delta,
        adaln_mod,
        segments,
        range,
        gate_slot,
    )
}

/// Persistent Q/K/V/O buffers allocated ONLY for multi-GPU CUDA Ulysses (`world_size > 1`) so
/// `StepCtx::no_graph(...)` can execute NCCL All-to-All between captured CUDA graph segments
/// with fixed step-invariant VAs (0 extra VRAM on single-GPU 6 GiB runs).
struct UlyssesAttnBuffers {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    /// Exact zero-based sampling `step_idx` stored right before each eager or CUDA-Graph-replayed
    /// denoising step so distributed `no_graph` attention matches single-GPU `step_idx` exactly
    /// across cold runs, mid-loop rebuilds, and warm graph replays.
    live_step: Arc<AtomicUsize>,
}

impl MinimaxH3Block {
    /// Crate-internal test entry point for [`crate::plugin`] to execute one DiT block
    /// (full-sequence or low-VRAM striped) against `packed_hidden` and `rope`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_plugin_step(
        &self,
        ctx: &mut StepCtx,
        idx: usize,
        step_idx: usize,
        total_steps: usize,
        global_seq_len: usize,
        protected_prefix: usize,
        packed_hidden: &mut Tensor,
        rope: &RopeTable,
        chunk_rows: usize,
        stripe: Option<H3ActivationStripeConfig>,
    ) -> strassen::Result<()> {
        self.forward(
            ctx,
            idx,
            idx + 1,
            step_idx,
            total_steps,
            global_seq_len,
            protected_prefix,
            packed_hidden,
            None,
            rope,
            &[],
            chunk_rows,
            None,
            stripe,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_ffn_chunk(
        &self,
        cs: &StepCtx,
        a_sub: &Tensor,
        packed_hidden: &mut Tensor,
        adaln_mod: Option<&Tensor>,
        segments: &[PackedSegment],
        range: std::ops::Range<usize>,
        ff_in_w4a8: &PreparedW4a8Weight,
        ff_out_w4a8: &PreparedW4a8Weight,
    ) -> strassen::Result<()> {
        let len = range.end - range.start;
        let o_sub = self.attn.to_out.forward(cs, a_sub)?;
        let single_seg = segments
            .iter()
            .find(|seg| seg.start <= range.start && seg.start + seg.len >= range.end);
        let ff0 = if self.ffn.ff_in.accepts_prequantized_fp8_only(cs, len)
            && (adaln_mod.is_none() || single_seg.is_some())
        {
            let mut h_sub = packed_hidden.narrow(0, range.start, len)?;
            let (fp8_act, row_scales) = match (adaln_mod, single_seg) {
                (Some(am), Some(seg)) => {
                    let gt = adaln_param(am, seg.t_slot, seg.tag, 2)?;
                    let sh = adaln_param(am, seg.t_slot, seg.tag, 3)?;
                    let sc = adaln_param(am, seg.t_slot, seg.tag, 4)?;
                    self.ffn.norm2.forward_residual_adaln_fp8(
                        cs,
                        &mut h_sub,
                        &o_sub,
                        Some(&gt),
                        GateMode::Linear,
                        Some(&sh),
                        Some(&sc),
                    )?
                }
                _ => self.ffn.norm2.forward_residual_adaln_fp8(
                    cs,
                    &mut h_sub,
                    &o_sub,
                    None,
                    GateMode::Linear,
                    None,
                    None,
                )?,
            };
            let mut out = cs.alloc([len, self.ffn.ff_in.out_features], DType::Bf16)?;
            self.ffn
                .ff_in
                .forward_prequantized_fp8_into(cs, &fp8_act, &row_scales, &mut out)?;
            out
        } else {
            let n2 = gate_residual_norm_adaln_chunk(
                cs,
                packed_hidden,
                &o_sub,
                &self.ffn.norm2,
                adaln_mod,
                segments,
                range.clone(),
                2,
                3,
                4,
            )?;
            self.ffn.ff_in.forward_with_w4a8(cs, &n2, ff_in_w4a8)?
        };
        linear_gate_residual_chunk(
            cs,
            &self.ffn.ff_out,
            &ff0,
            LinearPrologue::SwiGlu { gate_first: false },
            Some(ff_out_w4a8),
            packed_hidden,
            adaln_mod,
            segments,
            range,
            5,
        )
    }

    /// Algorithmic low-VRAM DiT block execution (`cr-408` Finding #15):
    /// - Projects Q/K/V + QK-norm + partial RoPE ONCE per block across `q_chunk` chunks when
    ///   host-staging is enabled (eliminating 7×–14× redundant full-56-head GEMM re-projection!);
    /// - Uses the exact same `is_dense_layer = idx <= 1` and Sol block-sparse selection as the
    ///   full-sequence path: on sparse blocks (`idx >= 2`, non-outlier, sparse step), runs Sol
    ///   block-sparse attention on full-sequence head-groups (`[1, S, h_g, hd]` with halved
    ///   `h_g = (head_group / 2).max(1)` so `4 * sparse_h_g <= 2 * head_group` preserves the
    ///   6 GiB device activation ceiling!), and on dense blocks/steps runs query-chunked SDPA;
    /// - Overwrites per-group host Q buffers in-place with attention output while freeing K/V
    ///   groups immediately after each head group, then streams chunked `to_out` + fused residual
    ///   + `norm2` + SwiGLU FFN in-place on `packed_hidden`.
    ///
    /// Keeps peak simultaneous live device activations strictly `<= 2.5 GiB` on 15s 768p/1080p
    /// geometries while preserving exact numerical parity (including Sol block-sparse blocks!)
    /// with the full-sequence path across every quantization lane and runtime LoRA stack.
    #[allow(clippy::too_many_arguments)]
    fn forward_striped(
        &self,
        ctx: &mut StepCtx,
        idx: usize,
        total_blocks: usize,
        step_idx: usize,
        total_steps: usize,
        global_seq_len: usize,
        protected_prefix: usize,
        packed_hidden: &mut Tensor,
        adaln_mod: Option<&Tensor>,
        rope: &RopeTable,
        segments: &[PackedSegment],
        stripe: H3ActivationStripeConfig,
        mut on_block_progress: Option<&mut dyn FnMut(H3BlockProgress)>,
        host_budget_override: Option<(&Arc<GlobalPinnedHostBudget>, Option<i64>)>,
    ) -> strassen::Result<()> {
        let s_r = packed_hidden.dim(0)?;
        if s_r == 0 {
            return Ok(());
        }
        let (heads, hd) = (self.attn.attn.heads, self.attn.attn.head_dim);
        stripe
            .validate(heads)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let capturing = ctx.is_capturing();
        if stripe.host_stage_attn_out && capturing {
            return Err(strassen::Error::Schedule(
                "MiniMax-H3 host-staged striped attention cannot run inside CUDA Graph capture; disable StepGraph when low-VRAM activation striping is active"
                    .into(),
            ));
        }

        let q_chunk = stripe.query_chunk_tokens.clamp(1, s_r);
        let ffn_chunk = stripe.ffn_chunk_tokens.clamp(1, s_r).min(8192);
        let head_group = stripe.head_group_size.clamp(1, heads);
        let is_dense_layer = idx <= 1;
        let is_exact_layer =
            crate::h3_block_is_exact_layer(idx, self.attn.has_outlier_keys, ctx.attn_policy());
        let resolved_backend = ctx.attn_policy().effective_backend_with_dense(
            ctx.engine().arch(),
            idx,
            step_idx,
            total_steps,
            global_seq_len.min(s_r),
            protected_prefix,
            is_exact_layer,
            is_dense_layer,
        )?;
        let use_sparse_full_group = resolved_backend.is_sparse();
        let attn_head_group = if use_sparse_full_group {
            (head_group / 2).max(1)
        } else {
            head_group
        };
        let mut group_ranges: Vec<(usize, usize)> = Vec::new();
        let mut h_off = 0usize;
        while h_off < heads {
            let h_g = (heads - h_off).min(attn_head_group);
            group_ranges.push((h_off, h_g));
            h_off += h_g;
        }
        let make_attn_spec = || {
            AttnSpec::new()
                .with_layer(idx)
                .with_step(step_idx)
                .with_total_steps(total_steps)
                .with_global_seq(global_seq_len)
                .with_protected_prefix(protected_prefix)
                .with_exact_layer(is_exact_layer)
                .with_dense_layer(is_dense_layer)
                .with_ulysses(UlyssesMode::Disabled)
        };
        let block_progress = H3BlockProgress {
            step_idx,
            total_steps,
            block_idx: idx,
            total_blocks,
        };
        let mut last_heartbeat = Instant::now();
        let row_bytes_full = self.inner_dim * 2;

        if ctx.engine().is_dry_run() {
            return ctx.scope_mut(|s| {
                let dev_buf = if stripe.host_stage_attn_out {
                    s.chunked(s_r, q_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let n1 = norm_adaln_chunk(
                            cs,
                            packed_hidden,
                            &self.attn.norm1,
                            adaln_mod,
                            segments,
                            range.clone(),
                            0,
                            1,
                        )?;
                        let rope_slice = rope.slice(range)?;
                        cs.scope(|sq| {
                            let mut q4 = self
                                .attn
                                .to_q
                                .forward(sq, &n1)?
                                .view([1, len, heads, hd])?;
                            rope_slice.apply_in_place(sq, &mut q4, Some(&self.attn.norm_q))
                        })?;
                        cs.scope(|sk| {
                            let mut k4 = self
                                .attn
                                .to_k
                                .forward(sk, &n1)?
                                .view([1, len, heads, hd])?;
                            rope_slice.apply_in_place(sk, &mut k4, Some(&self.attn.norm_k))
                        })?;
                        cs.scope(|sv| {
                            let _ = self.attn.to_v.forward(sv, &n1)?;
                            Ok(())
                        })
                    })?;
                    for &(_h_start, h_g) in &group_ranges {
                        let group_attn = Attention::new(h_g, hd);
                        s.scope(|s_grp| {
                            let k_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                            let v_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                            if use_sparse_full_group {
                                let q_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                                let mut o_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                                group_attn.forward_into(
                                    s_grp,
                                    &q_grp,
                                    &k_grp,
                                    &v_grp,
                                    make_attn_spec(),
                                    &mut o_grp,
                                )
                            } else {
                                s_grp.chunked(s_r, q_chunk, |cs, range| {
                                    let len = range.end - range.start;
                                    let q_g_c = cs.alloc([1, len, h_g, hd], DType::Bf16)?;
                                    let mut o_g_c = cs.alloc([1, len, h_g, hd], DType::Bf16)?;
                                    group_attn.forward_into(
                                        cs,
                                        &q_g_c,
                                        &k_grp,
                                        &v_grp,
                                        make_attn_spec(),
                                        &mut o_g_c,
                                    )
                                })
                            }
                        })?;
                    }
                    None
                } else {
                    let dev = s.alloc([s_r, self.inner_dim], DType::Bf16)?;
                    for &(h_start, h_g) in &group_ranges {
                        let group_attn = Attention::new(h_g, hd);
                        s.scope(|s_grp| {
                            let k_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                            let v_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                            if use_sparse_full_group {
                                let q_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                                s_grp.chunked(s_r, q_chunk, |cs, range| {
                                    let len = range.end - range.start;
                                    let n1 = norm_adaln_chunk(
                                        cs,
                                        packed_hidden,
                                        &self.attn.norm1,
                                        adaln_mod,
                                        segments,
                                        range.clone(),
                                        0,
                                        1,
                                    )?;
                                    let rope_slice = rope.slice(range.clone())?;
                                    cs.scope(|sq| {
                                        let q_all = self.attn.to_q.forward(sq, &n1)?;
                                        let q_2d = q_all.narrow(1, h_start * hd, h_g * hd)?;
                                        let mut q_g_c =
                                            contiguous(sq, &q_2d)?.view([1, len, h_g, hd])?;
                                        rope_slice.apply_in_place(
                                            sq,
                                            &mut q_g_c,
                                            Some(&self.attn.norm_q),
                                        )?;
                                        let mut q_dst = q_grp.narrow(1, range.start, len)?;
                                        copy_into(sq, &q_g_c, &mut q_dst)
                                    })?;
                                    cs.scope(|sk| {
                                        let k_all = self.attn.to_k.forward(sk, &n1)?;
                                        let k_2d = k_all.narrow(1, h_start * hd, h_g * hd)?;
                                        let mut k_g_c =
                                            contiguous(sk, &k_2d)?.view([1, len, h_g, hd])?;
                                        rope_slice.apply_in_place(
                                            sk,
                                            &mut k_g_c,
                                            Some(&self.attn.norm_k),
                                        )?;
                                        let mut k_dst = k_grp.narrow(1, range.start, len)?;
                                        copy_into(sk, &k_g_c, &mut k_dst)
                                    })?;
                                    cs.scope(|sv| {
                                        let v_all = self.attn.to_v.forward(sv, &n1)?;
                                        let v_2d = v_all.narrow(1, h_start * hd, h_g * hd)?;
                                        let v_g_c = contiguous(sv, &v_2d)?.view([1, len, h_g, hd])?;
                                        let mut v_dst = v_grp.narrow(1, range.start, len)?;
                                        copy_into(sv, &v_g_c, &mut v_dst)
                                    })
                                })?;
                                let mut o_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                                group_attn.forward_into(
                                    s_grp,
                                    &q_grp,
                                    &k_grp,
                                    &v_grp,
                                    make_attn_spec(),
                                    &mut o_grp,
                                )?;
                                let o_2d = o_grp.view([s_r, h_g * hd])?;
                                let mut dst = dev.narrow(1, h_start * hd, h_g * hd)?;
                                copy_into(s_grp, &o_2d, &mut dst)
                            } else {
                                s_grp.chunked(s_r, q_chunk, |cs, range| {
                                    let len = range.end - range.start;
                                    let n1 = norm_adaln_chunk(
                                        cs,
                                        packed_hidden,
                                        &self.attn.norm1,
                                        adaln_mod,
                                        segments,
                                        range.clone(),
                                        0,
                                        1,
                                    )?;
                                    cs.scope(|sk| {
                                        let k_all = self.attn.to_k.forward(sk, &n1)?;
                                        let k_2d = k_all.narrow(1, h_start * hd, h_g * hd)?;
                                        let mut k_g_c =
                                            contiguous(sk, &k_2d)?.view([1, len, h_g, hd])?;
                                        rope.slice(range.clone())?.apply_in_place(
                                            sk,
                                            &mut k_g_c,
                                            Some(&self.attn.norm_k),
                                        )?;
                                        let mut k_dst = k_grp.narrow(1, range.start, len)?;
                                        copy_into(sk, &k_g_c, &mut k_dst)
                                    })?;
                                    cs.scope(|sv| {
                                        let v_all = self.attn.to_v.forward(sv, &n1)?;
                                        let v_2d = v_all.narrow(1, h_start * hd, h_g * hd)?;
                                        let v_g_c = contiguous(sv, &v_2d)?.view([1, len, h_g, hd])?;
                                        let mut v_dst = v_grp.narrow(1, range.start, len)?;
                                        copy_into(sv, &v_g_c, &mut v_dst)
                                    })
                                })?;
                                s_grp.chunked(s_r, q_chunk, |cs, range| {
                                    let len = range.end - range.start;
                                    let mut q_g_c = cs.scoped_out(
                                        [1, len, h_g, hd],
                                        DType::Bf16,
                                        |sq, out| {
                                            let n1 = norm_adaln_chunk(
                                                sq,
                                                packed_hidden,
                                                &self.attn.norm1,
                                                adaln_mod,
                                                segments,
                                                range.clone(),
                                                0,
                                                1,
                                            )?;
                                            let q_all = self.attn.to_q.forward(sq, &n1)?;
                                            let q_2d = q_all.narrow(1, h_start * hd, h_g * hd)?;
                                            let q_c =
                                                contiguous(sq, &q_2d)?.view([1, len, h_g, hd])?;
                                            copy_into(sq, &q_c, out)
                                        },
                                    )?;
                                    rope.slice(range.clone())?.apply_in_place(
                                        cs,
                                        &mut q_g_c,
                                        Some(&self.attn.norm_q),
                                    )?;
                                    let mut o_g_c = cs.alloc([1, len, h_g, hd], DType::Bf16)?;
                                    group_attn.forward_into(
                                        cs,
                                        &q_g_c,
                                        &k_grp,
                                        &v_grp,
                                        make_attn_spec(),
                                        &mut o_g_c,
                                    )?;
                                    let o_2d = o_g_c.view([len, h_g * hd])?;
                                    let mut dst = dev
                                        .narrow(0, range.start, len)?
                                        .narrow(1, h_start * hd, h_g * hd)?;
                                    copy_into(cs, &o_2d, &mut dst)
                                })
                            }
                        })?;
                    }
                    Some(dev)
                };

                s.scope(|s_ffn| {
                    let reuse_w4a8 = s_r > ffn_chunk;
                    let ff_in_w4a8 = if reuse_w4a8 {
                        self.ffn.ff_in.prepare_w4a8_weight(s_ffn, ffn_chunk)?
                    } else {
                        PreparedW4a8Weight::none()
                    };
                    let ff_out_w4a8 = if reuse_w4a8 {
                        self.ffn.ff_out.prepare_w4a8_weight(s_ffn, ffn_chunk)?
                    } else {
                        PreparedW4a8Weight::none()
                    };
                    s_ffn.chunked(s_r, ffn_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let a_sub = match &dev_buf {
                            Some(dev) => dev.narrow(0, range.start, len)?,
                            None => cs.alloc([len, self.inner_dim], DType::Bf16)?,
                        };
                        self.forward_ffn_chunk(
                            cs,
                            &a_sub,
                            packed_hidden,
                            adaln_mod,
                            segments,
                            range,
                            &ff_in_w4a8,
                            &ff_out_w4a8,
                        )
                    })
                })
            });
        }

        enum StripedAttnAccum {
            HostGroups(Vec<Vec<u8>>, PinnedHostReservation),
            Device(Tensor),
        }

        ctx.scope_mut(|s| {
            let (host_budget, host_admission) =
                host_budget_override.unwrap_or_else(|| (global_pinned_host_budget(), None));
            let host_staged = if stripe.host_stage_attn_out {
                Some(admit_h3_striped_host_staging(
                    host_budget,
                    host_admission,
                    1,
                    s_r,
                    self.inner_dim,
                )?)
            } else {
                None
            };
            let attn_accum = if let Some((H3HostStagingPlan::FullQkv { .. }, host_res)) = host_staged {
                // Phase 1a (host-staged): Single-pass chunked Q/K/V projection + QK-norm + RoPE
                // across ALL `heads` ONCE per block, scattered into per-head-group host buffers
                // (`[s_r, h_g, hd]` BF16) — eliminating redundant 7×/14× full-head GEMMs while
                // keeping peak device activations at `packed_hidden + ~2 * q_chunk * inner_dim`.
                let mut q_or_o_host: Vec<Vec<u8>> = group_ranges
                    .iter()
                    .map(|&(_, h_g)| vec![0u8; s_r * h_g * hd * 2])
                    .collect();
                let mut k_host: Vec<Vec<u8>> = group_ranges
                    .iter()
                    .map(|&(_, h_g)| vec![0u8; s_r * h_g * hd * 2])
                    .collect();
                let mut v_host: Vec<Vec<u8>> = group_ranges
                    .iter()
                    .map(|&(_, h_g)| vec![0u8; s_r * h_g * hd * 2])
                    .collect();

                let scatter_chunk = |chunk_bytes: &[u8],
                                     range_start: usize,
                                     len: usize,
                                     dst_groups: &mut [Vec<u8>]| {
                    for (g, &(h_start, h_g)) in group_ranges.iter().enumerate() {
                        let col_off = h_start * hd * 2;
                        let grp_row_bytes = h_g * hd * 2;
                        let dst = &mut dst_groups[g];
                        for t in 0..len {
                            let src_off = t * row_bytes_full + col_off;
                            let dst_off = (range_start + t) * grp_row_bytes;
                            dst[dst_off..dst_off + grp_row_bytes]
                                .copy_from_slice(&chunk_bytes[src_off..src_off + grp_row_bytes]);
                        }
                    }
                };

                s.chunked(s_r, q_chunk, |cs, range| {
                    cs.check_cancelled()?;
                    let len = range.end - range.start;
                    let n1 = norm_adaln_chunk(
                        cs,
                        packed_hidden,
                        &self.attn.norm1,
                        adaln_mod,
                        segments,
                        range.clone(),
                        0,
                        1,
                    )?;
                    let rope_slice = rope.slice(range.clone())?;
                    cs.scope(|sq| {
                        let mut q4 = self
                            .attn
                            .to_q
                            .forward(sq, &n1)?
                            .view([1, len, heads, hd])?;
                        rope_slice.apply_in_place(sq, &mut q4, Some(&self.attn.norm_q))?;
                        let q_bytes = sq.to_host_bytes(&q4)?;
                        scatter_chunk(&q_bytes, range.start, len, &mut q_or_o_host);
                        Ok(())
                    })?;
                    cs.scope(|sk| {
                        let mut k4 = self
                            .attn
                            .to_k
                            .forward(sk, &n1)?
                            .view([1, len, heads, hd])?;
                        rope_slice.apply_in_place(sk, &mut k4, Some(&self.attn.norm_k))?;
                        let k_bytes = sk.to_host_bytes(&k4)?;
                        scatter_chunk(&k_bytes, range.start, len, &mut k_host);
                        Ok(())
                    })?;
                    cs.scope(|sv| {
                        let v_all = self.attn.to_v.forward(sv, &n1)?;
                        let v_bytes = sv.to_host_bytes(&v_all)?;
                        scatter_chunk(&v_bytes, range.start, len, &mut v_host);
                        Ok(())
                    })?;
                    if !capturing
                        && last_heartbeat.elapsed() >= H3_STRIPED_MID_BLOCK_HEARTBEAT_INTERVAL
                        && let Some(cb) = on_block_progress.as_deref_mut()
                    {
                        cb(block_progress);
                        last_heartbeat = Instant::now();
                    }
                    Ok(())
                })?;

                // Phase 1b (host-staged): Head-group attention. `k_host[g]`/`v_host[g]` are freed
                // immediately upon upload and `q_or_o_host[g]` is overwritten in-place by `o_grp`.
                for (g, &(_h_start, h_g)) in group_ranges.iter().enumerate() {
                    s.check_cancelled()?;
                    let group_attn = Attention::new(h_g, hd);
                    let k_bytes = std::mem::take(&mut k_host[g]);
                    let v_bytes = std::mem::take(&mut v_host[g]);
                    s.scope(|s_grp| {
                        let mut k_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                        s_grp.upload_bf16_into(&mut k_grp, &k_bytes)?;
                        drop(k_bytes);
                        let mut v_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                        s_grp.upload_bf16_into(&mut v_grp, &v_bytes)?;
                        drop(v_bytes);

                        if use_sparse_full_group {
                            let q_bytes = std::mem::take(&mut q_or_o_host[g]);
                            let mut q_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                            s_grp.upload_bf16_into(&mut q_grp, &q_bytes)?;
                            drop(q_bytes);
                            let mut o_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                            group_attn.forward_into(
                                s_grp,
                                &q_grp,
                                &k_grp,
                                &v_grp,
                                make_attn_spec(),
                                &mut o_grp,
                            )?;
                            q_or_o_host[g] = s_grp.to_host_bytes(&o_grp)?;
                            Ok(())
                        } else {
                            let grp_row_bytes = h_g * hd * 2;
                            s_grp.chunked(s_r, q_chunk, |cs, range| {
                                let len = range.end - range.start;
                                let byte_start = range.start * grp_row_bytes;
                                let byte_end = range.end * grp_row_bytes;
                                let mut q_g_c = cs.alloc([1, len, h_g, hd], DType::Bf16)?;
                                cs.upload_bf16_into(
                                    &mut q_g_c,
                                    &q_or_o_host[g][byte_start..byte_end],
                                )?;
                                let mut o_g_c = cs.alloc([1, len, h_g, hd], DType::Bf16)?;
                                group_attn.forward_into(
                                    cs,
                                    &q_g_c,
                                    &k_grp,
                                    &v_grp,
                                    make_attn_spec(),
                                    &mut o_g_c,
                                )?;
                                let chunk_bytes = cs.to_host_bytes(&o_g_c)?;
                                q_or_o_host[g][byte_start..byte_end].copy_from_slice(&chunk_bytes);
                                Ok(())
                            })
                        }
                    })?;
                    if !capturing
                        && last_heartbeat.elapsed() >= H3_STRIPED_MID_BLOCK_HEARTBEAT_INTERVAL
                        && let Some(cb) = on_block_progress.as_deref_mut()
                    {
                        cb(block_progress);
                        last_heartbeat = Instant::now();
                    }
                }
                drop(k_host);
                drop(v_host);
                StripedAttnAccum::HostGroups(q_or_o_host, host_res)
            } else {
                // Device-staged (graph-capturable) OR 1× output-only host-staged rechunked path.
                let mut rechunk_host = match host_staged {
                    Some((H3HostStagingPlan::OutputOnlyRechunked { .. }, host_res)) => {
                        Some((vec![Vec::new(); group_ranges.len()], host_res))
                    }
                    _ => None,
                };
                let dev_buf = if rechunk_host.is_none() {
                    Some(s.alloc([s_r, self.inner_dim], DType::Bf16)?)
                } else {
                    None
                };
                for (g, &(h_start, h_g)) in group_ranges.iter().enumerate() {
                    s.check_cancelled()?;
                    let group_attn = Attention::new(h_g, hd);
                    let mut host_out_slot = rechunk_host.as_mut().map(|(groups, _)| &mut groups[g]);
                    s.scope(|s_grp| {
                        let k_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                        let v_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;

                        if use_sparse_full_group {
                            let q_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                            s_grp.chunked(s_r, q_chunk, |cs, range| {
                                let len = range.end - range.start;
                                let n1 = norm_adaln_chunk(
                                    cs,
                                    packed_hidden,
                                    &self.attn.norm1,
                                    adaln_mod,
                                    segments,
                                    range.clone(),
                                    0,
                                    1,
                                )?;
                                let rope_slice = rope.slice(range.clone())?;
                                cs.scope(|sq| {
                                    let q_all = self.attn.to_q.forward(sq, &n1)?;
                                    let q_2d = q_all.narrow(1, h_start * hd, h_g * hd)?;
                                    let mut q_g_c =
                                        contiguous(sq, &q_2d)?.view([1, len, h_g, hd])?;
                                    rope_slice.apply_in_place(
                                        sq,
                                        &mut q_g_c,
                                        Some(&self.attn.norm_q),
                                    )?;
                                    let mut q_dst = q_grp.narrow(1, range.start, len)?;
                                    copy_into(sq, &q_g_c, &mut q_dst)
                                })?;
                                cs.scope(|sk| {
                                    let k_all = self.attn.to_k.forward(sk, &n1)?;
                                    let k_2d = k_all.narrow(1, h_start * hd, h_g * hd)?;
                                    let mut k_g_c =
                                        contiguous(sk, &k_2d)?.view([1, len, h_g, hd])?;
                                    rope_slice.apply_in_place(
                                        sk,
                                        &mut k_g_c,
                                        Some(&self.attn.norm_k),
                                    )?;
                                    let mut k_dst = k_grp.narrow(1, range.start, len)?;
                                    copy_into(sk, &k_g_c, &mut k_dst)
                                })?;
                                cs.scope(|sv| {
                                    let v_all = self.attn.to_v.forward(sv, &n1)?;
                                    let v_2d = v_all.narrow(1, h_start * hd, h_g * hd)?;
                                    let v_g_c = contiguous(sv, &v_2d)?.view([1, len, h_g, hd])?;
                                    let mut v_dst = v_grp.narrow(1, range.start, len)?;
                                    copy_into(sv, &v_g_c, &mut v_dst)
                                })
                            })?;

                            let mut o_grp = s_grp.alloc([1, s_r, h_g, hd], DType::Bf16)?;
                            group_attn.forward_into(
                                s_grp,
                                &q_grp,
                                &k_grp,
                                &v_grp,
                                make_attn_spec(),
                                &mut o_grp,
                            )?;
                            if let Some(out_buf) = host_out_slot.as_deref_mut() {
                                *out_buf = s_grp.to_host_bytes(&o_grp)?;
                                Ok(())
                            } else {
                                let o_2d = o_grp.view([s_r, h_g * hd])?;
                                let mut dst = dev_buf
                                    .as_ref()
                                    .expect("device staging buffer")
                                    .narrow(1, h_start * hd, h_g * hd)?;
                                copy_into(s_grp, &o_2d, &mut dst)
                            }
                        } else {
                            s_grp.chunked(s_r, q_chunk, |cs, range| {
                                let len = range.end - range.start;
                                let n1 = norm_adaln_chunk(
                                    cs,
                                    packed_hidden,
                                    &self.attn.norm1,
                                    adaln_mod,
                                    segments,
                                    range.clone(),
                                    0,
                                    1,
                                )?;
                                cs.scope(|sk| {
                                    let k_all = self.attn.to_k.forward(sk, &n1)?;
                                    let k_2d = k_all.narrow(1, h_start * hd, h_g * hd)?;
                                    let mut k_g_c =
                                        contiguous(sk, &k_2d)?.view([1, len, h_g, hd])?;
                                    rope.slice(range.clone())?.apply_in_place(
                                        sk,
                                        &mut k_g_c,
                                        Some(&self.attn.norm_k),
                                    )?;
                                    let mut k_dst = k_grp.narrow(1, range.start, len)?;
                                    copy_into(sk, &k_g_c, &mut k_dst)
                                })?;
                                cs.scope(|sv| {
                                    let v_all = self.attn.to_v.forward(sv, &n1)?;
                                    let v_2d = v_all.narrow(1, h_start * hd, h_g * hd)?;
                                    let v_g_c = contiguous(sv, &v_2d)?.view([1, len, h_g, hd])?;
                                    let mut v_dst = v_grp.narrow(1, range.start, len)?;
                                    copy_into(sv, &v_g_c, &mut v_dst)
                                })
                            })?;

                            let grp_row_bytes = h_g * hd * 2;
                            if let Some(out_buf) = host_out_slot.as_deref_mut() {
                                out_buf.resize(s_r * grp_row_bytes, 0);
                            }
                            s_grp.chunked(s_r, q_chunk, |cs, range| {
                                let len = range.end - range.start;
                                let mut q_g_c =
                                    cs.scoped_out([1, len, h_g, hd], DType::Bf16, |sq, out| {
                                        let n1 = norm_adaln_chunk(
                                            sq,
                                            packed_hidden,
                                            &self.attn.norm1,
                                            adaln_mod,
                                            segments,
                                            range.clone(),
                                            0,
                                            1,
                                        )?;
                                        let q_all = self.attn.to_q.forward(sq, &n1)?;
                                        let q_2d = q_all.narrow(1, h_start * hd, h_g * hd)?;
                                        let q_c =
                                            contiguous(sq, &q_2d)?.view([1, len, h_g, hd])?;
                                        copy_into(sq, &q_c, out)
                                    })?;
                                rope.slice(range.clone())?.apply_in_place(
                                    cs,
                                    &mut q_g_c,
                                    Some(&self.attn.norm_q),
                                )?;

                                let mut o_g_c = cs.alloc([1, len, h_g, hd], DType::Bf16)?;
                                group_attn.forward_into(
                                    cs,
                                    &q_g_c,
                                    &k_grp,
                                    &v_grp,
                                    make_attn_spec(),
                                    &mut o_g_c,
                                )?;
                                if let Some(out_buf) = host_out_slot.as_deref_mut() {
                                    let chunk_bytes = cs.to_host_bytes(&o_g_c)?;
                                    out_buf[range.start * grp_row_bytes..range.end * grp_row_bytes]
                                        .copy_from_slice(&chunk_bytes);
                                    Ok(())
                                } else {
                                    let o_2d = o_g_c.view([len, h_g * hd])?;
                                    let mut dst = dev_buf
                                        .as_ref()
                                        .expect("device staging buffer")
                                        .narrow(0, range.start, len)?
                                        .narrow(1, h_start * hd, h_g * hd)?;
                                    copy_into(cs, &o_2d, &mut dst)
                                }
                            })
                        }
                    })?;
                    if !capturing
                        && last_heartbeat.elapsed() >= H3_STRIPED_MID_BLOCK_HEARTBEAT_INTERVAL
                        && let Some(cb) = on_block_progress.as_deref_mut()
                    {
                        cb(block_progress);
                        last_heartbeat = Instant::now();
                    }
                }
                if let Some((o_groups, host_res)) = rechunk_host {
                    StripedAttnAccum::HostGroups(o_groups, host_res)
                } else {
                    StripedAttnAccum::Device(dev_buf.expect("device staging buffer"))
                }
            };

            // Phase 2: All `k_grp`/`v_grp` buffers are now freed. Stream assembled `attn_out`
            // chunks directly into the already-mapped scratch slab (`cs.alloc` + `upload_bf16_into`,
            // zero extra persistent GPU buffer allocation!) for `to_out` + fused residual +
            // `norm2` + SwiGLU FFN + residual.
            let mut gather_buf = if matches!(attn_accum, StripedAttnAccum::HostGroups(..)) {
                vec![0u8; ffn_chunk * row_bytes_full]
            } else {
                Vec::new()
            };
            s.scope(|s_ffn| {
                let reuse_w4a8 = s_r > ffn_chunk;
                let ff_in_w4a8 = if reuse_w4a8 {
                    self.ffn.ff_in.prepare_w4a8_weight(s_ffn, ffn_chunk)?
                } else {
                    PreparedW4a8Weight::none()
                };
                let ff_out_w4a8 = if reuse_w4a8 {
                    self.ffn.ff_out.prepare_w4a8_weight(s_ffn, ffn_chunk)?
                } else {
                    PreparedW4a8Weight::none()
                };
                s_ffn.chunked(s_r, ffn_chunk, |cs, range| {
                    let len = range.end - range.start;
                    let a_sub = match &attn_accum {
                        StripedAttnAccum::HostGroups(o_groups, _) => {
                            let chunk_bytes = len * row_bytes_full;
                            for (g, &(h_start, h_g)) in group_ranges.iter().enumerate() {
                                let col_off = h_start * hd * 2;
                                let grp_row_bytes = h_g * hd * 2;
                                let src = &o_groups[g];
                                for t in 0..len {
                                    let src_off = (range.start + t) * grp_row_bytes;
                                    let dst_off = t * row_bytes_full + col_off;
                                    gather_buf[dst_off..dst_off + grp_row_bytes]
                                        .copy_from_slice(&src[src_off..src_off + grp_row_bytes]);
                                }
                            }
                            let mut buf = cs.alloc([len, self.inner_dim], DType::Bf16)?;
                            cs.upload_bf16_into(&mut buf, &gather_buf[..chunk_bytes])?;
                            buf
                        }
                        StripedAttnAccum::Device(dev_buf) => dev_buf.narrow(0, range.start, len)?,
                    };
                    self.forward_ffn_chunk(
                        cs,
                        &a_sub,
                        packed_hidden,
                        adaln_mod,
                        segments,
                        range,
                        &ff_in_w4a8,
                        &ff_out_w4a8,
                    )
                })
            })
        })?;
        if !capturing
            && let Some(cb) = on_block_progress
        {
            cb(block_progress);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &mut StepCtx,
        idx: usize,
        total_blocks: usize,
        step_idx: usize,
        total_steps: usize,
        global_seq_len: usize,
        protected_prefix: usize,
        packed_hidden: &mut Tensor,
        adaln_mod: Option<&Tensor>,
        rope: &RopeTable,
        segments: &[PackedSegment],
        chunk_rows: usize,
        ulysses_bufs: Option<&UlyssesAttnBuffers>,
        stripe: Option<H3ActivationStripeConfig>,
        on_block_progress: Option<&mut dyn FnMut(H3BlockProgress)>,
    ) -> strassen::Result<()> {
        if ulysses_bufs.is_none()
            && let Some(sc) = stripe
        {
            return self.forward_striped(
                ctx,
                idx,
                total_blocks,
                step_idx,
                total_steps,
                global_seq_len,
                protected_prefix,
                packed_hidden,
                adaln_mod,
                rope,
                segments,
                sc,
                on_block_progress,
                None,
            );
        }
        let s_r = packed_hidden.dim(0)?;
        if s_r == 0 {
            return Ok(());
        }
        let eff_chunk = chunk_rows.clamp(1, s_r);
        let (heads, hd) = (self.attn.attn.heads, self.attn.attn.head_dim);

        ctx.scope_mut(|s| {
            // Phase 1 (`attn`): chunked norm1 + QKV + partial RoPE -> full/Ulysses SDPA.
            // Scoped so `q_full`, `k_full`, `v_full` are reclaimed IMMEDIATELY after SDPA before
            // `to_out` and FFN begin!
            // Owner decision (2026-12-17): Follow official upstream exact-layer protection
            // (`packages/p-h3-image/p_h3_image/model.py`, `packages/minimax-h3/minimax_h3/official.py`):
            // - `dense_paths`: blocks 0 and 1 are always dense (never sparse Sol).
            // - `exact_paths`: outlier-key blocks (45, 48, 49 via `KEY_GAIN_CREST = 3.0`) AND
            //   BOTH block 0 and block 1 stay exact 16-bit whenever the active dense attention
            //   kernel is quantized (including `Int8Mma`), because block 1 has activation key
            //   outliers invisible to `norm_k.weight`.
            let is_dense_layer = idx <= 1;
            let attn_policy = s.attn_policy();
            let is_exact_layer =
                crate::h3_block_is_exact_layer(idx, self.attn.has_outlier_keys, attn_policy);
            let attn_out = if let Some(ub) = ulysses_bufs {
                s.scope_mut(|s_attn| {
                    s_attn.chunked(s_r, eff_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let n1 = norm_adaln_chunk(
                            cs,
                            packed_hidden,
                            &self.attn.norm1,
                            adaln_mod,
                            segments,
                            range.clone(),
                            0,
                            1,
                        )?;
                        let mut q_c = ub.q.narrow(1, range.start, len)?.view([len, self.inner_dim])?;
                        let mut k_c = ub.k.narrow(1, range.start, len)?.view([len, self.inner_dim])?;
                        let mut v_c = ub.v.narrow(1, range.start, len)?.view([len, self.inner_dim])?;
                        self.attn.to_q.forward_into(cs, &n1, &mut q_c)?;
                        self.attn.to_k.forward_into(cs, &n1, &mut k_c)?;
                        self.attn.to_v.forward_into(cs, &n1, &mut v_c)?;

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

                    let attn_mod = self.attn.attn;
                    let q_u = ub.q.clone();
                    let k_u = ub.k.clone();
                    let v_u = ub.v.clone();
                    let out_u = ub.out.clone();
                    let step_counter = Arc::clone(&ub.live_step);
                    s_attn.no_graph(move |ec| {
                        let live_step = step_counter.load(Ordering::Acquire);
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
                                    .with_dense_layer(is_dense_layer)
                                    .with_ulysses(UlyssesMode::Auto),
                                &mut dst,
                            )
                        })
                    })
                })?;
                ub.out.view([s_r, self.inner_dim])?
            } else {
                s.scoped_out([s_r, self.inner_dim], DType::Bf16, |s_attn, out| {
                    let q_full = s_attn.alloc([1, s_r, heads, hd], DType::Bf16)?;
                    let k_full = s_attn.alloc([1, s_r, heads, hd], DType::Bf16)?;
                    let v_full = s_attn.alloc([1, s_r, heads, hd], DType::Bf16)?;
                    s_attn.chunked(s_r, eff_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let n1 = norm_adaln_chunk(
                            cs,
                            packed_hidden,
                            &self.attn.norm1,
                            adaln_mod,
                            segments,
                            range.clone(),
                            0,
                            1,
                        )?;
                        let (mut q_c, mut k_c, mut v_c) = (
                            q_full.narrow(1, range.start, len)?.view([len, self.inner_dim])?,
                            k_full.narrow(1, range.start, len)?.view([len, self.inner_dim])?,
                            v_full.narrow(1, range.start, len)?.view([len, self.inner_dim])?,
                        );
                        self.attn.to_q.forward_into(cs, &n1, &mut q_c)?;
                        self.attn.to_k.forward_into(cs, &n1, &mut k_c)?;
                        self.attn.to_v.forward_into(cs, &n1, &mut v_c)?;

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
                    let mut out_4d = out.view([1, s_r, heads, hd])?;
                    let ulysses_mode =
                        if s_attn.engine().is_dry_run() && s_attn.world_size() > 1 {
                            UlyssesMode::Auto
                        } else {
                            UlyssesMode::Disabled
                        };
                    self.attn.attn.forward_into(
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
                            .with_dense_layer(is_dense_layer)
                            .with_ulysses(ulysses_mode),
                        &mut out_4d,
                    )
                })?
            };

            // Phase 2 (`to_out` + fused attn residual + norm2 AdaLN + SwiGLU FFN + residual):
            // Dynamically scale the FFN chunk cap from the worker's VRAM budget (`ev-025`):
            // <=12 GiB -> 8192 (6 GiB safe), 13..27 GiB -> 16384 (24 GB safe), >=28 GiB -> 32768.
            let ffn_chunk = eff_chunk.min(resolve_h3_ffn_chunk_cap(s.vram_budget_bytes()));
            s.scope(|s_ffn| {
                let reuse_w4a8 = s_r > ffn_chunk;
                let ff_in_w4a8 = if reuse_w4a8 {
                    self.ffn.ff_in.prepare_w4a8_weight(s_ffn, ffn_chunk)?
                } else {
                    PreparedW4a8Weight::none()
                };
                let ff_out_w4a8 = if reuse_w4a8 {
                    self.ffn.ff_out.prepare_w4a8_weight(s_ffn, ffn_chunk)?
                } else {
                    PreparedW4a8Weight::none()
                };
                s_ffn.chunked(s_r, ffn_chunk, |cs, range| {
                    let len = range.end - range.start;
                    let a_sub = attn_out.narrow(0, range.start, len)?;
                    self.forward_ffn_chunk(
                        cs,
                        &a_sub,
                        packed_hidden,
                        adaln_mod,
                        segments,
                        range,
                        &ff_in_w4a8,
                        &ff_out_w4a8,
                    )
                })
            })
        })
    }
}

/// Dynamic Phase-2 FFN token chunk cap scaled by worker VRAM budget (`ev-025`).
#[inline]
pub(crate) fn resolve_h3_ffn_chunk_cap(vram_budget_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if vram_budget_bytes >= 28 * GIB {
        32_768
    } else if vram_budget_bytes > 12 * GIB {
        16_384
    } else {
        8_192
    }
}

/// Complete declarative MiniMax-H3 model weights — single source of truth for both
/// `WeightLoader::manifest()` (all 638 tensors, 313 quantizable linears) and live CPU/CUDA runs.
///
/// `blocks` holds ONLY the 50 streamed `attn + ffn` blocks (`10` tensors/block = 19.3 GB INT8);
/// per-block BF16 `adaln_proj` weights (`26.0 GB` across 50 blocks) are hoisted into lazy
/// stage-scoped `adaln_projs` so Turbo runs with `adaln_tables` touch 0 bytes of `adaln_proj`,
/// and standard `Full` runs precompute modulation once per schedule and evict `adaln_proj` before
/// denoising begins.
#[derive(Debug)]
pub struct MinimaxH3Weights {
    pub config: MinimaxH3Config,
    pub pinned: PinnedModule<MinimaxH3Pinned>,
    pub blocks: StreamedBlocks<MinimaxH3Block>,
    pub adaln_projs: Option<Vec<PinnedModule<Linear>>>,
    pub(crate) block_lane: QuantLane,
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
            let audio_proj_in = load_linear_f32(l, "audio_proj_in", a_dim, h)?;
            let audio_proj_out = load_linear_f32(l, "audio_proj_out", h, a_dim)?;
            let context_embedder = l.linear_bias("context_embedder", t_dim, h)?;
            let norm_out_norm = l.pp("norm_out").rms_norm("norm", h, cfg.final_norm_eps)?;
            let proj_in = load_linear_f32(l, "proj_in", v_dim, h)?;
            let proj_out = load_linear_f32(l, "proj_out", h, v_dim)?;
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

        let norm_k_keys: Vec<String> = (0..cfg.num_layers)
            .map(|i| format!("transformer_blocks.{i}.attn.norm_k.weight"))
            .collect();
        let preloaded_norm_k = loader.read_checkpoint_weights_f32_batch(&norm_k_keys);

        let blocks = loader.streamed_blocks(
            cfg.num_layers,
            |i| format!("transformer_blocks.{i}"),
            |i, g| {
                let b = g.pp(format!("transformer_blocks.{i}"));
                let attn = b.sub_phase("attn", |p| {
                    let a = p.pp("attn");
                    let norm_k = a.rms_norm("norm_k", hd, cfg.qk_norm_eps)?;
                    let has_outlier_keys = match preloaded_norm_k.as_ref() {
                        Some(batch) => batch
                            .get(i)
                            .and_then(|v| v.as_deref())
                            .is_some_and(has_outlier_key_gain),
                        None => norm_k
                            .weight
                            .as_ref()
                            .and_then(|w| p.read_weight_f32(w))
                            .is_some_and(|vals| has_outlier_key_gain(&vals)),
                    };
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
                    attn,
                    ffn,
                    hidden_size: h,
                    inner_dim: inner,
                })
            },
        )?;

        let adaln_projs = if cfg.modulation == MinimaxH3Modulation::Full {
            let mut projs = Vec::with_capacity(cfg.num_layers);
            for i in 0..cfg.num_layers {
                let group_name = format!("transformer_blocks.{i}.adaln_proj");
                let module = loader.stage_group(&group_name, |p| {
                    p.pp(format!("transformer_blocks.{i}"))
                        .pp("adaln_proj")
                        .linear_bias_no_quant("linear", te_dim, adaln_out)
                })?;
                projs.push(module);
            }
            Some(projs)
        } else {
            None
        };

        let block_lane = loader.dominant_lane();

        Ok(Self {
            config: cfg.clone(),
            pinned,
            blocks,
            adaln_projs,
            block_lane,
        })
    }

    /// Execute one real MiniMax-H3 joint Audio+Video DiT step on an `Engine::dry_run` [`StepCtx`]
    /// (`cr-415`), matching both full-sequence and striped low-VRAM execution and declaring
    /// [`DynamicBound::RegimeTransition`] at `schedule.sol_dense_steps`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_dry_run_step(
        &mut self,
        ctx: &mut StepCtx,
        geom: &H3SequenceGeometry,
        ref_segments: &[strassen::graph_cache::RefSegmentMeta],
        schedule: &H3DualSchedule,
        stripe: Option<H3ActivationStripeConfig>,
        step_idx: usize,
    ) -> strassen::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size as usize;
        let heads = cfg.num_attention_heads as usize;
        let hd = cfg.attention_head_dim as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let t_dim = cfg.text_dim as usize;
        let rotary_dim = cfg.rotary_dim();
        let world_size = ctx.world_size();
        let rank = ctx.rank();
        let topo = H3UlyssesTopology::build(world_size, geom, cfg)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let shard = &topo.shards[rank];
        let s_r = shard.seq_len.max(1);
        let eff_chunk = stripe
            .map(|sc| sc.query_chunk_tokens)
            .or_else(|| {
                MinimaxH3Model::recommended_chunk_tokens(
                    Some(ctx.vram_budget_bytes()),
                    geom.total_tokens,
                )
            })
            .unwrap_or(s_r)
            .clamp(1, s_r);

        // Persistent inputs matching live execution (zero host bytes allocated on Engine::dry_run).
        let packed_hidden = ctx.alloc_persistent([s_r, h], DType::Bf16)?;
        let rope_cos = ctx.alloc_persistent([s_r, rotary_dim / 2], DType::F32)?;
        let rope_sin = ctx.alloc_persistent([s_r, rotary_dim / 2], DType::F32)?;
        let rope_local = RopeTable::from_cos_sin(rope_cos, rope_sin, rotary_dim, RopeLayout::SplitHalf)?;
        let mut video_lat = (shard.target_video.len > 0)
            .then(|| ctx.alloc_persistent([shard.target_video.len, v_dim], DType::F32))
            .transpose()?;
        let mut audio_lat = (shard.audio.len > 0)
            .then(|| ctx.alloc_persistent([shard.audio.len, a_dim], DType::F32))
            .transpose()?;
        let txt_in = (shard.text.len > 0)
            .then(|| ctx.alloc_persistent([shard.text.len, t_dim], DType::Bf16))
            .transpose()?;

        // 1. Pinned shared input projections (text refiner + per-segment video/audio packing).
        self.pinned.with_pinned(ctx, |p| {
            if let Some(ref t_t) = txt_in {
                ctx.scope(|s| {
                    let mut rt = p.context_embedder.forward(s, t_t)?;
                    for rb in &p.refiner_blocks {
                        rb.forward(s, &mut rt)?;
                    }
                    let normed = p.refiner_final_norm.forward(s, &rt)?;
                    let mut dst = packed_hidden.narrow(0, shard.text.local_offset, shard.text.len)?;
                    copy_into(s, &normed, &mut dst)
                })?;
            }
            // Pack any explicit reference segments so cross-modal / distinct-length ref layouts
            // are accurately reflected in the recorded op sequence.
            for seg in ref_segments {
                let len = seg.token_len.min(s_r);
                if len == 0 {
                    continue;
                }
                match seg.role_tag {
                    crate::plugin::H3_ROLE_REF_IMAGE
                    | crate::plugin::H3_ROLE_REF_VIDEO
                    | crate::plugin::H3_ROLE_KEYFRAME_FIRST
                    | crate::plugin::H3_ROLE_KEYFRAME_LAST
                    | crate::plugin::H3_ROLE_CARRY_VIDEO => {
                        ctx.scope(|s| {
                            let c_in = s.alloc([len.min(eff_chunk), v_dim], DType::F32)?;
                            let h_f32 = p.proj_in.forward(s, &c_in)?;
                            let _ = to_dtype(s, &h_f32, DType::Bf16)?;
                            Ok(())
                        })?;
                    }
                    crate::plugin::H3_ROLE_REF_AUDIO | crate::plugin::H3_ROLE_CARRY_AUDIO => {
                        ctx.scope(|s| {
                            let c_in = s.alloc([len.min(eff_chunk), a_dim], DType::F32)?;
                            let h_f32 = p.audio_proj_in.forward(s, &c_in)?;
                            let _ = to_dtype(s, &h_f32, DType::Bf16)?;
                            Ok(())
                        })?;
                    }
                    _ => {}
                }
            }
            if let Some(ref al) = audio_lat {
                let len = shard.audio.len.min(eff_chunk);
                ctx.scope(|s| {
                    let src = al.narrow(0, 0, len)?;
                    let h_f32 = p.audio_proj_in.forward(s, &src)?;
                    let h_bf16 = to_dtype(s, &h_f32, DType::Bf16)?;
                    let mut dst = packed_hidden.narrow(0, shard.audio.local_offset, len)?;
                    copy_into(s, &h_bf16, &mut dst)
                })?;
            }
            if let Some(ref vl) = video_lat {
                let len = shard.target_video.len.min(eff_chunk);
                ctx.scope(|s| {
                    let src = vl.narrow(0, 0, len)?;
                    let h_f32 = p.proj_in.forward(s, &src)?;
                    let h_bf16 = to_dtype(s, &h_f32, DType::Bf16)?;
                    let mut dst = packed_hidden.narrow(0, shard.target_video.local_offset, len)?;
                    copy_into(s, &h_bf16, &mut dst)
                })?;
            }
            Ok(())
        })?;

        // Declare the dense -> Sol block-sparse regime transition bound at `schedule.sol_dense_steps`.
        let ref_token_total: usize = ref_segments
            .iter()
            .filter(|s| {
                matches!(
                    s.role_tag,
                    crate::plugin::H3_ROLE_REF_IMAGE
                        | crate::plugin::H3_ROLE_REF_VIDEO
                        | crate::plugin::H3_ROLE_REF_AUDIO
                        | crate::plugin::H3_ROLE_KEYFRAME_FIRST
                        | crate::plugin::H3_ROLE_KEYFRAME_LAST
                        | crate::plugin::H3_ROLE_CARRY_VIDEO
                        | crate::plugin::H3_ROLE_CARRY_AUDIO
                )
            })
            .map(|s| s.token_len)
            .sum();
        let sol_transition_extra_bytes: u64 = if let Some(sc) = stripe {
            let h_g = (sc.head_group_size as u64).clamp(1, heads as u64);
            let sparse_h_g = (h_g / 2).max(1);
            let dense_ws = 48 * 1024 * 1024_u64;
            let sol_ws_extra = crate::estimate_sol_sparse_workspace_bytes(
                1,
                sparse_h_g,
                s_r as u64,
                s_r as u64,
                hd as u64,
            )
            .saturating_sub(dense_ws);
            let sparse_qkvo_extra = (4u64.saturating_mul(sparse_h_g))
                .saturating_sub(2u64.saturating_mul(h_g))
                .saturating_mul(s_r as u64)
                .saturating_mul(hd as u64)
                .saturating_mul(2);
            let ref_meta = ((ref_segments.len() as u64) * 64 + 1024 * 1024).max(2 * 1024 * 1024);
            sol_ws_extra
                .saturating_add(sparse_qkvo_extra)
                .saturating_add(ref_meta)
        } else {
            24 * 1024 * 1024 + (ref_token_total as u64).saturating_mul(16)
        };
        ctx.declare_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: format!(
                "{}@step{}",
                crate::plugin::H3ExecutionRegime::BlockSparse.tag(),
                schedule.sol_dense_steps
            ),
            transition_step: schedule.sol_dense_steps,
            worst_case_batch: 1,
            extra_bytes: sol_transition_extra_bytes,
        });

        // 2. All streamed DiT transformer blocks (`attn` + `ffn` sub-phases).
        let mut active_hidden = packed_hidden.narrow(0, 0, s_r)?;
        let total_blocks = cfg.num_layers as usize;
        let num_steps = schedule.num_evaluations().max(1);
        let protected_prefix = geom.text_tokens + geom.condition_video_tokens + geom.audio_tokens;
        let segments = local_packed_segments(shard);
        self.blocks.for_each(ctx, None, |c, idx, blk| {
            blk.forward(
                c,
                idx,
                total_blocks,
                step_idx,
                num_steps,
                geom.total_tokens,
                protected_prefix,
                &mut active_hidden,
                None,
                &rope_local,
                &segments,
                eff_chunk,
                None,
                stripe,
                None,
            )
        })?;

        // 3. Final `norm_out` + `proj_out` / `audio_proj_out` + FP32 Euler update.
        self.pinned.with_pinned(ctx, |p| {
            if let Some(ref mut vl) = video_lat {
                let len = shard.target_video.len.min(eff_chunk);
                let v_hid = packed_hidden.narrow(0, shard.target_video.local_offset, len)?;
                ctx.scope(|s| {
                    let normed = p.norm_out_norm.forward(s, &v_hid)?;
                    let normed_f32 = to_dtype(s, &normed, DType::F32)?;
                    let pred = p.proj_out.forward(s, &normed_f32)?;
                    let mut vl_sub = vl.narrow(0, 0, len)?;
                    euler_step_in_place(s, &mut vl_sub, &pred, -0.1)
                })?;
            }
            if let Some(ref mut al) = audio_lat {
                let len = shard.audio.len.min(eff_chunk);
                let a_hid = packed_hidden.narrow(0, shard.audio.local_offset, len)?;
                ctx.scope(|s| {
                    let normed = p.norm_out_norm.forward(s, &a_hid)?;
                    let normed_f32 = to_dtype(s, &normed, DType::F32)?;
                    let pred = p.audio_proj_out.forward(s, &normed_f32)?;
                    let mut al_sub = al.narrow(0, 0, len)?;
                    euler_step_in_place(s, &mut al_sub, &pred, -0.1)
                })?;
            }
            Ok(())
        })?;

        Ok(())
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
    dense_layers: Vec<usize>,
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
            dense_layers: p.dense_layers.clone(),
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
    has_adaln_backing: bool,
    has_ulysses_bufs: bool,
    ulysses_num_steps: Option<usize>,
    use_graphs: bool,
    activation_striping: Option<H3ActivationStripeConfig>,
    quant_policy: QuantPolicy,
    attn_policy: AttentionPolicyKey,
    lora_ptr: usize,
}

/// Minimum live free VRAM required to retain BOTH `dense` (`slot_namespace = 0`) and `sparse`
/// (`slot_namespace = 1`) captured [`StepGraph`] slots simultaneously inside
/// [`Ref2VaWarmGraphState`] (`1 GiB`). Below this floor on tight GPUs, regime switches fall back
/// to a single slot and evict the inactive regime's graph handles under memory pressure.
const DUAL_REGIME_GRAPH_MIN_FREE_BYTES: u64 = 1024 * 1024 * 1024;

/// Attention regime key separating dense steps (e.g. H3 Turbo steps 0..4) from Sol sparse steps
/// (e.g. H3 Turbo steps 4..8) so switching regimes retains distinct warm `StepGraph` slots instead
/// of overwriting and recapturing all 50 block graphs on every run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum H3GraphRegime {
    Dense,
    Sparse,
}

impl H3GraphRegime {
    #[inline]
    fn from_sparse_flag(sparse_regime: usize) -> Self {
        if sparse_regime != 0 {
            Self::Sparse
        } else {
            Self::Dense
        }
    }
}

/// Baseline non-activation VRAM reserve subtracted before checking unstriped headroom:
/// accounts for co-resident idle `cozy-llama` CUDA context (~560 MiB), `next_scratch_capacity_bytes`
/// `+12.5%` VMM scratch slab growth cushion (~300 MiB on 5s 38k tokens), and GPU allocator safety slack
/// (~192 MiB) so 5s `1344×768` under `--gpu-memory-limit 6GiB` engages host-staged striping instead
/// of mapping an unstriped `~2.65 GiB` scratch slab.
const H3_STRIPING_RUNTIME_RESERVE_BYTES: u64 = 1024 * 1024 * 1024;

/// Additional headroom reserved when runtime LoRAs (such as PDD-8 Turbo) are active so CoW
/// quantized LoRA baking (`base_pin + baked_pin + 64 MiB` bake scratch) fits cleanly alongside
/// activations and never falls back to unbounded `lora_cache` accumulation.
const H3_STRIPING_LORA_BAKE_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// Compute the effective planning VRAM budget passed to
/// [`MinimaxH3Model::recommended_activation_striping`], accounting for non-activation runtime
/// overhead and active LoRA CoW baking peak. Returns `None` when `raw_budget_bytes == 0`
/// (uncapped/unknown budget).
#[inline]
pub(crate) fn effective_striping_budget_bytes(
    raw_budget_bytes: u64,
    has_active_loras: bool,
) -> Option<u64> {
    if raw_budget_bytes == 0 {
        return None;
    }
    let reserve = H3_STRIPING_RUNTIME_RESERVE_BYTES.saturating_add(if has_active_loras {
        H3_STRIPING_LORA_BAKE_RESERVE_BYTES
    } else {
        0
    });
    Some(raw_budget_bytes.saturating_sub(reserve))
}

/// Compute effective free VRAM headroom respecting an explicit `--gpu-memory-limit` cap
/// (`budget_cap_bytes > 0`) on larger GPUs (e.g. a 32 GiB RTX 5090 capped to 6 GiB) so dual-regime
/// `StepGraph` and warm LRU retention policies never mistake uncapped physical VRAM for usable
/// headroom.
#[inline]
pub(crate) fn effective_free_vram_bytes(
    used_bytes: u64,
    total_bytes: u64,
    budget_cap_bytes: u64,
    vmm_weight_vram_bytes: u64,
    use_vmm_streaming: bool,
) -> u64 {
    let eff_total = if budget_cap_bytes > 0 {
        total_bytes.min(budget_cap_bytes)
    } else {
        total_bytes
    };
    let raw_free = eff_total.saturating_sub(used_bytes);
    if use_vmm_streaming {
        raw_free.saturating_add(vmm_weight_vram_bytes)
    } else {
        raw_free
    }
}

/// Whether the device has enough free VRAM headroom to retain distinct `dense` and `sparse`
/// `StepGraph` slots simultaneously (always `true` on CPU for offline tests; requires
/// `>= DUAL_REGIME_GRAPH_MIN_FREE_BYTES` live free VRAM on CUDA).
#[inline]
pub(crate) fn should_retain_dual_regime_graphs(
    is_cuda: bool,
    free_vram_bytes: Option<u64>,
) -> bool {
    if !is_cuda {
        return true;
    }
    free_vram_bytes.is_some_and(|free| free >= DUAL_REGIME_GRAPH_MIN_FREE_BYTES)
}

/// Maximum number of distinct geometry states (each with dual `dense` + optional `sparse`
/// `StepGraph`s and fixed-VA staging buffers) retained in [`MinimaxH3Pipeline`]'s LRU warm graph cache.
pub const H3_WARM_GRAPH_LRU_CAPACITY: usize = 4;

/// Dual regime-keyed [`StepGraph`] container (`dense` at `base_slot_namespace`, optional `sparse`
/// at `base_slot_namespace + 1`) sharing one fixed-VA staging state.
struct H3RegimeStepGraphs {
    dense: StepGraph,
    sparse: Option<StepGraph>,
    enabled: bool,
    base_slot_namespace: u16,
}

impl H3RegimeStepGraphs {
    fn new(enabled: bool) -> Self {
        Self::with_base_slot_namespace(enabled, 0)
    }

    fn with_base_slot_namespace(enabled: bool, base_slot_namespace: u16) -> Self {
        Self {
            dense: StepGraph::with_slot_namespace(enabled, base_slot_namespace),
            sparse: None,
            enabled,
            base_slot_namespace,
        }
    }

    #[inline]
    fn base_slot_namespace(&self) -> u16 {
        self.base_slot_namespace
    }

    #[inline]
    fn is_enabled(&self) -> bool {
        self.enabled && self.dense.is_enabled()
    }

    #[inline]
    fn has_sparse_slot(&self) -> bool {
        self.sparse.is_some()
    }

    fn invalidate_all(&mut self) {
        self.dense.invalidate_all();
        if let Some(ref mut sg) = self.sparse {
            sg.invalidate_all();
        }
    }

    fn combined_stats(&self) -> GraphStats {
        let mut s = self.dense.stats();
        if let Some(ref sg) = self.sparse {
            let ss = sg.stats();
            s.warmups += ss.warmups;
            s.captures += ss.captures;
            s.replays += ss.replays;
            s.invalidations += ss.invalidations;
            s.eager_runs += ss.eager_runs;
            s.capture_fallbacks += ss.capture_fallbacks;
        }
        s
    }

    /// Prepare the active slot for `regime` given `allow_dual_slots`:
    /// - When `allow_dual_slots` is `true`, allocates the dedicated `sparse` slot (`ns = 1`) on
    ///   the first sparse step while preserving `dense` (`ns = 0`) intact across runs.
    /// - When `allow_dual_slots` is `false` (tight VRAM / memory pressure), evicts the inactive
    ///   regime's cached graph handles (syncing CUDA compute stream first) so at most one 50-block
    ///   `CUgraphExec` set is retained concurrently.
    fn prepare_for_regime(
        &mut self,
        regime: H3GraphRegime,
        allow_dual_slots: bool,
        sync_cuda: impl FnOnce(),
    ) {
        match regime {
            H3GraphRegime::Dense => {
                if !allow_dual_slots
                    && let Some(mut sg) = self.sparse.take()
                {
                    sync_cuda();
                    sg.invalidate_all();
                    drop(sg);
                }
            }
            H3GraphRegime::Sparse => {
                if allow_dual_slots {
                    if self.sparse.is_none() {
                        self.sparse = Some(StepGraph::with_slot_namespace(
                            self.enabled,
                            self.base_slot_namespace + 1,
                        ));
                    }
                } else if self.sparse.is_some() {
                    sync_cuda();
                    self.dense.invalidate_all();
                }
            }
        }
    }

    /// Return the active [`StepGraph`] for `regime` (after calling [`Self::prepare_for_regime`]).
    #[inline]
    fn active_mut(&mut self, regime: H3GraphRegime) -> &mut StepGraph {
        match regime {
            H3GraphRegime::Dense => &mut self.dense,
            H3GraphRegime::Sparse => self.sparse.as_mut().unwrap_or(&mut self.dense),
        }
    }
}

/// Fixed-VA persistent buffers and dual regime-keyed captured [`StepGraph`] slots (`dense` +
/// optional `sparse`) cached across identical-shape `denoise_ref2va` requests so warm invokes
/// replay BOTH regimes from step 0 with zero regime-switch invalidation.
///
/// Field declaration order is safety-critical: `graphs` MUST drop before all persistent tensors so
/// `cuGraphExecDestroy` always runs before freeing any device VAs baked into either captured graph.
struct Ref2VaWarmGraphState {
    graphs: H3RegimeStepGraphs,
    key: Ref2VaWarmGraphKey,
    captured_scratch_capacity: usize,
    packed_hidden: Tensor,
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
/// Field declaration order is safety-critical: `warm_ref2va_graphs` MUST drop before `cached_ctx`,
/// `weights`, and `engine` so every captured `StepGraph` releases before persistent buffers or
/// scratch arenas.
pub struct MinimaxH3Pipeline {
    /// LRU cache (oldest at index `0`, MRU at back) of up to `H3_WARM_GRAPH_LRU_CAPACITY`
    /// fixed-VA staging + dual-regime `StepGraph` states.
    warm_ref2va_graphs: Vec<Ref2VaWarmGraphState>,
    cached_ctx: Option<StepCtx>,
    engine: Arc<Engine>,
    weights: MinimaxH3Weights,
    dist: Option<Arc<ProcessGroup>>,
    loras: Option<Arc<LoraSet>>,
    pdd8_heads: Option<Arc<PddOutputHeads>>,
    adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    yield_gate: Option<Arc<StepYieldGate>>,
    variant_label: String,
    use_graphs: bool,
    chunk_tokens: Option<usize>,
    activation_striping: Option<H3ActivationStripeConfig>,
    scratch_bytes: usize,
    last_ref2va_graph_stats: GraphStats,
    ref2va_graph_cache_hits: u64,
    ref2va_graph_cache_misses: u64,
    last_step_verifications: Vec<StepVerificationReport>,
    step_verifier_override: Option<(DryRunTape, DevicePrepPlan)>,
    step_verification_mode: StepVerificationMode,
}

impl MinimaxH3Pipeline {
    pub fn variant(&self) -> &str {
        &self.variant_label
    }

    pub fn new(engine: Arc<Engine>, weights: MinimaxH3Weights, use_graphs: bool) -> Self {
        let variant_label = MinimaxH3Model::new(weights.config.clone()).variant_name();
        Self {
            warm_ref2va_graphs: Vec::new(),
            cached_ctx: None,
            engine,
            weights,
            dist: None,
            loras: None,
            pdd8_heads: None,
            adaln_tables: None,
            yield_gate: None,
            variant_label,
            use_graphs,
            chunk_tokens: None,
            activation_striping: None,
            scratch_bytes: 128 * 1024 * 1024,
            last_ref2va_graph_stats: GraphStats::default(),
            ref2va_graph_cache_hits: 0,
            ref2va_graph_cache_misses: 0,
            last_step_verifications: Vec::new(),
            step_verifier_override: None,
            step_verification_mode: StepVerificationMode::ObserveOnly,
        }
    }

    /// Configure live [`StepVerifier`] enforcement mode ([`StepVerificationMode::ObserveOnly`]
    /// for production user renders, [`StepVerificationMode::Strict`] for qualification / tests).
    pub fn with_step_verification_mode(mut self, mode: StepVerificationMode) -> Self {
        self.step_verification_mode = mode;
        self
    }

    /// Update live [`StepVerifier`] enforcement mode in-place.
    pub fn set_step_verification_mode(&mut self, mode: StepVerificationMode) {
        self.step_verification_mode = mode;
    }

    /// Effective [`StepVerificationMode`] combining pipeline policy and any explicit `Strict`
    /// override propagated via `StepCtx` or `Engine` (e.g. typed `--verify-plan`).
    #[inline]
    fn effective_step_verification_mode(&self, ctx: &StepCtx) -> StepVerificationMode {
        if ctx.step_verification_mode() == StepVerificationMode::Strict
            || self.engine.step_verification_mode() == StepVerificationMode::Strict
        {
            StepVerificationMode::Strict
        } else {
            self.step_verification_mode
        }
    }

    /// Attach an explicit `(DryRunTape, DevicePrepPlan)` override used by live [`StepVerifier`]
    /// checks on step 0 and regime transitions (enabling deterministic anti-cheat negative tests).
    pub fn with_step_verifier_override(
        mut self,
        tape: DryRunTape,
        plan: DevicePrepPlan,
    ) -> Self {
        self.step_verifier_override = Some((tape, plan));
        self
    }

    /// Replace or clear the live [`StepVerifier`] override.
    pub fn set_step_verifier_override(&mut self, pair: Option<(DryRunTape, DevicePrepPlan)>) {
        self.step_verifier_override = pair;
    }

    /// Live [`StepVerificationReport`]s captured on step 0 and regime transitions during the most
    /// recent `denoise` / `denoise_ref2va` call.
    #[inline]
    pub fn last_step_verifications(&self) -> &[StepVerificationReport] {
        &self.last_step_verifications
    }

    fn resolve_live_step_plan(&self, tape: &DryRunTape, world_size: usize) -> DevicePrepPlan {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let resolver = CudaWorkspaceResolver::new(&self.engine);
            return DevicePrepPlan::prepare(tape, &resolver, world_size.max(1));
        }
        let resolver = MapWorkspaceResolver::new();
        DevicePrepPlan::prepare(tape, &resolver as &dyn WorkspaceResolver, world_size.max(1))
    }

    fn finish_live_step_verification(
        &mut self,
        ctx: &StepCtx,
        step_idx: usize,
    ) -> strassen::Result<()> {
        match ctx.finish_step_verification() {
            Ok(report) => {
                if let Some(ref mismatch) = report.mismatch {
                    tracing::warn!(
                        step_idx,
                        mode = ?report.mode,
                        limit_kind = ?mismatch.limit_kind,
                        planned_bytes = mismatch.planned_bytes,
                        observed_bytes = mismatch.observed_bytes,
                        op_mismatch = ?mismatch.op_mismatch,
                        "MiniMax-H3 live StepVerifier observed plan drift in ObserveOnly mode; continuing run"
                    );
                }
                self.last_step_verifications.push(report);
                Ok(())
            }
            Err(failure) => Err(failure.into()),
        }
    }

    fn attach_built_step_verifier(
        &self,
        ctx: &StepCtx,
        step_idx: usize,
        built: strassen::Result<StepVerifier>,
    ) -> strassen::Result<bool> {
        let mode = self.effective_step_verification_mode(ctx);
        match built {
            Ok(verifier) => {
                ctx.attach_step_verifier(verifier);
                Ok(true)
            }
            Err(err) if mode == StepVerificationMode::ObserveOnly => {
                let total_mismatches = strassen::plan::record_step_verifier_mismatch();
                tracing::warn!(
                    step_idx,
                    error = %err,
                    total_mismatches,
                    "MiniMax-H3 live StepVerifier build failed in ObserveOnly mode; continuing run"
                );
                Ok(false)
            }
            Err(err) => Err(err),
        }
    }

    /// Build a live [`StepVerifier`] for one `denoise_with_progress` step by recording the exact
    /// step ops through `Engine::dry_run` + `DevicePrepPlan::prepare`.
    #[allow(clippy::too_many_arguments)]
    fn build_denoise_step_verifier(
        &self,
        live_ctx: &StepCtx,
        geom: &H3SequenceGeometry,
        shard: &H3RankShard,
        segments: &[PackedSegment],
        eff_chunk: usize,
        eff_stripe: Option<H3ActivationStripeConfig>,
        step_idx: usize,
        num_steps: usize,
        protected_prefix: usize,
        sol_dense_steps: usize,
        has_adaln: bool,
        has_ulysses_bufs: bool,
        has_text: bool,
        has_cond_video: bool,
        has_audio: bool,
        has_video: bool,
        run_video_out: bool,
        run_audio_out: bool,
    ) -> strassen::Result<StepVerifier> {
        let rank = live_ctx.rank();
        let mode = self.effective_step_verification_mode(live_ctx);
        if let Some((ref tape, ref plan)) = self.step_verifier_override {
            return Ok(StepVerifier::for_rank(tape, plan, rank)
                .with_mode(mode)
                .with_schedule_step(step_idx as u64));
        }
        let world_size = live_ctx.world_size();
        let arch = self.engine.arch();
        let cfg = &self.weights.config;
        let h = cfg.hidden_size as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let rotary_dim = cfg.rotary_dim();
        let s_r = shard.seq_len;

        let dry_eng = Engine::dry_run(arch, world_size, rank);
        dry_eng.set_dry_run_label("minimax-h3.live.denoise");
        let mut dry_ctx = StepCtx::with_engine(Arc::clone(&dry_eng), 64 * 1024)?
            .with_quant_policy(live_ctx.quant_policy().clone())
            .with_attn_policy(live_ctx.attn_policy().clone())
            .with_vram_budget_bytes(live_ctx.vram_budget_bytes());
        if world_size > 1 {
            dry_ctx = dry_ctx.with_dist(ProcessGroup::simulated_cpu(world_size, rank)?);
        }
        let dry_wl = WeightLoader::synthetic_on(Arc::clone(&dry_eng), self.weights.block_lane, 0)
            .with_vram_budget(u64::MAX, 0);
        let mut dry_w = MinimaxH3Weights::load(cfg, &dry_wl)?;
        let packed_hidden = dry_ctx.alloc_persistent([s_r.max(1), h], DType::Bf16)?;
        let rope_local = RopeTable::from_cos_sin(
            dry_ctx.alloc_persistent([s_r.max(1), rotary_dim / 2], DType::F32)?,
            dry_ctx.alloc_persistent([s_r.max(1), rotary_dim / 2], DType::F32)?,
            rotary_dim,
            RopeLayout::SplitHalf,
        )?;
        let num_t_slots = if geom.condition_video_tokens > 0 { 3 } else { 2 };
        let norm_out_mod = dry_ctx.alloc_persistent([num_t_slots, 2 * h], DType::Bf16)?;
        let adaln_backing = has_adaln
            .then(|| dry_ctx.alloc_persistent([cfg.num_layers, num_t_slots * 3, 6, h], DType::Bf16))
            .transpose()?;
        let dry_ulysses_bufs = if has_ulysses_bufs && s_r > 0 {
            let heads = cfg.num_attention_heads as usize;
            let hd = cfg.attention_head_dim as usize;
            Some(UlyssesAttnBuffers {
                q: dry_ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                k: dry_ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                v: dry_ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                out: dry_ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                live_step: Arc::new(AtomicUsize::new(step_idx)),
            })
        } else {
            None
        };
        let rt_slice = (has_text && shard.text.len > 0)
            .then(|| dry_ctx.alloc_persistent([shard.text.len, h], DType::Bf16))
            .transpose()?;
        let cond_lat = (has_cond_video && shard.cond_video.len > 0)
            .then(|| dry_ctx.alloc_persistent([shard.cond_video.len, v_dim], DType::F32))
            .transpose()?;
        let mut audio_lat = (has_audio && shard.audio.len > 0)
            .then(|| dry_ctx.alloc_persistent([shard.audio.len, a_dim], DType::F32))
            .transpose()?;
        let mut video_lat = (has_video && shard.target_video.len > 0)
            .then(|| dry_ctx.alloc_persistent([shard.target_video.len, v_dim], DType::F32))
            .transpose()?;

        dry_ctx.begin_step();
        if sol_dense_steps > 0 {
            dry_ctx.declare_dynamic_bound(DynamicBound::RegimeTransition {
                regime_name: format!("h3.block_sparse@step{sol_dense_steps}"),
                transition_step: sol_dense_steps,
                worst_case_batch: 1,
                extra_bytes: 0,
            });
        }
        if s_r > 0 {
            if let Some(ref rt) = rt_slice {
                dry_ctx.scope(|s| {
                    let normed = dry_w.pinned.refiner_final_norm.forward(s, rt)?;
                    let mut dst = packed_hidden.narrow(0, shard.text.local_offset, shard.text.len)?;
                    copy_into(s, &normed, &mut dst)
                })?;
            }
            if let Some(ref cl) = cond_lat {
                dry_ctx.chunked(shard.cond_video.len, eff_chunk, |cs, range| {
                    let len = range.end - range.start;
                    let src = cl.narrow(0, range.start, len)?;
                    let h_f32 = dry_w.pinned.proj_in.forward(cs, &src)?;
                    let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                    let mut dst = packed_hidden.narrow(0, shard.cond_video.local_offset + range.start, len)?;
                    copy_into(cs, &h_bf16, &mut dst)
                })?;
            }
            if let Some(ref al) = audio_lat {
                dry_ctx.chunked(shard.audio.len, eff_chunk, |cs, range| {
                    let len = range.end - range.start;
                    let src = al.narrow(0, range.start, len)?;
                    let h_f32 = dry_w.pinned.audio_proj_in.forward(cs, &src)?;
                    let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                    let mut dst = packed_hidden.narrow(0, shard.audio.local_offset + range.start, len)?;
                    copy_into(cs, &h_bf16, &mut dst)
                })?;
            }
            if let Some(ref vl) = video_lat {
                dry_ctx.chunked(shard.target_video.len, eff_chunk, |cs, range| {
                    let len = range.end - range.start;
                    let src = vl.narrow(0, range.start, len)?;
                    let h_f32 = dry_w.pinned.proj_in.forward(cs, &src)?;
                    let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                    let mut dst = packed_hidden.narrow(0, shard.target_video.local_offset + range.start, len)?;
                    copy_into(cs, &h_bf16, &mut dst)
                })?;
            }
        }
        let mut active_hidden = packed_hidden.narrow(0, 0, s_r)?;
        let total_blocks = cfg.num_layers as usize;
        dry_w.blocks.for_each(&mut dry_ctx, None, |c, idx, blk| {
            let adaln_row = match &adaln_backing {
                Some(b) => Some(b.narrow(0, idx, 1)?.squeeze(0)?),
                None => None,
            };
            blk.forward(
                c,
                idx,
                total_blocks,
                step_idx,
                num_steps,
                geom.total_tokens,
                protected_prefix,
                &mut active_hidden,
                adaln_row.as_ref(),
                &rope_local,
                segments,
                eff_chunk,
                dry_ulysses_bufs.as_ref(),
                eff_stripe,
                None,
            )
        })?;
        if run_video_out && let Some(ref mut vl) = video_lat {
            let v_hid = packed_hidden.narrow(0, shard.target_video.local_offset, shard.target_video.len)?;
            let v_mod = norm_out_mod.narrow(0, 0, 1)?.squeeze(0)?;
            let (v_sh, v_sc) = (v_mod.narrow(0, 0, h)?, v_mod.narrow(0, h, h)?);
            dry_ctx.chunked(shard.target_video.len, eff_chunk, |cs, range| {
                let len = range.end - range.start;
                let h_sub = v_hid.narrow(0, range.start, len)?;
                let normed = if has_adaln {
                    dry_w.pinned.norm_out_norm.forward_adaln(cs, &h_sub, &v_sh, &v_sc)?
                } else {
                    dry_w.pinned.norm_out_norm.forward(cs, &h_sub)?
                };
                let normed_f32 = to_dtype(cs, &normed, DType::F32)?;
                let pred = dry_w.pinned.proj_out.forward(cs, &normed_f32)?;
                let mut vl_sub = vl.narrow(0, range.start, len)?;
                euler_step_in_place(cs, &mut vl_sub, &pred, -0.1)
            })?;
        }
        if run_audio_out && let Some(ref mut al) = audio_lat {
            let a_hid = packed_hidden.narrow(0, shard.audio.local_offset, shard.audio.len)?;
            let a_mod = norm_out_mod.narrow(0, 1, 1)?.squeeze(0)?;
            let (a_sh, a_sc) = (a_mod.narrow(0, 0, h)?, a_mod.narrow(0, h, h)?);
            dry_ctx.chunked(shard.audio.len, eff_chunk, |cs, range| {
                let len = range.end - range.start;
                let h_sub = a_hid.narrow(0, range.start, len)?;
                let normed = if has_adaln {
                    dry_w.pinned.norm_out_norm.forward_adaln(cs, &h_sub, &a_sh, &a_sc)?
                } else {
                    dry_w.pinned.norm_out_norm.forward(cs, &h_sub)?
                };
                let normed_f32 = to_dtype(cs, &normed, DType::F32)?;
                let pred = dry_w.pinned.audio_proj_out.forward(cs, &normed_f32)?;
                let mut al_sub = al.narrow(0, range.start, len)?;
                euler_step_in_place(cs, &mut al_sub, &pred, -0.1)
            })?;
        }
        let tape = dry_eng.finish_dry_run_tape()?;
        let plan = self.resolve_live_step_plan(&tape, world_size);
        Ok(StepVerifier::for_rank(&tape, &plan, rank)
            .with_mode(mode)
            .with_schedule_step(step_idx as u64))
    }

    /// Build a live [`StepVerifier`] for one `denoise_ref2va_with_progress` step (the loaded
    /// `MinimaxH3Session` path) by recording the exact step ops through `Engine::dry_run` +
    /// `DevicePrepPlan::prepare`.
    #[allow(clippy::too_many_arguments)]
    fn build_ref2va_step_verifier(
        &self,
        live_ctx: &StepCtx,
        stage: &Ref2VaStageRuns,
        segments_ref: &[PackedSegment],
        eff_stripe: Option<H3ActivationStripeConfig>,
        step_idx: usize,
        num_steps: usize,
        global_seq: usize,
        protected_prefix: usize,
        sol_dense_steps: usize,
        has_adaln: bool,
        has_ulysses_bufs: bool,
        has_text: bool,
        has_cond_video: bool,
        has_target_video: bool,
        has_cond_audio: bool,
        has_target_audio: bool,
        run_video_out: bool,
        run_audio_out: bool,
    ) -> strassen::Result<StepVerifier> {
        let rank = live_ctx.rank();
        let mode = self.effective_step_verification_mode(live_ctx);
        if let Some((ref tape, ref plan)) = self.step_verifier_override {
            return Ok(StepVerifier::for_rank(tape, plan, rank)
                .with_mode(mode)
                .with_schedule_step(step_idx as u64));
        }
        let world_size = live_ctx.world_size();
        let arch = self.engine.arch();
        let cfg = &self.weights.config;
        let h = cfg.hidden_size as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let rotary_dim = cfg.rotary_dim();
        let cpu_pdd8 = self.pdd8_heads.is_some() && !self.engine.is_cuda();

        let dry_eng = Engine::dry_run(arch, world_size, rank);
        dry_eng.set_dry_run_label("minimax-h3.live.ref2va");
        let mut dry_ctx = StepCtx::with_engine(Arc::clone(&dry_eng), 64 * 1024)?
            .with_quant_policy(live_ctx.quant_policy().clone())
            .with_attn_policy(live_ctx.attn_policy().clone())
            .with_vram_budget_bytes(live_ctx.vram_budget_bytes());
        if world_size > 1 {
            dry_ctx = dry_ctx.with_dist(ProcessGroup::simulated_cpu(world_size, rank)?);
        }
        let dry_wl = WeightLoader::synthetic_on(Arc::clone(&dry_eng), self.weights.block_lane, 0)
            .with_vram_budget(u64::MAX, 0);
        let mut dry_w = MinimaxH3Weights::load(cfg, &dry_wl)?;

        let packed_hidden = dry_ctx.alloc_persistent([stage.s_len.max(1), h], DType::Bf16)?;
        let rope_local = RopeTable::from_cos_sin(
            dry_ctx.alloc_persistent([stage.s_len.max(1), rotary_dim / 2], DType::F32)?,
            dry_ctx.alloc_persistent([stage.s_len.max(1), rotary_dim / 2], DType::F32)?,
            rotary_dim,
            RopeLayout::SplitHalf,
        )?;
        let norm_out_mod = dry_ctx.alloc_persistent([4, 2 * h], DType::Bf16)?;
        let adaln_backing = has_adaln
            .then(|| dry_ctx.alloc_persistent([cfg.num_layers, 12, 6, h], DType::Bf16))
            .transpose()?;
        let dry_ulysses_bufs = if has_ulysses_bufs && stage.s_len > 0 {
            let heads = cfg.num_attention_heads as usize;
            let hd = cfg.attention_head_dim as usize;
            Some(UlyssesAttnBuffers {
                q: dry_ctx.alloc_persistent([1, stage.s_len, heads, hd], DType::Bf16)?,
                k: dry_ctx.alloc_persistent([1, stage.s_len, heads, hd], DType::Bf16)?,
                v: dry_ctx.alloc_persistent([1, stage.s_len, heads, hd], DType::Bf16)?,
                out: dry_ctx.alloc_persistent([1, stage.s_len, heads, hd], DType::Bf16)?,
                live_step: Arc::new(AtomicUsize::new(step_idx)),
            })
        } else {
            None
        };
        let max_text_end = stage
            .text_runs
            .iter()
            .map(|r| r.modality_offset + r.len)
            .max()
            .unwrap_or(0);
        let rt_full = (has_text && max_text_end > 0)
            .then(|| dry_ctx.alloc_persistent([max_text_end, h], DType::Bf16))
            .transpose()?;
        let cond_v = (has_cond_video && stage.cond_video_len > 0)
            .then(|| dry_ctx.alloc_persistent([stage.cond_video_len, v_dim], DType::F32))
            .transpose()?;
        let mut target_v = (has_target_video && stage.target_video_len > 0)
            .then(|| dry_ctx.alloc_persistent([stage.target_video_len, v_dim], DType::F32))
            .transpose()?;
        let cond_a = (has_cond_audio && stage.cond_audio_len > 0)
            .then(|| dry_ctx.alloc_persistent([stage.cond_audio_len, a_dim], DType::F32))
            .transpose()?;
        let mut target_a = (has_target_audio && stage.target_audio_len > 0)
            .then(|| dry_ctx.alloc_persistent([stage.target_audio_len, a_dim], DType::F32))
            .transpose()?;

        dry_ctx.begin_step();
        if sol_dense_steps > 0 {
            dry_ctx.declare_dynamic_bound(DynamicBound::RegimeTransition {
                regime_name: format!("h3.block_sparse@step{sol_dense_steps}"),
                transition_step: sol_dense_steps,
                worst_case_batch: 1,
                extra_bytes: 0,
            });
        }
        if stage.s_len > 0 {
            if let Some(ref rt) = rt_full {
                for run in &stage.text_runs {
                    dry_ctx.scope(|s| {
                        let src = rt.narrow(0, run.modality_offset, run.len)?;
                        let normed = dry_w.pinned.refiner_final_norm.forward(s, &src)?;
                        let mut dst = packed_hidden.narrow(0, run.local_packed_offset, run.len)?;
                        copy_into(s, &normed, &mut dst)
                    })?;
                }
            }
            if let Some(ref cl) = cond_v {
                for run in &stage.cond_video_runs {
                    dry_ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let src = cl.narrow(0, run.rank_buf_offset + range.start, len)?;
                        let h_f32 = dry_w.pinned.proj_in.forward(cs, &src)?;
                        let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                        let mut dst = packed_hidden.narrow(0, run.local_packed_offset + range.start, len)?;
                        copy_into(cs, &h_bf16, &mut dst)
                    })?;
                }
            }
            if let Some(ref vl) = target_v {
                for run in &stage.target_video_runs {
                    dry_ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let src = vl.narrow(0, run.rank_buf_offset + range.start, len)?;
                        let h_f32 = dry_w.pinned.proj_in.forward(cs, &src)?;
                        let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                        let mut dst = packed_hidden.narrow(0, run.local_packed_offset + range.start, len)?;
                        copy_into(cs, &h_bf16, &mut dst)
                    })?;
                }
            }
            if let Some(ref ca) = cond_a {
                for run in &stage.cond_audio_runs {
                    dry_ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let src = ca.narrow(0, run.rank_buf_offset + range.start, len)?;
                        let h_f32 = dry_w.pinned.audio_proj_in.forward(cs, &src)?;
                        let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                        let mut dst = packed_hidden.narrow(0, run.local_packed_offset + range.start, len)?;
                        copy_into(cs, &h_bf16, &mut dst)
                    })?;
                }
            }
            if let Some(ref al) = target_a {
                for run in &stage.target_audio_runs {
                    dry_ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                        let len = range.end - range.start;
                        let src = al.narrow(0, run.rank_buf_offset + range.start, len)?;
                        let h_f32 = dry_w.pinned.audio_proj_in.forward(cs, &src)?;
                        let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                        let mut dst = packed_hidden.narrow(0, run.local_packed_offset + range.start, len)?;
                        copy_into(cs, &h_bf16, &mut dst)
                    })?;
                }
            }
        }
        let mut active_hidden = packed_hidden.narrow(0, 0, stage.s_len)?;
        let total_blocks = cfg.num_layers as usize;
        dry_w.blocks.for_each(&mut dry_ctx, None, |c, idx, blk| {
            let adaln_row = match &adaln_backing {
                Some(b) => Some(b.narrow(0, idx, 1)?.squeeze(0)?),
                None => None,
            };
            blk.forward(
                c,
                idx,
                total_blocks,
                step_idx,
                num_steps,
                global_seq,
                protected_prefix,
                &mut active_hidden,
                adaln_row.as_ref(),
                &rope_local,
                segments_ref,
                stage.eff_chunk,
                dry_ulysses_bufs.as_ref(),
                eff_stripe,
                None,
            )
        })?;
        if run_video_out && let Some(ref mut vl) = target_v {
            let v_mod = norm_out_mod.narrow(0, 0, 1)?.squeeze(0)?;
            let (v_sh, v_sc) = (v_mod.narrow(0, 0, h)?, v_mod.narrow(0, h, h)?);
            for run in &stage.target_video_runs {
                let v_hid = packed_hidden.narrow(0, run.local_packed_offset, run.len)?;
                let vl_run = vl.narrow(0, run.rank_buf_offset, run.len)?;
                dry_ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                    let len = range.end - range.start;
                    let h_sub = v_hid.narrow(0, range.start, len)?;
                    let normed = if has_adaln {
                        dry_w.pinned.norm_out_norm.forward_adaln(cs, &h_sub, &v_sh, &v_sc)?
                    } else {
                        dry_w.pinned.norm_out_norm.forward(cs, &h_sub)?
                    };
                    let pred_f32 = if cpu_pdd8 {
                        let _ = contiguous(cs, &normed)?;
                        cs.alloc_persistent([len, v_dim], DType::F32)?
                    } else {
                        let normed_f32 = to_dtype(cs, &normed, DType::F32)?;
                        dry_w.pinned.proj_out.forward(cs, &normed_f32)?
                    };
                    let mut vl_sub = vl_run.narrow(0, range.start, len)?;
                    euler_step_in_place(cs, &mut vl_sub, &pred_f32, -0.1)
                })?;
            }
        }
        if run_audio_out && let Some(ref mut al) = target_a {
            let a_mod = norm_out_mod.narrow(0, 1, 1)?.squeeze(0)?;
            let (a_sh, a_sc) = (a_mod.narrow(0, 0, h)?, a_mod.narrow(0, h, h)?);
            for run in &stage.target_audio_runs {
                let a_hid = packed_hidden.narrow(0, run.local_packed_offset, run.len)?;
                let al_run = al.narrow(0, run.rank_buf_offset, run.len)?;
                dry_ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                    let len = range.end - range.start;
                    let h_sub = a_hid.narrow(0, range.start, len)?;
                    let normed = if has_adaln {
                        dry_w.pinned.norm_out_norm.forward_adaln(cs, &h_sub, &a_sh, &a_sc)?
                    } else {
                        dry_w.pinned.norm_out_norm.forward(cs, &h_sub)?
                    };
                    let pred_f32 = if cpu_pdd8 {
                        let _ = contiguous(cs, &normed)?;
                        cs.alloc_persistent([len, a_dim], DType::F32)?
                    } else {
                        let normed_f32 = to_dtype(cs, &normed, DType::F32)?;
                        dry_w.pinned.audio_proj_out.forward(cs, &normed_f32)?
                    };
                    let mut al_sub = al_run.narrow(0, range.start, len)?;
                    euler_step_in_place(cs, &mut al_sub, &pred_f32, -0.1)
                })?;
            }
        }
        let tape = dry_eng.finish_dry_run_tape()?;
        let plan = self.resolve_live_step_plan(&tape, world_size);
        Ok(StepVerifier::for_rank(&tape, &plan, rank)
            .with_mode(mode)
            .with_schedule_step(step_idx as u64))
    }

    fn clear_warm_ref2va_graph(&mut self) {
        if !self.warm_ref2va_graphs.is_empty() {
            if self.engine.is_cuda() {
                let _ = self.engine.sync_compute();
            }
            for st in &mut self.warm_ref2va_graphs {
                st.graphs.invalidate_all();
            }
            self.warm_ref2va_graphs.clear();
        }
    }

    /// Release any cached ephemeral `StepCtx` scratch slab and captured warm `StepGraph` state
    /// (e.g. when offloading to host RAM or reclaiming VMM weights).
    pub fn clear_cached_ctx(&mut self) {
        self.clear_warm_ref2va_graph();
        self.cached_ctx = None;
    }

    /// Current byte capacity of the idle cached `StepCtx` scratch slab, or `0` if none is cached.
    #[inline]
    pub fn cached_scratch_capacity_bytes(&self) -> u64 {
        self.cached_ctx
            .as_ref()
            .filter(|c| c.world_size() == 1)
            .map_or(0, |c| c.scratch().capacity_bytes() as u64)
    }

    /// Temporarily borrow the idle single-GPU cached `StepCtx` so a downstream stage on the same
    /// `Engine` (such as `H3ViTDecoder` streaming decode) can reuse the already-mapped
    /// `VmmScratchSlab` without allocating a duplicate multi-GiB slab or invalidating
    /// `warm_ref2va_graph` / `lora_cache`.
    ///
    /// Swaps `loras` to an empty `LoraSet` while borrowed and restores `quant_policy`,
    /// `attn_policy`, `loras`, and scratch cursor (`begin_step()`) on exit (both `Ok` and `Err`).
    /// Returns `None` when no single-GPU `cached_ctx` is present.
    pub fn with_cached_ctx_mut<T>(
        &mut self,
        f: impl FnOnce(&mut StepCtx) -> strassen::Result<T>,
    ) -> Option<strassen::Result<T>> {
        let ctx = self.cached_ctx.as_mut()?;
        if ctx.world_size() != 1 {
            return None;
        }
        let prev_quant = ctx.quant_policy().clone();
        let prev_attn = ctx.attn_policy().clone();
        let prev_loras = Arc::clone(ctx.loras());
        ctx.set_loras(LoraSet::empty_arc());
        ctx.begin_step();
        let res = f(ctx);
        ctx.replace_quant_policy(prev_quant);
        ctx.replace_attn_policy(prev_attn);
        ctx.set_loras(prev_loras);
        ctx.begin_step();
        Some(res)
    }

    /// Whether any warm fixed-VA `StepGraph` state is currently cached for `denoise_ref2va`.
    pub fn has_cached_ref2va_graph(&self) -> bool {
        !self.warm_ref2va_graphs.is_empty()
    }

    /// Number of warm geometry states currently resident in the `denoise_ref2va` LRU graph cache.
    pub fn cached_ref2va_graph_count(&self) -> usize {
        self.warm_ref2va_graphs.len()
    }

    /// Whether the most recently used cached warm `denoise_ref2va` graph state currently retains
    /// distinct `dense` and `sparse` `StepGraph` slots simultaneously.
    pub fn has_dual_regime_ref2va_graphs(&self) -> bool {
        self.warm_ref2va_graphs
            .last()
            .is_some_and(|w| w.graphs.has_sparse_slot())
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
    ///
    /// No-op (preserving cached `StepCtx` and warm `StepGraph` state) when both the existing and
    /// incoming LoRA sets are effectively empty (`None` or `LoraSet::is_empty()`) or share the
    /// exact same `Arc`.
    pub fn set_loras(&mut self, loras: Option<Arc<LoraSet>>) {
        let old_empty = self.loras.as_ref().is_none_or(|l| l.is_empty());
        let new_empty = loras.as_ref().is_none_or(|l| l.is_empty());
        let unchanged = match (&self.loras, &loras) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || (old_empty && new_empty),
            _ => old_empty && new_empty,
        };
        if unchanged {
            self.loras = loras;
            return;
        }
        self.clear_cached_ctx();
        self.loras = loras;
    }

    /// Replace or clear the active multi-GPU [`ProcessGroup`] without reloading DiT weights,
    /// invalidating cached `StepCtx` / `StepGraph` state whenever topology changes.
    pub fn set_dist(&mut self, dist: Option<Arc<ProcessGroup>>) {
        let changed = match (&self.dist, &dist) {
            (None, None) => false,
            (Some(a), Some(b)) => {
                !Arc::ptr_eq(a, b)
                    || a.world_size() != b.world_size()
                    || a.rank() != b.rank()
                    || a.comm_generation() != b.comm_generation()
                    || a.ordered_physical_ranks() != b.ordered_physical_ranks()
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
    #[allow(clippy::type_complexity)]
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
    ///
    /// No-op when unchanged (`(None, None)` or identical `Arc`), avoiding spurious graph clears.
    pub fn set_adaln_tables(&mut self, tables: Option<Arc<AdalnPrunedHostTables>>) {
        let unchanged = match (&self.adaln_tables, &tables) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if unchanged {
            return;
        }
        self.clear_warm_ref2va_graph();
        self.adaln_tables = tables;
    }

    pub fn with_chunk_tokens(mut self, chunk_tokens: Option<usize>) -> Self {
        self.chunk_tokens = chunk_tokens;
        self
    }

    /// Explicitly set or clear the algorithmic low-VRAM DiT activation striping configuration
    /// (`cr-408` Finding #15). When `None`, `denoise` / `denoise_ref2va` automatically engage
    /// striping via [`MinimaxH3Model::recommended_activation_striping`] whenever `engine.vram_budget_bytes()`
    /// cannot safely hold the full 5-tensor attention peak (`~6.99 GiB` on 15s) with `>= 3.5 GiB`
    /// headroom, while leaving 24–80+ GiB GPUs on the untouched fused CUDA Graph path.
    pub fn with_activation_striping(mut self, stripe: Option<H3ActivationStripeConfig>) -> Self {
        self.activation_striping = stripe;
        self
    }

    /// Replace or clear the active [`H3ActivationStripeConfig`], invalidating warm cached graphs
    /// if the striping regime changed.
    pub fn set_activation_striping(&mut self, stripe: Option<H3ActivationStripeConfig>) {
        if self.activation_striping != stripe {
            self.clear_warm_ref2va_graph();
            self.activation_striping = stripe;
        }
    }

    /// Resolve the effective low-VRAM activation striping config for `total_tokens` on this
    /// pipeline's engine (`None` on multi-GPU Ulysses or high-VRAM GPUs).
    pub fn effective_activation_striping(
        &self,
        total_tokens: usize,
        world_size: usize,
    ) -> Option<H3ActivationStripeConfig> {
        if world_size > 1 {
            return None;
        }
        self.activation_striping.or_else(|| {
            let has_active_loras = self.loras.as_ref().is_some_and(|l| !l.is_empty());
            let eff_budget =
                effective_striping_budget_bytes(self.engine.vram_budget_bytes(), has_active_loras)?;
            MinimaxH3Model::new(self.weights.config.clone())
                .recommended_activation_striping(Some(eff_budget), total_tokens)
        })
    }

    #[inline]
    fn effective_free_vram_bytes(&self) -> Option<u64> {
        self.engine.mem_info().map(|(used, total)| {
            effective_free_vram_bytes(
                used,
                total,
                self.engine.vram_budget_bytes(),
                self.engine.vmm_weight_vram_bytes(),
                self.engine.use_vmm_streaming(),
            )
        })
    }

    pub fn with_scratch_bytes(mut self, bytes: usize) -> Self {
        self.scratch_bytes = bytes;
        self
    }

    /// Attach a cooperative Tier 2 [`StepYieldGate`] (`xs-262`) checked lock-free between denoise
    /// steps so an interactive request can pause and reclaim DiT VMM weight slabs without losing
    /// latent progress.
    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    /// Replace or clear the attached [`StepYieldGate`] on this pipeline without touching cached
    /// `StepCtx` or `StepGraph` state.
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Return the pipeline-level [`StepYieldGate`], if attached.
    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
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
        let mut adapter = RunCallbacksAdapter(cb);
        self.denoise_with_progress(
            geom,
            schedule,
            video_latent_bf16,
            audio_latent_bf16,
            prompt_embeds_bf16,
            cond_video_bf16,
            quant_policy,
            attn_policy,
            &mut adapter,
        )
    }

    /// Execute a full multi-step joint Audio+Video denoising pass with optional per-block
    /// progress/heartbeat callbacks during low-VRAM activation striping (`GV-82`).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_with_progress(
        &mut self,
        geom: &H3SequenceGeometry,
        schedule: &H3DualSchedule,
        video_latent_bf16: &[u8],
        audio_latent_bf16: &[u8],
        prompt_embeds_bf16: &[u8],
        cond_video_bf16: Option<&[u8]>,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn H3ProgressCallback,
    ) -> strassen::Result<(Tensor, Tensor, Vec<f64>, strassen::ctx::StepTelemetry, usize)> {
        let cfg = self.weights.config.clone();
        let h = cfg.hidden_size as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let t_dim = cfg.text_dim as usize;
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

        // Slice per-rank owned video, audio, and optional keyframe conditioning latents into
        // strict FP32 persistent buffers (matching `image_h3.rs`) so `proj_in`/`proj_out` and
        // every Euler update run in FP32 without BF16 accumulation drift.
        let mut video_lat = if shard.target_video.len > 0 {
            let start = shard.target_video.modality_offset * v_dim * 2;
            let len = shard.target_video.len * v_dim * 2;
            let init_f32 = bf16_bytes_to_f32(&video_latent_bf16[start..start + len]);
            Some(ctx.from_host_f32(&init_f32, [shard.target_video.len, v_dim])?)
        } else {
            None
        };
        let mut audio_lat = if shard.audio.len > 0 {
            let start = shard.audio.modality_offset * a_dim * 2;
            let len = shard.audio.len * a_dim * 2;
            let init_f32 = bf16_bytes_to_f32(&audio_latent_bf16[start..start + len]);
            Some(ctx.from_host_f32(&init_f32, [shard.audio.len, a_dim])?)
        } else {
            None
        };
        let cond_lat = if shard.cond_video.len > 0 {
            let raw = cond_video_bf16.ok_or_else(|| {
                strassen::Error::Config("geometry has keyframes but cond_video_bf16 is None".into())
            })?;
            let start = shard.cond_video.modality_offset * v_dim * 2;
            let len = shard.cond_video.len * v_dim * 2;
            let init_f32 = bf16_bytes_to_f32(&raw[start..start + len]);
            Some(ctx.from_host_f32(&init_f32, [shard.cond_video.len, v_dim])?)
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
        let mut norm_out_mod = ctx.alloc_persistent([num_t_slots, 2 * h], DType::Bf16)?;
        if cfg.modulation == MinimaxH3Modulation::AdalnPruned && self.adaln_tables.is_none() {
            return Err(strassen::Error::Config(
                "MinimaxH3Pipeline::denoise requires AdalnPrunedHostTables when modulation is AdalnPruned; attach tables via with_adaln_tables() or set_adaln_tables() before denoising"
                    .into(),
            ));
        }
        let num_steps = schedule.num_evaluations();
        let precomputed_adaln = if let Some(ref tbls) = self.adaln_tables {
            if tbls.block_tables.len() != cfg.num_layers || tbls.hidden_size != h {
                return Err(strassen::Error::Config(format!(
                    "AdalnPrunedHostTables ({} layers, hidden={}) do not match model ({} layers, hidden={h})",
                    tbls.block_tables.len(),
                    tbls.hidden_size,
                    cfg.num_layers,
                )));
            }
            None
        } else {
            let mut req_t = Vec::with_capacity(num_steps * num_t_slots);
            let mut req_pairs = Vec::with_capacity(num_steps * segments.len());
            for step_idx in 0..num_steps {
                let t_video = schedule.video.timesteps[step_idx];
                let t_audio = schedule.audio.timesteps[step_idx];
                let mut t_slots = vec![t_video, t_audio];
                if num_t_slots == 3 {
                    t_slots.push(t_video.max(H3_KEYFRAME_NOISE_AUG));
                }
                req_t.extend_from_slice(&t_slots);
                for seg in &segments {
                    req_pairs.push((t_slots[seg.t_slot], seg.tag));
                }
            }
            Some(PrecomputedAdalnHostBf16::compute(
                &ctx,
                &self.weights,
                &req_t,
                &req_pairs,
            )?)
        };
        let (mut adaln_block_backing, mut adaln_host_bf16) =
            if self.adaln_tables.is_some() || precomputed_adaln.is_some() {
                let backing =
                    ctx.alloc_persistent([cfg.num_layers, num_t_slots * 3, 6, h], DType::Bf16)?;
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
                live_step: Arc::new(AtomicUsize::new(0)),
            })
        } else {
            None
        };

        let eff_stripe = self.effective_activation_striping(geom.total_tokens, world_size);
        let eff_use_graphs =
            self.use_graphs && !eff_stripe.is_some_and(|sc| sc.host_stage_attn_out);
        let mut step_graphs = H3RegimeStepGraphs::new(eff_use_graphs);
        let _plan_guard = self.engine.denoise_plan_guard();
        let active_yield_gate = cb.yield_gate().or_else(|| self.yield_gate.clone());
        let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());
        let cancel_token = cb.cancel_token();
        let protected_prefix =
            geom.text_tokens + geom.condition_video_tokens + geom.audio_tokens;
        let mut per_step_ms = Vec::with_capacity(num_steps);
        self.last_step_verifications.clear();

        for step_idx in 0..num_steps {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.begin_schedule_step(step_idx as u64);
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

            let regime = H3GraphRegime::from_sparse_flag(sparse_regime);
            let graph_already_captured = {
                let g = step_graphs.active_mut(regime);
                g.is_enabled()
                    && g.state_of(0, 0) == Some(GraphState::Captured)
                    && g.geometry_of(0, 0) == Some(gh)
            };
            let should_verify = (step_idx == 0 || step_idx == schedule.sol_dense_steps)
                && (!graph_already_captured || self.step_verifier_override.is_some());
            let verifier_attached = if should_verify {
                let built = self.build_denoise_step_verifier(
                    &ctx,
                    geom,
                    shard,
                    &segments,
                    eff_chunk,
                    eff_stripe,
                    step_idx,
                    num_steps,
                    protected_prefix,
                    schedule.sol_dense_steps,
                    adaln_block_backing.is_some(),
                    ulysses_bufs.is_some(),
                    refined_text.is_some(),
                    cond_lat.is_some(),
                    audio_lat.is_some(),
                    video_lat.is_some(),
                    v_dt != 0.0,
                    a_dt != 0.0,
                );
                self.attach_built_step_verifier(&ctx, step_idx, built)?
            } else {
                false
            };

            // 1-2. Populate precomputed AdaLN modulation buffers in-place (fixed VA) + local
            //      modality packing into `packed_hidden[0..s_r]`.
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                let mut t_slots = vec![t_video, t_audio];
                if num_t_slots == 3 {
                    t_slots.push(t_video.max(H3_KEYFRAME_NOISE_AUG));
                }

                if let (Some(backing), Some(host_bf16)) =
                    (&mut adaln_block_backing, &mut adaln_host_bf16)
                {
                    if let Some(ref tbls) = self.adaln_tables {
                        populate_adaln_tables_for_step(
                            &ctx,
                            tbls,
                            &t_slots,
                            &t_slots,
                            &segments,
                            num_t_slots * 3,
                            cfg.num_layers,
                            h,
                            &mut norm_out_mod,
                            backing,
                            host_bf16,
                        )?;
                    } else if let Some(ref pre) = precomputed_adaln {
                        pre.populate_step(
                            &ctx,
                            &t_slots,
                            &t_slots,
                            &segments,
                            num_t_slots * 3,
                            &mut norm_out_mod,
                            backing,
                            host_bf16,
                        )?;
                    }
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
                        ctx.chunked(shard.cond_video.len, eff_chunk, |cs, range| {
                            let len = range.end - range.start;
                            let src = cl.narrow(0, range.start, len)?;
                            let h_f32 = self.weights.pinned.proj_in.forward(cs, &src)?;
                            let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                            let mut dst = packed_hidden.narrow(
                                0,
                                shard.cond_video.local_offset + range.start,
                                len,
                            )?;
                            copy_into(cs, &h_bf16, &mut dst)
                        })?;
                    }
                    if let Some(ref al) = audio_lat {
                        ctx.chunked(shard.audio.len, eff_chunk, |cs, range| {
                            let len = range.end - range.start;
                            let src = al.narrow(0, range.start, len)?;
                            let h_f32 = self.weights.pinned.audio_proj_in.forward(cs, &src)?;
                            let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                            let mut dst = packed_hidden.narrow(
                                0,
                                shard.audio.local_offset + range.start,
                                len,
                            )?;
                            copy_into(cs, &h_bf16, &mut dst)
                        })?;
                    }
                    if let Some(ref vl) = video_lat {
                        ctx.chunked(shard.target_video.len, eff_chunk, |cs, range| {
                            let len = range.end - range.start;
                            let src = vl.narrow(0, range.start, len)?;
                            let h_f32 = self.weights.pinned.proj_in.forward(cs, &src)?;
                            let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                            let mut dst = packed_hidden.narrow(
                                0,
                                shard.target_video.local_offset + range.start,
                                len,
                            )?;
                            copy_into(cs, &h_bf16, &mut dst)
                        })?;
                    }
                }
            }

            // 3. Execute all 50 main DiT blocks via StreamedBlocks + dual-regime StepGraph + StepCtx::chunked!
            let free_vram = self.effective_free_vram_bytes();
            let allow_dual = should_retain_dual_regime_graphs(self.engine.is_cuda(), free_vram);
            step_graphs.prepare_for_regime(regime, allow_dual, || {
                if self.engine.is_cuda() {
                    let _ = self.engine.sync_compute();
                }
            });
            let mut active_hidden = packed_hidden.narrow(0, 0, s_r)?;
            if let Some(ref ub) = ulysses_bufs {
                ub.live_step.store(step_idx, Ordering::Release);
            }
            let total_blocks = cfg.num_layers as usize;
            self.weights.blocks.for_each_with_geometry(
                &mut ctx,
                gh,
                Some(step_graphs.active_mut(regime)),
                |c, idx, blk| {
                    let adaln_row = match &adaln_block_backing {
                        Some(backing) => Some(backing.narrow(0, idx, 1)?.squeeze(0)?),
                        None => None,
                    };
                    let mut on_block = |progress: H3BlockProgress| {
                        cb.on_block_progress(progress);
                    };
                    blk.forward(
                        c,
                        idx,
                        total_blocks,
                        step_idx,
                        num_steps,
                        geom.total_tokens,
                        protected_prefix,
                        &mut active_hidden,
                        adaln_row.as_ref(),
                        &rope_local,
                        &segments,
                        eff_chunk,
                        ulysses_bufs.as_ref(),
                        eff_stripe,
                        Some(&mut on_block),
                    )
                },
            )?;

            // 4. Final `norm_out` + `proj_out` / `audio_proj_out` + exact data-ward Euler step.
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                let has_norm_out_mod =
                    self.adaln_tables.is_some() || precomputed_adaln.is_some();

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
                        let normed_f32 = to_dtype(cs, &normed, DType::F32)?;
                        let pred = self.weights.pinned.proj_out.forward(cs, &normed_f32)?;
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
                        let normed_f32 = to_dtype(cs, &normed, DType::F32)?;
                        let pred = self.weights.pinned.audio_proj_out.forward(cs, &normed_f32)?;
                        let mut al_sub = al.narrow(0, range.start, len)?;
                        euler_step_in_place(cs, &mut al_sub, &pred, a_dt)
                    })?;
                }
            }

            self.engine.sync_compute()?;
            if ctx.scratch().cursor() != 0 {
                let _ = ctx.detach_step_verifier();
                return Err(strassen::Error::Schedule(format!(
                    "MiniMax-H3 scratch arena leaked {} bytes at end of step {step_idx}",
                    ctx.scratch().cursor()
                )));
            }
            if verifier_attached {
                self.finish_live_step_verification(&ctx, step_idx)?;
            }
            per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
            cb.on_progress(step_idx + 1, num_steps, f64::from(schedule.video.sigmas[step_idx]));
            if let Some(ref gate) = active_yield_gate
                && step_idx + 1 < num_steps
            {
                let allow_plan_activate = !self.use_graphs || step_idx >= 1;
                let engine = Arc::clone(&self.engine);
                let loras = Arc::clone(ctx.loras());
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    Some(&cancel_token),
                    &mut self.weights.blocks,
                    |blocks| {
                        engine.sync_compute()?;
                        blocks.deactivate_plan();
                        Ok(engine.reclaim_own_vmm_weights() as u64)
                    },
                    |blocks| blocks.resume_plan(&loras, allow_plan_activate),
                )?;
            }
        }

        let v_out = match video_lat {
            Some(v) => v,
            None => ctx.from_host_f32(&[], [0, v_dim])?,
        };
        let a_out = match audio_lat {
            Some(a) => a,
            None => ctx.from_host_f32(&[], [0, a_dim])?,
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
        clips: Option<&mut ClipRows>,
        schedule: &H3DualSchedule,
        prompt_embeds_bf16: &[u8],
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<Ref2VaDenoiseOutput> {
        let mut adapter = RunCallbacksAdapter(cb);
        self.denoise_ref2va_with_progress(
            plan,
            clips,
            schedule,
            prompt_embeds_bf16,
            quant_policy,
            attn_policy,
            &mut adapter,
        )
    }

    /// Execute `denoise_ref2va` with optional per-block progress/heartbeat callbacks during
    /// low-VRAM activation striping (`GV-82`).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_ref2va_with_progress(
        &mut self,
        plan: &mut Ref2VaPackedPlan,
        mut clips: Option<&mut ClipRows>,
        schedule: &H3DualSchedule,
        prompt_embeds_bf16: &[u8],
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn H3ProgressCallback,
    ) -> strassen::Result<Ref2VaDenoiseOutput> {
        let cfg = self.weights.config.clone();
        let h = cfg.hidden_size as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let t_dim = cfg.text_dim as usize;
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
        // Take `warm_ref2va_graphs` immediately after `ctx` so Rust's reverse-declaration drop order
        // always destroys any cached StepGraphs BEFORE `ctx`'s scratch arena on any early `?` exit.
        let mut prev_warms = std::mem::take(&mut self.warm_ref2va_graphs);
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
        let precomputed_adaln = if let Some(ref tbls) = self.adaln_tables {
            if tbls.block_tables.len() != cfg.num_layers || tbls.hidden_size != h {
                return Err(strassen::Error::Config(format!(
                    "AdalnPrunedHostTables ({} layers, hidden={}) do not match model ({} layers, hidden={h})",
                    tbls.block_tables.len(),
                    tbls.hidden_size,
                    cfg.num_layers,
                )));
            }
            None
        } else {
            let mut req_t = Vec::with_capacity(num_steps * 4);
            let mut req_pairs = Vec::with_capacity(num_steps * 12);
            for step_idx in 0..num_steps {
                let step_plan = &plan.row_timestep_plan[step_idx];
                req_t.extend_from_slice(&step_plan.unique_timesteps);
                let mut seen_slot_tag = [[false; 3]; 4];
                for (&slot, &tag) in step_plan
                    .timestep_indices
                    .iter()
                    .zip(plan.token_tags.iter())
                {
                    if slot < step_plan.unique_timesteps.len() && usize::from(tag) < 3 {
                        seen_slot_tag[slot][usize::from(tag)] = true;
                    }
                }
                for (slot, &tv) in step_plan.unique_timesteps.iter().enumerate() {
                    for tag in 0u8..3u8 {
                        if seen_slot_tag[slot][usize::from(tag)] {
                            req_pairs.push((tv, tag));
                        }
                    }
                }
            }
            Some(PrecomputedAdalnHostBf16::compute(
                &ctx,
                &self.weights,
                &req_t,
                &req_pairs,
            )?)
        };
        let has_adaln_backing = self.adaln_tables.is_some() || precomputed_adaln.is_some();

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
        let mut eff_stripe = self.effective_activation_striping(plan.total_tokens(), world_size);
        let eff_use_graphs =
            self.use_graphs && !eff_stripe.is_some_and(|sc| sc.host_stage_attn_out);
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
            has_adaln_backing,
            has_ulysses_bufs,
            ulysses_num_steps: has_ulysses_bufs.then_some(num_steps),
            use_graphs: eff_use_graphs,
            activation_striping: eff_stripe,
            quant_policy: ctx.quant_policy().clone(),
            attn_policy: AttentionPolicyKey::from(ctx.attn_policy()),
            lora_ptr,
        };
        let cur_scratch_cap = ctx.scratch().capacity_bytes();
        let hit_pos = prev_warms.iter().position(|w| w.key == target_key);
        let hit_entry = if let Some(pos) = hit_pos {
            let is_valid = prev_warms[pos].captured_scratch_capacity == cur_scratch_cap
                && prev_warms[pos].graphs.is_enabled() == eff_use_graphs;
            if is_valid {
                Some(prev_warms.remove(pos))
            } else {
                if self.engine.is_cuda() {
                    let _ = self.engine.sync_compute();
                }
                let mut stale = prev_warms.remove(pos);
                stale.graphs.invalidate_all();
                drop(stale);
                None
            }
        } else {
            None
        };
        let warm = if let Some(mut cached) = hit_entry {
            self.ref2va_graph_cache_hits += 1;
            cached.refresh_rope(&ctx, plan, &cfg, rotary_dim)?;
            cached
        } else {
            self.ref2va_graph_cache_misses += 1;
            // Under tight VRAM on CUDA (< DUAL_REGIME_GRAPH_MIN_FREE_BYTES), evict inactive LRU
            // entries before allocating fresh persistent buffers; otherwise evict LRU at capacity.
            let free_vram = self.effective_free_vram_bytes();
            let retain_cap = if should_retain_dual_regime_graphs(self.engine.is_cuda(), free_vram) {
                H3_WARM_GRAPH_LRU_CAPACITY.saturating_sub(1)
            } else {
                0
            };
            while prev_warms.len() > retain_cap {
                if self.engine.is_cuda() {
                    let _ = self.engine.sync_compute();
                }
                let mut evicted = prev_warms.remove(0);
                evicted.graphs.invalidate_all();
                drop(evicted);
            }
            let base_ns = next_free_h3_base_slot_namespace(&prev_warms);
            Ref2VaWarmGraphState::allocate(
                &ctx,
                plan,
                &cfg,
                target_key,
                cur_scratch_cap,
                base_ns,
                h,
                heads,
                hd,
                rotary_dim,
            )?
        };
        let stats_before = warm.graphs.combined_stats();
        let mut warm_slot = Some(warm);

        let mut cond_video = upload_runs_f32(
            &ctx,
            plan.condition_video_slice(),
            &stage.cond_video_runs,
            stage.cond_video_len,
            v_dim,
        )?;
        let mut target_video = upload_runs_f32(
            &ctx,
            plan.target_video_slice(),
            &stage.target_video_runs,
            stage.target_video_len,
            v_dim,
        )?;
        let mut cond_audio = upload_runs_f32(
            &ctx,
            plan.condition_audio_slice(),
            &stage.cond_audio_runs,
            stage.cond_audio_len,
            a_dim,
        )?;
        let mut target_audio = upload_runs_f32(
            &ctx,
            plan.target_audio_slice(),
            &stage.target_audio_runs,
            stage.target_audio_len,
            a_dim,
        )?;

        let _plan_guard = self.engine.denoise_plan_guard();
        let active_yield_gate = cb.yield_gate().or_else(|| self.yield_gate.clone());
        let cancel_token = cb.cancel_token();
        let mut graph_rebuilds = 0usize;
        let mut per_step_ms = Vec::with_capacity(num_steps);
        let mut seq_len_per_step = Vec::with_capacity(num_steps);
        let mut unique_slots_per_step = Vec::with_capacity(num_steps);
        self.last_step_verifications.clear();

        let loop_res: strassen::Result<()> = (|| {
            let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());
            for step_idx in 0..num_steps {
                ctx.check_cancelled()?;
                let pre_step_rebuilds = graph_rebuilds;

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
                        eff_stripe =
                            self.effective_activation_striping(plan.total_tokens(), world_size);
                        let rebuild_use_graphs = self.use_graphs
                            && !eff_stripe.is_some_and(|sc| sc.host_stage_attn_out);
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
                            has_adaln_backing,
                            has_ulysses_bufs: rebuild_ulysses,
                            ulysses_num_steps: rebuild_ulysses.then_some(num_steps),
                            use_graphs: rebuild_use_graphs,
                            activation_striping: eff_stripe,
                            quant_policy: ctx.quant_policy().clone(),
                            attn_policy: AttentionPolicyKey::from(ctx.attn_policy()),
                            lora_ptr,
                        };
                        let rebuild_base_ns = if let Some(mut old_warm) = warm_slot.take() {
                            let ns = old_warm.graphs.base_slot_namespace();
                            if self.engine.is_cuda() {
                                let _ = self.engine.sync_compute();
                            }
                            old_warm.graphs.invalidate_all();
                            drop(old_warm);
                            ns
                        } else {
                            0
                        };
                        warm_slot = Some(Ref2VaWarmGraphState::allocate(
                            &ctx,
                            plan,
                            &cfg,
                            rebuild_key,
                            ctx.scratch().capacity_bytes(),
                            rebuild_base_ns,
                            h,
                            heads,
                            hd,
                            rotary_dim,
                        )?);
                        // Re-upload updated condition streams (dropped public video-ref rows are gone).
                        cond_video = upload_runs_f32(
                            &ctx,
                            plan.condition_video_slice(),
                            &stage.cond_video_runs,
                            stage.cond_video_len,
                            v_dim,
                        )?;
                        cond_audio = upload_runs_f32(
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
                                target_video = upload_runs_f32(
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
                                target_audio = upload_runs_f32(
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
                ctx.begin_schedule_step(step_idx as u64);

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

                // Use canonical fixed semantic role slots (`0=text/target_video`, `1=target_audio`,
                // `2=cond_video`, `3=cond_audio`) whenever `step_plan` matches them so Step 0
                // (where `t_video == t_audio == 0.0`) produces the EXACT same `segments` and
                // `geometry_hash` as Steps 1..N-1 — eliminating the 50-block Step 0 -> Step 1
                // `StepGraph` invalidation on every H3 run with bit-identical AdaLN modulation!
                let role_ts = [
                    t_video,
                    t_audio,
                    t_video.max(H3_KEYFRAME_NOISE_AUG),
                    1.0_f32,
                ];
                let use_canonical_slots = step_plan.slot_for(t_video).is_some()
                    && step_plan.slot_for(t_audio).is_some()
                    && stage.matches_canonical_role_timesteps(step_plan, &role_ts);
                let fallback_segments;
                let (segments_ref, norm_out_ts, slot_ts, v_slot, a_slot): (
                    &[PackedSegment],
                    &[f32],
                    &[f32],
                    usize,
                    usize,
                ) = if use_canonical_slots {
                    (
                        &stage.canonical_segments,
                        &role_ts[..2],
                        &role_ts[..],
                        0,
                        1,
                    )
                } else {
                    fallback_segments = build_step_segments(
                        step_plan,
                        &plan.token_tags,
                        stage.s_start,
                        stage.s_len,
                    );
                    let vs = step_plan.slot_for(t_video).ok_or_else(|| {
                        strassen::Error::Schedule(format!(
                            "t_video ({t_video}) missing from step {step_idx} unique_timesteps"
                        ))
                    })?;
                    let aslot = step_plan.slot_for(t_audio).ok_or_else(|| {
                        strassen::Error::Schedule(format!(
                            "t_audio ({t_audio}) missing from step {step_idx} unique_timesteps"
                        ))
                    })?;
                    (
                        &fallback_segments,
                        &step_plan.unique_timesteps,
                        &step_plan.unique_timesteps,
                        vs,
                        aslot,
                    )
                };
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
                    segments_ref,
                    sparse_regime,
                    dense_step,
                );

                let warm = warm_slot
                    .as_mut()
                    .expect("warm Ref2VaWarmGraphState always populated during step loop");
                let norm_out_mod = warm.norm_out_mod_backing.clone();
                let regime = H3GraphRegime::from_sparse_flag(sparse_regime);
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
                let step_rebuilt = graph_rebuilds > pre_step_rebuilds;
                let graph_already_captured = {
                    let g = warm.graphs.active_mut(regime);
                    g.is_enabled()
                        && g.state_of(0, 0) == Some(GraphState::Captured)
                        && g.geometry_of(0, 0) == Some(gh)
                };
                let should_verify =
                    (step_idx == 0 || step_idx == schedule.sol_dense_steps || step_rebuilt)
                        && (!graph_already_captured || self.step_verifier_override.is_some());
                let verifier_attached = if should_verify {
                    let built = self.build_ref2va_step_verifier(
                        &ctx,
                        &stage,
                        segments_ref,
                        eff_stripe,
                        step_idx,
                        num_steps,
                        global_seq,
                        protected_prefix,
                        schedule.sol_dense_steps,
                        has_adaln_backing,
                        warm.ulysses_bufs.is_some(),
                        refined_text_full.is_some(),
                        cond_video.is_some(),
                        target_video.is_some(),
                        cond_audio.is_some(),
                        target_audio.is_some(),
                        v_dt != 0.0,
                        a_dt != 0.0,
                    );
                    self.attach_built_step_verifier(&ctx, step_idx, built)?
                } else {
                    false
                };

                // 1-2. Populate precomputed AdaLN modulation buffers in-place (fixed VA) + pack
                //      text, locked cond video/audio, and live target video/audio into
                //      `packed_hidden`.
                {
                    #[cfg(feature = "cuda")]
                    let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                    if let (Some(backing), Some(host_bf16)) =
                        (&mut warm.adaln_block_backing, &mut warm.adaln_host_bf16)
                    {
                        let mut norm_out_active = norm_out_mod.narrow(0, 0, norm_out_ts.len())?;
                        if let Some(ref tbls) = self.adaln_tables {
                            populate_adaln_tables_for_step(
                                &ctx,
                                tbls,
                                norm_out_ts,
                                slot_ts,
                                segments_ref,
                                12,
                                cfg.num_layers,
                                h,
                                &mut norm_out_active,
                                backing,
                                host_bf16,
                            )?;
                        } else if let Some(ref pre) = precomputed_adaln {
                            pre.populate_step(
                                &ctx,
                                norm_out_ts,
                                slot_ts,
                                segments_ref,
                                12,
                                &mut norm_out_active,
                                backing,
                                host_bf16,
                            )?;
                        }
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
                                ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                                    let len = range.end - range.start;
                                    let src =
                                        cl.narrow(0, run.rank_buf_offset + range.start, len)?;
                                    let h_f32 = self.weights.pinned.proj_in.forward(cs, &src)?;
                                    let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                                    let mut dst = warm.packed_hidden.narrow(
                                        0,
                                        run.local_packed_offset + range.start,
                                        len,
                                    )?;
                                    copy_into(cs, &h_bf16, &mut dst)
                                })?;
                            }
                        }
                        if let Some(ref vl) = target_video {
                            for run in &stage.target_video_runs {
                                ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                                    let len = range.end - range.start;
                                    let src =
                                        vl.narrow(0, run.rank_buf_offset + range.start, len)?;
                                    let h_f32 = self.weights.pinned.proj_in.forward(cs, &src)?;
                                    let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                                    let mut dst = warm.packed_hidden.narrow(
                                        0,
                                        run.local_packed_offset + range.start,
                                        len,
                                    )?;
                                    copy_into(cs, &h_bf16, &mut dst)
                                })?;
                            }
                        }
                        if let Some(ref ca) = cond_audio {
                            for run in &stage.cond_audio_runs {
                                ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                                    let len = range.end - range.start;
                                    let src =
                                        ca.narrow(0, run.rank_buf_offset + range.start, len)?;
                                    let h_f32 =
                                        self.weights.pinned.audio_proj_in.forward(cs, &src)?;
                                    let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                                    let mut dst = warm.packed_hidden.narrow(
                                        0,
                                        run.local_packed_offset + range.start,
                                        len,
                                    )?;
                                    copy_into(cs, &h_bf16, &mut dst)
                                })?;
                            }
                        }
                        if let Some(ref al) = target_audio {
                            for run in &stage.target_audio_runs {
                                ctx.chunked(run.len, stage.eff_chunk, |cs, range| {
                                    let len = range.end - range.start;
                                    let src =
                                        al.narrow(0, run.rank_buf_offset + range.start, len)?;
                                    let h_f32 =
                                        self.weights.pinned.audio_proj_in.forward(cs, &src)?;
                                    let h_bf16 = to_dtype(cs, &h_f32, DType::Bf16)?;
                                    let mut dst = warm.packed_hidden.narrow(
                                        0,
                                        run.local_packed_offset + range.start,
                                        len,
                                    )?;
                                    copy_into(cs, &h_bf16, &mut dst)
                                })?;
                            }
                        }
                    }
                }

                // 3. Execute all 50 main DiT blocks via StreamedBlocks + dual-regime cached StepGraph + StepCtx::chunked!
                let free_vram = self.effective_free_vram_bytes();
                let allow_dual =
                    should_retain_dual_regime_graphs(self.engine.is_cuda(), free_vram);
                warm.graphs.prepare_for_regime(regime, allow_dual, || {
                    if self.engine.is_cuda() {
                        let _ = self.engine.sync_compute();
                    }
                });
                let mut active_hidden = warm.packed_hidden.narrow(0, 0, stage.s_len)?;
                let adaln_backing_ref = warm.adaln_block_backing.as_ref();
                let rope_local_ref = &warm.rope_local;
                let ulysses_bufs_ref = warm.ulysses_bufs.as_ref();
                if let Some(ub) = ulysses_bufs_ref {
                    ub.live_step.store(step_idx, Ordering::Release);
                }
                let active_graph = warm.graphs.active_mut(regime);
                let total_blocks = cfg.num_layers as usize;
                self.weights.blocks.for_each_with_geometry(
                    &mut ctx,
                    gh,
                    Some(active_graph),
                    |c, idx, blk| {
                        let adaln_row = match adaln_backing_ref {
                            Some(backing) => Some(backing.narrow(0, idx, 1)?.squeeze(0)?),
                            None => None,
                        };
                        let mut on_block = |progress: H3BlockProgress| {
                            cb.on_block_progress(progress);
                        };
                        blk.forward(
                            c,
                            idx,
                            total_blocks,
                            step_idx,
                            num_steps,
                            global_seq,
                            protected_prefix,
                            &mut active_hidden,
                            adaln_row.as_ref(),
                            rope_local_ref,
                            segments_ref,
                            stage.eff_chunk,
                            ulysses_bufs_ref,
                            eff_stripe,
                            Some(&mut on_block),
                        )
                    },
                )?;

                // 4. Hard-locked final `norm_out` + `proj_out` / `audio_proj_out` + Euler step:
                //    ONLY target video and target audio rows are updated; ALL condition rows stay frozen!
                {
                    #[cfg(feature = "cuda")]
                    let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                    let has_norm_out_mod = has_adaln_backing;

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
                                let pred_f32 = if let Some(ref heads) = self.pdd8_heads {
                                    heads
                                        .forward_video(cs, step_idx, &normed)
                                        .map_err(|e| strassen::Error::Kernel(e.to_string()))?
                                } else {
                                    let normed_f32 = to_dtype(cs, &normed, DType::F32)?;
                                    self.weights.pinned.proj_out.forward(cs, &normed_f32)?
                                };
                                let mut vl_sub = vl_run.narrow(0, range.start, len)?;
                                euler_step_in_place(cs, &mut vl_sub, &pred_f32, v_dt)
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
                                let pred_f32 = if let Some(ref heads) = self.pdd8_heads {
                                    heads
                                        .forward_audio(cs, step_idx, &normed)
                                        .map_err(|e| strassen::Error::Kernel(e.to_string()))?
                                } else {
                                    let normed_f32 = to_dtype(cs, &normed, DType::F32)?;
                                    self.weights.pinned.audio_proj_out.forward(cs, &normed_f32)?
                                };
                                let mut al_sub = al_run.narrow(0, range.start, len)?;
                                euler_step_in_place(cs, &mut al_sub, &pred_f32, a_dt)
                            })?;
                        }
                    }
                }

                self.engine.sync_compute()?;
                if ctx.scratch().cursor() != 0 {
                    let _ = ctx.detach_step_verifier();
                    return Err(strassen::Error::Schedule(format!(
                        "MiniMax-H3 Ref2VA scratch arena leaked {} bytes at end of step {step_idx}",
                        ctx.scratch().cursor()
                    )));
                }
                if verifier_attached {
                    self.finish_live_step_verification(&ctx, step_idx)?;
                }
                per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
                cb.on_progress(step_idx + 1, num_steps, f64::from(schedule.video.sigmas[step_idx]));
                if let Some(ref gate) = active_yield_gate
                    && step_idx + 1 < num_steps
                {
                    let next_is_regime_transition = step_idx + 1 == schedule.sol_dense_steps;
                    let allow_plan_activate =
                        !next_is_regime_transition && (!self.use_graphs || step_idx >= 1);
                    let engine = Arc::clone(&self.engine);
                    let loras = Arc::clone(ctx.loras());
                    gate.maybe_yield_at_step_boundary_with(
                        step_idx,
                        Some(&cancel_token),
                        &mut self.weights.blocks,
                        |blocks| {
                            engine.sync_compute()?;
                            blocks.deactivate_plan();
                            Ok(engine.reclaim_own_vmm_weights() as u64)
                        },
                        |blocks| blocks.resume_plan(&loras, allow_plan_activate),
                    )?;
                }
            }
            check_completed_steps(
                num_steps, &per_step_ms, &seq_len_per_step, &unique_slots_per_step,
            )
        })();

        if let Err(err) = loop_res {
            let _ = ctx.detach_step_verifier();
            if let Some(mut warm) = warm_slot.take() {
                if self.engine.is_cuda() {
                    let _ = self.engine.sync_compute();
                }
                warm.graphs.invalidate_all();
                drop(warm);
            }
            return Err(err);
        }

        let mut warm = warm_slot
            .take()
            .expect("warm Ref2VaWarmGraphState populated after loop");
        let stats_after = warm.graphs.combined_stats();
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
            None => ctx.from_host_f32(&[], [0, v_dim])?,
        };
        let out_a = match target_audio {
            Some(t) => t,
            None => ctx.from_host_f32(&[], [0, a_dim])?,
        };
        let out_cv = match cond_video {
            Some(t) => t,
            None => ctx.from_host_f32(&[], [0, v_dim])?,
        };
        let out_ca = match cond_audio {
            Some(t) => t,
            None => ctx.from_host_f32(&[], [0, a_dim])?,
        };
        let telemetry = ctx.telemetry();
        // Refresh `captured_scratch_capacity` after the loop so any cold Step-0 scratch auto-grow
        // matches `ctx.scratch().capacity_bytes()` on Request #2!
        warm.captured_scratch_capacity = ctx.scratch().capacity_bytes();
        self.cached_ctx = Some(ctx);
        if graph_rebuilds == 0 {
            prev_warms.push(warm);
        } else {
            if self.engine.is_cuda() {
                let _ = self.engine.sync_compute();
            }
            warm.graphs.invalidate_all();
            drop(warm);
        }
        self.warm_ref2va_graphs = prev_warms;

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

/// Require an observation for each completed step, including after a clip release.
/// Kernel memory admission and graph launch counting are separate concerns.
pub(crate) fn check_completed_steps(
    expected: usize,
    elapsed_ms: &[f64],
    sequence_lengths: &[usize],
    timestep_slots: &[usize],
) -> strassen::Result<()> {
    if expected == 0 || elapsed_ms.len() != expected || sequence_lengths.len() != expected
        || timestep_slots.len() != expected || sequence_lengths.contains(&0)
        || elapsed_ms.iter().any(|ms| !ms.is_finite() || *ms < 0.0)
        || timestep_slots.iter().any(|n| !(1..=4).contains(n))
    {
        return Err(strassen::Error::Schedule(format!(
            "invalid H3 step observations for {expected} evaluations: {} timings, {} lengths, {} slots",
            elapsed_ms.len(), sequence_lengths.len(), timestep_slots.len()
        )));
    }
    Ok(())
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

/// Declare a strict IEEE-754 FP32 non-quantizable [`Linear`] (`weight` + `bias` in `DType::F32`)
/// executing via `cuBLASLt` `CUBLAS_COMPUTE_32F` + `add_bias_f32` on CUDA and FP64-accumulated
/// FP32 on CPU (matching `image_h3.rs`).
fn load_linear_f32(
    g: &WeightLoader,
    name: &str,
    in_features: usize,
    out_features: usize,
) -> strassen::Result<Linear> {
    let sub = g.pp(name);
    let weight = sub.tensor_dtype("weight", [out_features, in_features], DType::F32)?;
    let bias = sub.tensor_dtype("bias", [out_features], DType::F32)?;
    Ok(Linear {
        weight,
        bias: Some(bias),
        in_features,
        out_features,
        quantizable: false,
        lora_target: name.to_owned(),
    })
}

fn upload_runs_f32(
    ctx: &StepCtx,
    stream_f32: &[f32],
    runs: &[PackedRun],
    total_rows: usize,
    row_width: usize,
) -> strassen::Result<Option<Tensor>> {
    if total_rows == 0 {
        return Ok(None);
    }
    let mut raw = Vec::with_capacity(total_rows * row_width);
    for run in runs {
        let src_start = run.modality_offset * row_width;
        let src_end = (run.modality_offset + run.len) * row_width;
        raw.extend_from_slice(&stream_f32[src_start..src_end]);
    }
    Ok(Some(ctx.from_host_f32(&raw, [total_rows, row_width])?))
}

/// All-gather a mid-loop denoised target stream (`target_video` or `target_audio`) across all
/// Ulysses ranks after `ClipRows::release()` shifts sequence partition boundaries, then narrow
/// out this rank's new owned [`PackedRun`] slices into a fresh persistent FP32 tensor.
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
            None => s.from_host_f32(&[], [0, row_width])?,
        };
        let full = s.all_gather_sequence_ragged_dim(&local_t, 0, prev_rank_counts)?;
        let out = if new_total_rows > 0 {
            let new_buf = s.alloc_persistent([new_total_rows, row_width], DType::F32)?;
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
    /// Fixed per-local-row semantic role slot (`0=text/target_video`, `1=target_audio`,
    /// `2=cond_video`, `3=cond_audio`) so Step 0 (`t_video == t_audio == 0.0`) shares identical
    /// segment layout & `StepGraph` geometry hash with Steps 1..N-1.
    role_slots: Vec<u8>,
    /// Pre-built step-invariant `PackedSegment`s indexed by `role_slots`.
    canonical_segments: Vec<PackedSegment>,
}

impl Ref2VaStageRuns {
    fn matches_canonical_role_timesteps(
        &self,
        step_plan: &StepTimestepPlan,
        role_ts: &[f32; 4],
    ) -> bool {
        if step_plan.timestep_indices.len() < self.s_start + self.s_len {
            return false;
        }
        for (r, &role) in self.role_slots.iter().enumerate() {
            let slot = step_plan.timestep_indices[self.s_start + r];
            let Some(&actual_t) = step_plan.unique_timesteps.get(slot) else {
                return false;
            };
            if canonical_f32_bits(actual_t) != canonical_f32_bits(role_ts[usize::from(role)]) {
                return false;
            }
        }
        true
    }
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

    let mut role_slots = vec![0u8; s_len];
    for run in &target_audio_runs {
        role_slots[run.local_packed_offset..run.local_packed_offset + run.len].fill(1);
    }
    for run in &cond_video_runs {
        role_slots[run.local_packed_offset..run.local_packed_offset + run.len].fill(2);
    }
    for run in &cond_audio_runs {
        role_slots[run.local_packed_offset..run.local_packed_offset + run.len].fill(3);
    }
    let mut canonical_segments: Vec<PackedSegment> = Vec::new();
    for (r, &role) in role_slots.iter().enumerate() {
        let t_slot = usize::from(role);
        let tag = plan.token_tags[s_start + r];
        if let Some(last) = canonical_segments.last_mut()
            && last.t_slot == t_slot
            && last.tag == tag
        {
            last.len += 1;
        } else {
            canonical_segments.push(PackedSegment {
                start: r,
                len: 1,
                t_slot,
                tag,
            });
        }
    }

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
        role_slots,
        canonical_segments,
    })
}

/// Allocate the smallest unused dual-regime `StepGraph` base slot namespace pair
/// `(2*k, 2*k + 1)` for `k in 0..H3_WARM_GRAPH_LRU_CAPACITY`.
fn next_free_h3_base_slot_namespace(warms: &[Ref2VaWarmGraphState]) -> u16 {
    for slot in 0..(H3_WARM_GRAPH_LRU_CAPACITY as u16) {
        let base = slot * 2;
        if !warms
            .iter()
            .any(|w| w.graphs.base_slot_namespace() == base)
        {
            return base;
        }
    }
    0
}

impl Ref2VaWarmGraphState {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        ctx: &StepCtx,
        plan: &Ref2VaPackedPlan,
        cfg: &MinimaxH3Config,
        key: Ref2VaWarmGraphKey,
        captured_scratch_capacity: usize,
        base_slot_namespace: u16,
        h: usize,
        heads: usize,
        hd: usize,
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
        let norm_out_mod_backing = ctx.alloc_persistent([4, 2 * h], DType::Bf16)?;
        let (adaln_block_backing, adaln_host_bf16) = if key.has_adaln_backing {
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
                live_step: Arc::new(AtomicUsize::new(0)),
            })
        } else {
            None
        };

        Ok(Self {
            graphs: H3RegimeStepGraphs::with_base_slot_namespace(
                key.use_graphs,
                base_slot_namespace,
            ),
            key,
            captured_scratch_capacity,
            packed_hidden,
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

// ============================================================================
// Benchmark & Parity Config, Helpers, HostTimeEmbedder, and CUDA Entry Point
// ============================================================================

pub fn summarize_bf16_bytes(raw: &[u8]) -> (Vec<f32>, TensorStats) {
    let values = bf16_bytes_to_f32(raw);
    let stats = summarize_f32(&values);
    (values, stats)
}

pub fn f32_bytes_to_bf16_bytes(raw_f32: &[u8]) -> Result<Vec<u8>> {
    convert_bytes_to_bf16("F32", raw_f32).map_err(|e| MinimaxH3Error::Config(e.to_string()))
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

#[cfg(test)]
mod tests {
    use strassen::SmArch;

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
    fn manifest_dry_run_packs_all_638_tensors_and_hoists_adaln_proj_out_of_streamed_blocks() {
        let model = MinimaxH3Model::fl2va();
        let manifest = model.manifest();
        assert_eq!(manifest.weights.len(), H3_CANONICAL_TENSOR_COUNT);
        assert_eq!(
            manifest.weights.iter().filter(|w| w.quantizable).count(),
            H3_QUANTIZABLE_LINEAR_COUNT
        );
        // 1 pinned_shared + 50 streamed blocks (attn/ffn) + 50 stage-only hoisted adaln_proj groups.
        assert_eq!(manifest.groups.len(), 1 + 50 + 50);
        for g in &manifest.groups {
            assert_eq!(g.aligned_bytes % 256, 0);
        }
        // Verify each of the 50 streamed main blocks declares ONLY `attn` and `ffn` sub-phases
        // and EXCLUDES `adaln_proj` (saving 26.0 GB of streamed BF16 weights).
        let main_blocks: Vec<_> = manifest
            .groups
            .iter()
            .filter(|g| g.kind == strassen::models::BlockGroupKind::StreamedBlock)
            .collect();
        assert_eq!(main_blocks.len(), 50);
        for b in &main_blocks {
            assert_eq!(b.sub_phases, vec!["attn", "ffn"]);
            assert!(
                !b.weights.iter().any(|k| k.contains("adaln_proj")),
                "streamed block {} must NOT contain adaln_proj weights",
                b.name
            );
            assert_eq!(b.weights.len(), 10);
        }
        // Verify the 50 hoisted `adaln_proj` groups are marked `stage_only = true` and excluded
        // from `manifest.pinned_bytes()`.
        let stage_adaln: Vec<_> = manifest
            .groups
            .iter()
            .filter(|g| g.stage_only)
            .collect();
        assert_eq!(stage_adaln.len(), 50);
        let total_adaln_bytes: u64 = stage_adaln.iter().map(|g| g.aligned_bytes).sum();
        // Exact BF16 size of 50 × (weight [96768, 2688] + bias [96768]): both tensors are exact
        // multiples of 256 B -> 50 × 520,418,304 = 26,020,915,200 B (26.02 GB / 24.23 GiB).
        let expected_adaln_bytes: u64 =
            50 * ((3 * 6 * 5376 * 2688 + 3 * 6 * 5376) * 2);
        assert_eq!(
            total_adaln_bytes, expected_adaln_bytes,
            "hoisted adaln_proj stage groups should account for exact 26.02 GB (24.23 GiB) BF16 ({expected_adaln_bytes} B), got {total_adaln_bytes} B"
        );
        assert!(
            manifest.pinned_bytes() < 2 * 1024 * 1024 * 1024,
            "stage-only adaln_proj must NOT inflate manifest.pinned_bytes() (got {} B)",
            manifest.pinned_bytes()
        );
        for (i, g) in stage_adaln.iter().enumerate() {
            assert_eq!(g.name, format!("transformer_blocks.{i}.adaln_proj"));
            assert_eq!(
                g.weights,
                vec![
                    format!("transformer_blocks.{i}.adaln_proj.linear.weight"),
                    format!("transformer_blocks.{i}.adaln_proj.linear.bias"),
                ]
            );
        }

        // Also verify `MinimaxH3Weights::load` streamed block manifests exclude `adaln_proj`
        // on both `Full` and `AdalnPruned` configs.
        let mut pruned_cfg = mini_h3_config();
        pruned_cfg.modulation = MinimaxH3Modulation::AdalnPruned;
        let pruned_loader = WeightLoader::manifest();
        let pruned_w = MinimaxH3Weights::load(&pruned_cfg, &pruned_loader).unwrap();
        assert!(pruned_w.adaln_projs.is_none());
        for bm in pruned_w.blocks.block_manifests() {
            assert!(!bm.weights.iter().any(|k| k.contains("adaln_proj")));
        }
    }

    #[test]
    fn hoisted_adaln_precompute_matches_explicit_adaln_tables_bit_exact() {
        use crate::pdd::{AdalnPrunedHostTables, AdalnTableLayout};
        use strassen::model::NoopCallbacks;

        let cfg = mini_h3_config();
        let h = cfg.hidden_size as usize;
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
        let weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();
        for bm in weights.blocks.block_manifests() {
            assert!(!bm.weights.iter().any(|k| k.contains("adaln_proj")));
        }

        let geom = H3SequenceGeometry::build(64, 64, 22, 4, Vec::new()).unwrap();
        let schedule = H3DualSchedule::build(2, false).unwrap();
        let v_elems = geom.target_video_tokens * cfg.video_patch_dim() as usize;
        let a_elems = geom.audio_tokens * cfg.audio_in_channels as usize;
        let p_elems = geom.text_tokens * cfg.text_dim as usize;
        let v_in = deterministic_bf16_vec(101, v_elems, 0.5);
        let a_in = deterministic_bf16_vec(202, a_elems, 0.5);
        let p_in = deterministic_bf16_vec(303, p_elems, 0.25);

        // 1. Run `Full` pipeline via hoisted pre-denoise `adaln_proj` precompute (`adaln_tables = None`).
        let mut pipe_hoisted = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, false);
        let mut cb = NoopCallbacks::new();
        let (v_hoisted, a_hoisted, _, _, _) = pipe_hoisted
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                None,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let v_hoisted_bytes = v_hoisted.to_host_bytes(&dl_ctx).unwrap();
        let a_hoisted_bytes = a_hoisted.to_host_bytes(&dl_ctx).unwrap();

        // 2. Build an `AdalnPrunedHostTables` from the exact same `Full` weights and run an
        //    `AdalnPruned` pipeline (which has `adaln_projs == None`) with those tables attached.
        let mut req_t = Vec::new();
        let mut req_pairs = Vec::new();
        for step_idx in 0..schedule.num_evaluations() {
            let tv = schedule.video.timesteps[step_idx];
            let ta = schedule.audio.timesteps[step_idx];
            req_t.push(tv);
            req_t.push(ta);
            req_pairs.push((tv, H3_VIDEO_TAG));
            req_pairs.push((tv, H3_TEXT_TAG));
            req_pairs.push((ta, H3_AUDIO_TAG));
        }
        let pre = PrecomputedAdalnHostBf16::compute(
            &dl_ctx,
            &pipe_hoisted.weights,
            &req_t,
            &req_pairs,
        )
        .unwrap();
        let mut unique_t = vec![0.0_f32; pre.timestep_to_idx.len()];
        for (&bits, &idx) in &pre.timestep_to_idx {
            unique_t[idx] = f32::from_bits(bits);
        }
        let mut block_keys = vec![(0usize, 0u8); pre.pair_to_row.len()];
        for (&pair, &row) in &pre.pair_to_row {
            block_keys[row] = pair;
        }
        let layout = AdalnTableLayout::new(unique_t, block_keys).unwrap();
        let tables = Arc::new(AdalnPrunedHostTables {
            layout,
            hidden_size: h,
            block_tables: pre
                .block_rows_bf16
                .iter()
                .map(|b| bf16_bytes_to_f32(b))
                .collect(),
            norm_out_table: bf16_bytes_to_f32(&pre.norm_out_bf16),
        });

        let mut pruned_cfg = cfg.clone();
        pruned_cfg.modulation = MinimaxH3Modulation::AdalnPruned;
        let engine_pruned = Engine::cpu(SmArch::Sm89);
        let pruned_loader =
            WeightLoader::synthetic_on(Arc::clone(&engine_pruned), QuantLane::Bf16, 77);
        let pruned_weights = MinimaxH3Weights::load(&pruned_cfg, &pruned_loader).unwrap();
        let mut pipe_table =
            MinimaxH3Pipeline::new(Arc::clone(&engine_pruned), pruned_weights, false)
                .with_adaln_tables(Arc::clone(&tables));
        let (v_table, a_table, _, _, _) = pipe_table
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                None,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        let dl_ctx_pruned = StepCtx::with_engine(Arc::clone(&engine_pruned), 4096).unwrap();
        assert_eq!(
            v_hoisted_bytes,
            v_table.to_host_bytes(&dl_ctx_pruned).unwrap(),
            "hoisted adaln_proj precompute must produce bit-identical video latents"
        );
        assert_eq!(
            a_hoisted_bytes,
            a_table.to_host_bytes(&dl_ctx_pruned).unwrap(),
            "hoisted adaln_proj precompute must produce bit-identical audio latents"
        );

        // 3. Attaching `adaln_tables` onto a `Full` pipeline MUST use the attached tables directly
        //    (never running or overwriting with `adaln_projs` or `norm_out_linear`)!
        let mut zero_tables = (*tables).clone();
        for bt in &mut zero_tables.block_tables {
            bt.fill(0.0);
        }
        zero_tables.norm_out_table.fill(0.0);
        pipe_hoisted.set_adaln_tables(Some(Arc::new(zero_tables)));
        let (v_override, _, _, _, _) = pipe_hoisted
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                None,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        assert_ne!(
            v_hoisted_bytes,
            v_override.to_host_bytes(&dl_ctx).unwrap(),
            "attached adaln_tables on a Full pipeline must take precedence over adaln_projs"
        );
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

        // On Sm90 (H100), native Hopper WGMMA `BlockSparseInt8Fp8Wgmma` engages at `seq >= 16_384`
        // (`H3_DATACENTER_MIN_SOL_SEQ_LEN`): short sequences (`< 16_384`) stay on dense
        // `Cudnn` BF16 (one StepGraph hash), while 5s–15s clips (`33k–99k`) invalidate StepGraph
        // at the Step 3 (dense `Cudnn`) -> Step 4 (sparse `BlockSparseInt8Fp8Wgmma`) boundary.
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
                "H100 native BlockSparseInt8Fp8Wgmma at seq={seq_len} must invalidate StepGraph at dense -> sparse boundary"
            );
        }
        let h100_pinned = h100_policy
            .with_validated_backend(AttentionBackend::BlockSparseInt8Fp8Wgmma, SmArch::Sm90)
            .unwrap();
        assert_ne!(
            h100_gh(&h100_pinned, 8_192, 3),
            h100_gh(&h100_pinned, 8_192, 4),
            "H100 explicitly Sol-pinned clip must invalidate StepGraph at dense -> Sol boundary even below 16k"
        );

        // Swapped `t_slot` assignments, changed `protected_prefix`, and toggled `explicit_backend`
        // must all invalidate their respective geometry/policy keys.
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
        assert_ne!(
            ref2va_step_geometry_hash(50, 50, 16, 50, 1, 4, 22, &segs_before, 0, 1),
            ref2va_step_geometry_hash(50, 50, 16, 50, 1, 4, 22, &segs_swapped, 0, 1),
        );
        let segs_pref = [PackedSegment { start: 0, len: 64, t_slot: 0, tag: H3_VIDEO_TAG }];
        assert_ne!(
            ref2va_step_geometry_hash(64, 64, 3072, 64, 1, 4, 16, &segs_pref, 1, 0),
            ref2va_step_geometry_hash(64, 64, 3072, 64, 1, 4, 24, &segs_pref, 1, 0),
        );
        let mut ap_auto = AttentionPolicy::auto();
        ap_auto.explicit_backend = false;
        let mut ap_explicit = ap_auto.clone();
        ap_explicit.explicit_backend = true;
        assert_ne!(
            AttentionPolicyKey::from(&ap_auto),
            AttentionPolicyKey::from(&ap_explicit),
        );
    }

    #[test]
    fn set_loras_noop_when_empty_preserves_cached_ctx() {
        let engine = Engine::cpu(SmArch::Sm89);
        let cfg = mini_h3_config();
        let mut pipe =
            MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg, QuantLane::Bf16, 42, false)
                .unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
        pipe.cached_ctx = Some(ctx);

        // Clearing an already-empty LoRA set (None -> None, None -> Some(empty), Some(empty) -> None)
        // must be a no-op that preserves `cached_ctx`.
        pipe.set_loras(None);
        assert!(pipe.cached_ctx.is_some());
        pipe.set_loras(Some(LoraSet::empty_arc()));
        assert!(pipe.cached_ctx.is_some());
        pipe.set_loras(None);
        assert!(pipe.cached_ctx.is_some());

        // `set_adaln_tables(None)` on already-None tables is also a no-op.
        pipe.set_adaln_tables(None);
        assert!(pipe.cached_ctx.is_some());
    }

    #[test]
    fn dual_regime_warm_graph_slots_preserve_dense_and_sparse_across_runs_and_evict_under_pressure() {
        use strassen::graph::GraphKey;

        // 1. Headroom policy: CPU always allows dual slots; CUDA requires >= 1 GiB free VRAM.
        assert!(should_retain_dual_regime_graphs(false, None));
        assert!(should_retain_dual_regime_graphs(false, Some(0)));
        assert!(should_retain_dual_regime_graphs(
            true,
            Some(DUAL_REGIME_GRAPH_MIN_FREE_BYTES)
        ));
        assert!(should_retain_dual_regime_graphs(
            true,
            Some(8 * DUAL_REGIME_GRAPH_MIN_FREE_BYTES)
        ));
        assert!(!should_retain_dual_regime_graphs(
            true,
            Some(DUAL_REGIME_GRAPH_MIN_FREE_BYTES - 1)
        ));
        assert!(!should_retain_dual_regime_graphs(true, None));

        let engine = Engine::cpu(SmArch::Sm90);
        let mut ctx = StepCtx::with_engine(engine, 1024 * 1024).unwrap();
        let mut graphs = H3RegimeStepGraphs::new(true);
        let num_blocks = 4usize;
        let dense_gh = 0x1111_u64;
        let sparse_gh = 0x2222_u64;

        let run_regime_step = |graphs: &mut H3RegimeStepGraphs,
                                   ctx: &mut StepCtx,
                                   regime: H3GraphRegime,
                                   gh: u64,
                                   allow_dual: bool,
                                   syncs: &mut usize| {
            ctx.begin_step();
            graphs.prepare_for_regime(regime, allow_dual, || *syncs += 1);
            let active = graphs.active_mut(regime);
            for blk in 0..num_blocks {
                let _ = active
                    .run(ctx, GraphKey::new(blk, 0, gh), |_c| Ok(()))
                    .unwrap();
            }
        };

        let mut syncs = 0usize;
        // Run 1: 4 dense steps (0..4) followed by 4 sparse steps (4..8) with ample headroom.
        for _ in 0..4 {
            run_regime_step(&mut graphs, &mut ctx, H3GraphRegime::Dense, dense_gh, true, &mut syncs);
        }
        assert!(!graphs.has_sparse_slot());
        for _ in 0..4 {
            run_regime_step(&mut graphs, &mut ctx, H3GraphRegime::Sparse, sparse_gh, true, &mut syncs);
        }
        assert!(graphs.has_sparse_slot());
        assert_eq!(graphs.dense.slot_namespace(), 0);
        assert_eq!(graphs.sparse.as_ref().unwrap().slot_namespace(), 1);
        let st1 = graphs.combined_stats();
        assert_eq!(st1.warmups, (2 * num_blocks) as u64);
        assert_eq!(st1.captures, (2 * num_blocks) as u64);
        assert_eq!(st1.replays, (4 * num_blocks) as u64);
        assert_eq!(
            st1.invalidations, 0,
            "switching dense -> sparse with headroom must NOT invalidate dense graphs"
        );

        // Run 2 (follow-up warm run!): BOTH dense (0..4) and sparse (4..8) replay from step 0 with
        // ZERO warmups, ZERO captures, and ZERO invalidations!
        for _ in 0..4 {
            run_regime_step(&mut graphs, &mut ctx, H3GraphRegime::Dense, dense_gh, true, &mut syncs);
        }
        for _ in 0..4 {
            run_regime_step(&mut graphs, &mut ctx, H3GraphRegime::Sparse, sparse_gh, true, &mut syncs);
        }
        let st2 = graphs.combined_stats();
        assert_eq!(st2.warmups, st1.warmups, "Run 2 must have 0 warmups");
        assert_eq!(st2.captures, st1.captures, "Run 2 must have 0 captures");
        assert_eq!(st2.invalidations, 0, "Run 2 must have 0 invalidations");
        assert_eq!(
            st2.replays - st1.replays,
            (8 * num_blocks) as u64,
            "Run 2 must replay all 8 steps across both dense and sparse regimes"
        );
        assert_eq!(syncs, 0);

        // Memory pressure arriving on Run 3 cleanly drops the inactive sparse slot before dense.
        run_regime_step(&mut graphs, &mut ctx, H3GraphRegime::Dense, dense_gh, false, &mut syncs);
        assert!(!graphs.has_sparse_slot());
        assert_eq!(syncs, 1);

        // Tight-VRAM single-slot fallback when entering sparse with `!allow_dual`: never allocates
        // a second sparse slot.
        run_regime_step(&mut graphs, &mut ctx, H3GraphRegime::Sparse, sparse_gh, false, &mut syncs);
        assert!(!graphs.has_sparse_slot());
    }

    #[test]
    fn canonical_role_slots_eliminate_step0_to_step1_graph_invalidation() {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = mini_h3_config();
        let text_tags = vec![H3_TEXT_TAG; 4];
        let mut plan = Ref2VaPackedPlan::build(
            &text_tags,
            &[],
            32,
            32,
            22,
            [1, 2, 2],
            cfg.video_patch_dim() as usize,
            cfg.audio_in_channels as usize,
        )
        .unwrap();
        let schedule = H3DualSchedule::pdd8_turbo().unwrap();
        plan.build_timestep_plan(&schedule).unwrap();

        // Step 0 has t_video == t_audio == 0.0 -> only 1 deduplicated timestep, whereas Step 1 has 2.
        assert_eq!(plan.row_timestep_plan[0].unique_timesteps.len(), 1);
        assert_eq!(plan.row_timestep_plan[1].unique_timesteps.len(), 2);

        let stage = build_ref2va_runs(
            &engine,
            &plan,
            None,
            1,
            0,
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
        )
        .unwrap();

        for step_idx in 0..schedule.num_evaluations() {
            let tv = schedule.video.timesteps[step_idx];
            let ta = schedule.audio.timesteps[step_idx];
            let role_ts = [tv, ta, tv.max(H3_KEYFRAME_NOISE_AUG), 1.0_f32];
            assert!(
                stage.matches_canonical_role_timesteps(&plan.row_timestep_plan[step_idx], &role_ts),
                "step {step_idx} must match canonical semantic role slots"
            );
        }

        // Dense steps 0..4 share one canonical segment layout -> identical geometry hash!
        let gh0 = ref2va_step_geometry_hash(
            plan.total_tokens(),
            stage.s_len,
            cfg.hidden_size as usize,
            stage.eff_chunk,
            1,
            4,
            plan.protected_prefix(),
            &stage.canonical_segments,
            0,
            1,
        );
        let gh1 = ref2va_step_geometry_hash(
            plan.total_tokens(),
            stage.s_len,
            cfg.hidden_size as usize,
            stage.eff_chunk,
            1,
            4,
            plan.protected_prefix(),
            &stage.canonical_segments,
            0,
            1,
        );
        assert_eq!(gh0, gh1);
        assert_eq!(stage.canonical_segments.len(), 3);
        assert_eq!(stage.canonical_segments[0].t_slot, 0); // text
        assert_eq!(stage.canonical_segments[1].t_slot, 1); // audio (fixed slot 1 on step 0 too!)
        assert_eq!(stage.canonical_segments[2].t_slot, 0); // target video
    }

    #[test]
    fn with_cached_ctx_mut_borrows_and_restores_policies_and_loras() {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = mini_h3_config();
        let mut pipe =
            MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg, QuantLane::Bf16, 42, true)
                .unwrap();
        assert_eq!(pipe.cached_scratch_capacity_bytes(), 0);
        assert!(pipe.with_cached_ctx_mut(|_| Ok(())).is_none());

        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
        let orig_quant = QuantPolicy::force_bf16();
        let orig_attn = AttentionPolicy::auto();
        ctx.replace_quant_policy(orig_quant.clone());
        ctx.replace_attn_policy(orig_attn.clone());
        pipe.cached_ctx = Some(ctx);
        assert!(pipe.cached_scratch_capacity_bytes() >= 64 * 1024);

        let borrowed_ok = pipe
            .with_cached_ctx_mut(|c| {
                assert!(c.loras().is_empty());
                c.replace_quant_policy(QuantPolicy::auto());
                Ok(c.scratch().capacity_bytes())
            })
            .expect("cached_ctx must be borrowable")
            .unwrap();
        assert!(borrowed_ok >= 64 * 1024);
        assert_eq!(pipe.cached_ctx.as_ref().unwrap().quant_policy(), &orig_quant);
        assert_eq!(pipe.cached_ctx.as_ref().unwrap().attn_policy(), &orig_attn);
    }

    #[test]
    fn denoise_step_yield_gate_preserves_bit_identical_output_and_cancels_cleanly() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use strassen::model::NoopCallbacks;
        use strassen::yield_gate::{StepYieldGate, YieldWaitOutcome};

        let cfg = mini_h3_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 99);
        let weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();

        let geom = H3SequenceGeometry::build(64, 64, 22, 4, Vec::new()).unwrap();
        let schedule = H3DualSchedule::build(3, false).unwrap();
        let v_elems = geom.target_video_tokens * cfg.video_patch_dim() as usize;
        let a_elems = geom.audio_tokens * cfg.audio_in_channels as usize;
        let p_elems = geom.text_tokens * cfg.text_dim as usize;
        let v_in = deterministic_bf16_vec(111, v_elems, 0.5);
        let a_in = deterministic_bf16_vec(222, a_elems, 0.5);
        let p_in = deterministic_bf16_vec(333, p_elems, 0.25);

        // 1. Baseline unpreempted run.
        let mut pipe = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, false);
        let mut noop = NoopCallbacks::new();
        let (v_base, a_base, _, _, _) = pipe
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                None,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &mut noop,
            )
            .unwrap();
        let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let v_base_bytes = v_base.to_host_bytes(&dl_ctx).unwrap();
        let a_base_bytes = a_base.to_host_bytes(&dl_ctx).unwrap();

        struct YieldTriggerCallbacks {
            gate: Arc<StepYieldGate>,
            cancel: Arc<AtomicBool>,
            cancel_while_yielded: bool,
            steps_seen: Arc<AtomicUsize>,
            waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>>,
        }

        impl RunCallbacks for YieldTriggerCallbacks {
            fn on_progress(&mut self, step: usize, _total_steps: usize, _sigma: f64) {
                self.steps_seen.fetch_add(1, Ordering::Relaxed);
                if step == 1 {
                    let handle = self.gate.request_yield();
                    let gate = Arc::clone(&self.gate);
                    let cancel = Arc::clone(&self.cancel);
                    let do_cancel = self.cancel_while_yielded;
                    self.waiter = Some(std::thread::spawn(move || {
                        let outcome = handle.wait_until_yielded();
                        if do_cancel {
                            cancel.store(true, Ordering::Release);
                            gate.cancel();
                        }
                        handle.release_yield();
                        outcome
                    }));
                }
            }

            fn cancel_token(&self) -> Arc<AtomicBool> {
                Arc::clone(&self.cancel)
            }
        }

        // 2. Preempted run between step 0 and step 1 must produce bit-identical latents.
        let gate = StepYieldGate::new_arc();
        pipe.set_yield_gate(Some(Arc::clone(&gate)));
        let steps_seen = Arc::new(AtomicUsize::new(0));
        let mut cb_yield = YieldTriggerCallbacks {
            gate: Arc::clone(&gate),
            cancel: Arc::new(AtomicBool::new(false)),
            cancel_while_yielded: false,
            steps_seen: Arc::clone(&steps_seen),
            waiter: None,
        };
        let (v_yielded, a_yielded, _, _, _) = pipe
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                None,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &mut cb_yield,
            )
            .unwrap();
        let outcome = cb_yield
            .waiter
            .take()
            .expect("step 1 must spawn yield waiter")
            .join()
            .unwrap();
        assert_eq!(
            outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 0,
            }
        );
        assert_eq!(steps_seen.load(Ordering::Relaxed), 3);
        assert_eq!(gate.stats().yield_count, 1);
        assert_eq!(v_yielded.to_host_bytes(&dl_ctx).unwrap(), v_base_bytes);
        assert_eq!(a_yielded.to_host_bytes(&dl_ctx).unwrap(), a_base_bytes);

        // 3. Cancellation while yielded returns `Error::Cancelled` without running steps 2..3.
        let cancel_gate = StepYieldGate::new_arc();
        pipe.set_yield_gate(Some(Arc::clone(&cancel_gate)));
        let cancel_steps = Arc::new(AtomicUsize::new(0));
        let mut cb_cancel = YieldTriggerCallbacks {
            gate: Arc::clone(&cancel_gate),
            cancel: Arc::new(AtomicBool::new(false)),
            cancel_while_yielded: true,
            steps_seen: Arc::clone(&cancel_steps),
            waiter: None,
        };
        let res = pipe.denoise(
            &geom,
            &schedule,
            &v_in,
            &a_in,
            &p_in,
            None,
            QuantPolicy::force_bf16(),
            AttentionPolicy::auto(),
            &mut cb_cancel,
        );
        assert!(matches!(res, Err(strassen::Error::Cancelled)));
        let cancel_outcome = cb_cancel
            .waiter
            .take()
            .expect("step 1 must spawn cancel waiter")
            .join()
            .unwrap();
        assert_eq!(
            cancel_outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 0,
            }
        );
        assert_eq!(cancel_steps.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn striped_low_vram_dit_matches_full_sequence_within_1e4_across_head_groups_and_chunks() {
        use strassen::model::NoopCallbacks;

        let mut cfg = mini_h3_config();
        // Use 6 heads so we test exact divisors (h_g = 2, h_g = 1) AND a non-divisor (h_g = 4)!
        cfg.num_attention_heads = 6;
        cfg.attention_head_dim = 16;
        cfg.hidden_size = 64;
        cfg.ffn_dim = 128;
        cfg.num_layers = 2;

        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 408);
        let weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();

        // Include first+last keyframes so ALL 4 modality segments (`text | cond_video | audio | target_video`)
        // with distinct AdaLN `(t_slot, tag)` modulation rows are exercised across chunk boundaries!
        let geom = H3SequenceGeometry::build(
            64,
            64,
            22,
            7,
            vec![KeyframeAnchor::First, KeyframeAnchor::Last],
        )
        .unwrap();
        let schedule = H3DualSchedule::build(2, false).unwrap();
        let v_elems = geom.target_video_tokens * cfg.video_patch_dim() as usize;
        let c_elems = geom.condition_video_tokens * cfg.video_patch_dim() as usize;
        let a_elems = geom.audio_tokens * cfg.audio_in_channels as usize;
        let p_elems = geom.text_tokens * cfg.text_dim as usize;

        let v_in = deterministic_bf16_vec(101, v_elems, 0.4);
        let c_in = deterministic_bf16_vec(202, c_elems, 0.4);
        let a_in = deterministic_bf16_vec(303, a_elems, 0.4);
        let p_in = deterministic_bf16_vec(404, p_elems, 0.25);

        let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();

        // 1. Full-sequence baseline (no striping).
        let mut pipe_full = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, false);
        let mut cb = NoopCallbacks::new();
        let (v_full, a_full, _, _, _) = pipe_full
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                Some(&c_in),
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        let v_full_f32 = dl_ctx.to_host_f32(&v_full).unwrap();
        let a_full_f32 = dl_ctx.to_host_f32(&a_full).unwrap();
        assert!(v_full_f32.iter().all(|v| v.is_finite()));
        assert!(a_full_f32.iter().all(|v| v.is_finite()));

        // 2. Compare multiple algorithmic striping configurations (host-staged AND device-staged,
        //    head groups of 2, 4 [non-divisor], and 1, with odd query/FFN chunks cutting across
        //    segment boundaries!) against the full-sequence reference.
        let configs = [
            H3ActivationStripeConfig {
                query_chunk_tokens: 13,
                head_group_size: 2,
                ffn_chunk_tokens: 11,
                host_stage_attn_out: true,
            },
            H3ActivationStripeConfig {
                query_chunk_tokens: 9,
                head_group_size: 4,
                ffn_chunk_tokens: 7,
                host_stage_attn_out: true,
            },
            H3ActivationStripeConfig {
                query_chunk_tokens: 17,
                head_group_size: 1,
                ffn_chunk_tokens: 15,
                host_stage_attn_out: false,
            },
        ];

        for sc in configs {
            pipe_full.set_activation_striping(Some(sc));
            let (v_s, a_s, _, _, _) = pipe_full
                .denoise(
                    &geom,
                    &schedule,
                    &v_in,
                    &a_in,
                    &p_in,
                    Some(&c_in),
                    QuantPolicy::force_bf16(),
                    AttentionPolicy::auto(),
                    &mut cb,
                )
                .unwrap();
            let v_s_f32 = dl_ctx.to_host_f32(&v_s).unwrap();
            let a_s_f32 = dl_ctx.to_host_f32(&a_s).unwrap();
            assert_eq!(v_s_f32.len(), v_full_f32.len());
            assert_eq!(a_s_f32.len(), a_full_f32.len());

            let max_v_diff = v_full_f32
                .iter()
                .zip(v_s_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_a_diff = a_full_f32
                .iter()
                .zip(a_s_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_v_diff <= 1e-4,
                "striped video parity exceeded 1e-4 for {sc:?}: max_v_diff={max_v_diff}"
            );
            assert!(
                max_a_diff <= 1e-4,
                "striped audio parity exceeded 1e-4 for {sc:?}: max_a_diff={max_a_diff}"
            );
        }
    }

    #[test]
    fn forward_striped_invokes_per_block_progress_heartbeat_across_all_blocks() {
        use std::sync::atomic::AtomicBool;

        struct RecordingH3Callbacks {
            cancel: Arc<AtomicBool>,
            step_events: Vec<(usize, usize)>,
            block_events: Vec<H3BlockProgress>,
        }

        impl RunCallbacks for RecordingH3Callbacks {
            fn on_progress(&mut self, step: usize, total_steps: usize, _sigma: f64) {
                self.step_events.push((step, total_steps));
            }

            fn cancel_token(&self) -> Arc<AtomicBool> {
                Arc::clone(&self.cancel)
            }
        }

        impl H3ProgressCallback for RecordingH3Callbacks {
            fn on_block_progress(&mut self, progress: H3BlockProgress) {
                self.block_events.push(progress);
            }
        }

        let mut cfg = mini_h3_config();
        cfg.num_layers = 3;
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 404);
        let weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();
        let geom = H3SequenceGeometry::build(64, 64, 22, 4, Vec::new()).unwrap();
        let schedule = H3DualSchedule::build(2, false).unwrap();
        let v_in =
            deterministic_bf16_vec(11, geom.target_video_tokens * cfg.video_patch_dim() as usize, 0.3);
        let a_in =
            deterministic_bf16_vec(22, geom.audio_tokens * cfg.audio_in_channels as usize, 0.3);
        let p_in = deterministic_bf16_vec(33, geom.text_tokens * cfg.text_dim as usize, 0.25);

        let mut pipe = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, false)
            .with_activation_striping(Some(H3ActivationStripeConfig {
                query_chunk_tokens: 13,
                head_group_size: 2,
                ffn_chunk_tokens: 11,
                host_stage_attn_out: true,
            }));
        let mut cb = RecordingH3Callbacks {
            cancel: Arc::new(AtomicBool::new(false)),
            step_events: Vec::new(),
            block_events: Vec::new(),
        };
        pipe.denoise_with_progress(
            &geom,
            &schedule,
            &v_in,
            &a_in,
            &p_in,
            None,
            QuantPolicy::force_bf16(),
            AttentionPolicy::auto(),
            &mut cb,
        )
        .unwrap();

        assert_eq!(cb.step_events, vec![(1, 2), (2, 2)]);
        let expected_blocks = vec![
            H3BlockProgress { step_idx: 0, total_steps: 2, block_idx: 0, total_blocks: 3 },
            H3BlockProgress { step_idx: 0, total_steps: 2, block_idx: 1, total_blocks: 3 },
            H3BlockProgress { step_idx: 0, total_steps: 2, block_idx: 2, total_blocks: 3 },
            H3BlockProgress { step_idx: 1, total_steps: 2, block_idx: 0, total_blocks: 3 },
            H3BlockProgress { step_idx: 1, total_steps: 2, block_idx: 1, total_blocks: 3 },
            H3BlockProgress { step_idx: 1, total_steps: 2, block_idx: 2, total_blocks: 3 },
        ];
        assert_eq!(cb.block_events, expected_blocks);

        // Non-striped execution must not emit striped per-block heartbeats.
        pipe.set_activation_striping(None);
        let mut cb_full = RecordingH3Callbacks {
            cancel: Arc::new(AtomicBool::new(false)),
            step_events: Vec::new(),
            block_events: Vec::new(),
        };
        pipe.denoise_with_progress(
            &geom,
            &schedule,
            &v_in,
            &a_in,
            &p_in,
            None,
            QuantPolicy::force_bf16(),
            AttentionPolicy::auto(),
            &mut cb_full,
        )
        .unwrap();
        assert_eq!(cb_full.step_events, vec![(1, 2), (2, 2)]);
        assert!(cb_full.block_events.is_empty());
    }

    #[test]
    fn striped_sparse_attention_matches_full_sequence_across_3_blocks_and_differs_from_dense() {
        use strassen::adapter::AttentionBackend;
        use strassen::model::NoopCallbacks;

        let mut cfg = mini_h3_config();
        // 3 blocks: blocks 0 and 1 are always dense (`is_dense_layer = idx <= 1`), while block 2
        // MUST execute Sol block-sparse attention on sparse steps in BOTH full and striped paths!
        cfg.num_attention_heads = 6;
        cfg.attention_head_dim = 16;
        cfg.hidden_size = 64;
        cfg.ffn_dim = 128;
        cfg.num_layers = 3;

        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 409);
        let weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();

        // Build >= 100 tokens with `< 29%` protected prefix (`text + audio` = 22 / 118 = 18.6%)
        // so `AttentionPolicy::is_prefix_heavy` is FALSE and Sol block-sparse attention with
        // `sol_block_size = 8` creates >= 14 Sol blocks, genuinely approximating non-near-diagonal
        // blocks (`|qb - j| > 1`) on block 2!
        let geom = H3SequenceGeometry::build(256, 192, 5, 4, Vec::new()).unwrap();
        assert!(
            geom.total_tokens >= 96,
            "expected >= 96 tokens for multi-block Sol sparse test, got {}",
            geom.total_tokens
        );
        let schedule = H3DualSchedule::build(2, false).unwrap();
        let v_elems = geom.target_video_tokens * cfg.video_patch_dim() as usize;
        let a_elems = geom.audio_tokens * cfg.audio_in_channels as usize;
        let p_elems = geom.text_tokens * cfg.text_dim as usize;

        let v_in = deterministic_bf16_vec(501, v_elems, 0.8);
        let a_in = deterministic_bf16_vec(502, a_elems, 0.8);
        let p_in = deterministic_bf16_vec(503, p_elems, 0.5);

        // Configure Sol block-sparse policy with `min_seq_len = 64` (strictly greater than
        // striped `query_chunk_tokens = 13` so any regression back to `s_q.min(s_k)` or
        // hardcoded `.with_dense_layer(true)` immediately fails parity!).
        let mut sparse_policy = AttentionPolicy::auto();
        sparse_policy.backend = AttentionBackend::BlockSparseInt8Mma;
        sparse_policy.explicit_backend = true;
        sparse_policy.min_seq_len = 64;
        sparse_policy.dense_first_steps = 1;
        sparse_policy.dense_last_steps = 0;
        sparse_policy.sol_block_size = 8;
        sparse_policy.tau = 1.5;
        assert!(
            sparse_policy.is_sparse_call(2, 1, 2, geom.total_tokens, geom.protected_prefix, false),
            "block 2 step 1 must qualify for Sol block-sparse attention (total={}, prefix={})",
            geom.total_tokens,
            geom.protected_prefix
        );

        let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let mut pipe = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, false);
        let mut cb = NoopCallbacks::new();

        // 1. Full-sequence dense baseline (for proving sparse genuinely diverges from dense!).
        let (v_dense, a_dense, _, _, _) = pipe
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                None,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        let v_dense_f32 = dl_ctx.to_host_f32(&v_dense).unwrap();
        let a_dense_f32 = dl_ctx.to_host_f32(&a_dense).unwrap();

        // 2. Full-sequence Sol block-sparse reference (blocks 0,1 dense; block 2 sparse on step 1).
        let (v_sparse_full, a_sparse_full, _, _, _) = pipe
            .denoise(
                &geom,
                &schedule,
                &v_in,
                &a_in,
                &p_in,
                None,
                QuantPolicy::force_bf16(),
                sparse_policy.clone(),
                &mut cb,
            )
            .unwrap();
        let v_sparse_full_f32 = dl_ctx.to_host_f32(&v_sparse_full).unwrap();
        let a_sparse_full_f32 = dl_ctx.to_host_f32(&a_sparse_full).unwrap();

        let dense_vs_sparse_v = v_dense_f32
            .iter()
            .zip(v_sparse_full_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            dense_vs_sparse_v > 1e-4,
            "expected block 2 Sol sparse output to differ measurably from dense baseline (got {dense_vs_sparse_v})"
        );

        // 3. Striped low-VRAM Sol block-sparse (BOTH host-staged and device-staged, with
        //    `query_chunk_tokens = 13 < min_seq_len = 64` and non-divisor `head_group_size = 4`!).
        let stripe_configs = [
            H3ActivationStripeConfig {
                query_chunk_tokens: 13,
                head_group_size: 4,
                ffn_chunk_tokens: 11,
                host_stage_attn_out: true,
            },
            H3ActivationStripeConfig {
                query_chunk_tokens: 13,
                head_group_size: 4,
                ffn_chunk_tokens: 11,
                host_stage_attn_out: false,
            },
        ];

        for sc in stripe_configs {
            pipe.set_activation_striping(Some(sc));
            let (v_s, a_s, _, _, _) = pipe
                .denoise(
                    &geom,
                    &schedule,
                    &v_in,
                    &a_in,
                    &p_in,
                    None,
                    QuantPolicy::force_bf16(),
                    sparse_policy.clone(),
                    &mut cb,
                )
                .unwrap();
            let v_s_f32 = dl_ctx.to_host_f32(&v_s).unwrap();
            let a_s_f32 = dl_ctx.to_host_f32(&a_s).unwrap();

            let max_v_diff = v_sparse_full_f32
                .iter()
                .zip(v_s_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_a_diff = a_sparse_full_f32
                .iter()
                .zip(a_s_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_v_diff <= 1e-4,
                "striped Sol sparse video parity exceeded 1e-4 for {sc:?}: max_v_diff={max_v_diff} (dense_vs_sparse={dense_vs_sparse_v})"
            );
            assert!(
                max_a_diff <= 1e-4,
                "striped Sol sparse audio parity exceeded 1e-4 for {sc:?}: max_a_diff={max_a_diff} (dense_vs_sparse={dense_vs_sparse_v})"
            );
            let _ = &a_dense_f32;
        }
    }

    #[test]
    fn h3_768p_15s_host_staging_counts_3x_qkv_sol_workspace_and_enforces_host_budget() {
        let model = MinimaxH3Model::fl2va();
        let geom = H3SequenceGeometry::for_duration(1344, 768, 15, 128, vec![]).unwrap();
        assert_eq!(geom.total_tokens, 109_190);
        let inner = model.config.attn_inner_dim();
        let stripe = model
            .recommended_activation_striping(Some(6u64 << 30), geom.total_tokens)
            .expect("6 GiB 15s 768p must select striping");
        let bd = model.estimate_activation_breakdown_striped(1, geom.total_tokens, stripe);

        // Exact 3x coexisting Q/K/V host staging: 109,190 * 56 * 128 * 2 * 3 = 4,696,043,520 B (~4.37 GiB).
        let expected_1x: u64 = 109_190 * 56 * 128 * 2;
        let expected_3x: u64 = expected_1x * 3;
        assert_eq!((expected_1x, expected_3x), (1_565_347_840, 4_696_043_520));
        assert_eq!(bd.host_output_only_staging_bytes, expected_1x);
        assert_eq!(bd.host_staging_bytes, expected_3x);

        // 4-head Sol sparse workspace at 109,190 tokens is ~188.6 MiB (~197.8 MB) > 48 MiB.
        let sparse_h_g = (stripe.head_group_size as u64 / 2).max(1);
        let sol_ws = crate::estimate_sol_sparse_workspace_bytes(1, sparse_h_g, 109_190, 109_190, 128);
        assert_eq!(bd.sol_workspace_bytes, sol_ws);
        assert!(sol_ws > 180 * 1024 * 1024 && sol_ws < 210 * 1024 * 1024, "got {sol_ws} B");
        assert!(bd.workspace_bytes >= sol_ws && bd.peak_live_bytes >= bd.sparse_phase_peak_bytes);

        // Budget admission: 5 GiB -> 3x FullQkv; 2 GiB -> 1x OutputOnlyRechunked; 1 GiB / low OS -> OOM.
        let b_5g = GlobalPinnedHostBudget::with_limit(5usize << 30);
        let (p_full, r_full) = admit_h3_striped_host_staging(&b_5g, Some(i64::MAX), 1, 109_190, inner as usize).unwrap();
        assert_eq!(p_full, H3HostStagingPlan::FullQkv { reserved_bytes: expected_3x as usize });
        assert_eq!(b_5g.used_bytes(), expected_3x as usize);
        drop(r_full);
        assert_eq!(b_5g.used_bytes(), 0);

        let b_2g = GlobalPinnedHostBudget::with_limit(2usize << 30);
        let (p_rechunk, r_rechunk) = admit_h3_striped_host_staging(&b_2g, Some(i64::MAX), 1, 109_190, inner as usize).unwrap();
        assert_eq!(p_rechunk, H3HostStagingPlan::OutputOnlyRechunked { reserved_bytes: expected_1x as usize });
        drop(r_rechunk);
        assert_eq!(b_2g.used_bytes(), 0);

        let b_1g = GlobalPinnedHostBudget::with_limit(1usize << 30);
        assert!(admit_h3_striped_host_staging(&b_1g, Some(i64::MAX), 1, 109_190, inner as usize).unwrap_err().is_oom());
        assert!(admit_h3_striped_host_staging(&b_5g, Some((1usize << 30) as i64), 1, 109_190, inner as usize).unwrap_err().is_oom());

        // Real CPU block parity: 1x OutputOnlyRechunked matches 3x FullQkv, and <1x refuses cleanly.
        let mut cfg = mini_h3_config();
        cfg.num_layers = 1;
        let engine = Engine::cpu(SmArch::Sm90);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
        let mut weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();
        let mut ctx = StepCtx::with_engine(engine, 16 * 1024 * 1024).unwrap();
        let (s_r, h, inner_t, rdim) = (16usize, cfg.hidden_size as usize, cfg.attn_inner_dim() as usize, cfg.rotary_dim());
        let cos_t = ctx.from_host_f32(&vec![1.0_f32; s_r * (rdim / 2)], [s_r, rdim / 2]).unwrap();
        let sin_t = ctx.from_host_f32(&vec![0.0_f32; s_r * (rdim / 2)], [s_r, rdim / 2]).unwrap();
        let rope = RopeTable::from_cos_sin(cos_t, sin_t, rdim, RopeLayout::SplitHalf).unwrap();
        let init_bf16 = f32_slice_to_bf16_bytes(&(0..s_r * h).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect::<Vec<_>>());
        let segs = [PackedSegment { start: 0, len: s_r, t_slot: 0, tag: H3_VIDEO_TAG }];
        let sc = H3ActivationStripeConfig { query_chunk_tokens: 5, head_group_size: 2, ffn_chunk_tokens: 6, host_stage_attn_out: true };
        let one_buf = s_r * inner_t * 2;
        let (mut x_3x, mut x_1x, mut x_0x) = (
            ctx.alloc_persistent([s_r, h], DType::Bf16).unwrap(),
            ctx.alloc_persistent([s_r, h], DType::Bf16).unwrap(),
            ctx.alloc_persistent([s_r, h], DType::Bf16).unwrap(),
        );
        for x in [&mut x_3x, &mut x_1x, &mut x_0x] {
            ctx.upload_bf16_into(x, &init_bf16).unwrap();
        }
        let (b3, b1, b0) = (
            GlobalPinnedHostBudget::with_limit(one_buf * 3),
            GlobalPinnedHostBudget::with_limit(one_buf),
            GlobalPinnedHostBudget::with_limit(one_buf - 1),
        );
        weights.blocks.for_each(&mut ctx, None, |c, idx, blk| {
            blk.forward_striped(c, idx, 1, 0, 1, s_r, 0, &mut x_3x, None, &rope, &segs, sc, None, Some((&b3, Some(i64::MAX))))?;
            blk.forward_striped(c, idx, 1, 0, 1, s_r, 0, &mut x_1x, None, &rope, &segs, sc, None, Some((&b1, Some(i64::MAX))))?;
            assert!(blk.forward_striped(c, idx, 1, 0, 1, s_r, 0, &mut x_0x, None, &rope, &segs, sc, None, Some((&b0, Some(i64::MAX)))).unwrap_err().is_oom());
            Ok(())
        }).unwrap();
        let max_diff = ctx.to_host_f32(&x_3x).unwrap().iter().zip(ctx.to_host_f32(&x_1x).unwrap().iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-4, "1x rechunked staging diverged from 3x Q/K/V: {max_diff}");
        assert_eq!((b3.used_bytes(), b1.used_bytes(), b0.used_bytes()), (0, 0, 0));
    }

    #[test]
    fn five_second_768p_6gib_engages_striping_and_clamps_capped_gpu_free_vram() {
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let model = MinimaxH3Model::fl2va();

        // Exact 5s 1344x768 default generate geometry: 120 -> 124 aligned frames, 37 latent
        // frames, 37,296 video + 414 audio + 128 text = 37,838 tokens.
        let geom_5s = H3SequenceGeometry::build(1344, 768, 120, 128, Vec::new()).unwrap();
        assert_eq!(geom_5s.num_frames, 124);
        assert_eq!(geom_5s.total_tokens, 37_838);

        // 15s 1344x768 geometry: 361 -> 362 aligned frames, 109,190 tokens.
        let geom_15s = H3SequenceGeometry::build(1344, 768, 361, 128, Vec::new()).unwrap();
        assert_eq!(geom_15s.total_tokens, 109_190);

        // Under a 6 GiB cap, effective_striping_budget_bytes accounts for runtime + cozy-llama +
        // scratch growth cushion (+ CoW LoRA baking reserve when Turbo LoRA is active), so 5s
        // 1344x768 engages tight host-staged activation striping instead of mapping an unstriped
        // ~2.65 GiB scratch slab.
        for has_lora in [false, true] {
            let eff_6g = effective_striping_budget_bytes(6 * gib, has_lora)
                .expect("6 GiB cap must yield an effective striping budget");
            let stripe_5s = model
                .recommended_activation_striping(Some(eff_6g), geom_5s.total_tokens)
                .expect("5s 1344x768 under 6 GiB cap must engage activation striping");
            assert!(stripe_5s.host_stage_attn_out);
            let bd_5s =
                model.estimate_activation_breakdown_striped(1, geom_5s.total_tokens, stripe_5s);
            assert!(
                bd_5s.peak_live_bytes <= crate::H3_TIGHT_6G_ACTIVATION_CAP_BYTES,
                "5s 1344x768 striped peak ({} MiB) must stay <= 1792 MiB (has_lora={has_lora})",
                bd_5s.peak_live_bytes / mib
            );

            // 15s 1344x768 under 6 GiB cap also stays <= 1792 MiB.
            let stripe_15s = model
                .recommended_activation_striping(Some(eff_6g), geom_15s.total_tokens)
                .expect("15s 1344x768 under 6 GiB cap must engage activation striping");
            assert!(stripe_15s.host_stage_attn_out);
            let bd_15s =
                model.estimate_activation_breakdown_striped(1, geom_15s.total_tokens, stripe_15s);
            assert!(
                bd_15s.peak_live_bytes <= crate::H3_TIGHT_6G_ACTIVATION_CAP_BYTES,
                "15s 1344x768 striped peak ({} MiB) must stay <= 1792 MiB (has_lora={has_lora})",
                bd_15s.peak_live_bytes / mib
            );

            // 8 GiB 5s and 24/32 GiB 5s+15s remain untouched on the unstriped CUDA Graph path.
            let eff_8g = effective_striping_budget_bytes(8 * gib, has_lora).unwrap();
            assert!(
                model
                    .recommended_activation_striping(Some(eff_8g), geom_5s.total_tokens)
                    .is_none(),
                "8 GiB 5s 1344x768 must stay unstriped (has_lora={has_lora})"
            );
            for high_gib in [24u64, 32u64] {
                let eff_high = effective_striping_budget_bytes(high_gib * gib, has_lora).unwrap();
                assert!(
                    model
                        .recommended_activation_striping(Some(eff_high), geom_5s.total_tokens)
                        .is_none()
                );
                assert!(
                    model
                        .recommended_activation_striping(Some(eff_high), geom_15s.total_tokens)
                        .is_none()
                );
            }
        }

        // Uncapped/unknown budget (0) returns None and never underflows into striping.
        assert_eq!(effective_striping_budget_bytes(0, false), None);
        assert_eq!(effective_striping_budget_bytes(0, true), None);

        // Verify `effective_free_vram_bytes` clamps a 32 GiB RTX 5090 capped to 6 GiB so
        // `should_retain_dual_regime_graphs` sees tight headroom instead of 26.5 GiB free.
        let capped_free =
            effective_free_vram_bytes(5 * gib + 512 * mib, 32 * gib, 6 * gib, 0, true);
        assert_eq!(capped_free, 512 * mib);
        assert!(!should_retain_dual_regime_graphs(true, Some(capped_free)));

        // Uncapped 32 GiB GPU with 5.5 GiB used still reports 26.5 GiB free and allows dual slots.
        let uncapped_free =
            effective_free_vram_bytes(5 * gib + 512 * mib, 32 * gib, 0, 0, true);
        assert_eq!(uncapped_free, 26 * gib + 512 * mib);
        assert!(should_retain_dual_regime_graphs(true, Some(uncapped_free)));
    }

    #[test]
    fn dynamic_ffn_chunk_cap_scales_safely_by_vram_budget_with_exact_parity() {
        const GIB: u64 = 1024 * 1024 * 1024;
        for b in [0, 6 * GIB, 8 * GIB, 12 * GIB] {
            assert_eq!(resolve_h3_ffn_chunk_cap(b), 8_192, "budget={b}");
        }
        for b in [13 * GIB, 16 * GIB, 20 * GIB, 24 * GIB, 27 * GIB] {
            assert_eq!(resolve_h3_ffn_chunk_cap(b), 16_384, "budget={b}");
        }
        for b in [28 * GIB, 31 * GIB, 32 * GIB, 80 * GIB] {
            assert_eq!(resolve_h3_ffn_chunk_cap(b), 32_768, "budget={b}");
        }

        // Row-independent FFN chunking produces bit-identical output across 6/24/32 GiB budgets.
        let mut cfg = mini_h3_config();
        cfg.num_layers = 1;
        let engine = Engine::cpu(SmArch::Sm120);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 91);
        let weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();
        let blk = weights.blocks.get(0).unwrap();
        let (s_r, h, rdim) = (12usize, cfg.hidden_size as usize, cfg.rotary_dim());
        let init_bf16 = f32_slice_to_bf16_bytes(
            &(0..s_r * h).map(|i| ((i % 11) as f32 - 5.0) * 0.04).collect::<Vec<_>>(),
        );
        let segs = [PackedSegment { start: 0, len: s_r, t_slot: 0, tag: H3_VIDEO_TAG }];
        let run_for_budget = |budget: u64| -> Vec<u8> {
            let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024)
                .unwrap()
                .with_vram_budget_bytes(budget);
            let cos_t = ctx.from_host_f32(&vec![1.0_f32; s_r * (rdim / 2)], [s_r, rdim / 2]).unwrap();
            let sin_t = ctx.from_host_f32(&vec![0.0_f32; s_r * (rdim / 2)], [s_r, rdim / 2]).unwrap();
            let rope = RopeTable::from_cos_sin(cos_t, sin_t, rdim, RopeLayout::SplitHalf).unwrap();
            let mut x = ctx.alloc_persistent([s_r, h], DType::Bf16).unwrap();
            ctx.upload_bf16_into(&mut x, &init_bf16).unwrap();
            blk.forward(&mut ctx, 0, 1, 0, 1, s_r, 0, &mut x, None, &rope, &segs, s_r, None, None, None)
                .unwrap();
            ctx.to_host_bytes(&x).unwrap()
        };
        let out_6g = run_for_budget(6 * GIB);
        assert_eq!(out_6g, run_for_budget(24 * GIB));
        assert_eq!(out_6g, run_for_budget(32 * GIB));
    }

    fn run_15s_int8_dryrun_blocks(budget_gib: u64, arch: SmArch) -> (DryRunTape, u64, usize) {
        let cfg = MinimaxH3Config::fl2va();
        let geom = H3SequenceGeometry::for_duration(1344, 768, 15, 128, vec![]).unwrap();
        let topo = H3UlyssesTopology::build(1, &geom, &cfg).unwrap();
        let shard = &topo.shards[0];
        let segments = local_packed_segments(shard);
        let (s_r, h, rdim) = (shard.seq_len, cfg.hidden_size as usize, cfg.rotary_dim());
        let dry_eng = Engine::dry_run(arch, 1, 0);
        let attn_policy = AttentionPolicy::from_table_for_lane(
            strassen::adapter::ModelWorkload::H3Turbo,
            strassen::adapter::InferenceProfile::Fast,
            arch,
            QuantLane::Int8ConvRot,
        );
        let mut dry_ctx = StepCtx::with_engine(Arc::clone(&dry_eng), 64 * 1024)
            .unwrap()
            .with_quant_policy(QuantPolicy::auto())
            .with_attn_policy(attn_policy)
            .with_vram_budget_bytes(budget_gib << 30);
        let dry_wl = WeightLoader::synthetic_on(Arc::clone(&dry_eng), QuantLane::Int8ConvRot, 0)
            .with_vram_budget(u64::MAX, 0);
        let mut dry_w = MinimaxH3Weights::load(&cfg, &dry_wl).unwrap();
        let mut packed_hidden = dry_ctx.alloc_persistent([s_r, h], DType::Bf16).unwrap();
        let rope_local = RopeTable::from_cos_sin(
            dry_ctx.alloc_persistent([s_r, rdim / 2], DType::F32).unwrap(),
            dry_ctx.alloc_persistent([s_r, rdim / 2], DType::F32).unwrap(),
            rdim,
            RopeLayout::SplitHalf,
        )
        .unwrap();
        let adaln = dry_ctx.alloc_persistent([cfg.num_layers, 6, 6, h], DType::Bf16).unwrap();
        dry_ctx.begin_step();
        dry_w
            .blocks
            .for_each(&mut dry_ctx, None, |c, idx, blk| {
                let row = adaln.narrow(0, idx, 1)?.squeeze(0)?;
                blk.forward(
                    c,
                    idx,
                    cfg.num_layers,
                    0,
                    8,
                    geom.total_tokens,
                    geom.protected_prefix,
                    &mut packed_hidden,
                    Some(&row),
                    &rope_local,
                    &segments,
                    s_r,
                    None,
                    None,
                    None,
                )
            })
            .unwrap();
        let tape = dry_eng.finish_dry_run_tape().unwrap();
        let scratch_hwm = dry_ctx.scratch().high_water_bytes() as u64;
        (tape, scratch_hwm, s_r)
    }

    #[test]
    fn fifteen_second_int8_dryrun_accounts_for_scoped_out_qact_and_int8_attn_workspace() {
        let (tape, scratch_hwm, _) = run_15s_int8_dryrun_blocks(32, SmArch::Sm120);
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
        // Phase-1 QKV holds out + q/k/v + norm1 parts + n1 + INT8 q_act + act_scales (~9.197 GB).
        assert!(
            plan.activation_peak_bytes >= scratch_hwm,
            "DryRun planned activation peak ({}) must cover live ScratchArena HWM ({scratch_hwm})",
            plan.activation_peak_bytes
        );
        assert!(
            plan.activation_peak_bytes >= 9_196_000_000,
            "15s 109k INT8 activation peak ({}) must include scoped_out + q_act + act_scales",
            plan.activation_peak_bytes
        );
        // 50 blocks x 39 verified ops/block (including 150 prepared to_q/to_k/to_v linear_quant ops).
        let linear_quant_ops = tape.ops.iter().filter(|o| o.op_name == "linear_quant").count();
        assert_eq!(linear_quant_ops, 50 * (3 + 4 * 3));
    }

    #[test]
    fn twenty_four_gib_15s_dryrun_records_all_ffn_chunks_without_silent_elision() {
        // On a 24 GiB card (`ffn_chunk = 16_384`), 15s 768p (`s_r = 109,089`) executes 7 FFN
        // chunks (>4). Previously, `ffn_limit` silently elided DryRun to 1 FFN chunk without a
        // bound, causing immediate Strict StepVerifier failures on 24 GiB / 1080p runs (N1).
        let (tape, _, s_r) = run_15s_int8_dryrun_blocks(24, SmArch::Sm89);
        let ffn_chunk = resolve_h3_ffn_chunk_cap(24u64 << 30);
        assert_eq!(ffn_chunk, 16_384);
        let expected_ffn_chunks = s_r.div_ceil(ffn_chunk);
        assert!(expected_ffn_chunks > 4, "24 GiB 15s must exercise >4 FFN chunks");
        let linear_quant_ops = tape.ops.iter().filter(|o| o.op_name == "linear_quant").count();
        assert_eq!(
            linear_quant_ops,
            50 * (3 + expected_ffn_chunks * 3),
            "24 GiB 15s dry-run must record all {expected_ffn_chunks} FFN chunks per block without elision"
        );
    }

    #[test]
    fn pipeline_step_verifier_observe_only_vs_strict_and_warm_request_step_index() {
        use strassen::model::NoopCallbacks;
        use strassen::plan::{StepVerificationMode, step_verifier_mismatch_count};

        let mut cfg = mini_h3_config();
        cfg.num_layers = 2;
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
        let weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();
        let geom = H3SequenceGeometry::build(64, 64, 22, 4, Vec::new()).unwrap();
        let sched = H3DualSchedule::pdd8_turbo().unwrap(); // 8 steps, sol_dense_steps = 4
        let v_in = deterministic_bf16_vec(1, geom.target_video_tokens * cfg.video_patch_dim() as usize, 0.2);
        let a_in = deterministic_bf16_vec(2, geom.audio_tokens * cfg.audio_in_channels as usize, 0.2);
        let p_in = deterministic_bf16_vec(3, geom.text_tokens * cfg.text_dim as usize, 0.2);
        let mut cb = NoopCallbacks::new();

        // 1. Default pipeline mode is ObserveOnly (no `cfg!(test)` branch); Engine::set_step_verification_mode
        //    propagates Strict mode cleanly across production and test binaries alike.
        let mut pipe = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, false)
            .with_activation_striping(None);
        let probe_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
        assert_eq!(pipe.effective_step_verification_mode(&probe_ctx), StepVerificationMode::ObserveOnly);

        // Verifier build failure in ObserveOnly logs + bumps mismatch counter without aborting;
        // in Strict mode it fails loudly.
        let before_build_err = step_verifier_mismatch_count();
        assert!(!pipe
            .attach_built_step_verifier(&probe_ctx, 0, Err(strassen::Error::Config("simulated build err".into())))
            .expect("ObserveOnly verifier build failure must not abort user render"));
        assert!(!probe_ctx.has_step_verifier());
        assert!(step_verifier_mismatch_count() > before_build_err);

        engine.set_step_verification_mode(StepVerificationMode::Strict);
        assert_eq!(pipe.effective_step_verification_mode(&probe_ctx), StepVerificationMode::Strict);
        assert!(pipe
            .attach_built_step_verifier(&probe_ctx, 0, Err(strassen::Error::Config("simulated build err".into())))
            .is_err());

        // Warm pipeline request #1 (8 steps) advances cached_ctx lifetime step counter >= 8 (> sol_dense_steps=4).
        pipe.denoise(&geom, &sched, &v_in, &a_in, &p_in, None, QuantPolicy::force_bf16(), AttentionPolicy::auto(), &mut cb)
            .expect("request #1 must pass Strict verification");
        assert_eq!(pipe.last_step_verifications().len(), 2);
        assert_eq!(pipe.last_step_verifications()[0].schedule_step_index, 0);
        assert_eq!(pipe.last_step_verifications()[1].schedule_step_index, sched.sol_dense_steps as u64);
        assert!(pipe.last_step_verifications().iter().all(StepVerificationReport::is_clean));

        // 2. Request #2 on the SAME warm pipeline with an op-mismatched override tape carrying
        //    RegimeTransition(transition_step=4) MUST STILL FAIL at schedule step 0 in Strict mode
        //    (proving schedule step 0 is used instead of cached_ctx's lifetime step counter >= 8!).
        let mut bad_tape = DryRunTape::new("warm-step-index-check");
        bad_tape.record_op(
            strassen::plan::TapeOp::new("dynamic_bound", vec![], vec![], DType::U8).with_dynamic_bound(
                DynamicBound::RegimeTransition {
                    regime_name: "sol@4".into(),
                    transition_step: sched.sol_dense_steps,
                    worst_case_batch: 1,
                    extra_bytes: 0,
                },
            ),
        );
        bad_tape.record_op(strassen::plan::TapeOp::new(
            "wrong_op_never_emitted",
            vec![],
            vec![vec![1, 1024, 1024]],
            DType::Bf16,
        ));
        bad_tape.set_step_persistent_delta_bytes(0);
        let bad_plan = DevicePrepPlan::prepare(&bad_tape, &MapWorkspaceResolver::new(), 1);

        pipe.set_step_verifier_override(Some((bad_tape.clone(), bad_plan.clone())));
        let err = pipe
            .denoise(&geom, &sched, &v_in, &a_in, &p_in, None, QuantPolicy::force_bf16(), AttentionPolicy::auto(), &mut cb)
            .expect_err("warm request #2 schedule step 0 must hard-fail Strict op mismatch via Engine mode");
        assert!(err.to_string().contains("step verification failed"), "unexpected err: {err}");

        // 3. Same mismatch in ObserveOnly mode (production default): completes the render,
        //    bumps mismatch counter, and records the mismatch in `last_step_verifications()`!
        let before = step_verifier_mismatch_count();
        engine.set_step_verification_mode(StepVerificationMode::ObserveOnly);
        pipe.set_step_verification_mode(StepVerificationMode::ObserveOnly);
        pipe.denoise(&geom, &sched, &v_in, &a_in, &p_in, None, QuantPolicy::force_bf16(), AttentionPolicy::auto(), &mut cb)
            .expect("ObserveOnly must log & record mismatch without aborting user render");
        assert!(step_verifier_mismatch_count() > before);
        assert!(pipe.last_step_verifications().iter().any(StepVerificationReport::has_mismatch));
        assert_eq!(pipe.last_step_verifications()[0].mode, StepVerificationMode::ObserveOnly);
        assert_eq!(pipe.last_step_verifications()[0].schedule_step_index, 0);
        pipe.set_step_verifier_override(None);
    }
}
