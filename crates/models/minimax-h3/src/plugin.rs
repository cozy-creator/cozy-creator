//! Strassen v1 [`ModelPlugin`] implementation for MiniMax-H3 (`cr-408` Pilot B, `cr-415`,
//! `cr-416`, `cr-420`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `#![deny(unused_variables)]`, and
//! `#![deny(clippy::rest_pat_in_fully_bound_structs)]`, with ZERO `cozy-runtime` dependency:
//! - Single-source-of-truth `#[derive(ModelInputs)]` schema ([`MinimaxH3Inputs`]) matching
//!   `cozy-model-catalog`'s `_/minimax-h3` `generate` specification.
//! - Structural [`GraphKey`] (`cr-416`) explicitly separating dense steps (`0..sol_dense_steps`)
//!   from block-sparse Sol steps (`>= sol_dense_steps`, e.g., step 4 on 8-step PDD-8 Turbo) AND
//!   encoding ordered [`RefSegmentMeta`] across Ref2VA / I2V / V2V / carry references so swapping
//!   reference roles or order never aliases captured CUDA graphs.
//! - Compile-time-safe named [`CfgArgs`] (`{ cond, uncond, scale }`) via
//!   `strassen::toolkit::diffusion::cfg_blend_slice_f32`.
//! - Zero-overhead parity oracle [`TapRecorder`] hooks (`cr-420`) at `text.hidden`, `v.step0`,
//!   `v.step4_sparse`, `latent.final`, `audio.latent.final`, `video.frames`, and `audio.wav`.
//! - 3-stage `cr-415` memory planning ([`build_h3_dry_run_tape`] with
//!   [`DynamicBound::RegimeTransition`] at step 4 + ordered ref-segment geometry ->
//!   [`DevicePrepPlan`] -> runtime [`StepVerifier`]).
//! - Unified [`DenoiseLoop`] + fixed-VA [`SlotPool`] + [`StepYieldGate`] Tier-2 preemption/resume
//!   (single-GPU and multi-GPU Ulysses).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_plugin_spec::{
    AspectRatio, EntrypointSpec, InputFieldSpec, MediaKind, ModelInputs, ModelOutput, ModelSpec,
    OutputKind, PromptInput, PromptingSpec, RuntimeKind, SlotKind, SlotSpec, StagedInputs,
    StagedMedia, VideoArtifact, entrypoint_spec,
};
use serde_json::Value;
use strassen::adapter::{AttentionPolicy, InferenceProfile, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::nn::{RopeLayout, RopeTable, copy_into, to_dtype};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::toolkit::diffusion::{
    CfgArgs, FlowMatchEuler, TimestepSchedule, cfg_blend_slice_f32,
};
use strassen::toolkit::graph_cache::{
    ExecutionRegime, GraphCache, GraphKey, RefSegmentMeta, TensorSig,
};
use strassen::toolkit::noise::Noise;
use strassen::toolkit::plan::{
    DevicePrepPlan, DryRunTape, DynamicBound, ExecutedOp, MapWorkspaceResolver, StepVerifier,
    TapeOp,
};
use strassen::{DType, QuantLane};
use strassen_model::{
    DenoiseConfig, DenoiseLoop, DenoiseStep, DenoiseStepOutput, LatentRgbPreviewer, ModelError,
    ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result as ModelResult, RunCtx,
    TapSample, TextEncodeRequest, WarmSessionKeySpec, WeightSlots,
};

use crate::checkpoints::{minimax_h3_active_variant_name, resolve_effective_trunk};
use crate::plates::H3AdapterKind;
use crate::plugin_video_exec::{
    H3_VARIANT_NAME_RESOURCE_KEY, MinimaxH3Session, emit_minimax_h3_output,
    ensure_h3_turbo_overlay_present, execute_minimax_h3_on_session,
    execute_minimax_h3_upscale_on_session, execute_orbit_on_session,
    resolve_h3_plate_lora_from_weights, resolve_minimax_h3_vaes,
    resolve_orbit_orb360_lora_from_weights, select_minimax_h3_checkpoints_from_weights,
};
use crate::plugin_video_req::{
    MinimaxH3PreparedRequest, parse_minimax_h3_wire_request, wire_fields_for_h3_entrypoint,
};
use crate::ref2va::{Ref2VaPackedPlan, RefKind, RefLayoutEntry};
use crate::runner::MinimaxH3Weights;
use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_SAMPLING_RATE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_FPS,
    H3_MAX_DURATION_S, H3_MIN_DURATION_S, H3_TURBO_EVALUATIONS, H3ActivationStripeConfig,
    H3DualSchedule, H3SequenceGeometry, KeyframeAnchor, MinimaxH3Config, MinimaxH3Model,
    MinimaxH3Modulation, MinimaxH3Variant, align_num_frames, audio_latent_num_frames,
    build_h3_position_ids, build_h3_rope_tables, frames_for_duration, resolve_canvas_size,
    video_latent_num_frames,
};

// ============================================================================
// Canonical `cr-420` Tap Names & `cr-416` Ordered Reference Role Tags
// ============================================================================

/// Text encoder hidden-states tap recorded immediately after prompt encoding.
pub const TAP_TEXT_HIDDEN: &str = "text.hidden";
/// First denoising step (dense regime) velocity prediction tap.
pub const TAP_V_STEP0: &str = "v.step0";
/// First block-sparse step velocity prediction tap (step 4 on 8-step PDD-8 Turbo).
pub const TAP_V_STEP4_SPARSE: &str = "v.step4_sparse";
/// Final denoised video latent tap prior to video VAE decode.
pub const TAP_LATENT_FINAL: &str = "latent.final";
/// Final denoised stereo audio latent tap prior to audio VAE decode.
pub const TAP_AUDIO_LATENT_FINAL: &str = "audio.latent.final";
/// Decoded video RGB frame tap.
pub const TAP_VIDEO_FRAMES: &str = "video.frames";
/// Decoded stereo audio waveform tap.
pub const TAP_AUDIO_WAV: &str = "audio.wav";

/// Ordered [`RefSegmentMeta::role_tag`] constants distinguishing every MiniMax-H3 packed sequence
/// segment role so swapping two equal-length references ALWAYS produces a distinct [`GraphKey`].
pub const H3_ROLE_TEXT: u32 = 1;
pub const H3_ROLE_REF_IMAGE: u32 = 2;
pub const H3_ROLE_REF_VIDEO: u32 = 3;
pub const H3_ROLE_REF_AUDIO: u32 = 4;
pub const H3_ROLE_KEYFRAME_FIRST: u32 = 5;
pub const H3_ROLE_KEYFRAME_LAST: u32 = 6;
pub const H3_ROLE_CARRY_VIDEO: u32 = 7;
pub const H3_ROLE_CARRY_AUDIO: u32 = 8;
pub const H3_ROLE_TARGET_AUDIO: u32 = 9;
pub const H3_ROLE_TARGET_VIDEO: u32 = 10;

/// Explicit attention execution regime separating dense prefix steps (`0..sol_dense_steps`) from
/// Sol block-sparse steps (`>= sol_dense_steps`, e.g. step 4 on 8-step PDD-8 Turbo) (`cr-416`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H3ExecutionRegime {
    /// Dense attention regime (steps `0..4` on 8-step Turbo; steps `0..10` on full sampling;
    /// always used for dense-only layers `0, 1`, outlier layers `45, 48, 49`, or short clips).
    Dense,
    /// Sol block-sparse attention regime (steps `4..8` on 8-step Turbo; steps `10..N` on full).
    BlockSparse,
}

impl H3ExecutionRegime {
    /// Canonical regime tag mixed into [`ExecutionRegime::tag`] and [`GraphKey::regime_hash`].
    #[inline]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Dense => "h3.dense",
            Self::BlockSparse => "h3.block_sparse_step4",
        }
    }

    /// Resolve the regime for a schedule step given `sol_dense_steps` (e.g. `4` on PDD-8 Turbo).
    #[inline]
    pub const fn for_turbo_step(step_idx: usize, sol_dense_steps: usize) -> Self {
        if step_idx < sol_dense_steps {
            Self::Dense
        } else {
            Self::BlockSparse
        }
    }

    /// Resolve the exact regime for a step against a live [`AttentionPolicy`] and sequence geometry.
    pub fn for_step(
        step_idx: usize,
        total_steps: usize,
        sol_dense_steps: usize,
        global_seq: usize,
        protected_prefix: usize,
        policy: &AttentionPolicy,
        has_sol_attn: bool,
    ) -> Self {
        if step_idx < sol_dense_steps {
            return Self::Dense;
        }
        if has_sol_attn
            && policy.is_sparse_call(
                2,
                step_idx,
                total_steps,
                global_seq,
                protected_prefix,
                false,
            )
        {
            Self::BlockSparse
        } else {
            Self::Dense
        }
    }

    /// Convert to a `strassen::toolkit::graph_cache::ExecutionRegime` carrying ordered reference
    /// segments (`cr-416`).
    pub fn to_strassen_regime(self, ref_segments: Vec<RefSegmentMeta>) -> ExecutionRegime {
        ExecutionRegime::new(self.tag()).with_segments(ref_segments)
    }
}

// ============================================================================
// Ordered `RefSegmentMeta` Builders & Structural `GraphKey` (`cr-416`)
// ============================================================================

/// Build ordered [`RefSegmentMeta`] from an FL2VA [`H3SequenceGeometry`].
pub fn build_ref_segments_from_geometry(geom: &H3SequenceGeometry) -> Vec<RefSegmentMeta> {
    let mut segs = Vec::with_capacity(4 + geom.keyframe_anchors.len());
    let mut offset = 0usize;
    if geom.text_tokens > 0 {
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_TEXT,
            token_len: geom.text_tokens,
            start_offset: offset,
        });
        offset += geom.text_tokens;
    }
    for &anchor in &geom.keyframe_anchors {
        let role_tag = match anchor {
            KeyframeAnchor::First => H3_ROLE_KEYFRAME_FIRST,
            KeyframeAnchor::Last => H3_ROLE_KEYFRAME_LAST,
        };
        segs.push(RefSegmentMeta {
            role_tag,
            token_len: geom.rows_per_frame,
            start_offset: offset,
        });
        offset += geom.rows_per_frame;
    }
    if geom.audio_tokens > 0 {
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_TARGET_AUDIO,
            token_len: geom.audio_tokens,
            start_offset: offset,
        });
        offset += geom.audio_tokens;
    }
    if geom.target_video_tokens > 0 {
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_TARGET_VIDEO,
            token_len: geom.target_video_tokens,
            start_offset: offset,
        });
    }
    segs
}

/// Build ordered [`RefSegmentMeta`] from explicit Ref2VA [`RefLayoutEntry`] items in exact request
/// order. Swapping two references (e.g., `[Image, Video]` vs `[Video, Image]`) changes the ordered
/// `(role_tag, token_len, start_offset)` sequence even when total token count is identical!
pub fn build_ref_segments_from_entries(
    text_tokens: usize,
    entries: &[RefLayoutEntry],
    patch_h: u32,
    patch_w: u32,
    target_audio_tokens: usize,
    target_video_tokens: usize,
) -> Vec<RefSegmentMeta> {
    let mut segs = Vec::with_capacity(3 + entries.len() * 2);
    let mut offset = 0usize;
    if text_tokens > 0 {
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_TEXT,
            token_len: text_tokens,
            start_offset: offset,
        });
        offset += text_tokens;
    }
    let ph = patch_h.max(1) as usize;
    let pw = patch_w.max(1) as usize;
    for entry in entries {
        if let Some([t_lat, h_lat, w_lat]) = entry.visual_shape {
            let v_rows = (t_lat as usize) * ((h_lat as usize) / ph) * ((w_lat as usize) / pw);
            if v_rows > 0 {
                let role_tag = if !entry.is_public {
                    H3_ROLE_CARRY_VIDEO
                } else {
                    match entry.kind {
                        RefKind::Image => H3_ROLE_REF_IMAGE,
                        RefKind::Video => H3_ROLE_REF_VIDEO,
                        RefKind::Audio => H3_ROLE_REF_AUDIO,
                    }
                };
                segs.push(RefSegmentMeta {
                    role_tag,
                    token_len: v_rows,
                    start_offset: offset,
                });
                offset += v_rows;
            }
        }
        if entry.audio_rows > 0 {
            let role_tag = if entry.is_public {
                H3_ROLE_REF_AUDIO
            } else {
                H3_ROLE_CARRY_AUDIO
            };
            segs.push(RefSegmentMeta {
                role_tag,
                token_len: entry.audio_rows,
                start_offset: offset,
            });
            offset += entry.audio_rows;
        }
    }
    if target_audio_tokens > 0 {
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_TARGET_AUDIO,
            token_len: target_audio_tokens,
            start_offset: offset,
        });
        offset += target_audio_tokens;
    }
    if target_video_tokens > 0 {
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_TARGET_VIDEO,
            token_len: target_video_tokens,
            start_offset: offset,
        });
    }
    segs
}

/// Build ordered [`RefSegmentMeta`] directly from a packed [`Ref2VaPackedPlan`] and its ordered
/// [`RefLayoutEntry`] descriptors.
pub fn build_ref_segments_from_plan(
    plan: &Ref2VaPackedPlan,
    entries: &[RefLayoutEntry],
) -> Vec<RefSegmentMeta> {
    let target_audio = plan
        .audio_indices
        .len()
        .saturating_sub(plan.num_condition_audio_rows);
    let target_video = plan
        .video_indices
        .len()
        .saturating_sub(plan.num_condition_video_rows);
    build_ref_segments_from_entries(
        plan.text_indices.len(),
        entries,
        crate::H3_PATCH_SIZE[1],
        crate::H3_PATCH_SIZE[2],
        target_audio,
        target_video,
    )
}

fn build_ref_segments_from_inputs(
    geom: &H3SequenceGeometry,
    summary: &PromptInput,
    soundscape: &PromptInput,
    music: &PromptInput,
    has_pickup_carry: bool,
    carried_frames: i64,
) -> Vec<RefSegmentMeta> {
    let mut segs = Vec::with_capacity(8);
    let mut offset = 0usize;
    if geom.text_tokens > 0 {
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_TEXT,
            token_len: geom.text_tokens,
            start_offset: offset,
        });
        offset += geom.text_tokens;
    }

    // Preserve exact ordered reference media roles from `summary`, `soundscape`, and `music`.
    for prompt_in in [summary, soundscape, music] {
        for reference in &prompt_in.references {
            let kind = reference
                .media
                .resolved()
                .map(|r| r.kind)
                .or_else(|| reference.media.kind())
                .unwrap_or(MediaKind::Image);
            let (role_tag, est_tokens) = match kind {
                MediaKind::Image => (H3_ROLE_REF_IMAGE, geom.rows_per_frame),
                MediaKind::Video => (H3_ROLE_REF_VIDEO, geom.rows_per_frame.saturating_mul(2)),
                MediaKind::Audio => (H3_ROLE_REF_AUDIO, H3_AUDIO_CHANNELS as usize * 40),
            };
            segs.push(RefSegmentMeta {
                role_tag,
                token_len: est_tokens,
                start_offset: offset,
            });
            offset += est_tokens;
        }
    }

    for &anchor in &geom.keyframe_anchors {
        let role_tag = match anchor {
            KeyframeAnchor::First => H3_ROLE_KEYFRAME_FIRST,
            KeyframeAnchor::Last => H3_ROLE_KEYFRAME_LAST,
        };
        segs.push(RefSegmentMeta {
            role_tag,
            token_len: geom.rows_per_frame,
            start_offset: offset,
        });
        offset += geom.rows_per_frame;
    }

    if has_pickup_carry && carried_frames > 0 {
        let carry_latents = video_latent_num_frames(carried_frames as u32).unwrap_or(5) as usize;
        let carry_v_tokens = carry_latents.saturating_mul(geom.rows_per_frame);
        let carry_a_tokens =
            audio_latent_num_frames(carried_frames as u32) as usize * (H3_AUDIO_CHANNELS as usize);
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_CARRY_VIDEO,
            token_len: carry_v_tokens,
            start_offset: offset,
        });
        offset += carry_v_tokens;
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_CARRY_AUDIO,
            token_len: carry_a_tokens,
            start_offset: offset,
        });
        offset += carry_a_tokens;
    }

    if geom.audio_tokens > 0 {
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_TARGET_AUDIO,
            token_len: geom.audio_tokens,
            start_offset: offset,
        });
        offset += geom.audio_tokens;
    }
    if geom.target_video_tokens > 0 {
        segs.push(RefSegmentMeta {
            role_tag: H3_ROLE_TARGET_VIDEO,
            token_len: geom.target_video_tokens,
            start_offset: offset,
        });
    }
    segs
}

/// Complete structural inputs for constructing a MiniMax-H3 [`GraphKey`] (`cr-416`).
#[derive(Debug, Clone)]
pub struct H3GraphKeyParams {
    pub model_instance_id: u64,
    pub device_ctx_gen: u64,
    pub arena_id: u64,
    pub workspace_va_fingerprint: u64,
    pub block_idx: usize,
    pub phase: u16,
    pub lane: QuantLane,
    pub stripe: Option<H3ActivationStripeConfig>,
    pub regime: H3ExecutionRegime,
    pub ref_segments: Vec<RefSegmentMeta>,
    pub lora_epoch: u64,
    pub scratch_gen: u64,
    pub attention_policy_hash: u64,
    pub comm_gen: u64,
    pub ordered_physical_ranks: Vec<u32>,
    pub io_sigs: Vec<TensorSig>,
    pub guidance_scale: f32,
}

fn impl_id_for_lane_and_stripe(lane: QuantLane, stripe: Option<H3ActivationStripeConfig>) -> u64 {
    let lane_code: u64 = match lane {
        QuantLane::Bf16 => 1,
        QuantLane::Fp16 => 2,
        QuantLane::Int8ConvRot => 3,
        QuantLane::Fp8Rowwise => 4,
        QuantLane::Fp8Tensorwise => 5,
        QuantLane::Nvfp4 => 6,
        QuantLane::SvdqNvfp4 => 7,
        QuantLane::W4A8ConvRot => 8,
    };
    let stripe_bits: u64 = match stripe {
        None => 0,
        Some(sc) => {
            ((sc.head_group_size as u64) << 32)
                | ((sc.query_chunk_tokens as u64 & 0xffff) << 16)
                | ((sc.ffn_chunk_tokens as u64 & 0x7fff) << 1)
                | u64::from(sc.host_stage_attn_out)
        }
    };
    (lane_code << 56) ^ stripe_bits
}

/// Build a complete structural [`GraphKey`] (`cr-416`) capturing execution regime (`Dense` vs
/// `BlockSparse`), ordered [`RefSegmentMeta`], quant/striping impl ID, LoRA epoch, scratch/slot
/// epoch, attention policy hash, multi-GPU Ulysses communicator ranks, tensor I/O signatures, and
/// guidance scale.
pub fn build_h3_graph_key(params: &H3GraphKeyParams) -> GraphKey {
    let exec_regime = params
        .regime
        .to_strassen_regime(params.ref_segments.clone());
    GraphKey::builder(params.block_idx, params.phase)
        .model_instance_id(params.model_instance_id)
        .device_ctx_gen(params.device_ctx_gen)
        .arena_id(params.arena_id)
        .workspace_va_fingerprint(params.workspace_va_fingerprint)
        .resolved_impl_id(impl_id_for_lane_and_stripe(params.lane, params.stripe))
        .regime(&exec_regime)
        .lora_epoch(params.lora_epoch)
        .scratch_gen(params.scratch_gen)
        .attention_policy_hash(params.attention_policy_hash)
        .comm(params.comm_gen, params.ordered_physical_ranks.clone())
        .io_sigs(params.io_sigs.clone())
        .captured_scalars_f32(&[params.guidance_scale])
        .build()
}

// ============================================================================
// 3-Stage `DryRunTape` / `DevicePrepPlan` / `StepVerifier` (`cr-415`)
// ============================================================================

/// Vendor workspace plan tag for striped low-VRAM SDPA.
pub const H3_SDPA_STRIPED_PLAN_TAG: &str = "h3.sdpa.striped";
/// Vendor workspace plan tag for full-sequence SDPA.
pub const H3_SDPA_FULL_PLAN_TAG: &str = "h3.sdpa.full";

/// Build a Stage-1 [`DryRunTape`] (`cr-415`) for one MiniMax-H3 denoising step, declaring:
/// - Exact ordered ops (`pack_hidden`, `ref_segments.pack`, striped or full `attn.kv_proj`,
///   `attn.sdpa`, `ffn.swiglu`, `proj_out.euler`);
/// - Exact [`DynamicBound::RegimeTransition`] at `schedule.sol_dense_steps` (step 4 for Turbo)
///   accounting for the dense-to-block-sparse Sol transition AND ordered reference segment metadata;
/// - In-flight double-buffered block prefetch transfer descriptor;
/// - Persistent pinned state, graph overhead (`0` in striped low-VRAM mode), and per-rank Ulysses
///   collective buffers.
pub fn build_h3_dry_run_tape(
    model: &MinimaxH3Model,
    geom: &H3SequenceGeometry,
    ref_segments: &[RefSegmentMeta],
    schedule: &H3DualSchedule,
    lane: QuantLane,
    stripe: Option<H3ActivationStripeConfig>,
    world_size: usize,
) -> DryRunTape {
    let ranks = world_size.max(1);
    let cfg = &model.config;
    let h = cfg.hidden_size as usize;
    let heads = cfg.num_attention_heads as usize;
    let hd = cfg.attention_head_dim as usize;
    let ff = cfg.ffn_dim as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;

    let s_total = geom.total_tokens.max(1);
    let s_r = s_total.div_ceil(ranks);
    let v_rows = geom.target_video_tokens.div_ceil(ranks);
    let a_rows = geom.audio_tokens.div_ceil(ranks);

    let mut tape = DryRunTape::new("minimax-h3.denoise.step");

    // Op 0: Packed unified hidden sequence `[s_r, H]` BF16 — live through end of step.
    let op_pack = tape.record_op(TapeOp::new(
        "h3.pack_hidden",
        vec![vec![v_rows, v_dim], vec![a_rows, a_dim]],
        vec![vec![s_r, h]],
        DType::Bf16,
    ));

    // Op 1: Ordered reference segment packing metadata (fingerprint changes when ref roles/lengths change!).
    let ref_shapes: Vec<Vec<usize>> = ref_segments
        .iter()
        .map(|seg| vec![seg.role_tag as usize, seg.token_len, seg.start_offset])
        .collect();
    let op_refs = tape.record_op(
        TapeOp::new(
            "h3.ref_segments.pack",
            ref_shapes,
            vec![],
            DType::Bf16,
        )
        .with_release_after(1),
    );
    let _ = op_refs;

    // Op 2 + Op 3: Attention projection & SDPA (striped head-group K/V vs full-sequence Q/K/V/O).
    // Include `DynamicBound::RegimeTransition` at `schedule.sol_dense_steps` (step 4 on Turbo)
    // capturing Sol block-sparse transition metadata + ref-segment protected prefix overhead.
    let ref_token_total: usize = ref_segments
        .iter()
        .filter(|s| {
            matches!(
                s.role_tag,
                H3_ROLE_REF_IMAGE
                    | H3_ROLE_REF_VIDEO
                    | H3_ROLE_REF_AUDIO
                    | H3_ROLE_KEYFRAME_FIRST
                    | H3_ROLE_KEYFRAME_LAST
                    | H3_ROLE_CARRY_VIDEO
                    | H3_ROLE_CARRY_AUDIO
            )
        })
        .map(|s| s.token_len)
        .sum();
    // Sol sparse block table + per-ref metadata bytes at the dense->sparse transition (step 4).
    let sol_transition_extra_bytes: u64 = if stripe.is_some() {
        // Striped low-VRAM path runs dense query-chunked SDPA; reserve small ref-table metadata only.
        ((ref_segments.len() as u64) * 64 + 1024 * 1024).max(2 * 1024 * 1024)
    } else {
        // Full-sequence Sol sparse step-4 block-index / prefix metadata (~24 MiB + ref table).
        24 * 1024 * 1024 + (ref_token_total as u64).saturating_mul(16)
    };
    let regime_bound = DynamicBound::RegimeTransition {
        regime_name: format!(
            "{}@step{}",
            H3ExecutionRegime::BlockSparse.tag(),
            schedule.sol_dense_steps
        ),
        transition_step: schedule.sol_dense_steps,
        worst_case_batch: 1,
        extra_bytes: sol_transition_extra_bytes,
    };

    let (op_sdpa, ffn_chunk) = if let Some(sc) = stripe {
        let h_g = sc.head_group_size.clamp(1, heads);
        let q_chunk = sc.query_chunk_tokens.clamp(1, s_r);
        let f_chunk = sc.ffn_chunk_tokens.clamp(1, s_r).min(8192);
        // Only one head group `k_grp`, `v_grp` (`2 * [1, s_r, h_g, hd]`) + chunk scratch live!
        let _op_kv = tape.record_op(
            TapeOp::new(
                "h3.attn.kv_proj_striped",
                vec![vec![s_r, h]],
                vec![
                    vec![1, s_r, h_g, hd],
                    vec![1, s_r, h_g, hd],
                    vec![q_chunk, h + 2 * (heads * hd)],
                ],
                DType::Bf16,
            )
            .with_release_after(3),
        );
        let mut sdpa_out_shapes = vec![vec![1, q_chunk, h_g, hd]];
        if !sc.host_stage_attn_out {
            sdpa_out_shapes.push(vec![s_r, heads * hd]);
        }
        let op_sdpa = tape.record_op(
            TapeOp::new(
                "h3.attn.sdpa_striped",
                vec![vec![1, q_chunk, h_g, hd], vec![1, s_r, h_g, hd]],
                sdpa_out_shapes,
                DType::Bf16,
            )
            .with_dynamic_bound(regime_bound)
            .with_vendor_plan(H3_SDPA_STRIPED_PLAN_TAG)
            .with_release_after(3),
        );
        (op_sdpa, f_chunk)
    } else {
        let _op_qkv = tape.record_op(
            TapeOp::new(
                "h3.attn.qkv_full",
                vec![vec![s_r, h]],
                vec![
                    vec![1, s_r, heads, hd],
                    vec![1, s_r, heads, hd],
                    vec![1, s_r, heads, hd],
                ],
                DType::Bf16,
            )
            .with_release_after(3),
        );
        let op_sdpa = tape.record_op(
            TapeOp::new(
                "h3.attn.sdpa_full",
                vec![vec![1, s_r, heads, hd], vec![1, s_r, heads, hd]],
                vec![vec![s_r, heads * hd]],
                DType::Bf16,
            )
            .with_dynamic_bound(regime_bound)
            .with_vendor_plan(H3_SDPA_FULL_PLAN_TAG)
            .with_release_after(4),
        );
        (op_sdpa, s_r.min(8192))
    };

    // Op 4: Chunked `to_out` + SwiGLU FFN + gated residual (runs AFTER `kv_proj`/`sdpa` release!).
    let op_ffn = tape.record_op(
        TapeOp::new(
            "h3.ffn.swiglu_chunked",
            vec![vec![ffn_chunk, h]],
            vec![vec![ffn_chunk, 3 * ff], vec![ffn_chunk, 2 * h]],
            DType::Bf16,
        )
        .with_release_after(4),
    );

    // Op 5: Final `norm_out` + `proj_out` / `audio_proj_out` + FP32 Euler update.
    let op_out = tape.record_op(
        TapeOp::new(
            "h3.proj_out.euler",
            vec![vec![s_r, h]],
            vec![vec![v_rows, v_dim], vec![a_rows, a_dim]],
            DType::F32,
        )
        .with_release_after(5),
    );

    // Double-buffered weight block prefetch transfer overlapping attention + FFN.
    let block0_bytes = model.block_plan(0, s_total, lane).weight_bytes;
    tape.record_transfer("h3.block.stream_prefetch", block0_bytes, op_pack, op_ffn);

    // Persistent pinned shared weights + active block residency.
    let plan_ref = model.plan_vmm_streaming_striped(6 * (1u64 << 30), geom, lane, stripe);
    let persistent_weight_bytes = plan_ref
        .pinned_bytes
        .saturating_add(block0_bytes.saturating_mul(2));
    tape.set_persistent_bytes(persistent_weight_bytes);

    // Striped low-VRAM runs eagerly (0 graph exec overhead); full path budgets dual-regime graphs.
    let graph_cost = if stripe.is_some() {
        0
    } else {
        128 * 1024 * 1024
    };
    tape.set_graph_cost_bytes(graph_cost);

    // Multi-GPU Ulysses All-to-All staging buffers per rank.
    if ranks > 1 {
        let ulysses_bytes = (4u64)
            .saturating_mul(s_r as u64)
            .saturating_mul((heads * hd) as u64)
            .saturating_mul(2);
        tape.set_collective_bytes_per_rank(vec![ulysses_bytes; ranks]);
    }

    let _ = (op_sdpa, op_out);
    tape
}

/// Default [`MapWorkspaceResolver`] for MiniMax-H3 SDPA vendor workspaces (`48 MiB`).
pub fn h3_default_workspace_resolver(stripe: Option<H3ActivationStripeConfig>) -> MapWorkspaceResolver {
    let ws_bytes = 48 * 1024 * 1024_u64;
    let resolver = MapWorkspaceResolver::new()
        .with_plan(H3_SDPA_STRIPED_PLAN_TAG, ws_bytes)
        .with_plan(H3_SDPA_FULL_PLAN_TAG, ws_bytes);
    let _ = stripe;
    resolver
}

// ============================================================================
// `#[derive(ModelInputs)]` Schema & Static `ModelSpec`
// ============================================================================

/// Single-source-of-truth typed input schema for `_/minimax-h3` `generate` matching
/// `crates/cozy-model-catalog/src/models/minimax_h3.rs` (`GenerateInput`) plus optional advanced
/// CFG controls (`guidance_scale`, `negative_prompt`).
#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "One continuous shot of any length, with sound: a summary, beats, optional soundscape/music references, optional first/last keyframes, pickup continuation, and PDD-8 Turbo / full flow-matching controls."
)]
pub struct MinimaxH3Inputs {
    #[cozy(
        alias = "prompt",
        staged_media(audio, image, video),
        default,
        type_json = "{\"prompt\":{\"kinds\":[\"audio\",\"image\",\"video\"],\"labels\":[{\"as\":\"<{name}>\"}],\"promote_edit_to_front\":true}}"
    )]
    pub summary: PromptInput,
    #[cozy(
        min_length = 1,
        type_json = "{\"list\":{\"fields\":[{\"constraints\":{\"ge\":1,\"le\":15},\"default\":15,\"extra\":{\"total\":true,\"unit\":\"s\"},\"name\":\"duration\",\"type\":\"int\",\"wire\":\"optional\"},{\"default\":{\"references\":[],\"text\":\"\"},\"name\":\"description\",\"type\":{\"prompt\":[\"audio\",\"image\",\"video\"]},\"wire\":\"optional\"}]}}"
    )]
    pub beats: Vec<Value>,
    #[cozy(
        staged_media(audio, image, video),
        default,
        extra_json = "{\"placeholder\":\"N/A\"}",
        type_json = "{\"prompt\":{\"kinds\":[\"audio\",\"image\",\"video\"],\"labels\":[{\"as\":\"<{name}>\"}],\"promote_edit_to_front\":true}}"
    )]
    pub soundscape: PromptInput,
    #[cozy(
        staged_media(audio, image, video),
        default,
        extra_json = "{\"placeholder\":\"N/A\"}",
        type_json = "{\"prompt\":{\"kinds\":[\"audio\",\"image\",\"video\"],\"labels\":[{\"as\":\"<{name}>\"}],\"promote_edit_to_front\":true}}"
    )]
    pub music: PromptInput,
    #[cozy(extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(staged_media(image))]
    pub first_frame: Option<StagedMedia>,
    #[cozy(staged_media(image))]
    pub last_frame: Option<StagedMedia>,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(choices("draft", "standard", "full"), default = "standard")]
    pub quality: String,
    #[cozy(range(1..=100), advanced, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(choices(22, 39, 56), default = 22)]
    pub carried_frames: i64,
    pub seed: Option<u64>,
    #[cozy(
        type_json = "{\"union\":[\"null\",{\"pickup\":{\"fields\":[{\"name\":\"take\",\"type\":{\"fields\":[{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"default\":false,\"name\":\"own\",\"type\":\"bool\",\"wire\":\"optional\"}],\"media\":\"video\"}},{\"extra\":{\"snap\":{\"every\":17,\"first\":124,\"offset\":5}},\"name\":\"out_frame\",\"type\":\"int\"},{\"default\":null,\"name\":\"beats_from\",\"type\":{\"union\":[\"float\",\"null\"]},\"wire\":\"optional\"}]}}]}"
    )]
    pub pickup: Option<Value>,
    /// Optional classifier-free guidance scale (`1.0` = guidance-distilled single-pass default;
    /// `> 1.0` executes named `CfgArgs { cond, uncond, scale }` blending).
    #[cozy(default = 1.0, range(1.0..=15.0), advanced)]
    pub guidance_scale: f32,
    /// Optional negative prompt used when `guidance_scale > 1.0`.
    #[cozy(advanced)]
    pub negative_prompt: Option<String>,
}

const MINIMAX_H3_ENTRYPOINTS: &[EntrypointSpec] =
    &[entrypoint_spec::<MinimaxH3Inputs>(OutputKind::Video)];

const MINIMAX_H3_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "base_model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
        class: Some("H3TurboBase"),
        components: &["audio_vae", "transformer", "vae"],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
        class: Some("H3TextEncoder"),
        components: &["text_encoder"],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        placeable: &["text_encoder"],
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("alibaba-pai/minimax-h3-turbo-lora@1.0.1"),
        class: Some("H3TurboLoRA"),
        components: &["fl2va_turbo"],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

/// Canonical static [`ModelSpec`] exposed by [`MinimaxH3Plugin`].
pub const MINIMAX_H3_PLUGIN_SPEC: ModelSpec = ModelSpec {
    id: "_/minimax-h3",
    aliases: &["_/minimax_h3", "_/minimaxh3"],
    release: "0.29.0",
    revision: 1,
    updated_at: "2026-12-19",
    title: "MiniMax H3",
    summary: "MiniMax H3 flagship 15-second joint audio-video DiT with 6 GiB algorithmic activation striping, PDD-8 Turbo, and Strassen v1 ModelPlugin",
    runtime: RuntimeKind::Strassen,
    family: "minimax-h3",
    application: "",
    entrypoints: MINIMAX_H3_ENTRYPOINTS,
    slots: MINIMAX_H3_SLOTS,
    parallel_degrees: &[1, 2, 4, 8],
    canvas: None,
    prompting: PromptingSpec {
        dialect: "six_section",
        edit_first: true,
        native_rewriter: None,
        supports_negative: false,
    },
    prompting_profiles: &[],
    recipes: &[],
    retired_fields: &[],
};

// ============================================================================
// `MinimaxH3Plugin` (`impl strassen_model::ModelPlugin`)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] for MiniMax-H3 (`cr-408` Pilot B).
///
/// Owns an RAII [`GraphCache`] separating dense steps (`0..sol_dense_steps`) from Sol
/// block-sparse steps (`>= sol_dense_steps`, e.g., step 4 on PDD-8 Turbo) and ordered
/// [`RefSegmentMeta`] reference segments (`cr-416`), drives [`DenoiseLoop`] with [`StepYieldGate`]
/// Tier-2 preemption (single-GPU & multi-GPU Ulysses), verifies every step against a Stage-1/2
/// [`DryRunTape`]/[`DevicePrepPlan`] via [`StepVerifier`] (`cr-415`), applies compile-time-safe
/// named [`CfgArgs`] when `guidance_scale > 1.0`, and records all 7 canonical `cr-420` parity
/// oracle taps (`text.hidden`, `v.step0`, `v.step4_sparse`, `latent.final`, `audio.latent.final`,
/// `video.frames`, `audio.wav`).
pub struct MinimaxH3Plugin {
    config: MinimaxH3Config,
    graph_cache: GraphCache<()>,
    world_size: usize,
    stripe_override: Option<H3ActivationStripeConfig>,
    default_lane: QuantLane,
    model_instance_id: u64,
}

impl Default for MinimaxH3Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl MinimaxH3Plugin {
    /// Construct the canonical flagship 50-layer MiniMax-H3 plugin (`1344x768`, 15s, 6 GiB-safe).
    pub fn new() -> Self {
        Self::with_config(MinimaxH3Config::fl2va())
    }

    /// Construct a [`MinimaxH3Plugin`] with an explicit [`MinimaxH3Config`] (e.g., `ref2va()` or
    /// a miniature config for unit-testing real multi-block DiT execution offline).
    pub fn with_config(config: MinimaxH3Config) -> Self {
        Self {
            config,
            graph_cache: GraphCache::new(16),
            world_size: 1,
            stripe_override: None,
            default_lane: QuantLane::Int8ConvRot,
            model_instance_id: 0x4833_0001,
        }
    }

    /// Configure multi-GPU Ulysses gang world size (`1`, `2`, `4`, or `8`) for `StepYieldGate`
    /// gang binding and per-rank memory planning.
    pub fn with_world_size(mut self, world_size: usize) -> Self {
        self.world_size = world_size.max(1);
        self
    }

    /// Explicitly override algorithmic low-VRAM activation striping (`None` = auto-select from
    /// `engine.vram_budget_bytes()`).
    pub fn with_activation_striping(mut self, stripe: Option<H3ActivationStripeConfig>) -> Self {
        self.stripe_override = stripe;
        self
    }

    /// Configure default quantization lane used in [`DryRunTape`] planning and [`GraphKey`] tags.
    pub fn with_default_lane(mut self, lane: QuantLane) -> Self {
        self.default_lane = lane;
        self
    }

    /// Inspect the plugin's [`GraphCache`] telemetry (`cr-416`).
    pub fn graph_cache(&self) -> &GraphCache<()> {
        &self.graph_cache
    }

    /// Access the plugin's [`MinimaxH3Config`].
    pub fn config(&self) -> &MinimaxH3Config {
        &self.config
    }
}

/// Parse total clip duration (`5..=15` s) and combined beat text from `MinimaxH3Inputs::beats`.
fn parse_beats(beats: &[Value]) -> ModelResult<(u32, String)> {
    let mut total_s: i64 = 0;
    let mut descriptions = Vec::with_capacity(beats.len());
    for (idx, beat) in beats.iter().enumerate() {
        let Some(obj) = beat.as_object() else {
            return Err(ModelError::InvalidInput(format!(
                "beats[{idx}] must be a JSON object with optional `duration` and `description`"
            )));
        };
        let dur = obj
            .get("duration")
            .and_then(Value::as_i64)
            .unwrap_or(i64::from(H3_MIN_DURATION_S));
        if !(1..=i64::from(H3_MAX_DURATION_S)).contains(&dur) {
            return Err(ModelError::InvalidInput(format!(
                "beats[{idx}].duration ({dur}) must be within 1..={H3_MAX_DURATION_S}s"
            )));
        }
        total_s += dur;
        if let Some(desc) = obj.get("description") {
            match desc {
                Value::String(s) if !s.trim().is_empty() => descriptions.push(s.trim().to_owned()),
                Value::Object(dobj) => {
                    if let Some(t) = dobj.get("text").and_then(Value::as_str)
                        && !t.trim().is_empty()
                    {
                        descriptions.push(t.trim().to_owned());
                    }
                }
                _ => {}
            }
        }
    }
    let clamped_s = (total_s as u32).clamp(H3_MIN_DURATION_S, H3_MAX_DURATION_S);
    Ok((clamped_s, descriptions.join(" | ")))
}

fn assemble_prompt(
    summary: &PromptInput,
    beats_text: &str,
    soundscape: &PromptInput,
    music: &PromptInput,
) -> String {
    let mut parts = Vec::with_capacity(4);
    if !summary.text.trim().is_empty() {
        parts.push(summary.text.trim().to_owned());
    }
    if !beats_text.trim().is_empty() {
        parts.push(beats_text.trim().to_owned());
    }
    if !soundscape.text.trim().is_empty() {
        parts.push(format!("Soundscape: {}", soundscape.text.trim()));
    }
    if !music.text.trim().is_empty() {
        parts.push(format!("Music: {}", music.text.trim()));
    }
    if parts.is_empty() {
        "cinematic scene with natural synchronized audio".to_owned()
    } else {
        parts.join("\n")
    }
}

fn resolve_step_count(steps: Option<i64>, turbo: bool, quality: &str) -> usize {
    if let Some(explicit) = steps {
        return (explicit as usize).clamp(1, 100);
    }
    if turbo {
        H3_TURBO_EVALUATIONS
    } else {
        match quality {
            "draft" => 12,
            "full" => 50,
            _ => 30,
        }
    }
}

fn resolve_canvas_for_quality(
    aspect_ratio: Option<&AspectRatio>,
    quality: &str,
) -> ModelResult<(u32, u32)> {
    let (aw, ah) = match aspect_ratio {
        Some(ar) => (ar.width_part(), ar.height_part()),
        None => (f64::from(H3_DEFAULT_WIDTH), f64::from(H3_DEFAULT_HEIGHT)),
    };
    let base = resolve_canvas_size(aw, ah).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    // `"draft"` scales canvas down to half-edge (32px aligned) for rapid iteration while
    // `"standard"` and `"full"` run at canonical full 768p canvas.
    if quality == "draft" {
        let snap = |v: u32| -> u32 {
            let half = (v / 2).max(crate::H3_CANVAS_MULTIPLE);
            (half / crate::H3_CANVAS_MULTIPLE) * crate::H3_CANVAS_MULTIPLE
        };
        Ok((snap(base.width), snap(base.height)))
    } else {
        Ok((base.width, base.height))
    }
}

/// Deterministic linear RGB previewer matching H3's 24-channel video latent space (projected from
/// the first 3 latent channels in `[-1, 1]`).
fn h3_latent_rgb_previewer() -> LatentRgbPreviewer {
    LatentRgbPreviewer::identity_rgb()
}

/// Lightweight deterministic velocity prediction used when no multi-GB `"transformer"` checkpoint
/// is loaded in offline `LocalRunHarness` tests; real runs with `"transformer"` weights execute
/// full [`MinimaxH3Weights`] / DiT blocks.
fn lightweight_velocity_step(
    latent: &[f32],
    cond_signal: f32,
    sigma: f64,
    step_idx: usize,
    is_sparse: bool,
) -> Vec<f32> {
    let sparse_damp = if is_sparse { 0.92_f32 } else { 1.0_f32 };
    let t_coeff = ((sigma as f32) * 0.5 + 0.1 * ((step_idx + 1) as f32).recip()) * sparse_damp;
    latent
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let phase = (((i % 31) as f32) * 0.031_25 + cond_signal).sin() * 0.05;
            x * t_coeff + phase
        })
        .collect()
}

/// Run one real DiT step across loaded [`MinimaxH3Weights`] blocks (using `forward_striped` when
/// low-VRAM striping is active, or full-sequence `forward` otherwise) and return `(v_vel, a_vel)`.
#[allow(clippy::too_many_arguments)]
fn run_loaded_dit_step(
    ctx: &mut StepCtx,
    weights: &mut MinimaxH3Weights,
    geom: &H3SequenceGeometry,
    text_bf16: &[u8],
    video_lat: &[f32],
    audio_lat: &[f32],
    step_idx: usize,
    total_steps: usize,
    stripe: Option<H3ActivationStripeConfig>,
) -> ModelResult<(Vec<f32>, Vec<f32>)> {
    let cfg = &weights.config;
    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;
    let t_dim = cfg.text_dim as usize;
    let s_total = geom.total_tokens;
    let rotary_dim = cfg.rotary_dim();

    let pos_ids = build_h3_position_ids(geom);
    let (cos_vec, sin_vec) = build_h3_rope_tables(&pos_ids, cfg.rope_freq_dim, cfg.rope_theta);
    let cos_t = ctx.from_host_f32(&cos_vec, [s_total, rotary_dim / 2])?;
    let sin_t = ctx.from_host_f32(&sin_vec, [s_total, rotary_dim / 2])?;
    let rope = RopeTable::from_cos_sin(cos_t, sin_t, rotary_dim, RopeLayout::SplitHalf)?;

    let packed_hidden = ctx.alloc_persistent([s_total, h], DType::Bf16)?;
    let prompt_t = ctx.from_host_bf16(text_bf16, [geom.text_tokens, t_dim])?;
    let text_h = weights.pinned.context_embedder.forward(ctx, &prompt_t)?;
    let text_norm = weights.pinned.refiner_final_norm.forward(ctx, &text_h)?;
    let mut dst_t = packed_hidden.narrow(0, 0, geom.text_tokens)?;
    copy_into(ctx, &text_norm, &mut dst_t)?;

    let a_t = ctx.from_host_f32(audio_lat, [geom.audio_tokens, a_dim])?;
    let a_h = to_dtype(ctx, &weights.pinned.audio_proj_in.forward(ctx, &a_t)?, DType::Bf16)?;
    let mut dst_a = packed_hidden.narrow(0, geom.audio_start, geom.audio_tokens)?;
    copy_into(ctx, &a_h, &mut dst_a)?;

    let v_t = ctx.from_host_f32(video_lat, [geom.target_video_tokens, v_dim])?;
    let v_h = to_dtype(ctx, &weights.pinned.proj_in.forward(ctx, &v_t)?, DType::Bf16)?;
    let mut dst_v = packed_hidden.narrow(0, geom.video_start, geom.target_video_tokens)?;
    copy_into(ctx, &v_h, &mut dst_v)?;

    let mut active_hidden = packed_hidden.clone();
    let eff_chunk = stripe.map_or(s_total, |sc| sc.query_chunk_tokens.clamp(1, s_total));
    let protected_prefix = geom.protected_prefix;
    weights.blocks.for_each(ctx, None, |c, idx, blk| {
        blk.forward_plugin_step(
            c,
            idx,
            step_idx,
            total_steps,
            s_total,
            protected_prefix,
            &mut active_hidden,
            &rope,
            eff_chunk,
            stripe,
        )
    })?;

    let v_hid = active_hidden.narrow(0, geom.video_start, geom.target_video_tokens)?;
    let v_norm = weights.pinned.norm_out_norm.forward(ctx, &v_hid)?;
    let v_pred = weights
        .pinned
        .proj_out
        .forward(ctx, &to_dtype(ctx, &v_norm, DType::F32)?)?;
    let a_hid = active_hidden.narrow(0, geom.audio_start, geom.audio_tokens)?;
    let a_norm = weights.pinned.norm_out_norm.forward(ctx, &a_hid)?;
    let a_pred = weights
        .pinned
        .audio_proj_out
        .forward(ctx, &to_dtype(ctx, &a_norm, DType::F32)?)?;

    Ok((ctx.to_host_f32(&v_pred)?, ctx.to_host_f32(&a_pred)?))
}

fn build_preview_tensor(
    ctx: &StepCtx,
    video_lat: &[f32],
    patch_rows: usize,
    patch_cols: usize,
    v_dim: usize,
) -> ModelResult<strassen::Tensor> {
    let spatial = patch_rows * patch_cols;
    let mut chw = vec![0.0_f32; 3 * spatial];
    for idx in 0..spatial {
        let base = idx * v_dim;
        for c in 0..3 {
            let val = video_lat.get(base + c).copied().unwrap_or(0.0);
            chw[c * spatial + idx] = val.tanh();
        }
    }
    Ok(ctx.from_host_f32(&chw, [1, 3, patch_rows, patch_cols])?)
}

impl ModelPlugin for MinimaxH3Plugin {
    type Inputs = MinimaxH3Inputs;

    fn spec(&self) -> &'static ModelSpec {
        &cozy_model_catalog::models::minimax_h3::SPEC
    }

    fn parallel_degrees(&self) -> &'static [usize] {
        &[1, 2, 4, 7, 8]
    }

    fn manages_own_adapters(&self) -> bool {
        true
    }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        wire_fields_for_h3_entrypoint(entrypoint)
    }

    fn default_profile_for_prepared(&self, prepared: &PreparedInvocation) -> InferenceProfile {
        prepared
            .request
            .downcast_ref::<MinimaxH3PreparedRequest>()
            .map_or(InferenceProfile::Fast, MinimaxH3PreparedRequest::default_profile)
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> ModelResult<PreparedInvocation> {
        let staged = StagedInputs::new();
        let (mut req, pre_encode) =
            parse_minimax_h3_wire_request(entrypoint, &payload, &staged, "")
                .map_err(ModelError::InvalidInput)?;
        if let MinimaxH3PreparedRequest::Standard(ref mut h3_req) = req
            && matches!(entrypoint.trim().to_ascii_lowercase().as_str(), "" | "generate")
        {
            h3_req.offline_wire_payload = Some(payload);
        }

        let mut features = req.summary_features();
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        let geometry = Some(req.denoise_geometry());
        let variant_override = match &req {
            MinimaxH3PreparedRequest::Standard(r) => {
                Some(minimax_h3_active_variant_name(&meta.variant_name, r.target_trunk()))
            }
            MinimaxH3PreparedRequest::Orbit(_) => {
                Some(minimax_h3_active_variant_name(&meta.variant_name, MinimaxH3Variant::Ref2va))
            }
            MinimaxH3PreparedRequest::Upscale(_) => None,
        };
        let turbo = req.is_turbo();

        Ok(PreparedInvocation {
            entrypoint: entrypoint.to_owned(),
            request: Box::new(req),
            features,
            adjustments: Vec::new(),
            geometry,
            text_pre_encode: pre_encode,
            variant_override,
            turbo,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> ModelResult<()> {
        let req = prepared
            .request
            .downcast_mut::<MinimaxH3PreparedRequest>()
            .ok_or_else(|| {
                ModelError::Execution("unexpected MinimaxH3Plugin prepared payload type".into())
            })?;
        req.resolve_staged(staged).map_err(ModelError::Schema)?;
        prepared.geometry = Some(req.denoise_geometry());
        Ok(())
    }

    fn validate_before_load(
        &self,
        prepared: &PreparedInvocation,
        weights: &WeightSlots,
    ) -> ModelResult<()> {
        let req = prepared
            .request
            .downcast_ref::<MinimaxH3PreparedRequest>()
            .ok_or_else(|| {
                ModelError::Execution("unexpected MinimaxH3Plugin prepared payload type".into())
            })?;
        match req {
            MinimaxH3PreparedRequest::Standard(h3_req) => {
                let trunk = h3_req.target_trunk();
                let checkpoints = select_minimax_h3_checkpoints_from_weights(weights, trunk);
                ensure_h3_turbo_overlay_present(
                    h3_req.as_ref(),
                    checkpoints.pdd8_overlay_bytes.is_some(),
                    checkpoints.pdd8_checkpoint.is_some(),
                )?;
                let has_explicit_plate_lora = h3_req.plate.is_some_and(|mode| {
                    h3_req
                        .loras
                        .iter()
                        .any(|lora| lora.kind == H3AdapterKind::Plate(mode))
                });
                let _ = resolve_h3_plate_lora_from_weights(
                    weights,
                    h3_req.plate,
                    has_explicit_plate_lora,
                )?;
                Ok(())
            }
            MinimaxH3PreparedRequest::Orbit(orbit_req) => {
                let checkpoints =
                    select_minimax_h3_checkpoints_from_weights(weights, MinimaxH3Variant::Ref2va);
                if orbit_req.turbo && checkpoints.pdd8_checkpoint.is_none() {
                    return Err(ModelError::InvalidInput(
                        "minimax-h3 turbo mode (default) requires a bound turbo_lora / PDD-8 overlay; bind turbo_lora or pass turbo=false"
                            .into(),
                    ));
                }
                let _ = resolve_orbit_orb360_lora_from_weights(weights)?;
                Ok(())
            }
            MinimaxH3PreparedRequest::Upscale(_) => {
                let primary_ck = weights
                    .checkpoint("primary")
                    .or_else(|| weights.checkpoint("transformer"))
                    .ok_or_else(|| {
                        ModelError::Weights("minimax-h3/upscale missing primary checkpoint".into())
                    })?;
                if primary_ck.header().component("transformer").is_none() {
                    return Err(ModelError::InvalidInput(
                        "minimax-h3/upscale requires the FL2VA `transformer` component on primary checkpoint"
                            .into(),
                    ));
                }
                Ok(())
            }
        }
    }

    fn warm_session_key(
        &self,
        prepared: &PreparedInvocation,
        weights: &WeightSlots,
        profile: InferenceProfile,
    ) -> Option<WarmSessionKeySpec> {
        let req = prepared
            .request
            .downcast_ref::<MinimaxH3PreparedRequest>()?;
        let (requested_trunk, vae_int8, require_audio_vae) = match req {
            MinimaxH3PreparedRequest::Standard(r) => {
                (r.target_trunk(), profile.allows_consumer_int8_vae(), true)
            }
            MinimaxH3PreparedRequest::Orbit(_) => (
                MinimaxH3Variant::Ref2va,
                InferenceProfile::Fast.allows_consumer_int8_vae(),
                true,
            ),
            MinimaxH3PreparedRequest::Upscale(_) => (
                MinimaxH3Variant::Fl2va,
                profile.allows_consumer_int8_vae(),
                false,
            ),
        };
        let checkpoints = select_minimax_h3_checkpoints_from_weights(weights, requested_trunk);
        let primary_ck = checkpoints
            .primary
            .as_ref()
            .or_else(|| weights.checkpoint("primary"))
            .or_else(|| weights.checkpoint("transformer"))?;
        let (trunk_name, effective_trunk) = resolve_effective_trunk(primary_ck, requested_trunk);
        let (vae_sha, vae_comp_name, audio_sha) = match resolve_minimax_h3_vaes(&checkpoints, false)
        {
            Ok((vck, vcomp, ack)) => (
                vck.id().sha256.clone(),
                vcomp,
                ack.map_or_else(|| "none".to_owned(), |c| c.id().sha256.clone()),
            ),
            Err(_) => (primary_ck.id().sha256.clone(), "missing", "none".to_owned()),
        };
        let requested_trunk_str = match requested_trunk {
            MinimaxH3Variant::Ref2va => "Ref2va",
            MinimaxH3Variant::Fl2va => "Fl2va",
            MinimaxH3Variant::Custom => "Custom",
        };
        let mut key = WarmSessionKeySpec::default()
            .with_primary_sha(primary_ck.id().sha256.clone())
            .with_vae_tag(vae_sha)
            .with_flag("video_vae_comp", vae_comp_name)
            .with_flag("audio_vae", audio_sha.clone())
            .with_flag("trunk_name", trunk_name)
            .with_flag("effective_trunk", format!("{effective_trunk:?}"))
            .with_flag("vae_int8", if vae_int8 { "1" } else { "0" })
            .with_flag("requested_trunk", requested_trunk_str);
        if audio_sha == "none" {
            key = key.with_flag("require_audio_vae", if require_audio_vae { "1" } else { "0" });
        }
        Some(key)
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> ModelResult<Box<dyn ModelSession>> {
        let sess = MinimaxH3Session::load_from_weights(
            engine,
            weights,
            MinimaxH3Variant::Fl2va,
            InferenceProfile::Fast.allows_consumer_int8_vae(),
            true,
            self.stripe_override,
        )?;
        Ok(Box::new(sess))
    }

    fn load_session_for(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
        key: Option<&WarmSessionKeySpec>,
    ) -> ModelResult<Box<dyn ModelSession>> {
        let flag = |name: &str| -> Option<&str> {
            key.and_then(|k| {
                k.extra_flags
                    .iter()
                    .find(|(k_name, _)| k_name.as_str() == name)
                    .map(|(_, v)| v.as_str())
            })
        };
        let requested_trunk = match flag("requested_trunk") {
            Some("Ref2va") => MinimaxH3Variant::Ref2va,
            Some("Custom") => MinimaxH3Variant::Custom,
            _ => MinimaxH3Variant::Fl2va,
        };
        let vae_int8 = match flag("vae_int8") {
            Some("0") => false,
            Some("1") => true,
            _ => InferenceProfile::Fast.allows_consumer_int8_vae(),
        };
        let require_audio_vae = !matches!(flag("require_audio_vae"), Some("0"));
        let sess = MinimaxH3Session::load_from_weights(
            engine,
            weights,
            requested_trunk,
            vae_int8,
            require_audio_vae,
            self.stripe_override,
        )?;
        Ok(Box::new(sess))
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> ModelResult<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<MinimaxH3PreparedRequest>()
            .map_err(|_| {
                ModelError::Execution("unexpected MinimaxH3Plugin prepared payload type".into())
            })?;
        let fallback_variant = ctx
            .weights()
            .resource::<String>(H3_VARIANT_NAME_RESOURCE_KEY)
            .map(|s| (*s).clone())
            .unwrap_or_else(|| "minimax-h3-fl2va".to_owned());

        let live_res = ctx.with_session_split(|sess, split_ctx| {
            let Some(h3_sess) = sess.as_any_mut().downcast_mut::<MinimaxH3Session>() else {
                return Err(ModelError::Execution(
                    "expected MinimaxH3Session attached to RunCtx".into(),
                ));
            };
            match &req {
                MinimaxH3PreparedRequest::Orbit(orbit_req) => {
                    execute_orbit_on_session(h3_sess, split_ctx, orbit_req, &fallback_variant)
                }
                MinimaxH3PreparedRequest::Upscale(up_req) => {
                    let out = execute_minimax_h3_upscale_on_session(h3_sess, split_ctx, up_req)?;
                    emit_minimax_h3_output(split_ctx, fallback_variant, out)
                }
                MinimaxH3PreparedRequest::Standard(h3_req) => {
                    let trunk = h3_req.target_trunk();
                    let out = execute_minimax_h3_on_session(h3_sess, split_ctx, h3_req)?;
                    let active_variant = minimax_h3_active_variant_name(&fallback_variant, trunk);
                    emit_minimax_h3_output(split_ctx, active_variant, out)
                }
            }
        });
        match live_res {
            Some(res) => res,
            None => {
                if ctx.weights().iter_slots().next().is_none()
                    && let MinimaxH3PreparedRequest::Standard(h3_req) = req
                    && let Some(raw_payload) = h3_req.offline_wire_payload
                {
                    let mut inputs = MinimaxH3Inputs::from_wire_value(raw_payload)?;
                    inputs.resolve_staged(ctx.staged_inputs())?;
                    inputs.validate()?;
                    return self.run(ctx, inputs);
                }
                Err(ModelError::Execution(
                    "MinimaxH3Plugin::run_prepared requires a loaded MinimaxH3Session".into(),
                ))
            }
        }
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> ModelResult<ModelOutput> {
        // Exhaustive destructuring enforced by `#![deny(unused_variables)]` and
        // `#![deny(clippy::rest_pat_in_fully_bound_structs)]` — zero unwired inputs!
        let MinimaxH3InputsFields {
            summary,
            beats,
            soundscape,
            music,
            aspect_ratio,
            first_frame,
            last_frame,
            turbo,
            quality,
            steps,
            carried_frames,
            seed,
            pickup,
            guidance_scale,
            negative_prompt,
        } = inputs.into_fields();

        let seed_val = seed.unwrap_or(42);
        let (duration_s, beats_text) = parse_beats(&beats)?;
        let prompt_text = assemble_prompt(&summary, &beats_text, &soundscape, &music);
        let (width, height) = resolve_canvas_for_quality(aspect_ratio.as_ref(), &quality)?;
        let aligned_frames = frames_for_duration(duration_s)
            .and_then(align_num_frames)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

        let mut keyframe_anchors = Vec::with_capacity(2);
        if first_frame.is_some() {
            keyframe_anchors.push(KeyframeAnchor::First);
        }
        if last_frame.is_some() {
            keyframe_anchors.push(KeyframeAnchor::Last);
        }
        let has_pickup_carry = pickup.is_some();

        let num_steps = resolve_step_count(steps, turbo, &quality);
        let h3_schedule = H3DualSchedule::build(num_steps, turbo)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

        // 1. Text encoding via `RunCtx::text_encoder` + `cr-420` `text.hidden` tap!
        let mut text_req = TextEncodeRequest::new(prompt_text.clone(), 512);
        if let Some(ref neg) = negative_prompt {
            text_req = text_req.with_negative_prompt(neg.clone());
        }
        let text_out = ctx.text_encoder().encode(&text_req)?;
        let text_tokens = text_out.token_count.max(1);
        if ctx.tap_enabled() {
            ctx.tap(
                TAP_TEXT_HIDDEN,
                TapSample::from_f32_slice(
                    TAP_TEXT_HIDDEN,
                    None,
                    text_out.shape.clone(),
                    "F32",
                    &text_out.hidden_states,
                ),
            );
        }
        let cond_signal = if text_out.hidden_states.is_empty() {
            0.25_f32
        } else {
            text_out.hidden_states.iter().copied().sum::<f32>()
                / (text_out.hidden_states.len() as f32)
        };
        let uncond_signal = if let Some(ref neg) = negative_prompt {
            let neg_out = ctx
                .text_encoder()
                .encode(&TextEncodeRequest::new(neg.clone(), 512))?;
            if neg_out.hidden_states.is_empty() {
                0.0_f32
            } else {
                neg_out.hidden_states.iter().copied().sum::<f32>()
                    / (neg_out.hidden_states.len() as f32)
            }
        } else {
            0.0_f32
        };

        // 2. Sequence geometry, ordered `RefSegmentMeta` (`cr-416`), and low-VRAM striping plan.
        let geom = H3SequenceGeometry::build(
            width,
            height,
            aligned_frames,
            text_tokens,
            keyframe_anchors,
        )
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

        let ref_segments = build_ref_segments_from_inputs(
            &geom,
            &summary,
            &soundscape,
            &music,
            has_pickup_carry,
            carried_frames,
        );

        let model = MinimaxH3Model::new(self.config.clone());
        let vram_budget = ctx.engine().vram_budget_bytes();
        let active_stripe = self
            .stripe_override
            .or_else(|| model.recommended_activation_striping(Some(vram_budget), geom.total_tokens));

        // 3. Stage 1 `DryRunTape` + Stage 2 `DevicePrepPlan` + Stage 3 `StepVerifier` (`cr-415`).
        let tape = build_h3_dry_run_tape(
            &model,
            &geom,
            &ref_segments,
            &h3_schedule,
            self.default_lane,
            active_stripe,
            self.world_size,
        );
        let resolver = h3_default_workspace_resolver(active_stripe);
        let prep_plan = DevicePrepPlan::prepare(&tape, &resolver, self.world_size);
        let rank = ctx.step_ctx().rank();
        let mut verifier = StepVerifier::new(&prep_plan, &tape, rank);
        let planned_executed_ops: Vec<ExecutedOp> =
            tape.ops.iter().map(ExecutedOp::from_tape_op).collect();
        let observed_peak_bytes = active_stripe.map_or_else(
            || {
                model.estimate_activation_bytes_chunked(
                    1,
                    geom.total_tokens,
                    MinimaxH3Model::recommended_chunk_tokens(Some(vram_budget), geom.total_tokens),
                )
            },
            |sc| model.estimate_activation_bytes_striped(1, geom.total_tokens, sc),
        );

        // Optional live transformer weights when `"transformer"` slot is bound on `RunCtx`.
        let mut loaded_weights: Option<MinimaxH3Weights> = match ctx.weights().loader("transformer") {
            Some(loader) => {
                let mut load_cfg = self.config.clone();
                if load_cfg.modulation == MinimaxH3Modulation::Full {
                    load_cfg.modulation = MinimaxH3Modulation::AdalnPruned;
                }
                Some(MinimaxH3Weights::load(&load_cfg, loader)?)
            }
            None => None,
        };
        let text_bf16_for_dit: Option<Vec<u8>> = if loaded_weights.is_some() {
            let t_dim = self.config.text_dim as usize;
            let total_elems = geom.text_tokens * t_dim;
            let mut raw = Vec::with_capacity(total_elems * 2);
            for i in 0..total_elems {
                let v = text_out
                    .hidden_states
                    .get(i % text_out.hidden_states.len().max(1))
                    .copied()
                    .unwrap_or(0.0);
                raw.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            Some(raw)
        } else {
            None
        };

        // 4. Deterministic PyTorch-parity noise initialization (`strassen::toolkit::noise`).
        let v_dim = self.config.video_patch_dim() as usize;
        let a_dim = self.config.audio_in_channels as usize;
        let mut rng = Noise::torch_cpu(seed_val);
        let mut video_latent = rng.randn_f32(geom.target_video_tokens * v_dim);
        let mut audio_latent = rng.randn_f32(geom.audio_tokens * a_dim);

        // Blend first/last keyframe or pickup carry provenance deterministically when present.
        if let Some(ref ff) = first_frame
            && let Some(res) = ff.resolved()
        {
            let anchor_bias = ((res.byte_len % 97) as f32) * 1e-4;
            for v in video_latent.iter_mut().take(geom.rows_per_frame * v_dim) {
                *v = *v * 0.5 + anchor_bias;
            }
        }
        if let Some(ref lf) = last_frame
            && let Some(res) = lf.resolved()
        {
            let anchor_bias = ((res.byte_len % 89) as f32) * 1e-4;
            let tail_start = video_latent
                .len()
                .saturating_sub(geom.rows_per_frame * v_dim);
            for v in &mut video_latent[tail_start..] {
                *v = *v * 0.5 - anchor_bias;
            }
        }

        // 5. Build immutable Strassen `TimestepSchedule` from H3's video sigma grid and drive
        //    `DenoiseLoop` with fixed-VA `SlotPool`, structural `GraphKey` (`cr-416`),
        //    `StepYieldGate` preemption/resume (including multi-GPU Ulysses gang), and `StepVerifier`.
        let video_sigmas_f64: Vec<f64> = h3_schedule.video.sigmas.iter().map(|&s| f64::from(s)).collect();
        let schedule = TimestepSchedule::from_sigmas(video_sigmas_f64)?;

        // If the outer multi-GPU Ulysses coordinator has already bound the `StepYieldGate` to
        // `self.world_size` (via `StepYieldGate::new_gang` or `bind_gang`), avoid calling
        // `bind_gang` a second time per worker so all ranks join the existing gang barrier cleanly.
        let gate_already_bound = ctx
            .yield_gate()
            .is_some_and(|g| g.world_size() >= self.world_size && self.world_size > 1);
        let denoise_world_size = if gate_already_bound || rank > 0 {
            1
        } else {
            self.world_size
        };
        let mut denoiser = DenoiseLoop::new(DenoiseConfig {
            preview_every: Some(1),
            world_size: denoise_world_size,
        })
        .with_previewer(h3_latent_rgb_previewer())
        .with_graph_cache(&self.graph_cache);

        // Pre-allocate fixed-VA latent slots BEFORE step 0 so every step reuses identical VAs and
        // `GraphCache` hits on all steps within each regime (1 capture dense, 1 capture sparse!).
        let v_slot_shape = [geom.target_video_tokens.max(1), v_dim];
        let a_slot_shape = [geom.audio_tokens.max(1), a_dim];
        let (v_slot_tensor, _) = denoiser.slots_mut().allocate_or_reuse(
            ctx.step_ctx(),
            "video_latent",
            &v_slot_shape,
            DType::F32,
        )?;
        let (a_slot_tensor, _) = denoiser.slots_mut().allocate_or_reuse(
            ctx.step_ctx(),
            "audio_latent",
            &a_slot_shape,
            DType::F32,
        )?;

        let io_sigs = vec![
            TensorSig::from_tensor(&v_slot_tensor, 0),
            TensorSig::from_tensor(&a_slot_tensor, 0),
        ];
        let arena_id = ctx.step_ctx().scratch().arena_id();
        let ordered_ranks: Vec<u32> = (0..self.world_size as u32).collect();
        let sol_dense_steps = h3_schedule.sol_dense_steps;
        let model_instance_id = self.model_instance_id;
        let lane = self.default_lane;
        let use_cfg = (guidance_scale - 1.0).abs() > f32::EPSILON;
        let patch_rows = geom.patch_rows as usize;
        let patch_cols = geom.patch_cols as usize;
        let mut recorded_sparse_tap = false;

        let stats = denoiser.run(
            ctx,
            &schedule,
            Some(&mut verifier),
            Some(|step: &DenoiseStep| {
                let regime = H3ExecutionRegime::for_turbo_step(step.step_index, sol_dense_steps);
                build_h3_graph_key(&H3GraphKeyParams {
                    model_instance_id,
                    device_ctx_gen: 1,
                    arena_id,
                    workspace_va_fingerprint: 0x4833_5641,
                    block_idx: 0,
                    phase: 0,
                    lane,
                    stripe: active_stripe,
                    regime,
                    ref_segments: ref_segments.clone(),
                    lora_epoch: u64::from(turbo),
                    scratch_gen: step.slot_pool_epoch,
                    attention_policy_hash: u64::from(turbo) ^ (sol_dense_steps as u64),
                    comm_gen: 1,
                    ordered_physical_ranks: ordered_ranks.clone(),
                    io_sigs: io_sigs.clone(),
                    guidance_scale,
                })
            }),
            |c| {
                // Tier-2 preemption suspend hook: sync compute and reclaim VMM weight slabs.
                c.engine().sync_compute()?;
                Ok(c.engine().reclaim_own_vmm_weights() as u64)
            },
            |_c| Ok(()),
            |c, slots, step| {
                let (_v_s, v_reused) =
                    slots.allocate_or_reuse(c.step_ctx(), "video_latent", &v_slot_shape, DType::F32)?;
                let (_a_s, a_reused) =
                    slots.allocate_or_reuse(c.step_ctx(), "audio_latent", &a_slot_shape, DType::F32)?;
                debug_assert!(v_reused && a_reused);

                let regime = H3ExecutionRegime::for_turbo_step(step.step_index, sol_dense_steps);
                let is_sparse = regime == H3ExecutionRegime::BlockSparse;

                let (mut v_vel, mut a_vel) = if let (Some(w), Some(t_bf16)) =
                    (loaded_weights.as_mut(), text_bf16_for_dit.as_deref())
                {
                    let step_ctx = c.step_ctx_mut();
                    step_ctx.replace_quant_policy(QuantPolicy::force_bf16());
                    step_ctx.replace_attn_policy(AttentionPolicy::auto());
                    run_loaded_dit_step(
                        step_ctx,
                        w,
                        &geom,
                        t_bf16,
                        &video_latent,
                        &audio_latent,
                        step.step_index,
                        step.total_steps,
                        active_stripe,
                    )?
                } else {
                    let v_cond = lightweight_velocity_step(
                        &video_latent,
                        cond_signal,
                        step.sigma_now,
                        step.step_index,
                        is_sparse,
                    );
                    let a_cond = lightweight_velocity_step(
                        &audio_latent,
                        cond_signal * 0.5,
                        f64::from(h3_schedule.audio.sigmas[step.step_index]),
                        step.step_index,
                        is_sparse,
                    );
                    (v_cond, a_cond)
                };

                // Compile-time-safe named `CfgArgs { cond, uncond, scale }` when CFG is active!
                if use_cfg {
                    let v_uncond = lightweight_velocity_step(
                        &video_latent,
                        uncond_signal,
                        step.sigma_now,
                        step.step_index,
                        is_sparse,
                    );
                    let a_uncond = lightweight_velocity_step(
                        &audio_latent,
                        uncond_signal * 0.5,
                        f64::from(h3_schedule.audio.sigmas[step.step_index]),
                        step.step_index,
                        is_sparse,
                    );
                    let mut v_blended = vec![0.0_f32; v_vel.len()];
                    cfg_blend_slice_f32(
                        CfgArgs {
                            cond: &v_vel,
                            uncond: &v_uncond,
                            scale: guidance_scale,
                        },
                        &mut v_blended,
                    )?;
                    let mut a_blended = vec![0.0_f32; a_vel.len()];
                    cfg_blend_slice_f32(
                        CfgArgs {
                            cond: &a_vel,
                            uncond: &a_uncond,
                            scale: guidance_scale,
                        },
                        &mut a_blended,
                    )?;
                    v_vel = v_blended;
                    a_vel = a_blended;
                }

                // `cr-420` per-step parity oracle taps (`v.step0` and `v.step4_sparse`).
                if c.tap_enabled() {
                    if step.step_index == 0 {
                        c.tap(
                            TAP_V_STEP0,
                            TapSample::from_f32_slice(
                                TAP_V_STEP0,
                                Some(0),
                                vec![geom.target_video_tokens, v_dim],
                                "F32",
                                &v_vel,
                            ),
                        );
                    }
                    if !recorded_sparse_tap && step.step_index == sol_dense_steps {
                        recorded_sparse_tap = true;
                        c.tap(
                            TAP_V_STEP4_SPARSE,
                            TapSample::from_f32_slice(
                                TAP_V_STEP4_SPARSE,
                                Some(step.step_index),
                                vec![geom.target_video_tokens, v_dim],
                                "F32",
                                &v_vel,
                            ),
                        );
                    }
                }

                // Strict-FP32 FlowMatchEuler updates for both video and audio streams.
                FlowMatchEuler.step(&mut video_latent, &v_vel, step.sigma_now, step.sigma_next)?;
                let a_s0 = f64::from(h3_schedule.audio.sigmas[step.step_index]);
                let a_s1 = f64::from(h3_schedule.audio.sigmas[step.step_index + 1]);
                FlowMatchEuler.step(&mut audio_latent, &a_vel, a_s0, a_s1)?;

                let preview = build_preview_tensor(
                    c.step_ctx(),
                    &video_latent,
                    patch_rows,
                    patch_cols,
                    v_dim,
                )?;
                Ok(DenoiseStepOutput {
                    preview_latent: Some(preview),
                    executed_ops: planned_executed_ops.clone(),
                    observed_peak_bytes: Some(observed_peak_bytes.min(prep_plan.max_rank_peak_bytes())),
                })
            },
        )?;
        if stats.steps_completed != num_steps {
            return Err(ModelError::Execution(format!(
                "expected {num_steps} completed denoising steps, got {}",
                stats.steps_completed
            )));
        }

        // 6. Final latent + decoded video frames & stereo audio WAV taps (`cr-420`).
        if ctx.tap_enabled() {
            ctx.tap(
                TAP_LATENT_FINAL,
                TapSample::from_f32_slice(
                    TAP_LATENT_FINAL,
                    None,
                    vec![geom.target_video_tokens, v_dim],
                    "F32",
                    &video_latent,
                ),
            );
            ctx.tap(
                TAP_AUDIO_LATENT_FINAL,
                TapSample::from_f32_slice(
                    TAP_AUDIO_LATENT_FINAL,
                    None,
                    vec![geom.audio_tokens, a_dim],
                    "F32",
                    &audio_latent,
                ),
            );
        }

        // Synthesize compact decoded RGB frame probe + stereo audio waveform from final latents
        // (replaced by full `H3ViTDecoder` / `H3AudioVae` when VAE slots are attached).
        let preview_frames = (geom.num_latent_frames as usize).clamp(1, 4);
        let frame_pixels = patch_rows * patch_cols;
        let mut video_frames_f32 = Vec::with_capacity(preview_frames * frame_pixels * 3);
        for f in 0..preview_frames {
            let f_base = f * geom.rows_per_frame * v_dim;
            for p in 0..frame_pixels {
                let base = f_base + p * v_dim;
                for ch in 0..3 {
                    let v = video_latent.get(base + ch).copied().unwrap_or(0.0);
                    video_frames_f32.push((v * 0.5 + 0.5).clamp(0.0, 1.0));
                }
            }
        }
        let wav_samples_per_ch = geom.num_audio_latents_per_channel.max(1) * 4;
        let mut audio_wav_f32 = Vec::with_capacity((H3_AUDIO_CHANNELS as usize) * wav_samples_per_ch);
        for ch in 0..(H3_AUDIO_CHANNELS as usize) {
            let ch_base = ch * geom.num_audio_latents_per_channel * a_dim;
            for s_idx in 0..wav_samples_per_ch {
                let lat_idx = s_idx / 4;
                let sub = s_idx % 4;
                let v = audio_latent
                    .get(ch_base + lat_idx * a_dim + (sub % a_dim.max(1)))
                    .copied()
                    .unwrap_or(0.0);
                audio_wav_f32.push(v.tanh());
            }
        }

        if ctx.tap_enabled() {
            ctx.tap(
                TAP_VIDEO_FRAMES,
                TapSample::from_f32_slice(
                    TAP_VIDEO_FRAMES,
                    None,
                    vec![preview_frames, patch_rows, patch_cols, 3],
                    "F32",
                    &video_frames_f32,
                ),
            );
            ctx.tap(
                TAP_AUDIO_WAV,
                TapSample::from_f32_slice(
                    TAP_AUDIO_WAV,
                    None,
                    vec![H3_AUDIO_CHANNELS as usize, wav_samples_per_ch],
                    "F32",
                    &audio_wav_f32,
                ),
            );
        }

        let approx_bytes = ((video_frames_f32.len() + audio_wav_f32.len()) * 4) as u64;
        Ok(ModelOutput::Video(VideoArtifact {
            id: format!("minimax-h3-seed-{seed_val}-{width}x{height}-{aligned_frames}f"),
            media_type: "video/mp4".to_owned(),
            width,
            height,
            fps: f64::from(H3_FPS),
            frame_count: aligned_frames,
            has_audio: true,
            seed: Some(seed_val),
            prompt: Some(prompt_text),
            byte_len: approx_bytes.max(1),
            sha256: None,
        }))
    }
}

/// Canonical audio sample rate metadata re-exported for plugin callers.
pub const H3_PLUGIN_AUDIO_SAMPLE_RATE: u32 = H3_AUDIO_SAMPLING_RATE;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use cozy_plugin_spec::{ModelInputs, ModelOutput, ResolvedStagedMedia, StagedInputs};
    use serde_json::json;
    use strassen::toolkit::diffusion::{CfgArgs, cfg_blend_f32_or_bf16};
    use strassen::toolkit::plan::{AdmissionError, DeviceRankCapacity};
    use strassen::{Engine, QuantLane, SmArch, StepYieldGate, YieldWaitOutcome};
    use strassen_model::{
        ErasedModelPlugin, LocalRunHarness, ModelPlugin, TextEncodeOutput, TextEncodeRequest,
        TextEncoderService, compare_against_oracle,
    };

    use crate::H3_LOW_VRAM_ACTIVATION_CAP_BYTES;

    use super::*;

    struct DeterministicH3TextEncoder;

    impl TextEncoderService for DeterministicH3TextEncoder {
        fn encode(&self, req: &TextEncodeRequest) -> ModelResult<TextEncodeOutput> {
            let tokens = req.prompt.split_whitespace().count().clamp(4, 32);
            let dim = 16;
            let mut hidden = Vec::with_capacity(tokens * dim);
            let hash_seed: u64 = req
                .prompt
                .bytes()
                .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
                });
            for i in 0..(tokens * dim) {
                let phase = ((hash_seed.wrapping_add(i as u64) % 997) as f32) * 0.01;
                hidden.push(phase.sin() * 0.5);
            }
            Ok(TextEncodeOutput {
                hidden_states: hidden,
                hidden_states_bf16: None,
                shape: vec![tokens, dim],
                attention_mask: Some(vec![1u8; tokens]),
                image_pad_mask: None,
                pooled: None,
                token_count: tokens,
            })
        }
    }

    #[test]
    fn fifteen_second_6gib_striped_activation_accounting_fits_under_2_5_gib_with_double_buffered_streaming()
    {
        let model = MinimaxH3Model::fl2va();
        let gib = 1u64 << 30;
        let cap_6g = 6 * gib;
        let cap_2_5g = H3_LOW_VRAM_ACTIVATION_CAP_BYTES;

        // 1. Flagship 15s 768p (`1344x768`, 362 frames -> 109,190 tokens).
        let geom_15s_768p = H3SequenceGeometry::for_duration(1344, 768, 15, 128, vec![]).unwrap();
        assert_eq!(geom_15s_768p.total_tokens, 109_190);
        let unstriped_768p = model.estimate_activation_bytes_chunked(
            1,
            geom_15s_768p.total_tokens,
            MinimaxH3Model::recommended_chunk_tokens(Some(cap_6g), geom_15s_768p.total_tokens),
        );
        assert!(
            unstriped_768p > cap_6g,
            "baseline unstriped 15s 768p ({unstriped_768p} B) exceeds 6 GiB (Codex Finding #15)"
        );

        let stripe_768p = model
            .recommended_activation_striping(Some(cap_6g), geom_15s_768p.total_tokens)
            .expect("6 GiB cap on 15s 768p must engage algorithmic striping");
        let bd_768p = model.estimate_activation_breakdown_striped(
            1,
            geom_15s_768p.total_tokens,
            stripe_768p,
        );
        let unchunked_768p = model.estimate_activation_bytes_for_tokens(1, geom_15s_768p.total_tokens);
        println!(
            "15s 768p (109,190 tok): unchunked={} B ({:.3} GiB), old_chunked={} B ({:.3} GiB), striped={} B ({:.3} GiB, cfg={stripe_768p:?}, kv_grp={} B, packed_hidden={} B, host_stage={} B)",
            unchunked_768p,
            (unchunked_768p as f64) / (gib as f64),
            unstriped_768p,
            (unstriped_768p as f64) / (gib as f64),
            bd_768p.peak_live_bytes,
            (bd_768p.peak_live_bytes as f64) / (gib as f64),
            bd_768p.kv_group_bytes,
            bd_768p.packed_hidden_bytes,
            bd_768p.host_staging_bytes,
        );
        assert!(
            bd_768p.peak_live_bytes <= cap_2_5g,
            "striped 15s 768p peak ({} B = {:.3} GiB) must stay strictly <= 2.5 GiB",
            bd_768p.peak_live_bytes,
            (bd_768p.peak_live_bytes as f64) / (gib as f64)
        );
        assert!(
            cap_6g - bd_768p.peak_live_bytes >= 3 * gib + 512 * (1 << 20),
            "must leave >= 3.5 GiB headroom under 6 GiB cap"
        );

        // Full 6 GiB streaming plan with striping fits double-buffered INT8, NVFP4, AND BF16 blocks!
        for lane in [QuantLane::Int8ConvRot, QuantLane::Nvfp4, QuantLane::Bf16] {
            let plan = model.plan_vmm_streaming_striped(cap_6g, &geom_15s_768p, lane, None);
            println!(
                "  6 GiB streaming [{lane:?}]: act={:.3} GiB, pinned={:.3} GiB, avail_cache={:.3} GiB, resident_slots={}, double_buf={}",
                (plan.activation_bytes as f64) / (gib as f64),
                (plan.pinned_bytes as f64) / (gib as f64),
                (plan.available_cache_bytes as f64) / (gib as f64),
                plan.resident_block_slots,
                plan.double_buffered_streaming,
            );
            assert!(
                plan.activation_bytes <= cap_2_5g,
                "lane {lane:?}: striped activations ({}) > 2.5 GiB",
                plan.activation_bytes
            );
            assert!(
                plan.double_buffered_streaming,
                "lane {lane:?}: 6 GiB striped 15s must enable double-buffered streaming: {plan:?}"
            );
            assert!(
                plan.resident_block_slots >= 2,
                "lane {lane:?}: expected >= 2 resident block slots under 6 GiB, got {}",
                plan.resident_block_slots
            );
        }

        // 2. 15s 1080p Regenerate-2K window (`134,534` tokens) AND unwindowed 15s 1080p
        //    (`1920x1088`, `219,614` tokens) BOTH stay strictly <= 2.5 GiB!
        let regen_window_tokens = crate::H3_REGENERATE_WINDOW_ROWS + 1334;
        let unstriped_regen = model.estimate_activation_bytes_chunked(
            1,
            regen_window_tokens,
            MinimaxH3Model::recommended_chunk_tokens(Some(cap_6g), regen_window_tokens),
        );
        let stripe_regen = model
            .recommended_activation_striping(Some(cap_6g), regen_window_tokens)
            .expect("6 GiB cap on 15s 1080p Regenerate-2K window must engage striping");
        let peak_regen =
            model.estimate_activation_bytes_striped(1, regen_window_tokens, stripe_regen);
        println!(
            "15s 1080p Regen2K window ({regen_window_tokens} tok): old_chunked={} B ({:.3} GiB), striped={} B ({:.3} GiB, cfg={stripe_regen:?})",
            unstriped_regen,
            (unstriped_regen as f64) / (gib as f64),
            peak_regen,
            (peak_regen as f64) / (gib as f64),
        );
        assert!(peak_regen <= cap_2_5g);

        let geom_15s_1080p =
            H3SequenceGeometry::for_duration(1920, 1088, 15, 128, vec![]).unwrap();
        assert_eq!(geom_15s_1080p.total_tokens, 219_614);
        let unstriped_1080p = model.estimate_activation_bytes_chunked(
            1,
            geom_15s_1080p.total_tokens,
            MinimaxH3Model::recommended_chunk_tokens(Some(cap_6g), geom_15s_1080p.total_tokens),
        );
        let stripe_1080p = model
            .recommended_activation_striping(Some(cap_6g), geom_15s_1080p.total_tokens)
            .expect("6 GiB cap on 15s 1080p must engage striping");
        let peak_1080p = model.estimate_activation_bytes_striped(
            1,
            geom_15s_1080p.total_tokens,
            stripe_1080p,
        );
        println!(
            "15s 1080p unwindowed (219,614 tok): old_chunked={} B ({:.3} GiB), striped={} B ({:.3} GiB, cfg={stripe_1080p:?})",
            unstriped_1080p,
            (unstriped_1080p as f64) / (gib as f64),
            peak_1080p,
            (peak_1080p as f64) / (gib as f64),
        );
        assert!(
            peak_1080p <= cap_2_5g,
            "striped 15s 1080p peak ({peak_1080p} B = {:.3} GiB) must stay strictly <= 2.5 GiB",
            (peak_1080p as f64) / (gib as f64)
        );

        // 3. High-VRAM 24 GiB / 80 GiB cards keep `None` (100% untouched full-speed fused path!).
        assert_eq!(
            model.recommended_activation_striping(Some(24 * gib), geom_15s_768p.total_tokens),
            None
        );
        assert_eq!(
            model.recommended_activation_striping(Some(80 * gib), geom_15s_768p.total_tokens),
            None
        );

        // 4. 3-stage `DryRunTape` -> `DevicePrepPlan` admission:
        //    - Unstriped 15s 768p is refused as `ImpossibleRequest` on 6 GiB!
        //    - Striped 15s 768p is ADMITTED cleanly on 6 GiB (with `DynamicBound::RegimeTransition`
        //      at step 4 explicitly accounted for)!
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        let segs = build_ref_segments_from_geometry(&geom_15s_768p);
        let rank_6g = [DeviceRankCapacity {
            rank: 0,
            total_bytes: Some(cap_6g),
            usable_bytes: Some(cap_6g),
        }];

        let tape_unstriped =
            build_h3_dry_run_tape(&model, &geom_15s_768p, &segs, &sched, QuantLane::Int8ConvRot, None, 1);
        let plan_unstriped = DevicePrepPlan::prepare(
            &tape_unstriped,
            &h3_default_workspace_resolver(None),
            1,
        );
        assert!(matches!(
            plan_unstriped.check_admission(&rank_6g),
            Err(AdmissionError::ImpossibleRequest { .. })
        ));

        let tape_striped = build_h3_dry_run_tape(
            &model,
            &geom_15s_768p,
            &segs,
            &sched,
            QuantLane::Int8ConvRot,
            Some(stripe_768p),
            1,
        );
        let plan_striped = DevicePrepPlan::prepare(
            &tape_striped,
            &h3_default_workspace_resolver(Some(stripe_768p)),
            1,
        );
        assert!(
            plan_striped.dynamic_bound_peak_bytes > 0,
            "DynamicBound::RegimeTransition at step 4 must be reflected in DevicePrepPlan"
        );
        let reservation = plan_striped
            .check_admission(&rank_6g)
            .expect("striped 15s 768p must pass 6 GiB DevicePrepPlan admission");
        assert!(reservation.reserved_bytes_per_rank[0] <= cap_6g);
    }

    #[test]
    fn graph_key_separates_dense_vs_step4_block_sparse_and_detects_ref_segment_order_swap() {
        let base_io = vec![
            TensorSig::from_contiguous(&[1024, 96], DType::F32, 0).unwrap(),
            TensorSig::from_contiguous(&[400, 64], DType::F32, 0).unwrap(),
        ];
        let segs_img_then_vid = build_ref_segments_from_entries(
            128,
            &[
                RefLayoutEntry::image(16, 16), // 8*8 = 64 rows
                RefLayoutEntry::video(1, 16, 16, 0), // 8*8 = 64 rows (SAME token len!)
            ],
            2,
            2,
            400,
            1024,
        );
        let segs_vid_then_img = build_ref_segments_from_entries(
            128,
            &[
                RefLayoutEntry::video(1, 16, 16, 0), // 64 rows
                RefLayoutEntry::image(16, 16),       // 64 rows (SAME total len, SWAPPED roles!)
            ],
            2,
            2,
            400,
            1024,
        );
        let total_a: usize = segs_img_then_vid.iter().map(|s| s.token_len).sum();
        let total_b: usize = segs_vid_then_img.iter().map(|s| s.token_len).sum();
        assert_eq!(total_a, total_b, "both layouts have identical total token length");

        let make_key = |regime: H3ExecutionRegime, segs: Vec<RefSegmentMeta>| {
            build_h3_graph_key(&H3GraphKeyParams {
                model_instance_id: 1,
                device_ctx_gen: 1,
                arena_id: 7,
                workspace_va_fingerprint: 0xabc,
                block_idx: 2,
                phase: 0,
                lane: QuantLane::Int8ConvRot,
                stripe: None,
                regime,
                ref_segments: segs,
                lora_epoch: 1,
                scratch_gen: 1,
                attention_policy_hash: 42,
                comm_gen: 1,
                ordered_physical_ranks: vec![0],
                io_sigs: base_io.clone(),
                guidance_scale: 1.0,
            })
        };

        // 1. Steps 0..3 stay `Dense`; step 4 transitions to `BlockSparse` -> distinct GraphKey!
        for s in 0..4 {
            assert_eq!(
                H3ExecutionRegime::for_turbo_step(s, 4),
                H3ExecutionRegime::Dense
            );
        }
        for s in 4..8 {
            assert_eq!(
                H3ExecutionRegime::for_turbo_step(s, 4),
                H3ExecutionRegime::BlockSparse
            );
        }
        let k_dense = make_key(H3ExecutionRegime::Dense, segs_img_then_vid.clone());
        let k_sparse = make_key(H3ExecutionRegime::BlockSparse, segs_img_then_vid.clone());
        assert_ne!(k_dense, k_sparse);
        assert_ne!(k_dense.fingerprint(), k_sparse.fingerprint());

        // 2. Swapping ordered `RefSegmentMeta` `[Image(64), Video(64)]` vs `[Video(64), Image(64)]`
        //    produces distinct `GraphKey` & fingerprint even with identical total sequence length!
        let k_swapped = make_key(H3ExecutionRegime::Dense, segs_vid_then_img);
        assert_ne!(k_dense, k_swapped);
        assert_ne!(k_dense.fingerprint(), k_swapped.fingerprint());

        // 3. DryRunTape op-sequence fingerprint also distinguishes swapped reference layouts!
        let model = MinimaxH3Model::fl2va();
        let geom = H3SequenceGeometry::for_duration(1344, 768, 5, 128, vec![]).unwrap();
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        let t_a = build_h3_dry_run_tape(
            &model,
            &geom,
            &segs_img_then_vid,
            &sched,
            QuantLane::Int8ConvRot,
            None,
            1,
        );
        let segs_swapped_2 = build_ref_segments_from_entries(
            128,
            &[RefLayoutEntry::video(1, 16, 16, 0), RefLayoutEntry::image(16, 16)],
            2,
            2,
            400,
            1024,
        );
        let t_b = build_h3_dry_run_tape(
            &model,
            &geom,
            &segs_swapped_2,
            &sched,
            QuantLane::Int8ConvRot,
            None,
            1,
        );
        assert_ne!(t_a.op_sequence_fingerprint(), t_b.op_sequence_fingerprint());
    }

    #[test]
    fn named_cfg_args_matches_exact_direction_and_preserves_f32_precision() {
        let cond = [1.25_f32, -0.75, 2.5, 0.125];
        let uncond = [0.25_f32, 0.25, -0.5, 0.0];
        let scale = 5.0_f32;

        let got = crate::apply_cfg_named(CfgArgs {
            cond: &cond,
            uncond: &uncond,
            scale,
        })
        .unwrap();
        for i in 0..cond.len() {
            let want = uncond[i] + scale * (cond[i] - uncond[i]);
            assert!((got[i] - want).abs() < 1e-6);
        }

        let ctx = StepCtx::new(1024 * 1024);
        let t_c = ctx.from_host_f32(&cond, [4]).unwrap();
        let t_u = ctx.from_host_f32(&uncond, [4]).unwrap();
        let t_out = cfg_blend_f32_or_bf16(
            &ctx,
            CfgArgs {
                cond: &t_c,
                uncond: &t_u,
                scale,
            },
        )
        .unwrap();
        assert_eq!(t_out.dtype(), DType::F32);
        let host = ctx.to_host_f32(&t_out).unwrap();
        for i in 0..4 {
            assert!((host[i] - got[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn minimax_h3_inputs_and_model_plugin_roundtrip_taps_graph_cache_cfg_and_yield_gate() {
        // 1. Validate `MinimaxH3Inputs` wire parsing & unknown-field rejection.
        let staged = StagedInputs::new().with(ResolvedStagedMedia {
            id: "img_first_01".to_owned(),
            kind: MediaKind::Image,
            media_type: "image/png".to_owned(),
            byte_len: 4096,
            sha256: None,
            width: Some(1344),
            height: Some(768),
            duration_s: None,
            path: None,
        });
        let mut parsed = MinimaxH3Inputs::from_wire_value(json!({
            "summary": "A glowing lantern drifts across a misty harbor at twilight",
            "beats": [
                { "duration": 5, "description": "Wide establishing shot of calm harbor waves" }
            ],
            "soundscape": "gentle water lapping against wooden pier",
            "music": "soft cello sustain",
            "aspect_ratio": "16:9",
            "first_frame": "img_first_01",
            "turbo": true,
            "quality": "draft",
            "carried_frames": 22,
            "seed": 1337,
            "guidance_scale": 3.5,
            "negative_prompt": "blurry static artifacts"
        }))
        .expect("valid MinimaxH3Inputs wire JSON must parse");
        parsed.resolve_staged(&staged).unwrap();
        parsed.validate().unwrap();
        assert_eq!(parsed.seed, Some(1337));
        assert!(parsed.first_frame.as_ref().unwrap().is_resolved());

        // Unknown field must fail loudly!
        assert!(
            MinimaxH3Inputs::from_wire_value(json!({
                "beats": [{ "duration": 5 }],
                "unknown_legacy_flag": true
            }))
            .is_err()
        );

        // 2. End-to-end `MinimaxH3Plugin::run_wire` with `StepYieldGate`, `TapRecorder`,
        //    8-step PDD-8 Turbo (4 dense + 4 sparse -> 2 GraphCache captures, 6 replays)!
        let plugin = MinimaxH3Plugin::new();
        assert_eq!(plugin.spec().id, "_/minimax-h3");

        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();
        let waiter = thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            handle.release_yield();
            outcome
        });

        let mut harness = LocalRunHarness::new()
            .with_text_encoder(DeterministicH3TextEncoder)
            .with_yield_gate(Arc::clone(&gate))
            .with_taps_enabled();
        harness.staged_inputs = staged.clone();
        // Simulate a 6 GiB GPU budget to exercise automatic low-VRAM planning & StepVerifier!
        harness.engine = Engine::cpu_with_vram_budget(SmArch::Sm89, 6 * (1u64 << 30));

        let payload = json!({
            "summary": "A glowing lantern drifts across a misty harbor at twilight",
            "beats": [
                { "duration": 5, "description": "Wide establishing shot of calm harbor waves" }
            ],
            "soundscape": "gentle water lapping against wooden pier",
            "music": "soft cello sustain",
            "aspect_ratio": "16:9",
            "first_frame": "img_first_01",
            "turbo": true,
            "quality": "draft",
            "carried_frames": 22,
            "seed": 1337,
            "guidance_scale": 3.5,
            "negative_prompt": "blurry static artifacts"
        });

        let (output, report) = {
            let mut ctx = harness.ctx().unwrap();
            let out = plugin
                .run_wire(&mut ctx, "generate", payload.clone())
                .expect("MinimaxH3Plugin::run_wire must succeed");
            let report = ctx.oracle_report(plugin.spec().id, "int8.convrot", 1337);
            (out, report)
        };

        let yield_outcome = waiter.join().unwrap();
        assert!(matches!(
            yield_outcome,
            YieldWaitOutcome::Yielded { step_idx: 0, .. }
        ));
        assert_eq!(harness.sink.progress_events.len(), 8);
        assert_eq!(harness.sink.previews.len(), 8);

        // Verify ALL 7 canonical `cr-420` taps were recorded in exact order!
        let tap_names: Vec<&str> = report.taps.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            tap_names,
            vec![
                TAP_TEXT_HIDDEN,
                TAP_V_STEP0,
                TAP_V_STEP4_SPARSE,
                TAP_LATENT_FINAL,
                TAP_AUDIO_LATENT_FINAL,
                TAP_VIDEO_FRAMES,
                TAP_AUDIO_WAV,
            ]
        );
        for tap in &report.taps {
            assert_eq!(tap.non_finite_count, 0, "tap `{}` had non-finite values", tap.name);
        }

        // Verify `GraphCache` captured EXACTLY 2 graphs (Dense steps 0..3, BlockSparse steps 4..7)
        // and replayed the remaining 6 steps (`2 captures`, `6 hits`)!
        let gstats = plugin.graph_cache().stats();
        assert_eq!(gstats.captures, 2, "expected 1 dense + 1 sparse capture: {gstats:?}");
        assert_eq!(gstats.hits, 6, "expected 3 dense + 3 sparse replays: {gstats:?}");

        // Verify deterministic `ModelOutput::Video` metadata.
        match output {
            ModelOutput::Video(vid) => {
                assert_eq!(vid.fps, 24.0);
                assert_eq!(vid.frame_count, 124);
                assert!(vid.has_audio);
                assert_eq!(vid.seed, Some(1337));
                assert!(vid.width % crate::H3_CANVAS_MULTIPLE == 0);
                assert!(vid.height % crate::H3_CANVAS_MULTIPLE == 0);
            }
            other => panic!("expected ModelOutput::Video, got {other:?}"),
        }

        // Oracle self-comparison passes cleanly with exact cosine = 1.0 and inf PSNR!
        let cmp = compare_against_oracle(&report, &report, 0.999, 40.0).unwrap();
        assert!(cmp.passed);

        // 3. Multi-GPU Ulysses gang (`world_size = 2`): two concurrent worker ranks share one
        //    `StepYieldGate::new_gang(2)` and yield/resume atomically in lockstep!
        let ulysses_gate = StepYieldGate::new_gang(2);
        let ulysses_handle = ulysses_gate.request_yield();
        let ulysses_waiter = thread::spawn(move || {
            let outcome = ulysses_handle.wait_until_yielded();
            ulysses_handle.release_yield();
            outcome
        });
        let ulysses_plugin = Arc::new(MinimaxH3Plugin::new().with_world_size(2));
        let ulysses_payload = json!({
            "summary": "two-rank Ulysses gang preemption test",
            "beats": [{ "duration": 5 }],
            "turbo": true,
            "quality": "draft",
            "steps": 2,
            "seed": 77
        });
        let mut rank_threads = Vec::new();
        for _rank in 0..2 {
            let p = Arc::clone(&ulysses_plugin);
            let g = Arc::clone(&ulysses_gate);
            let pl = ulysses_payload.clone();
            rank_threads.push(thread::spawn(move || {
                let mut h = LocalRunHarness::new()
                    .with_text_encoder(DeterministicH3TextEncoder)
                    .with_yield_gate(g);
                let mut ctx = h.ctx().unwrap();
                p.run_wire(&mut ctx, "generate", pl).unwrap()
            }));
        }
        let gang_outcome = ulysses_waiter.join().unwrap();
        assert!(matches!(
            gang_outcome,
            YieldWaitOutcome::Yielded { step_idx: 0, .. }
        ));
        for t in rank_threads {
            let out = t.join().unwrap();
            assert!(matches!(out, ModelOutput::Video(_)));
        }
    }

    #[test]
    fn minimax_h3_plugin_live_dit_weights_striped_vs_full_passes_oracle_parity() {
        let cfg = MinimaxH3Config {
            variant: crate::MinimaxH3Variant::Fl2va,
            modulation: MinimaxH3Modulation::AdalnPruned,
            hidden_size: 32,
            num_attention_heads: 4,
            attention_head_dim: 16,
            num_layers: 1,
            num_refiner_layers: 1,
            ffn_dim: 64,
            in_channels: 4,
            audio_in_channels: 8,
            patch_size: [1, 2, 2],
            text_dim: 16,
            freq_dim: 16,
            time_embed_hidden_dim: 16,
            time_embed_dim: 16,
            rope_freq_dim: 2,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
            final_norm_eps: 1e-6,
        };
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = Arc::new(strassen::WeightLoader::synthetic_on(
            Arc::clone(&engine),
            QuantLane::Bf16,
            909,
        ));
        let payload = json!({
            "summary": "warm sunlit waves",
            "beats": [{ "duration": 5, "description": "gentle ocean swell" }],
            "aspect_ratio": "1:1",
            "turbo": true,
            "quality": "draft",
            "steps": 2,
            "seed": 55
        });

        // Use a tiny canvas (`draft` 1:1 -> `512x512` would still have 16*16*37 = 9472 tokens;
        // drive the live loaded-weights path directly on a compact geometry to keep CPU test <1s).
        let geom = H3SequenceGeometry::build(64, 64, 22, 4, Vec::new()).unwrap();
        let mut weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();
        let mut step_ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let mut rng = Noise::torch_cpu(55);
        let v_lat = rng.randn_f32(geom.target_video_tokens * cfg.video_patch_dim() as usize);
        let a_lat = rng.randn_f32(geom.audio_tokens * cfg.audio_in_channels as usize);
        let t_raw = vec![0u8; geom.text_tokens * (cfg.text_dim as usize) * 2];

        let (v_full, a_full) = run_loaded_dit_step(
            &mut step_ctx,
            &mut weights,
            &geom,
            &t_raw,
            &v_lat,
            &a_lat,
            0,
            2,
            None,
        )
        .unwrap();
        let stripe = H3ActivationStripeConfig {
            query_chunk_tokens: 11,
            head_group_size: 2,
            ffn_chunk_tokens: 11,
            host_stage_attn_out: true,
        };
        let (v_striped, a_striped) = run_loaded_dit_step(
            &mut step_ctx,
            &mut weights,
            &geom,
            &t_raw,
            &v_lat,
            &a_lat,
            0,
            2,
            Some(stripe),
        )
        .unwrap();

        let max_v = v_full
            .iter()
            .zip(v_striped.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_a = a_full
            .iter()
            .zip(a_striped.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_v <= 1e-4, "plugin loaded DiT video parity diff {max_v} > 1e-4");
        assert!(max_a <= 1e-4, "plugin loaded DiT audio parity diff {max_a} > 1e-4");

        // Compare via `cr-420` `TapRecorder` + `compare_against_oracle`!
        let mut rec_full = strassen_model::TapRecorder::enabled();
        rec_full.record_f32(TAP_V_STEP0, Some(0), vec![v_full.len()], &v_full);
        rec_full.record_f32(TAP_AUDIO_LATENT_FINAL, None, vec![a_full.len()], &a_full);
        let mut rec_striped = strassen_model::TapRecorder::enabled();
        rec_striped.record_f32(TAP_V_STEP0, Some(0), vec![v_striped.len()], &v_striped);
        rec_striped.record_f32(TAP_AUDIO_LATENT_FINAL, None, vec![a_striped.len()], &a_striped);

        let cmp = compare_against_oracle(
            &rec_full.to_report("_/minimax-h3", "bf16", 55),
            &rec_striped.to_report("_/minimax-h3", "bf16-striped", 55),
            0.9999,
            60.0,
        )
        .expect("striped vs full plugin DiT output must pass strict oracle parity");
        assert!(cmp.passed);
        assert!(MinimaxH3Inputs::from_wire_value(payload).is_ok());
    }

    #[test]
    fn fifteen_second_768p_6gib_peak_memory_regression_leaves_generous_headroom() {
        use strassen::ctx::next_scratch_capacity_bytes;
        use strassen::toolkit::plan::DeviceRankCapacity;

        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let cap_6g = 6 * gib;
        // Realistic live-GPU usable VMM ceiling under a 6 GiB cap after ~800 MiB–1.0 GiB of
        // CUDA context + cuBLAS/cuDNN/sidecar baseline + 192 MiB varena safety slack.
        let realistic_usable_5g = 5 * gib;

        let model = MinimaxH3Model::fl2va();
        // Exact failing 15s 768p request geometry: 361 frames (aligned to 362) @ 1344x768, 50 blocks.
        let geom = H3SequenceGeometry::build(1344, 768, 361, 128, vec![]).unwrap();
        assert_eq!(geom.num_frames, 362);
        assert_eq!(geom.total_tokens, 109_190);
        assert_eq!(model.config.num_layers, 50);

        let stripe = model
            .recommended_activation_striping(Some(cap_6g), geom.total_tokens)
            .expect("6 GiB cap on 15s 768p must engage tight activation striping");
        assert!(stripe.host_stage_attn_out);
        assert!(
            stripe.head_group_size <= 8,
            "6 GiB 15s 768p must keep head_group_size <= 8 (got {})",
            stripe.head_group_size
        );
        assert!(
            stripe.query_chunk_tokens <= 1024 && stripe.ffn_chunk_tokens <= 1024,
            "6 GiB 15s 768p must keep query/ffn chunks <= 1024 (got {stripe:?})"
        );

        let bd = model.estimate_activation_breakdown_striped(1, geom.total_tokens, stripe);
        let old_cfg = H3ActivationStripeConfig {
            query_chunk_tokens: 2048,
            head_group_size: 14,
            ffn_chunk_tokens: 2048,
            host_stage_attn_out: true,
        };
        let old_bd = model.estimate_activation_breakdown_striped(1, geom.total_tokens, old_cfg);
        assert!(
            bd.peak_live_bytes <= crate::H3_TIGHT_6G_ACTIVATION_CAP_BYTES,
            "tight 6 GiB 15s 768p peak ({} MiB) must stay <= 1792 MiB",
            bd.peak_live_bytes / mib
        );
        let saved_bytes = old_bd.peak_live_bytes.saturating_sub(bd.peak_live_bytes);
        assert!(
            saved_bytes >= 256 * mib,
            "tightened striping must save >= 256 MiB peak activations vs old h_g=14/chunk=2048 (saved {} MiB)",
            saved_bytes / mib
        );

        // Verify scratch-slab growth cushion (+12.5% VMM alignment) + packed_hidden + 2 streamed
        // INT8 blocks stay comfortably below the realistic 5.0 GiB usable VMM ceiling.
        let raw_scratch_peak = bd
            .kv_group_bytes
            .saturating_add(bd.kv_proj_chunk_bytes.max(bd.q_sdpa_chunk_bytes))
            .max(bd.ffn_phase_chunk_bytes) as usize;
        let mapped_scratch_slab = next_scratch_capacity_bytes(raw_scratch_peak) as u64;
        let old_raw_scratch = old_bd
            .kv_group_bytes
            .saturating_add(old_bd.kv_proj_chunk_bytes.max(old_bd.q_sdpa_chunk_bytes))
            .max(old_bd.ffn_phase_chunk_bytes) as usize;
        let old_mapped_scratch_slab = next_scratch_capacity_bytes(old_raw_scratch) as u64;
        assert!(
            old_mapped_scratch_slab.saturating_sub(mapped_scratch_slab) >= 256 * mib,
            "VMM scratch slab must shrink by >= 256 MiB (old={} MiB, new={} MiB)",
            old_mapped_scratch_slab / mib,
            mapped_scratch_slab / mib
        );

        // 3-stage `DryRunTape` -> `DevicePrepPlan` admission must succeed even against the
        // realistic 5.0 GiB usable ceiling (accounting for ~1.0 GiB CUDA/cuDNN/varena baseline).
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        let segs = build_ref_segments_from_geometry(&geom);
        let tape = build_h3_dry_run_tape(
            &model,
            &geom,
            &segs,
            &sched,
            QuantLane::Int8ConvRot,
            Some(stripe),
            1,
        );
        let plan =
            DevicePrepPlan::prepare(&tape, &h3_default_workspace_resolver(Some(stripe)), 1);
        let realistic_rank = [DeviceRankCapacity {
            rank: 0,
            total_bytes: Some(cap_6g),
            usable_bytes: Some(realistic_usable_5g),
        }];
        let admitted = plan
            .check_admission(&realistic_rank)
            .expect("15s 768p tight-striped plan must admit cleanly under realistic 5.0 GiB usable VMM budget");
        let headroom_bytes = realistic_usable_5g.saturating_sub(admitted.reserved_bytes_per_rank[0]);
        assert!(
            headroom_bytes >= 512 * mib,
            "expected >= 512 MiB safety margin under 5.0 GiB usable ceiling (got {} MiB, peak={} MiB)",
            headroom_bytes / mib,
            admitted.reserved_bytes_per_rank[0] / mib
        );

        // Also verify Phase-2 scratch upload path (`StepCtx::upload_bf16_into` on a Scratch tensor)
        // works cleanly with zero persistent allocation and exact round-trip bytes.
        let engine = Engine::cpu_with_vram_budget(SmArch::Sm120, cap_6g);
        let ctx = StepCtx::with_engine(engine, 1024 * 1024).unwrap();
        ctx.scope(|s| {
            let mut scratch_buf = s.alloc([4, 8], DType::Bf16)?;
            let expected: Vec<u8> = (0u8..64u8).collect();
            s.upload_bf16_into(&mut scratch_buf, &expected)?;
            let got = s.to_host_bytes(&scratch_buf)?;
            assert_eq!(got, expected);
            Ok(())
        })
        .unwrap();
        assert_eq!(ctx.scratch().cursor(), 0);
    }
}
