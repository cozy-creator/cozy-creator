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
//! - Live session checks completed denoise observations and muxed frame counts.
//!   The offline memory estimate does not verify device execution.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_plugin_spec::{
    AspectRatio, EntrypointSpec, InputFieldSpec, ModelInputs, ModelOutput, ModelSpec, OutputKind,
    PromptInput, PromptingSpec, RuntimeKind, SlotKind, SlotSpec, StagedInputs, StagedMedia,
    entrypoint_spec,
};
use serde_json::Value;
use strassen::adapter::{AttentionPolicy, InferenceProfile, ModelWorkload};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::toolkit::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta, TensorSig};
use strassen::toolkit::plan::{
    DryRunTape, WorkspaceQuery, WorkspaceResolution, WorkspaceResolver,
};
use strassen::{DenoiseGeometry, QuantLane, SmArch, WeightLoader};
use strassen_model::plugin::DryRunOptions;
use strassen_model::{
    CompanionSlotSpec, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result as ModelResult, RunCtx, VARIANT_NAME_RESOURCE_KEY, WarmSessionKeySpec, WeightSlots,
};

use crate::checkpoints::{minimax_h3_active_variant_name, resolve_effective_trunk};
use crate::orbit::{ORBIT_GENERATED_FRAMES, OrbitLoopMode};
use crate::plates::H3AdapterKind;
use crate::plugin_video_exec::{
    MinimaxH3Session, emit_minimax_h3_output,
    ensure_h3_turbo_overlay_present, execute_minimax_h3_on_session,
    execute_minimax_h3_upscale_on_session, execute_orbit_on_session,
    resolve_h3_plate_lora_from_weights, resolve_minimax_h3_vaes,
    resolve_orbit_orb360_lora_from_weights, select_minimax_h3_checkpoints_from_weights,
};
use crate::plugin_video_req::{
    H3_DEFAULT_FULL_STEPS, H3_DEFAULT_TURBO_STEPS, MinimaxH3PreparedRequest,
    parse_minimax_h3_wire_request, resolve_canvas_from_media_dims, wire_fields_for_h3_entrypoint,
};
use crate::ref2va::{Ref2VaPackedPlan, RefKind, RefLayoutEntry, clip_latent_frames, clip_size};
use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_SAMPLING_RATE, H3_MIN_FRAMES, H3_PATCH_SIZE,
    H3_VAE_SPATIAL_COMPRESSION, H3ActivationStripeConfig, H3DualSchedule, H3SequenceGeometry,
    KeyframeAnchor, MinimaxH3Config, MinimaxH3Model, MinimaxH3Variant, align_num_frames,
    audio_latent_num_frames, video_latent_num_frames,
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
// `DryRunTape` / `DevicePrepPlan` (`cr-415`)
// ============================================================================

/// Default [`WorkspaceResolver`] for MiniMax-H3 SDPA vendor workspaces (`48 MiB`) resolving real
/// `Engine::dry_run` `sdpa:...` tags while failing closed on unknown vendor tags.
#[derive(Debug, Clone, Copy)]
pub struct H3DefaultWorkspaceResolver {
    pub workspace_bytes: u64,
}

impl WorkspaceResolver for H3DefaultWorkspaceResolver {
    fn resolve_workspace(&self, query: &WorkspaceQuery) -> WorkspaceResolution {
        if query.vendor_plan_tag.starts_with("sdpa:") {
            WorkspaceResolution::Resolved(self.workspace_bytes)
        } else {
            WorkspaceResolution::Unknown {
                reason: format!(
                    "H3DefaultWorkspaceResolver does not recognize vendor plan `{}` for op `{}`",
                    query.vendor_plan_tag, query.op_name
                ),
            }
        }
    }
}

/// Record a real Stage-1 [`DryRunTape`] (`cr-415`) by running one MiniMax-H3 DiT denoising step
/// (refiner/packing + all streamed transformer blocks + `DynamicBound::RegimeTransition` at
/// `schedule.sol_dense_steps` + `norm_out`/`proj_out`/`audio_proj_out`/Euler) under
/// `Engine::dry_run` + `WeightLoader`.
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
    strassen_model::record_dry_run_tape(
        "minimax-h3.denoise.step",
        SmArch::Sm89,
        ranks,
        0,
        |ctx| {
            let loader = WeightLoader::synthetic_on(Arc::clone(ctx.engine()), lane, 0)
                .with_vram_budget(u64::MAX, 0);
            let mut weights = crate::runner::MinimaxH3Weights::load(&model.config, &loader)?;
            weights.run_dry_run_step(ctx, geom, ref_segments, schedule, stripe, 0)?;
            Ok(())
        },
    )
    .expect("MinimaxH3Plugin Engine::dry_run step")
}

/// Default [`WorkspaceResolver`] for MiniMax-H3 SDPA vendor workspaces (`48 MiB`).
pub fn h3_default_workspace_resolver(
    _stripe: Option<H3ActivationStripeConfig>,
) -> H3DefaultWorkspaceResolver {
    H3DefaultWorkspaceResolver {
        workspace_bytes: 48 * 1024 * 1024_u64,
    }
}

// ============================================================================
// `#[derive(ModelInputs)]` Schema & Static `ModelSpec`
// ============================================================================

/// Single-source-of-truth typed input schema for `_/minimax-h3` `generate` matching
/// `crates/cozy-model-catalog/src/models/minimax_h3.rs` (`GenerateInput`).
#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "One continuous shot up to 15 seconds, with sound: a single prompt with optional audio, image, and video references, duration, optional first and last keyframes, pickup continuation, and PDD-8 Turbo / full flow-matching controls.",
    retired(
        "instructions" => "The `instructions` field is retired; use `prompt` instead.",
        "summary" => "The `summary` field is retired; use `prompt` instead.",
        "beats" => "The `beats` field is retired; use `prompt` and `duration_s` instead.",
        "soundscape" => "The `soundscape` field is retired; describe audio in `prompt` instead.",
        "music" => "The `music` field is retired; describe music in `prompt` instead."
    )
)]
pub struct MinimaxH3Inputs {
    #[cozy(
        staged_media(audio, image, video),
        default,
        type_json = "{\"prompt\":{\"kinds\":[\"audio\",\"image\",\"video\"],\"labels\":[{\"as\":\"<{name}>\"}],\"promote_edit_to_front\":true}}"
    )]
    pub prompt: PromptInput,
    #[cozy(
        default = 5.0,
        range(5.0..=15.0),
        alias = "duration",
        extra_json = "{\"step\":1,\"unit\":\"s\"}"
    )]
    pub duration_s: f64,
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
    parallel_degrees: cozy_model_catalog::models::minimax_h3::SPEC.parallel_degrees,
    canvas: None,
    prompting: PromptingSpec {
        dialect: "six_section",
        edit_first: true,
        native_rewriter: None,
        supports_negative: false,
    },
    prompting_profiles: &[],
    recipes: &[],
    retired_fields: cozy_model_catalog::models::minimax_h3::SPEC.retired_fields,
};

// ============================================================================
// `MinimaxH3Plugin` (`impl strassen_model::ModelPlugin`)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] for MiniMax-H3 (`cr-408` Pilot B).
///
/// Dispatches live GPU / CPU inference through [`ModelPlugin::run_prepared`] backed by a loaded
/// [`MinimaxH3Session`] (FL2VA, Ref2VA, Retake, Orbit, Regenerate-2K, and Steppe latent upscale).
pub struct MinimaxH3Plugin {
    config: MinimaxH3Config,
    stripe_override: Option<H3ActivationStripeConfig>,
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
            stripe_override: None,
        }
    }

    /// Explicitly override algorithmic low-VRAM activation striping (`None` = auto-select from
    /// `engine.vram_budget_bytes()`).
    pub fn with_activation_striping(mut self, stripe: Option<H3ActivationStripeConfig>) -> Self {
        self.stripe_override = stripe;
        self
    }

    /// Access the plugin's [`MinimaxH3Config`].
    pub fn config(&self) -> &MinimaxH3Config {
        &self.config
    }
}

/// Run one real DiT step across loaded [`MinimaxH3Weights`] blocks (using `forward_striped` when
/// low-VRAM striping is active, or full-sequence `forward` otherwise) and return `(v_vel, a_vel)`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn run_loaded_dit_step(
    ctx: &mut strassen::ctx::StepCtx,
    weights: &mut crate::runner::MinimaxH3Weights,
    geom: &H3SequenceGeometry,
    text_bf16: &[u8],
    video_lat: &[f32],
    audio_lat: &[f32],
    step_idx: usize,
    total_steps: usize,
    stripe: Option<H3ActivationStripeConfig>,
) -> ModelResult<(Vec<f32>, Vec<f32>)> {
    use strassen::DType;
    use strassen::nn::{RopeLayout, RopeTable, copy_into, to_dtype};

    let cfg = &weights.config;
    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;
    let t_dim = cfg.text_dim as usize;
    let s_total = geom.total_tokens;
    let rotary_dim = cfg.rotary_dim();

    let pos_ids = crate::build_h3_position_ids(geom);
    let (cos_vec, sin_vec) =
        crate::build_h3_rope_tables(&pos_ids, cfg.rope_freq_dim, cfg.rope_theta);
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

const H3_COMPANION_SLOTS: &[CompanionSlotSpec] = &[CompanionSlotSpec {
    slot_name: "latent_upscaler",
    component_name: "upscaler",
    fallback_slots: &["latent_upsampler"],
    unbound_leaves: &["latent_upscaler", "latent_upsampler"],
    include_in_warm_key: false,
}];

fn build_h3_geometry_and_segments_for_dry_run(
    width: u32, height: u32, frames: u32, text_tokens: usize,
    keyframe_anchors: Vec<KeyframeAnchor>, ref_entries: &[RefLayoutEntry],
) -> ModelResult<(H3SequenceGeometry, Vec<RefSegmentMeta>)> {
    let (w, h, f) = ((width.max(32) / 32) * 32, (height.max(32) / 32) * 32, frames.max(H3_MIN_FRAMES));
    let mut h3_geom = H3SequenceGeometry::build(w, h, f, text_tokens.max(1), keyframe_anchors)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    if ref_entries.is_empty() {
        let segs = build_ref_segments_from_geometry(&h3_geom);
        return Ok((h3_geom, segs));
    }
    let (ph, pw) = (H3_PATCH_SIZE[1].max(1) as usize, H3_PATCH_SIZE[2].max(1) as usize);
    let (mut extra_vis, mut extra_aud) = (0usize, 0usize);
    for entry in ref_entries {
        if let Some([t, hl, wl]) = entry.visual_shape {
            extra_vis += (t as usize) * ((hl as usize) / ph) * ((wl as usize) / pw);
        }
        extra_aud += entry.audio_rows;
    }
    let (base_aud, base_vid) = (h3_geom.audio_tokens, h3_geom.target_video_tokens);
    h3_geom.condition_video_tokens += extra_vis;
    h3_geom.audio_start += extra_vis;
    h3_geom.audio_tokens += extra_aud;
    h3_geom.video_start += extra_vis + extra_aud;
    h3_geom.total_tokens += extra_vis + extra_aud;
    h3_geom.protected_prefix = h3_geom.text_tokens + h3_geom.condition_video_tokens + h3_geom.audio_tokens;
    let mut segs = build_ref_segments_from_entries(h3_geom.text_tokens, ref_entries, H3_PATCH_SIZE[1], H3_PATCH_SIZE[2], 0, 0);
    let mut offset: usize = segs.iter().map(|s| s.token_len).sum();
    for &anchor in &h3_geom.keyframe_anchors {
        let role_tag = match anchor { KeyframeAnchor::First => H3_ROLE_KEYFRAME_FIRST, KeyframeAnchor::Last => H3_ROLE_KEYFRAME_LAST };
        segs.push(RefSegmentMeta { role_tag, token_len: h3_geom.rows_per_frame, start_offset: offset });
        offset += h3_geom.rows_per_frame;
    }
    if base_aud > 0 { segs.push(RefSegmentMeta { role_tag: H3_ROLE_TARGET_AUDIO, token_len: base_aud, start_offset: offset }); offset += base_aud; }
    if base_vid > 0 { segs.push(RefSegmentMeta { role_tag: H3_ROLE_TARGET_VIDEO, token_len: base_vid, start_offset: offset }); }
    Ok((h3_geom, segs))
}

struct ResolvedH3DryRunPlan {
    requested_trunk: Option<MinimaxH3Variant>,
    geom: H3SequenceGeometry,
    segs: Vec<RefSegmentMeta>,
    sched: H3DualSchedule,
    attn_policy: Option<AttentionPolicy>,
    has_active_loras: bool,
}

fn h3_latent_hw(width: u32, height: u32) -> (u32, u32) {
    ((height.max(32) / H3_VAE_SPATIAL_COMPRESSION).max(H3_PATCH_SIZE[1]),
     (width.max(32) / H3_VAE_SPATIAL_COMPRESSION).max(H3_PATCH_SIZE[2]))
}

fn h3_audio_rows(frames: u32) -> usize {
    (audio_latent_num_frames(frames.max(H3_MIN_FRAMES)) as usize) * (H3_AUDIO_CHANNELS as usize)
}

fn resolve_h3_dry_run_plan(
    arch: SmArch, geom: &DenoiseGeometry, weights: &WeightSlots,
    prepared: Option<&PreparedInvocation>, options: &DryRunOptions, ctx_has_loras: bool,
) -> ModelResult<ResolvedH3DryRunPlan> {
    let text_tokens = (geom.text_tokens as usize).max(1);
    let base_lora = options.has_active_loras() || ctx_has_loras;
    let resolve_policy = |workload: ModelWorkload, def_prof: InferenceProfile, req_be| -> ModelResult<Option<AttentionPolicy>> {
        if options.attn_policy.is_some() { return Ok(None); }
        let base = AttentionPolicy::from_table(workload, options.profile.unwrap_or(def_prof), arch);
        Ok(Some(match options.attention_backend.or(req_be) {
            Some(be) => base.with_validated_backend(be, arch).map_err(|e| ModelError::InvalidInput(e.to_string()))?,
            None => base,
        }))
    };

    if let Some(req) = prepared.and_then(|p| p.request.downcast_ref::<MinimaxH3PreparedRequest>()) {
        match req {
            MinimaxH3PreparedRequest::Standard(r) => {
                let mut keyframes = Vec::new();
                if r.first_frame.is_some() { keyframes.push(KeyframeAnchor::First); }
                if r.last_frame.is_some() { keyframes.push(KeyframeAnchor::Last); }
                let mut refs = Vec::new();
                for ref_in in &r.references {
                    match ref_in.kind {
                        RefKind::Image => {
                            let (iw, ih) = ref_in.source.probe_image_dimensions().unwrap_or((r.width, r.height));
                            let (rw, rh) = resolve_canvas_from_media_dims(iw, ih).unwrap_or((r.width, r.height));
                            let (lh, lw) = h3_latent_hw(rw, rh);
                            refs.push(RefLayoutEntry::image(lh, lw));
                        }
                        RefKind::Video => {
                            let (vw, vh) = ref_in.source.probe_video_dimensions().unwrap_or((r.width, r.height));
                            let (mh, mw) = clip_size(vw, vh, false).unwrap_or((r.height, r.width));
                            let fc = ref_in.source.probe_video_24fps_frame_count().map(|(c, _)| c as u32).unwrap_or(H3_MIN_FRAMES);
                            let (lh, lw) = h3_latent_hw(mw, mh);
                            let aud = if ref_in.has_audio == Some(true) { h3_audio_rows(fc) } else { 0 };
                            refs.push(RefLayoutEntry::video(clip_latent_frames(fc).unwrap_or(5), lh, lw, aud));
                        }
                        RefKind::Audio => refs.push(RefLayoutEntry::audio(h3_audio_rows(r.num_frames))),
                    }
                }
                if let Some(ref guide) = r.guide_video {
                    let (vw, vh) = guide.probe_video_dimensions().unwrap_or((r.width, r.height));
                    let (gh, gw) = clip_size(vw, vh, true).unwrap_or((r.height, r.width));
                    let t_lat = video_latent_num_frames(align_num_frames(r.num_frames.max(H3_MIN_FRAMES)).unwrap_or(H3_MIN_FRAMES)).unwrap_or(5);
                    let (lh, lw) = h3_latent_hw(gw, gh);
                    refs.push(RefLayoutEntry::video(t_lat, lh, lw, 0));
                }
                for (carry_f, carry_a) in r.continuation.as_ref().map(|c| (c.carry_frames, c.carry_audio)).into_iter()
                    .chain(r.pickup.as_ref().map(|p| (p.carry_frames, true)))
                {
                    let aligned = align_num_frames(carry_f.max(H3_MIN_FRAMES)).unwrap_or(H3_MIN_FRAMES);
                    let (lh, lw) = h3_latent_hw(r.width, r.height);
                    refs.push(RefLayoutEntry::context(Some([video_latent_num_frames(aligned).unwrap_or(5), lh, lw]), if carry_a { h3_audio_rows(aligned) } else { 0 }));
                }
                let (h3_geom, segs) = build_h3_geometry_and_segments_for_dry_run(r.width, r.height, r.num_frames, text_tokens, keyframes, &refs)?;
                let sched = H3DualSchedule::build(r.steps, r.turbo).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                let wl = if r.turbo { ModelWorkload::H3Turbo } else { ModelWorkload::H3Regular };
                return Ok(ResolvedH3DryRunPlan {
                    requested_trunk: Some(r.target_trunk()), geom: h3_geom, segs, sched,
                    attn_policy: resolve_policy(wl, r.profile, r.attention_backend)?,
                    has_active_loras: base_lora || r.turbo || r.plate.is_some() || !r.loras.is_empty(),
                });
            }
            MinimaxH3PreparedRequest::Orbit(o) => {
                let mut keyframes = vec![KeyframeAnchor::First];
                if o.loop_mode == OrbitLoopMode::Pinned { keyframes.push(KeyframeAnchor::Last); }
                let (iw, ih) = o.subject.probe_image_dimensions().unwrap_or((o.width, o.height));
                let (rw, rh) = resolve_canvas_from_media_dims(iw, ih).unwrap_or((o.width, o.height));
                let (lh, lw) = h3_latent_hw(rw, rh);
                let (h3_geom, segs) = build_h3_geometry_and_segments_for_dry_run(o.width, o.height, ORBIT_GENERATED_FRAMES, text_tokens, keyframes, &[RefLayoutEntry::image(lh, lw)])?;
                let steps = if o.turbo { H3_DEFAULT_TURBO_STEPS } else { H3_DEFAULT_FULL_STEPS };
                let sched = H3DualSchedule::build(steps, o.turbo).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                let wl = if o.turbo { ModelWorkload::H3Turbo } else { ModelWorkload::H3Regular };
                return Ok(ResolvedH3DryRunPlan {
                    requested_trunk: Some(MinimaxH3Variant::Ref2va), geom: h3_geom, segs, sched,
                    attn_policy: resolve_policy(wl, InferenceProfile::Fast, None)?, has_active_loras: true,
                });
            }
            MinimaxH3PreparedRequest::Upscale(u) => {
                let (comp_h, comp_w, _) = u.resolution.canonical_16_9();
                let frames = u.video.probe_video_24fps_frame_count().map(|(c, _)| c as u32).unwrap_or(H3_MIN_FRAMES);
                let (h3_geom, segs) = build_h3_geometry_and_segments_for_dry_run(comp_w, comp_h, frames, text_tokens, Vec::new(), &[])?;
                let (dense_opt, _) = u.preset.dense_and_tau();
                let mut sched = H3DualSchedule::build(4, false).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                sched.sol_dense_steps = dense_opt.unwrap_or(4);
                return Ok(ResolvedH3DryRunPlan {
                    requested_trunk: Some(MinimaxH3Variant::Fl2va), geom: h3_geom, segs, sched,
                    attn_policy: resolve_policy(ModelWorkload::H3Regenerate, u.profile, u.attention_backend)?,
                    has_active_loras: base_lora || weights.checkpoint("regenerate_lora").is_some(),
                });
            }
        }
    }

    let (w, h) = ((geom.width.max(32) / 32) * 32, (geom.height.max(32) / 32) * 32);
    let ref_count = (geom.reference_tokens as usize).min(crate::ref2va::H3_MAX_REFERENCES);
    let (lh, lw) = h3_latent_hw(w, h);
    let refs = vec![RefLayoutEntry::image(lh, lw); ref_count];
    let (h3_geom, segs) = build_h3_geometry_and_segments_for_dry_run(w, h, geom.frames, text_tokens, Vec::new(), &refs)?;
    let sched = H3DualSchedule::pdd8_turbo().map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    Ok(ResolvedH3DryRunPlan {
        requested_trunk: (ref_count > 0).then_some(MinimaxH3Variant::Ref2va), geom: h3_geom, segs, sched,
        attn_policy: resolve_policy(ModelWorkload::H3Turbo, InferenceProfile::Fast, None)?,
        has_active_loras: base_lora,
    })
}

impl ModelPlugin for MinimaxH3Plugin {
    type Inputs = MinimaxH3Inputs;

    fn spec(&self) -> &'static ModelSpec {
        &cozy_model_catalog::models::minimax_h3::SPEC
    }

    fn companion_specs(&self) -> &'static [&'static ModelSpec] {
        &[&cozy_model_catalog::models::orbit::SPEC]
    }

    fn dry_run_step(&self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots) -> ModelResult<()> {
        self.dry_run_step_for_prepared(ctx, geom, weights, None, &DryRunOptions::default())
    }

    fn dry_run_step_for_prepared(
        &self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots,
        prepared: Option<&PreparedInvocation>, options: &DryRunOptions,
    ) -> ModelResult<()> {
        let plan = resolve_h3_dry_run_plan(ctx.engine().arch(), geom, weights, prepared, options, !ctx.loras().is_empty())?;
        if let Some(attn_policy) = plan.attn_policy { let _ = ctx.replace_attn_policy(attn_policy); }
        let selected_ck = plan.requested_trunk
            .and_then(|t| select_minimax_h3_checkpoints_from_weights(weights, t).primary)
            .or_else(|| weights.checkpoint("primary").or_else(|| weights.checkpoint("transformer")).or_else(|| weights.checkpoint("model")).cloned());
        let comp_name = match (selected_ck.as_ref(), plan.requested_trunk) {
            (Some(ck), Some(t)) => resolve_effective_trunk(ck, t).0,
            (Some(ck), None) if ck.header().component("transformer").is_none() && ck.header().component("transformer_ref").is_some() => "transformer_ref",
            _ => "transformer",
        };
        let cfg = weights.resource::<MinimaxH3Config>("transformer_config").map(|c| (*c).clone())
            .or_else(|| selected_ck.as_ref().and_then(|ck| ck.component(comp_name).or_else(|_| ck.component("transformer")).or_else(|_| ck.component("transformer_ref")).ok()).and_then(|c| MinimaxH3Config::from_component(c).ok()))
            .unwrap_or_else(|| self.config.clone());
        let loader = if let Some(ck) = selected_ck.as_ref() && ck.header().component(comp_name).is_some() {
            WeightLoader::dry_run_from_checkpoint(ck, comp_name, ctx.engine())?
        } else {
            strassen_model::dry_run_weight_loader(ctx.engine(), weights, &["primary", "transformer", "model"], comp_name)?
        };
        let model = MinimaxH3Model::new(cfg.clone());
        let stripe = self.stripe_override.or_else(|| {
            (ctx.world_size() <= 1)
                .then(|| crate::runner::effective_striping_budget_bytes(ctx.vram_budget_bytes(), plan.has_active_loras))
                .flatten()
                .and_then(|b| model.recommended_activation_striping(Some(b), plan.geom.total_tokens))
        });
        let mut h3_weights = crate::runner::MinimaxH3Weights::load(&cfg, &loader)?;
        h3_weights.run_dry_run_step(ctx, &plan.geom, &plan.segs, &plan.sched, stripe, 0)?;
        Ok(())
    }

    fn manages_own_adapters(&self) -> bool {
        true
    }

    fn companion_slots(&self) -> &'static [CompanionSlotSpec] {
        H3_COMPANION_SLOTS
    }

    fn resolve_entrypoint_alias(
        &self,
        application: &str,
        entrypoint: &str,
        payload: &Value,
    ) -> Option<&'static str> {
        crate::plugin_video_req::is_orbit_request(application, entrypoint, payload)
            .then_some("orbit")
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
        let (req, pre_encode) =
            parse_minimax_h3_wire_request(entrypoint, &payload, &staged, &meta.application)
                .map_err(ModelError::InvalidInput)?;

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
        if let MinimaxH3PreparedRequest::Orbit(orbit) = req {
            prepared.features.insert("width".into(), Value::from(orbit.width));
            prepared.features.insert("height".into(), Value::from(orbit.height));
        }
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
        let fallback_variant = if !ctx.invoke_meta().variant_name.is_empty() {
            ctx.invoke_meta().variant_name.clone()
        } else {
            ctx.weights()
                .resource::<String>(VARIANT_NAME_RESOURCE_KEY)
                .map(|s| (*s).clone())
                .unwrap_or_else(|| "minimax-h3-fl2va".to_owned())
        };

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
            None => Err(ModelError::Execution(
                "MinimaxH3Plugin::run_prepared requires a loaded MinimaxH3Session".into(),
            )),
        }
    }

    fn run(&self, _ctx: &mut RunCtx<'_>, _inputs: Self::Inputs) -> ModelResult<ModelOutput> {
        Err(ModelError::Strassen(strassen::Error::Unsupported(
            "MinimaxH3Plugin requires live loaded checkpoint via run_prepared".into(),
        )))
    }
}

/// Canonical audio sample rate metadata re-exported for plugin callers.
pub const H3_PLUGIN_AUDIO_SAMPLE_RATE: u32 = H3_AUDIO_SAMPLING_RATE;

#[cfg(test)]
mod tests {
    #[test]
    fn completed_steps_reject_missing_observations_even_when_the_schedule_is_valid() {
        let check = crate::runner::check_completed_steps;
        assert!(check(2, &[1., 2.], &[128, 64], &[1, 4]).is_ok());
        assert!(check(2, &[1.], &[128, 64], &[1, 4]).is_err());
        assert!(check(2, &[1., 2.], &[128], &[1, 4]).is_err());
        assert!(check(2, &[1., 2.], &[128, 64], &[1, 0]).is_err());
        assert!(check(1, &[f64::NAN], &[128], &[1]).is_err());
    }

    use std::sync::Arc;

    use cozy_plugin_spec::{MediaKind, ModelInputs, ResolvedStagedMedia, StagedInputs};
    use serde_json::json;
    use strassen::ctx::StepCtx;
    use strassen::toolkit::diffusion::{CfgArgs, cfg_blend_f32_or_bf16};
    use strassen::toolkit::noise::Noise;
    use strassen::toolkit::plan::{AdmissionError, DevicePrepPlan, DeviceRankCapacity};
    use strassen::{DType, Engine, QuantLane, SmArch};
    use strassen_model::{
        ErasedModelPlugin, LocalRunHarness, ModelPlugin, compare_against_oracle,
    };

    use crate::runner::MinimaxH3Weights;
    use crate::{H3_LOW_VRAM_ACTIVATION_CAP_BYTES, MinimaxH3Modulation};

    use super::*;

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
        let unchunked_768p =
            model.estimate_activation_bytes_chunked(1, geom_15s_768p.total_tokens, None);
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
        let bd_1080p = model.estimate_activation_breakdown_striped(
            1,
            geom_15s_1080p.total_tokens,
            stripe_1080p,
        );
        let dense_peak_1080p = bd_1080p
            .kv_phase_peak_bytes
            .max(bd_1080p.sdpa_phase_peak_bytes)
            .max(bd_1080p.ffn_phase_peak_bytes);
        println!(
            "15s 1080p unwindowed (219,614 tok): old_chunked={} B ({:.3} GiB), dense_striped={} B ({:.3} GiB), sparse_striped={} B ({:.3} GiB, cfg={stripe_1080p:?})",
            unstriped_1080p,
            (unstriped_1080p as f64) / (gib as f64),
            dense_peak_1080p,
            (dense_peak_1080p as f64) / (gib as f64),
            bd_1080p.sparse_phase_peak_bytes,
            (bd_1080p.sparse_phase_peak_bytes as f64) / (gib as f64),
        );
        // Dense phases stay <= 2.5 GiB; honest Sol sparse peak at h_g=1 holds 4 full-seq head
        // tensors + ~106.5 MiB Sol workspace on top of 2.20 GiB packed_hidden (~2.51 GiB),
        // which is why 1080p uses the Regenerate-2K window under tight 6 GiB caps.
        assert!(
            dense_peak_1080p <= cap_2_5g,
            "striped 15s 1080p dense peak ({dense_peak_1080p} B = {:.3} GiB) must stay <= 2.5 GiB",
            (dense_peak_1080p as f64) / (gib as f64)
        );
        assert!(
            bd_1080p.peak_live_bytes <= 2688 * (1 << 20),
            "striped 15s 1080p sparse peak ({} B = {:.3} GiB) must stay bounded under 2.625 GiB",
            bd_1080p.peak_live_bytes,
            (bd_1080p.peak_live_bytes as f64) / (gib as f64)
        );
        assert_eq!(
            bd_1080p.host_staging_bytes,
            3 * (geom_15s_1080p.total_tokens as u64) * 56 * 128 * 2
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

        // 3. Real Engine::dry_run DryRunTape op-sequence fingerprint distinguishes cross-modal /
        //    distinct-length reference layout swaps cleanly while GraphKey distinguishes even
        //    equal-length visual role swaps!
        let model = MinimaxH3Model::fl2va();
        let geom = H3SequenceGeometry::for_duration(1344, 768, 5, 128, vec![]).unwrap();
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        let segs_img_then_aud = build_ref_segments_from_entries(
            128,
            &[RefLayoutEntry::image(16, 16), RefLayoutEntry::audio(64)],
            2,
            2,
            400,
            1024,
        );
        let segs_aud_then_img = build_ref_segments_from_entries(
            128,
            &[RefLayoutEntry::audio(64), RefLayoutEntry::image(16, 16)],
            2,
            2,
            400,
            1024,
        );
        let t_a = build_h3_dry_run_tape(
            &model,
            &geom,
            &segs_img_then_aud,
            &sched,
            QuantLane::Int8ConvRot,
            None,
            1,
        );
        let t_b = build_h3_dry_run_tape(
            &model,
            &geom,
            &segs_aud_then_img,
            &sched,
            QuantLane::Int8ConvRot,
            None,
            1,
        );
        assert!(t_a.ops.len() > 100);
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
    fn minimax_h3_inputs_validate_and_plugin_run_refuses_synthetic_execution_cleanly() {
        // 1. Validate `MinimaxH3Inputs` wire parsing & unknown/retired-field rejection.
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
        let payload = json!({
            "prompt": "[summary]\nA glowing lantern drifts across a misty harbor at twilight.\n\n[detailed_description]\n[Shot 1] Wide establishing shot of calm harbor waves.\n\n[overall_soundscape]\nGentle water lapping against wooden pier.\n\n[non_diegetic_music]\nSoft cello sustain.",
            "duration_s": 5.0,
            "aspect_ratio": "16:9",
            "first_frame": "img_first_01",
            "turbo": true,
            "quality": "draft",
            "carried_frames": 22,
            "seed": 1337
        });
        let mut parsed = MinimaxH3Inputs::from_wire_value(payload.clone())
            .expect("valid MinimaxH3Inputs wire JSON must parse");
        parsed.resolve_staged(&staged).unwrap();
        parsed.validate().unwrap();
        assert_eq!(parsed.duration_s, 5.0);
        assert_eq!(parsed.seed, Some(1337));
        assert!(parsed.first_frame.as_ref().unwrap().is_resolved());

        // Unknown and retired guidance-distilled / legacy multi-beat fields MUST fail loudly
        // on both `MinimaxH3Inputs` and live `parse_minimax_h3_wire_request`!
        assert!(
            MinimaxH3Inputs::from_wire_value(json!({
                "prompt": "misty harbor",
                "unknown_legacy_flag": true
            }))
            .is_err()
        );
        for retired in [
            json!({ "prompt": "misty harbor", "guidance_scale": 3.5 }),
            json!({ "prompt": "misty harbor", "negative_prompt": "blurry" }),
        ] {
            assert!(MinimaxH3Inputs::from_wire_value(retired.clone()).is_err());
            let err = parse_minimax_h3_wire_request("generate", &retired, &staged, "")
                .expect_err("live H3 wire parser must reject retired CFG fields");
            assert!(
                err.contains("guidance-distilled"),
                "expected explicit guidance-distilled refusal, got: {err}"
            );
        }
        for retired_key in ["instructions", "summary", "beats", "soundscape", "music"] {
            let bad = json!({ retired_key: "legacy" });
            let schema_err = MinimaxH3Inputs::from_wire_value(bad.clone()).unwrap_err();
            assert!(
                matches!(schema_err, cozy_plugin_spec::SchemaError::RetiredField { ref field, .. } if field == retired_key),
                "MinimaxH3Inputs must refuse retired `{retired_key}`, got: {schema_err:?}"
            );
            let wire_err = parse_minimax_h3_wire_request("generate", &bad, &staged, "")
                .expect_err("live H3 wire parser must reject retired multi-beat/instructions keys");
            assert!(
                wire_err.contains("retired"),
                "expected retired error for `{retired_key}`, got: {wire_err}"
            );
        }
        let wire_fields = wire_fields_for_h3_entrypoint("generate").unwrap();
        for forbidden in [
            "guidance_scale",
            "negative_prompt",
            "instructions",
            "summary",
            "beats",
            "soundscape",
            "music",
        ] {
            assert!(
                wire_fields.iter().all(|f| f.name != forbidden),
                "wire fields must not expose retired `{forbidden}`"
            );
        }

        // 2. `MinimaxH3Plugin::run` MUST refuse cleanly instead of returning fake synthetic video!
        let plugin = MinimaxH3Plugin::new();
        assert_eq!(plugin.spec().id, "_/minimax-h3");

        let mut harness = LocalRunHarness::new();
        harness.staged_inputs = staged.clone();
        {
            let mut ctx = harness.ctx().unwrap();
            let err = plugin
                .run(&mut ctx, parsed)
                .expect_err("MinimaxH3Plugin::run must refuse synthetic offline execution");
            assert!(
                matches!(
                    err,
                    ModelError::Strassen(strassen::Error::Unsupported(ref msg))
                        if msg.contains("run_prepared")
                ),
                "expected Unsupported(run_prepared) refusal, got: {err:?}"
            );
        }

        // 3. `run_wire` without a loaded `MinimaxH3Session` MUST also refuse cleanly (zero fake fallback!).
        {
            let mut ctx = harness.ctx().unwrap();
            let err = plugin
                .run_wire(&mut ctx, "generate", payload)
                .expect_err("run_wire without loaded MinimaxH3Session must fail cleanly");
            assert!(
                matches!(err, ModelError::Execution(ref msg) if msg.contains("MinimaxH3Session")),
                "expected missing MinimaxH3Session refusal, got: {err:?}"
            );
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
            "prompt": "warm sunlit waves with gentle ocean swell",
            "duration_s": 5.0,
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
            &rec_striped.to_report("_/minimax-h3", "bf16", 55),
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

    #[test]
    fn minimax_h3_plugin_dry_run_and_live_pipeline_step_verifier_anti_cheat() {
        use strassen::adapter::QuantPolicy;
        use strassen::model::NoopCallbacks;
        use strassen::plan::{DryRunTape, MapWorkspaceResolver, OfflineUnknownResolver};
        use crate::ref2va::Ref2VaPackedPlan;
        use crate::runner::MinimaxH3Pipeline;

        // 1. Canonical MinimaxH3Plugin::build_dry_run_tape produces real ops, sdpa: tags,
        //    DynamicBound::RegimeTransition, and monotonically scaling peaks across durations.
        let plugin = MinimaxH3Plugin::new().with_activation_striping(None);
        let tape_short = ModelPlugin::build_dry_run_tape(
            &plugin,
            SmArch::Sm89,
            1,
            0,
            &DenoiseGeometry::video(256, 256, 22).with_text_tokens(32),
            &WeightSlots::new(),
        )
        .expect("short H3 dry-run tape");
        let tape_long = ModelPlugin::build_dry_run_tape(
            &plugin,
            SmArch::Sm89,
            1,
            0,
            &DenoiseGeometry::video(512, 512, 66).with_text_tokens(32),
            &WeightSlots::new(),
        )
        .expect("longer H3 dry-run tape");
        assert!(tape_short.ops.len() > 100);
        assert!(tape_short
            .ops
            .iter()
            .any(|o| o.vendor_plan_tag.as_deref().is_some_and(|t| t.starts_with("sdpa:"))));
        assert!(tape_short.ops.iter().any(|o| matches!(
            o.dynamic_bound,
            Some(strassen::plan::DynamicBound::RegimeTransition { .. })
        )));
        let plan_short = DevicePrepPlan::prepare(&tape_short, &OfflineUnknownResolver, 1);
        let plan_long = DevicePrepPlan::prepare(&tape_long, &OfflineUnknownResolver, 1);
        assert!(plan_short.activation_peak_bytes > 0);
        assert!(
            plan_long.max_rank_peak_bytes() > plan_short.max_rank_peak_bytes(),
            "H3 dry-run peak must scale monotonically ({} vs {})",
            plan_long.max_rank_peak_bytes(),
            plan_short.max_rank_peak_bytes()
        );

        // 2. Real anti-cheat live StepVerifier inside MinimaxH3Pipeline::denoise AND
        //    MinimaxH3Pipeline::denoise_ref2va (the exact loaded MinimaxH3Session path!) across
        //    both step 0 (dense) AND step 4 (block-sparse regime transition)!
        let cfg = MinimaxH3Config {
            variant: crate::MinimaxH3Variant::Fl2va,
            modulation: MinimaxH3Modulation::Full,
            hidden_size: 32,
            num_attention_heads: 4,
            attention_head_dim: 16,
            num_layers: 2,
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
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 123);
        let weights = MinimaxH3Weights::load(&cfg, &loader).unwrap();
        let mut pipe = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, false)
            .with_activation_striping(None);

        let geom = H3SequenceGeometry::build(64, 64, 22, 4, vec![]).unwrap();
        let sched = H3DualSchedule::pdd8_turbo().unwrap(); // 8 steps, sol_dense_steps = 4!
        let v_bf16 = vec![0u8; geom.target_video_tokens * (cfg.video_patch_dim() as usize) * 2];
        let a_bf16 = vec![0u8; geom.audio_tokens * (cfg.audio_in_channels as usize) * 2];
        let t_bf16 = vec![0u8; geom.text_tokens * (cfg.text_dim as usize) * 2];

        let mut cb = NoopCallbacks::default();
        pipe.denoise(
            &geom,
            &sched,
            &v_bf16,
            &a_bf16,
            &t_bf16,
            None,
            QuantPolicy::auto(),
            AttentionPolicy::default(),
            &mut cb,
        )
        .expect("real H3 CPU denoise must pass live StepVerifier on step 0 and step 4");
        assert_eq!(
            pipe.last_step_verifications().len(),
            2,
            "denoise must verify both step 0 (dense) and step 4 (block-sparse regime transition)"
        );
        assert_eq!(
            pipe.last_step_verifications()[0].observed_op_fingerprint,
            pipe.last_step_verifications()[0].expected_op_fingerprint
        );
        assert!(pipe.last_step_verifications()[0].observed_op_count > 10);

        // Also test `denoise_ref2va` (loaded MinimaxH3Session path!).
        let text_tags = vec![0u8; geom.text_tokens];
        let mut ref_plan = Ref2VaPackedPlan::build(
            &text_tags,
            &[],
            64,
            64,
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
        pipe.denoise_ref2va(
            &mut ref_plan,
            None,
            &sched,
            &t_bf16,
            QuantPolicy::auto(),
            AttentionPolicy::default(),
            &mut cb,
        )
        .expect("real H3 CPU denoise_ref2va (loaded-session path) must pass live StepVerifier");
        assert_eq!(
            pipe.last_step_verifications().len(),
            2,
            "denoise_ref2va must verify step 0 and step 4"
        );
        assert_eq!(
            pipe.last_step_verifications()[0].observed_op_fingerprint,
            pipe.last_step_verifications()[0].expected_op_fingerprint
        );

        // Anti-cheat negative proof on loaded-session `denoise_ref2va` path:
        // a tiny/empty planned tape (smaller planned peak & missing ops) MUST FAIL HONESTLY!
        let tiny_tape = DryRunTape::new("anti-cheat-undersized");
        let tiny_plan = DevicePrepPlan::prepare(&tiny_tape, &MapWorkspaceResolver::new(), 1);
        pipe.set_step_verifier_override(Some((tiny_tape, tiny_plan)));
        let err = match pipe.denoise_ref2va(
            &mut ref_plan,
            None,
            &sched,
            &t_bf16,
            QuantPolicy::auto(),
            AttentionPolicy::default(),
            &mut cb,
        ) {
            Ok(_) => panic!(
                "undersized/mismatched plan MUST fail live StepVerifier on loaded-session path"
            ),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("step verification failed"),
            "expected honest StepVerifier failure, got: {err}"
        );
        pipe.set_step_verifier_override(None);
    }

    #[test]
    fn minimax_h3_dry_run_reflects_keyframes_references_loras_and_vram_budgets() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let (plugin, meta, slots, ws) = (MinimaxH3Plugin::new(), PrepareMeta::default(), WeightSlots::new(), h3_default_workspace_resolver(None));
        let tape_for = |prep: &PreparedInvocation, opts: &DryRunOptions| {
            ModelPlugin::build_dry_run_tape_with_options(&plugin, SmArch::Sm89, 1, 0, &prep.geometry.unwrap(), &slots, Some(prep), opts).unwrap()
        };
        let opts_32g = DryRunOptions::default().with_vram_budget_bytes(32 * GIB);

        // (a) Reference + keyframe input expands packed sequence & op tape vs text-only baseline.
        let prep_base = plugin.prepare_wire("generate", json!({"prompt": "ocean waves", "duration_s": 5, "turbo": false}), &meta).unwrap();
        let prep_ref = plugin.prepare_wire("generate", json!({
            "prompt": "ocean waves", "duration_s": 5, "turbo": false,
            "first_frame": "sha256:0000000000000000000000000000000000000000000000000000000000000001",
            "last_frame": "sha256:0000000000000000000000000000000000000000000000000000000000000002",
            "references": [{"kind": "image", "file": "sha256:0000000000000000000000000000000000000000000000000000000000000003"}],
        }), &meta).unwrap();
        let (t_base, t_ref) = (tape_for(&prep_base, &opts_32g), tape_for(&prep_ref, &opts_32g));
        assert!(t_ref.persistent_bytes > t_base.persistent_bytes && t_ref.ops.len() > t_base.ops.len());
        assert_ne!(t_ref.op_sequence_fingerprint(), t_base.op_sequence_fingerprint());

        // (b) Active LoRA / Turbo adapter flips striping at boundary budget and switches step 10 -> 4.
        let prep_15f = plugin.prepare_wire("generate", json!({"prompt": "long shot", "duration_s": 15, "turbo": false}), &meta).unwrap();
        let prep_15t = plugin.prepare_wire("generate", json!({"prompt": "long shot", "duration_s": 15, "turbo": true}), &meta).unwrap();
        let g15 = H3SequenceGeometry::for_duration(1344, 768, 15, 128, vec![]).unwrap();
        let boundary = MinimaxH3Model::fl2va().estimate_activation_bytes_chunked(1, g15.total_tokens, None) + 4 * GIB + 768 * MIB;
        let t_no_lora = tape_for(&prep_15f, &DryRunOptions::default().with_vram_budget_bytes(boundary));
        let t_lora = tape_for(&prep_15f, &DryRunOptions::default().with_vram_budget_bytes(boundary).with_has_active_loras(true));
        let t_turbo = tape_for(&prep_15t, &DryRunOptions::default().with_vram_budget_bytes(boundary));
        let (p_no, p_lo, p_tu) = (DevicePrepPlan::prepare(&t_no_lora, &ws, 1), DevicePrepPlan::prepare(&t_lora, &ws, 1), DevicePrepPlan::prepare(&t_turbo, &ws, 1));
        assert!(p_lo.activation_peak_bytes < p_no.activation_peak_bytes && p_tu.activation_peak_bytes < p_no.activation_peak_bytes);
        let tstep = |t: &DryRunTape| t.ops.iter().find_map(|o| match &o.dynamic_bound {
            Some(strassen::plan::DynamicBound::RegimeTransition { transition_step, .. }) => Some(*transition_step), _ => None,
        });
        assert_eq!((tstep(&t_no_lora), tstep(&t_turbo)), (Some(10), Some(4)));

        // (c) 6 GiB (striped) vs 32 GiB (full-sequence) on 15s 768p.
        let p_6g = DevicePrepPlan::prepare(&tape_for(&prep_15t, &DryRunOptions::default().with_vram_budget_bytes(6 * GIB)), &ws, 1);
        let p_32g = DevicePrepPlan::prepare(&tape_for(&prep_15t, &opts_32g), &ws, 1);
        assert!(p_6g.activation_peak_bytes < p_32g.activation_peak_bytes);
        let c6 = [DeviceRankCapacity { rank: 0, total_bytes: Some(6 * GIB), usable_bytes: Some(6 * GIB) }];
        let c32 = [DeviceRankCapacity { rank: 0, total_bytes: Some(32 * GIB), usable_bytes: Some(32 * GIB) }];
        assert!(p_6g.check_admission(&c6).is_ok() && p_32g.check_admission(&c32).is_ok());
        assert!(matches!(p_32g.check_admission(&c6), Err(AdmissionError::ImpossibleRequest { .. })));
    }
}
