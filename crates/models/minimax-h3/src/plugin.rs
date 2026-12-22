//! Strassen Developer API [`ModelPlugin`] implementation for **MiniMax-H3** (`_/minimax-h3`).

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
use strassen::QuantLane;
use strassen::adapter::{AttentionPolicy, InferenceProfile};
use strassen::engine::Engine;
use strassen::toolkit::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta, TensorSig};
use strassen_model::{
    CompanionSlotSpec, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result as ModelResult, RunCtx, VARIANT_NAME_RESOURCE_KEY, WarmSessionKeySpec, WeightSlots,
};

use crate::checkpoints::{minimax_h3_active_variant_name, resolve_effective_trunk};
use crate::plates::H3AdapterKind;
use crate::plugin_video_exec::{
    MinimaxH3Session, emit_minimax_h3_output, ensure_h3_turbo_overlay_present,
    execute_minimax_h3_on_session, execute_minimax_h3_upscale_on_session,
    execute_orbit_on_session, resolve_h3_plate_lora_from_weights, resolve_minimax_h3_vaes,
    resolve_orbit_orb360_lora_from_weights, select_minimax_h3_checkpoints_from_weights,
};
use crate::plugin_video_req::{
    MinimaxH3PreparedRequest, parse_minimax_h3_wire_request, wire_fields_for_h3_entrypoint,
};
use crate::ref2va::{Ref2VaPackedPlan, RefKind, RefLayoutEntry};
use crate::{
    H3_AUDIO_SAMPLING_RATE, H3ActivationStripeConfig, H3SequenceGeometry, KeyframeAnchor,
    MinimaxH3Config, MinimaxH3Variant,
};

pub const TAP_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_V_STEP0: &str = "v.step0";
pub const TAP_V_STEP4_SPARSE: &str = "v.step4_sparse";
pub const TAP_LATENT_FINAL: &str = "latent.final";
pub const TAP_AUDIO_LATENT_FINAL: &str = "audio.latent.final";
pub const TAP_VIDEO_FRAMES: &str = "video.frames";
pub const TAP_AUDIO_WAV: &str = "audio.wav";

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

/// Explicit attention execution regime separating dense prefix steps from Sol block-sparse steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H3ExecutionRegime {
    Dense,
    BlockSparse,
}

impl H3ExecutionRegime {
    #[inline]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Dense => "h3.dense",
            Self::BlockSparse => "h3.block_sparse_step4",
        }
    }

    #[inline]
    pub const fn for_turbo_step(step_idx: usize, sol_dense_steps: usize) -> Self {
        if step_idx < sol_dense_steps { Self::Dense } else { Self::BlockSparse }
    }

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
            && policy.is_sparse_call(2, step_idx, total_steps, global_seq, protected_prefix, false)
        {
            Self::BlockSparse
        } else {
            Self::Dense
        }
    }

    pub fn to_strassen_regime(self, ref_segments: Vec<RefSegmentMeta>) -> ExecutionRegime {
        ExecutionRegime::new(self.tag()).with_segments(ref_segments)
    }
}

pub fn build_ref_segments_from_geometry(geom: &H3SequenceGeometry) -> Vec<RefSegmentMeta> {
    let mut segs = Vec::with_capacity(4 + geom.keyframe_anchors.len());
    let mut offset = 0usize;
    if geom.text_tokens > 0 {
        segs.push(RefSegmentMeta { role_tag: H3_ROLE_TEXT, token_len: geom.text_tokens, start_offset: offset });
        offset += geom.text_tokens;
    }
    for &anchor in &geom.keyframe_anchors {
        let role_tag = match anchor {
            KeyframeAnchor::First => H3_ROLE_KEYFRAME_FIRST,
            KeyframeAnchor::Last => H3_ROLE_KEYFRAME_LAST,
        };
        segs.push(RefSegmentMeta { role_tag, token_len: geom.rows_per_frame, start_offset: offset });
        offset += geom.rows_per_frame;
    }
    if geom.audio_tokens > 0 {
        segs.push(RefSegmentMeta { role_tag: H3_ROLE_TARGET_AUDIO, token_len: geom.audio_tokens, start_offset: offset });
        offset += geom.audio_tokens;
    }
    if geom.target_video_tokens > 0 {
        segs.push(RefSegmentMeta { role_tag: H3_ROLE_TARGET_VIDEO, token_len: geom.target_video_tokens, start_offset: offset });
    }
    segs
}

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
        segs.push(RefSegmentMeta { role_tag: H3_ROLE_TEXT, token_len: text_tokens, start_offset: offset });
        offset += text_tokens;
    }
    let (ph, pw) = (patch_h.max(1) as usize, patch_w.max(1) as usize);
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
                segs.push(RefSegmentMeta { role_tag, token_len: v_rows, start_offset: offset });
                offset += v_rows;
            }
        }
        if entry.audio_rows > 0 {
            let role_tag = if entry.is_public { H3_ROLE_REF_AUDIO } else { H3_ROLE_CARRY_AUDIO };
            segs.push(RefSegmentMeta { role_tag, token_len: entry.audio_rows, start_offset: offset });
            offset += entry.audio_rows;
        }
    }
    if target_audio_tokens > 0 {
        segs.push(RefSegmentMeta { role_tag: H3_ROLE_TARGET_AUDIO, token_len: target_audio_tokens, start_offset: offset });
        offset += target_audio_tokens;
    }
    if target_video_tokens > 0 {
        segs.push(RefSegmentMeta { role_tag: H3_ROLE_TARGET_VIDEO, token_len: target_video_tokens, start_offset: offset });
    }
    segs
}

pub fn build_ref_segments_from_plan(plan: &Ref2VaPackedPlan, entries: &[RefLayoutEntry]) -> Vec<RefSegmentMeta> {
    build_ref_segments_from_entries(
        plan.text_indices.len(),
        entries,
        crate::H3_PATCH_SIZE[1],
        crate::H3_PATCH_SIZE[2],
        plan.audio_indices.len().saturating_sub(plan.num_condition_audio_rows),
        plan.video_indices.len().saturating_sub(plan.num_condition_video_rows),
    )
}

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

pub fn build_h3_graph_key(params: &H3GraphKeyParams) -> GraphKey {
    let exec_regime = params.regime.to_strassen_regime(params.ref_segments.clone());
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
        type_json = "{\"union\":[\"null\",{\"pickup\":{\"fields\":[{\"name\":\"take\",\"type\":{\"fields\":[{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"default\":false,\"name\":\"own\",\"type\":\"bool\",\"wire\":\"optional\"}],\"media\":\"video\"}},{\"extra\":{\"snap\":{\"every\":17,\"first\":124,\"offset\":5}},\"name\":\"out_frame\",\"type\":\"int\"}]}}]}"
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

pub const MINIMAX_H3_PLUGIN_SPEC: ModelSpec = ModelSpec {
    id: "_/minimax-h3",
    aliases: &["_/minimax_h3", "_/minimaxh3"],
    release: "0.30.0",
    revision: 1,
    updated_at: "2026-12-21",
    title: "MiniMax H3",
    summary: "MiniMax H3 flagship 15-second joint audio-video DiT on the unified Strassen Developer API with Sol INT8 block-sparse attention, PDD-8 Turbo, and multi-GPU Ulysses SP",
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

pub struct MinimaxH3Plugin {
    config: MinimaxH3Config,
    stripe_override: Option<H3ActivationStripeConfig>,
}

impl Default for MinimaxH3Plugin {
    fn default() -> Self { Self::new() }
}

impl MinimaxH3Plugin {
    pub fn new() -> Self { Self::with_config(MinimaxH3Config::fl2va()) }
    pub fn with_config(config: MinimaxH3Config) -> Self { Self { config, stripe_override: None } }
    pub fn with_activation_striping(mut self, stripe: Option<H3ActivationStripeConfig>) -> Self {
        self.stripe_override = stripe;
        self
    }
    pub fn config(&self) -> &MinimaxH3Config { &self.config }
}

const H3_COMPANION_SLOTS: &[CompanionSlotSpec] = &[CompanionSlotSpec {
    slot_name: "latent_upscaler",
    component_name: "upscaler",
    fallback_slots: &["latent_upsampler"],
    unbound_leaves: &["latent_upscaler", "latent_upsampler"],
    include_in_warm_key: false,
}];

impl ModelPlugin for MinimaxH3Plugin {
    type Inputs = MinimaxH3Inputs;

    fn spec(&self) -> &'static ModelSpec { &cozy_model_catalog::models::minimax_h3::SPEC }
    fn companion_specs(&self) -> &'static [&'static ModelSpec] { &[&cozy_model_catalog::models::orbit::SPEC] }
    fn manages_own_adapters(&self) -> bool { true }
    fn companion_slots(&self) -> &'static [CompanionSlotSpec] { H3_COMPANION_SLOTS }

    fn resolve_entrypoint_alias(&self, application: &str, entrypoint: &str, _payload: &Value) -> Option<&'static str> {
        crate::plugin_video_req::is_orbit_request(application, entrypoint).then_some("orbit")
    }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        wire_fields_for_h3_entrypoint(entrypoint)
    }

    fn default_profile_for_prepared(&self, prepared: &PreparedInvocation) -> InferenceProfile {
        prepared.request.downcast_ref::<MinimaxH3PreparedRequest>()
            .map_or(InferenceProfile::Fast, MinimaxH3PreparedRequest::default_profile)
    }

    fn prepare(&self, entrypoint: &str, payload: Value, meta: &PrepareMeta) -> ModelResult<PreparedInvocation> {
        let staged = StagedInputs::new();
        let (req, pre_encode) = parse_minimax_h3_wire_request(entrypoint, &payload, &staged, &meta.application)
            .map_err(ModelError::InvalidInput)?;
        let mut features = req.summary_features();
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref mode) = meta.residency_mode { features.insert("residency_mode".into(), mode.clone()); }
        let geometry = Some(req.denoise_geometry());
        let variant_override = match &req {
            MinimaxH3PreparedRequest::Standard(r) => Some(minimax_h3_active_variant_name(&meta.variant_name, r.target_trunk())),
            MinimaxH3PreparedRequest::Orbit(_) => Some(minimax_h3_active_variant_name(&meta.variant_name, MinimaxH3Variant::Ref2va)),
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

    fn resolve_staged_prepared(&self, prepared: &mut PreparedInvocation, staged: &StagedInputs) -> ModelResult<()> {
        let req = prepared.request.downcast_mut::<MinimaxH3PreparedRequest>()
            .ok_or_else(|| ModelError::Execution("unexpected MinimaxH3Plugin prepared payload type".into()))?;
        req.resolve_staged(staged).map_err(ModelError::Schema)?;
        match req {
            MinimaxH3PreparedRequest::Standard(std_req) => {
                prepared.features.insert("width".into(), Value::from(std_req.width));
                prepared.features.insert("height".into(), Value::from(std_req.height));
                prepared.features.insert("num_frames".into(), Value::from(std_req.num_frames));
                prepared.features.insert("duration_s".into(), Value::from(std_req.duration_s));
            }
            MinimaxH3PreparedRequest::Orbit(orbit) => {
                prepared.features.insert("width".into(), Value::from(orbit.width));
                prepared.features.insert("height".into(), Value::from(orbit.height));
            }
            MinimaxH3PreparedRequest::Upscale(_) => {}
        }
        prepared.geometry = Some(req.denoise_geometry());
        Ok(())
    }

    fn validate_before_load(&self, prepared: &PreparedInvocation, weights: &WeightSlots) -> ModelResult<()> {
        let req = prepared.request.downcast_ref::<MinimaxH3PreparedRequest>()
            .ok_or_else(|| ModelError::Execution("unexpected MinimaxH3Plugin prepared payload type".into()))?;
        match req {
            MinimaxH3PreparedRequest::Standard(h3_req) => {
                let checkpoints = select_minimax_h3_checkpoints_from_weights(weights, h3_req.target_trunk());
                ensure_h3_turbo_overlay_present(h3_req.as_ref(), checkpoints.pdd8_overlay_bytes.is_some(), checkpoints.pdd8_checkpoint.is_some())?;
                let has_explicit_plate = h3_req.plate.is_some_and(|m| h3_req.loras.iter().any(|l| l.kind == H3AdapterKind::Plate(m)));
                let _ = resolve_h3_plate_lora_from_weights(weights, h3_req.plate, has_explicit_plate)?;
                Ok(())
            }
            MinimaxH3PreparedRequest::Orbit(orbit_req) => {
                let checkpoints = select_minimax_h3_checkpoints_from_weights(weights, MinimaxH3Variant::Ref2va);
                if orbit_req.turbo && checkpoints.pdd8_checkpoint.is_none() {
                    return Err(ModelError::InvalidInput("minimax-h3 turbo mode requires a bound turbo_lora / PDD-8 overlay".into()));
                }
                let _ = resolve_orbit_orb360_lora_from_weights(weights)?;
                Ok(())
            }
            MinimaxH3PreparedRequest::Upscale(_) => {
                let primary = weights.checkpoint("primary").or_else(|| weights.checkpoint("transformer"))
                    .ok_or_else(|| ModelError::Weights("minimax-h3/upscale missing primary checkpoint".into()))?;
                if primary.header().component("transformer").is_none() {
                    return Err(ModelError::InvalidInput("minimax-h3/upscale requires FL2VA `transformer` component".into()));
                }
                Ok(())
            }
        }
    }

    fn warm_session_key(&self, prepared: &PreparedInvocation, weights: &WeightSlots, profile: InferenceProfile) -> Option<WarmSessionKeySpec> {
        let req = prepared.request.downcast_ref::<MinimaxH3PreparedRequest>()?;
        let (requested_trunk, vae_int8, require_audio_vae) = match req {
            MinimaxH3PreparedRequest::Standard(r) => (r.target_trunk(), profile.allows_consumer_int8_vae(), true),
            MinimaxH3PreparedRequest::Orbit(_) => (MinimaxH3Variant::Ref2va, InferenceProfile::Fast.allows_consumer_int8_vae(), true),
            MinimaxH3PreparedRequest::Upscale(_) => (MinimaxH3Variant::Fl2va, profile.allows_consumer_int8_vae(), false),
        };
        let checkpoints = select_minimax_h3_checkpoints_from_weights(weights, requested_trunk);
        let primary_ck = checkpoints.primary.as_ref().or_else(|| weights.checkpoint("primary")).or_else(|| weights.checkpoint("transformer"))?;
        let (trunk_name, effective_trunk) = resolve_effective_trunk(primary_ck, requested_trunk);
        let (vae_sha, vae_comp_name, audio_sha) = match resolve_minimax_h3_vaes(&checkpoints, false) {
            Ok((vck, vcomp, ack)) => (vck.id().sha256.clone(), vcomp, ack.map_or_else(|| "none".to_owned(), |c| c.id().sha256.clone())),
            Err(_) => (primary_ck.id().sha256.clone(), "missing", "none".to_owned()),
        };
        let req_str = match requested_trunk {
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
            .with_flag("requested_trunk", req_str);
        if audio_sha == "none" {
            key = key.with_flag("require_audio_vae", if require_audio_vae { "1" } else { "0" });
        }
        Some(key)
    }

    fn load_session(&self, engine: Arc<Engine>, weights: &WeightSlots) -> ModelResult<Box<dyn ModelSession>> {
        Ok(Box::new(MinimaxH3Session::load_from_weights(
            engine, weights, MinimaxH3Variant::Fl2va, InferenceProfile::Fast.allows_consumer_int8_vae(), true, self.stripe_override,
        )?))
    }

    fn load_session_for(&self, engine: Arc<Engine>, weights: &WeightSlots, key: Option<&WarmSessionKeySpec>) -> ModelResult<Box<dyn ModelSession>> {
        let flag = |name: &str| key.and_then(|k| k.extra_flags.iter().find(|(kn, _)| kn.as_str() == name).map(|(_, v)| v.as_str()));
        let requested_trunk = match flag("requested_trunk") {
            Some("Ref2va") => MinimaxH3Variant::Ref2va,
            Some("Custom") => MinimaxH3Variant::Custom,
            _ => MinimaxH3Variant::Fl2va,
        };
        let vae_int8 = !matches!(flag("vae_int8"), Some("0"));
        let require_audio_vae = !matches!(flag("require_audio_vae"), Some("0"));
        Ok(Box::new(MinimaxH3Session::load_from_weights(
            engine, weights, requested_trunk, vae_int8, require_audio_vae, self.stripe_override,
        )?))
    }

    fn run_prepared(&self, ctx: &mut RunCtx<'_>, prepared: PreparedInvocation) -> ModelResult<ModelOutput> {
        let req = *prepared.request.downcast::<MinimaxH3PreparedRequest>()
            .map_err(|_| ModelError::Execution("unexpected MinimaxH3Plugin prepared payload type".into()))?;
        let fallback_variant = if !ctx.invoke_meta().variant_name.is_empty() {
            ctx.invoke_meta().variant_name.clone()
        } else {
            ctx.weights().resource::<String>(VARIANT_NAME_RESOURCE_KEY)
                .map(|s| (*s).clone())
                .unwrap_or_else(|| "minimax-h3-fl2va".to_owned())
        };
        let live_res = ctx.with_session_split(|sess, split_ctx| {
            let Some(h3_sess) = sess.as_any_mut().downcast_mut::<MinimaxH3Session>() else {
                return Err(ModelError::Execution("expected MinimaxH3Session attached to RunCtx".into()));
            };
            match &req {
                MinimaxH3PreparedRequest::Orbit(orbit_req) => execute_orbit_on_session(h3_sess, split_ctx, orbit_req, &fallback_variant),
                MinimaxH3PreparedRequest::Upscale(up_req) => {
                    let out = execute_minimax_h3_upscale_on_session(h3_sess, split_ctx, up_req)?;
                    emit_minimax_h3_output(split_ctx, fallback_variant, out)
                }
                MinimaxH3PreparedRequest::Standard(h3_req) => {
                    let trunk = h3_req.target_trunk();
                    let out = execute_minimax_h3_on_session(h3_sess, split_ctx, h3_req)?;
                    emit_minimax_h3_output(split_ctx, minimax_h3_active_variant_name(&fallback_variant, trunk), out)
                }
            }
        });
        live_res.unwrap_or_else(|| Err(ModelError::Execution("MinimaxH3Plugin::run_prepared requires a loaded MinimaxH3Session".into())))
    }

    fn run(&self, _ctx: &mut RunCtx<'_>, _inputs: Self::Inputs) -> ModelResult<ModelOutput> {
        Err(ModelError::Strassen(strassen::Error::Unsupported(
            "MinimaxH3Plugin requires live loaded checkpoint via run_prepared".into(),
        )))
    }
}

pub const H3_PLUGIN_AUDIO_SAMPLE_RATE: u32 = H3_AUDIO_SAMPLING_RATE;
