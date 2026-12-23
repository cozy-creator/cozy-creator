//! Pure `#[entrypoint]` + `EntrypointPackage` implementation for **MiniMax-H3** (`_/minimax-h3`
//! + companion `_/orbit`) on ONE unified host & weight store (ZERO `ModelPlugin`, ZERO
//! `ModelSession`, ZERO dual-host split!).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::minimax_h3::{
    EditInput, Fl2vaSegmentInput, GenerateInput, Ref2vaSegmentInput, RegenerateShotInput,
    RetakeInput, SPEC as MINIMAX_H3_SPEC, UpscaleInput,
};
use cozy_model_catalog::models::orbit::{OrbitInput, SPEC as ORBIT_SPEC};
use cozy_plugin_spec::{ModelSpec, StagedInputs};
use serde_json::{Value, json};
use strassen::QuantLane;
use strassen::adapter::{AttentionPolicy, InferenceProfile, ModelWorkload};
use strassen::prelude::*;
use strassen::toolkit::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta, TensorSig};
use strassen_model::entrypoint_pkg::{
    CompanionSlotSpec, EntrypointMountPlan, EntrypointPackage, EntrypointPrepareHints,
    EntrypointSlotMount, PrepareMeta, SlotMountKind, WarmSessionKeySpec,
};
use strassen_model::{ModelError, Result as ModelResult, TextEncodeRequest, WeightSlots};

use crate::audio_vae::H3_AUDIO_VAE_SLOT;
use crate::checkpoints::{minimax_h3_active_variant_name, resolve_effective_trunk};
use crate::plates::{H3AdapterKind, PlateMode};
use crate::plugin_video_exec::{
    H3_PREPARED_REQ_SLOT, H3_VIDEO_META_RESOURCE_KEY, H3VideoSessionMeta, LATENT_UPSCALER_SLOT,
    TE_SLOT, VAE_DECODER_SLOT, VAE_ENCODER_SLOT, emit_minimax_h3_video_on_request,
    ensure_h3_turbo_overlay_present, execute_minimax_h3_on_request,
    execute_minimax_h3_upscale_on_request, execute_orbit_on_request, mount_h3_video_slots,
    resolve_h3_plate_lora_from_weights, resolve_h3_request_adapters, resolve_minimax_h3_vaes,
    resolve_orbit_orb360_lora_from_weights, select_minimax_h3_checkpoints_from_weights,
};
use crate::plugin_video_req::{
    MinimaxH3PreparedRequest, is_minimax_h3_upscale_entrypoint, is_orbit_request,
    parse_minimax_h3_wire_request, wire_fields_for_h3_entrypoint,
};
use crate::ref2va::{Ref2VaPackedPlan, RefKind, RefLayoutEntry};
use crate::regenerate::RegenerateResolution;
use crate::{H3_AUDIO_SAMPLING_RATE, H3ActivationStripeConfig, H3SequenceGeometry, KeyframeAnchor, MinimaxH3Variant};

pub use cozy_model_catalog::models::minimax_h3::{
    GenerateInput as MinimaxH3Inputs, GenerateInputFields as MinimaxH3InputsFields,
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

pub const MINIMAX_H3_PLUGIN_SPEC: ModelSpec = MINIMAX_H3_SPEC;
pub const H3_PLUGIN_AUDIO_SAMPLE_RATE: u32 = H3_AUDIO_SAMPLING_RATE;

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
        if step_idx < sol_dense_steps {
            Self::Dense
        } else {
            Self::BlockSparse
        }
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

pub fn build_ref_segments_from_plan(
    plan: &Ref2VaPackedPlan,
    entries: &[RefLayoutEntry],
) -> Vec<RefSegmentMeta> {
    build_ref_segments_from_entries(
        plan.text_indices.len(),
        entries,
        crate::H3_PATCH_SIZE[1],
        crate::H3_PATCH_SIZE[2],
        plan.audio_indices
            .len()
            .saturating_sub(plan.num_condition_audio_rows),
        plan.video_indices
            .len()
            .saturating_sub(plan.num_condition_video_rows),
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

// ============================================================================
// Pure `#[entrypoint]` Functions (All 7 `_/minimax-h3` + `_/orbit`)
// ============================================================================

async fn dispatch_h3_prepared_request(req: &mut Request<'_>) -> AuthorResult<Video> {
    let prepared: MinimaxH3PreparedRequest = req.config(H3_PREPARED_REQ_SLOT)?;
    let fallback_variant = req
        .host_resource::<H3VideoSessionMeta>(H3_VIDEO_META_RESOURCE_KEY)
        .map(|m| m.fallback_variant.clone())
        .unwrap_or_else(|| "minimax-h3-fl2va".to_owned());
    match prepared {
        MinimaxH3PreparedRequest::Orbit(orbit_req) => {
            execute_orbit_on_request(req, &orbit_req).await
        }
        MinimaxH3PreparedRequest::Upscale(up_req) => {
            let out = execute_minimax_h3_upscale_on_request(req, &up_req).await?;
            emit_minimax_h3_video_on_request(req, fallback_variant, out)
        }
        MinimaxH3PreparedRequest::Standard(h3_req) => {
            let trunk = h3_req.target_trunk();
            let out = execute_minimax_h3_on_request(req, &h3_req).await?;
            emit_minimax_h3_video_on_request(
                req,
                minimax_h3_active_variant_name(&fallback_variant, trunk),
                out,
            )
        }
    }
}

#[entrypoint(package = "_/minimax-h3")]
async fn generate(req: &mut Request<'_>, _input: GenerateInput) -> AuthorResult<Video> {
    dispatch_h3_prepared_request(req).await
}

#[entrypoint(package = "_/minimax-h3")]
async fn edit(req: &mut Request<'_>, _input: EditInput) -> AuthorResult<Video> {
    dispatch_h3_prepared_request(req).await
}

#[entrypoint(package = "_/minimax-h3")]
async fn retake(req: &mut Request<'_>, _input: RetakeInput) -> AuthorResult<Video> {
    dispatch_h3_prepared_request(req).await
}

#[entrypoint(package = "_/minimax-h3")]
async fn upscale(req: &mut Request<'_>, _input: UpscaleInput) -> AuthorResult<Video> {
    dispatch_h3_prepared_request(req).await
}

#[entrypoint(package = "_/minimax-h3")]
async fn fl2va_segment(
    req: &mut Request<'_>,
    _input: Fl2vaSegmentInput,
) -> AuthorResult<Video> {
    dispatch_h3_prepared_request(req).await
}

#[entrypoint(package = "_/minimax-h3")]
async fn ref2va_segment(
    req: &mut Request<'_>,
    _input: Ref2vaSegmentInput,
) -> AuthorResult<Video> {
    dispatch_h3_prepared_request(req).await
}

#[entrypoint(package = "_/minimax-h3")]
async fn regenerate_shot(
    req: &mut Request<'_>,
    _input: RegenerateShotInput,
) -> AuthorResult<Video> {
    dispatch_h3_prepared_request(req).await
}

#[entrypoint(package = "_/orbit")]
async fn orbit(req: &mut Request<'_>, _input: OrbitInput) -> AuthorResult<Video> {
    dispatch_h3_prepared_request(req).await
}

// ============================================================================
// Declarative `EntrypointPackage` Wiring (`prepare`, `validate`, `mount_plan`)
// ============================================================================

const H3_COMPANION_SLOTS: &[CompanionSlotSpec] = &[CompanionSlotSpec {
    slot_name: "latent_upscaler",
    component_name: "upscaler",
    fallback_slots: &["latent_upsampler"],
    unbound_leaves: &["latent_upscaler", "latent_upsampler"],
    include_in_warm_key: false,
}];

fn resolve_h3_entrypoint_alias(
    application: &str,
    entrypoint: &str,
    _payload: &Value,
) -> Option<&'static str> {
    is_orbit_request(application, entrypoint).then_some("orbit")
}

fn canonical_h3_entrypoint(application: &str, entrypoint: &str) -> ModelResult<&'static str> {
    if is_orbit_request(application, entrypoint) {
        return Ok("orbit");
    }
    let ep_lower = entrypoint.trim().to_ascii_lowercase();
    if ep_lower == "regenerate_shot" {
        return Ok("regenerate_shot");
    }
    if is_minimax_h3_upscale_entrypoint(entrypoint) {
        return Ok("upscale");
    }
    match ep_lower.as_str() {
        "" | "generate" | "generate_turbo" => Ok("generate"),
        "edit" => Ok("edit"),
        "retake" => Ok("retake"),
        "fl2va_segment" => Ok("fl2va_segment"),
        "ref2va_segment" => Ok("ref2va_segment"),
        _ => Err(ModelError::InvalidInput(format!(
            "unknown minimax-h3 entrypoint `{entrypoint}`"
        ))),
    }
}

/// Synthesize a catalog-schema-valid dispatch payload matching the canonical `#[entrypoint]`'s
/// `ModelInputs` struct from the already strictly-validated [`MinimaxH3PreparedRequest`].
///
/// Full wire validation (`#[serde(deny_unknown_fields)]`, retired field rejection, extended fields
/// like `width`/`height`/`plate`/`steppe_upscale`, staged media resolution) is already performed
/// by `parse_minimax_h3_wire_request`, and the authoritative parsed request travels via
/// `req.config::<MinimaxH3PreparedRequest>(H3_PREPARED_REQ_SLOT)`.
fn canonical_dispatch_payload(canonical_ep: &str, req: &MinimaxH3PreparedRequest) -> Value {
    match (canonical_ep, req) {
        ("orbit", MinimaxH3PreparedRequest::Orbit(o)) => json!({
            "prompt": { "text": o.prompt },
            "seed": o.seed,
        }),
        ("regenerate_shot", MinimaxH3PreparedRequest::Upscale(u)) => {
            let res = match u.resolution {
                RegenerateResolution::R768p => "768p",
                RegenerateResolution::R1080p => "1080p",
                RegenerateResolution::R1440p => "1440p",
                RegenerateResolution::R2160p => "2160p",
            };
            json!({
                "video": "staged_video",
                "latents": Value::Null,
                "prompt": u.prompt,
                "resolution": res,
                "strength": u.strength,
                "seed": u.effective_seed(),
                "quality": "standard",
            })
        }
        ("upscale", MinimaxH3PreparedRequest::Upscale(u)) => {
            let to = match u.resolution {
                RegenerateResolution::R768p | RegenerateResolution::R1080p => "1080p",
                RegenerateResolution::R1440p => "1440p",
                RegenerateResolution::R2160p => "2160p",
            };
            json!({
                "video": { "asset": "staged_video" },
                "prompt": { "text": u.prompt },
                "to": to,
                "strength": u.strength.clamp(0.7, 0.909),
            })
        }
        ("edit", MinimaxH3PreparedRequest::Standard(r)) => {
            let edit_name = match r.plate.unwrap_or(PlateMode::VfxEdit) {
                PlateMode::CharacterSwap => "character_swap",
                PlateMode::HeadSwap => "head_swap",
                PlateMode::MotionTransfer => "motion_transfer",
                PlateMode::StyleTransfer => "style_transfer",
                PlateMode::VfxEdit => "vfx_edit",
            };
            json!({
                "plate": "staged_plate",
                "edit": edit_name,
                "prompt": { "text": r.prompt },
                "duration_s": (r.duration_s as f64).clamp(5.0, 15.0),
                "turbo": r.turbo,
                "quality": "standard",
                "seed": r.seed,
            })
        }
        ("retake", MinimaxH3PreparedRequest::Standard(r)) => {
            let (start_s, end_s) = r
                .retake
                .as_ref()
                .map(|rt| (rt.start_s.clamp(0.0, 3600.0), rt.end_s.clamp(0.0, 3600.0)))
                .unwrap_or((0.0, 5.0));
            json!({
                "video": { "asset": "staged_video" },
                "start_s": start_s,
                "end_s": end_s,
                "prompt": { "text": r.prompt },
                "turbo": r.turbo,
                "quality": "standard",
                "seed": r.seed,
            })
        }
        ("fl2va_segment", MinimaxH3PreparedRequest::Standard(r)) => json!({
            "prompt": r.prompt,
            "seed": r.seed,
            "duration_s": (r.duration_s as i64).clamp(5, 15),
            "steps": Value::Null,
            "turbo": r.turbo,
            "quality": "standard",
            "first_frame": Value::Null,
            "last_frame": Value::Null,
            "canvas": [r.width as i64, r.height as i64],
            "next_context_frames": 0,
            "next_context_audio": false,
            "latents": false,
        }),
        ("ref2va_segment", MinimaxH3PreparedRequest::Standard(r)) => json!({
            "prompt": r.prompt,
            "seed": r.seed,
            "duration_s": (r.duration_s as i64).clamp(5, 15),
            "steps": Value::Null,
            "turbo": r.turbo,
            "frames": r.num_frames as i64,
            "videos": [],
            "canvas": [r.width as i64, r.height as i64],
            "quality": "standard",
            "assets": [{ "asset": "staged_ref" }],
        }),
        (_, MinimaxH3PreparedRequest::Standard(r)) => json!({
            "prompt": { "text": r.prompt },
            "duration_s": (r.duration_s as f64).clamp(5.0, 15.0),
            "turbo": r.turbo,
            "quality": "standard",
            "carried_frames": 22,
            "seed": r.seed,
        }),
        (_, MinimaxH3PreparedRequest::Orbit(o)) => json!({
            "prompt": { "text": o.prompt },
            "seed": o.seed,
        }),
        (_, MinimaxH3PreparedRequest::Upscale(u)) => json!({
            "video": { "asset": "staged_video" },
            "prompt": { "text": u.prompt },
            "to": "1440p",
            "strength": u.strength.clamp(0.7, 0.909),
        }),
    }
}

fn prepare_h3(
    entrypoint: &str,
    payload: Value,
    meta: &PrepareMeta,
    staged: Option<&StagedInputs>,
) -> ModelResult<EntrypointPrepareHints> {
    let canonical_ep = canonical_h3_entrypoint(&meta.application, entrypoint)?;
    let empty_staged = StagedInputs::new();
    let staged_ref = staged.unwrap_or(&empty_staged);
    let (mut req, _pre_encode) =
        parse_minimax_h3_wire_request(entrypoint, &payload, staged_ref, &meta.application)
            .map_err(ModelError::InvalidInput)?;
    if let Some(staged_in) = staged {
        req.resolve_staged(staged_in).map_err(ModelError::Schema)?;
    }

    let mut features = req.summary_features();
    features.insert("block_count".into(), Value::from(meta.block_count));
    if let Some(ref mode) = meta.residency_mode {
        features.insert("residency_mode".into(), mode.clone());
    }
    match &req {
        MinimaxH3PreparedRequest::Standard(std_req) => {
            features.insert("width".into(), Value::from(std_req.width));
            features.insert("height".into(), Value::from(std_req.height));
            features.insert("num_frames".into(), Value::from(std_req.num_frames));
            features.insert("duration_s".into(), Value::from(std_req.duration_s));
        }
        MinimaxH3PreparedRequest::Orbit(orbit) => {
            features.insert("width".into(), Value::from(orbit.width));
            features.insert("height".into(), Value::from(orbit.height));
        }
        MinimaxH3PreparedRequest::Upscale(_) => {}
    }

    let geometry = Some(req.denoise_geometry());
    let variant_override = match &req {
        MinimaxH3PreparedRequest::Standard(r) => {
            Some(minimax_h3_active_variant_name(&meta.variant_name, r.target_trunk()))
        }
        MinimaxH3PreparedRequest::Orbit(_) => Some(minimax_h3_active_variant_name(
            &meta.variant_name,
            MinimaxH3Variant::Ref2va,
        )),
        MinimaxH3PreparedRequest::Upscale(_) => None,
    };
    let turbo = req.is_turbo();
    let default_profile = req.default_profile();
    let steps_hint = match &req {
        MinimaxH3PreparedRequest::Standard(r) => r.steps.max(1),
        MinimaxH3PreparedRequest::Orbit(o) => {
            if o.turbo {
                8
            } else {
                30
            }
        }
        MinimaxH3PreparedRequest::Upscale(_) => 4,
    };

    let dispatch_payload = canonical_dispatch_payload(canonical_ep, &req);
    let mut hints = EntrypointPrepareHints::new(canonical_ep, dispatch_payload);
    hints.features = features;
    hints.geometry = geometry;
    hints.turbo = turbo;
    hints.variant_override = variant_override;
    hints.steps_hint = steps_hint;
    hints.default_profile = default_profile;
    hints.resolved_slot_configs.insert(
        H3_PREPARED_REQ_SLOT.into(),
        serde_json::to_value(&req).map_err(|e| ModelError::Execution(e.to_string()))?,
    );
    match &req {
        MinimaxH3PreparedRequest::Standard(r) => {
            hints.output_meta.prompt = r.effective_prompt.clone();
            hints.output_meta.width = r.width;
            hints.output_meta.height = r.height;
            hints.output_meta.seed = r.seed;
            hints.output_meta.audio_sample_rate = H3_AUDIO_SAMPLING_RATE;
        }
        MinimaxH3PreparedRequest::Orbit(o) => {
            hints.output_meta.prompt = o.prompt.clone();
            hints.output_meta.width = o.width;
            hints.output_meta.height = o.height;
            hints.output_meta.seed = o.seed;
        }
        MinimaxH3PreparedRequest::Upscale(u) => {
            hints.output_meta.prompt = u.prompt.clone();
            hints.output_meta.seed = u.effective_seed();
            hints.output_meta.audio_sample_rate = H3_AUDIO_SAMPLING_RATE;
        }
    }
    Ok(hints)
}

fn decode_prepared_from_hints(
    hints: &EntrypointPrepareHints,
) -> ModelResult<MinimaxH3PreparedRequest> {
    let raw = hints
        .resolved_slot_configs
        .get(H3_PREPARED_REQ_SLOT)
        .ok_or_else(|| {
            ModelError::Execution("missing prepared MinimaxH3PreparedRequest in hints".into())
        })?;
    serde_json::from_value(raw.clone())
        .map_err(|e| ModelError::Execution(format!("decode MinimaxH3PreparedRequest: {e}")))
}

fn validate_h3_before_load(
    hints: &EntrypointPrepareHints,
    weights: &WeightSlots,
) -> ModelResult<()> {
    let req = decode_prepared_from_hints(hints)?;
    match req {
        MinimaxH3PreparedRequest::Standard(h3_req) => {
            let checkpoints =
                select_minimax_h3_checkpoints_from_weights(weights, h3_req.target_trunk());
            ensure_h3_turbo_overlay_present(
                h3_req.as_ref(),
                checkpoints.pdd8_overlay_bytes.is_some(),
                checkpoints.pdd8_checkpoint.is_some(),
            )?;
            let has_explicit_plate = h3_req
                .plate
                .is_some_and(|m| h3_req.loras.iter().any(|l| l.kind == H3AdapterKind::Plate(m)));
            let _ = resolve_h3_plate_lora_from_weights(weights, h3_req.plate, has_explicit_plate)?;
            Ok(())
        }
        MinimaxH3PreparedRequest::Orbit(orbit_req) => {
            let checkpoints =
                select_minimax_h3_checkpoints_from_weights(weights, MinimaxH3Variant::Ref2va);
            if orbit_req.turbo && checkpoints.pdd8_checkpoint.is_none() {
                return Err(ModelError::InvalidInput(
                    "minimax-h3 turbo mode requires a bound turbo_lora / PDD-8 overlay".into(),
                ));
            }
            let _ = resolve_orbit_orb360_lora_from_weights(weights)?;
            Ok(())
        }
        MinimaxH3PreparedRequest::Upscale(_) => {
            let primary = weights
                .checkpoint("primary")
                .or_else(|| weights.checkpoint("transformer"))
                .ok_or_else(|| {
                    ModelError::Weights("minimax-h3/upscale missing primary checkpoint".into())
                })?;
            if primary.header().component("transformer").is_none() {
                return Err(ModelError::InvalidInput(
                    "minimax-h3/upscale requires FL2VA `transformer` component".into(),
                ));
            }
            Ok(())
        }
    }
}

fn h3_video_mount_plan(
    weights: &WeightSlots,
    hints: &EntrypointPrepareHints,
) -> ModelResult<EntrypointMountPlan> {
    let prepared = decode_prepared_from_hints(hints)?;
    let (requested_trunk, require_audio_vae, profile) = match &prepared {
        MinimaxH3PreparedRequest::Standard(r) => (r.target_trunk(), true, r.profile),
        MinimaxH3PreparedRequest::Orbit(_) => (MinimaxH3Variant::Ref2va, true, InferenceProfile::Fast),
        MinimaxH3PreparedRequest::Upscale(u) => (MinimaxH3Variant::Fl2va, false, u.profile),
    };
    let vae_int8 = profile.allows_consumer_int8_vae();
    let checkpoints = select_minimax_h3_checkpoints_from_weights(weights, requested_trunk);
    let primary_ck = checkpoints
        .primary
        .as_ref()
        .or_else(|| weights.checkpoint("primary"))
        .or_else(|| weights.checkpoint("transformer"));
    let (trunk_name, warm_key) = if let Some(primary_ck) = primary_ck {
        let (trunk_name, effective_trunk) = resolve_effective_trunk(primary_ck, requested_trunk);
        let (vae_sha, vae_comp_name, audio_sha) = match resolve_minimax_h3_vaes(&checkpoints, false) {
            Ok((vck, vcomp, ack)) => (
                vck.id().sha256.clone(),
                vcomp,
                ack.map_or_else(|| "none".to_owned(), |c| c.id().sha256.clone()),
            ),
            Err(_) => (primary_ck.id().sha256.clone(), "missing", "none".to_owned()),
        };
        let req_str = match requested_trunk {
            MinimaxH3Variant::Ref2va => "Ref2va",
            MinimaxH3Variant::Fl2va => "Fl2va",
            MinimaxH3Variant::Custom => "Custom",
        };
        let mut key = WarmSessionKeySpec::new()
            .with_primary_sha(primary_ck.id().sha256.clone())
            .with_vae_tag(vae_sha)
            .with_flag("video_vae_comp", vae_comp_name)
            .with_flag("audio_vae", audio_sha.clone())
            .with_flag("trunk_name", trunk_name)
            .with_flag("effective_trunk", format!("{effective_trunk:?}"))
            .with_flag("vae_int8", if vae_int8 { "1" } else { "0" })
            .with_flag("requested_trunk", req_str);
        if audio_sha == "none" {
            key = key.with_flag(
                "require_audio_vae",
                if require_audio_vae { "1" } else { "0" },
            );
        }
        (trunk_name.to_owned(), Some(key))
    } else {
        ("transformer".to_owned(), None)
    };

    Ok(EntrypointMountPlan {
        default_slot: "model".into(),
        slots: vec![EntrypointSlotMount {
            slot_name: "model".into(),
            weight_slot: "transformer".into(),
            fallback_weight_slots: vec!["primary".into(), "model".into()],
            required: true,
            kind: SlotMountKind::Custom {
                mount: Arc::new(move |engine, store, w, slot_cfgs, resources| {
                    mount_h3_video_slots(
                        requested_trunk,
                        require_audio_vae,
                        engine,
                        store,
                        w,
                        slot_cfgs,
                        resources,
                    )
                }),
            },
        }],
        extra_slot_configs: BTreeMap::new(),
        extra_resources: BTreeMap::new(),
        declared_roles: vec![
            "model".into(),
            VAE_ENCODER_SLOT.into(),
            VAE_DECODER_SLOT.into(),
            H3_AUDIO_VAE_SLOT.into(),
            LATENT_UPSCALER_SLOT.into(),
            TE_SLOT.into(),
        ],
        warm_key,
        primary_quant_slot: Some(("transformer".into(), Some(trunk_name))),
        text_encode_template: Some(
            TextEncodeRequest::new("", 0)
                .with_qwen3vl_mode("preformatted")
                .with_layer_indices(vec![49])
                .with_max_layer(50)
                .with_hf_hidden_state_index(false)
                .with_chat_template_tokens(false, true),
        ),
        concurrent_llm_worker: false,
    })
}

/// Declarative pure `#[entrypoint]` package for **MiniMax-H3** (`_/minimax-h3`) and companion
/// **Orbit** (`_/orbit`).
pub fn video_package() -> EntrypointPackage {
    EntrypointPackage {
        spec: &MINIMAX_H3_SPEC,
        companion_specs: &[&ORBIT_SPEC],
        companion_slots: H3_COMPANION_SLOTS,
        entrypoints: &[
            &GENERATE_REGISTRATION,
            &EDIT_REGISTRATION,
            &RETAKE_REGISTRATION,
            &UPSCALE_REGISTRATION,
            &FL2VA_SEGMENT_REGISTRATION,
            &REF2VA_SEGMENT_REGISTRATION,
            &REGENERATE_SHOT_REGISTRATION,
            &ORBIT_REGISTRATION,
        ],
        workload: Some(ModelWorkload::H3Turbo),
        resolve_alias: Some(resolve_h3_entrypoint_alias),
        wire_fields: Some(wire_fields_for_h3_entrypoint),
        prepare: prepare_h3,
        mount_plan: Some(h3_video_mount_plan),
        validate_before_load: Some(validate_h3_before_load),
        is_excluded_adapter_slot: None,
        resolve_request_adapters: Some(resolve_h3_request_adapters),
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::ModelInputs as _;
    use super::*;

    #[test]
    fn all_three_minimax_h3_packages_register_cleanly_with_valid_schema_hashes() {
        let video = video_package();
        let video_reg = video.build_registry().expect("video_package registry");
        for (pkg, op) in [
            ("_/minimax-h3", "generate"),
            ("_/minimax-h3", "edit"),
            ("_/minimax-h3", "retake"),
            ("_/minimax-h3", "upscale"),
            ("_/minimax-h3", "fl2va_segment"),
            ("_/minimax-h3", "ref2va_segment"),
            ("_/minimax-h3", "regenerate_shot"),
            ("_/orbit", "orbit"),
        ] {
            let entry = video_reg
                .get(pkg, op)
                .unwrap_or_else(|| panic!("missing {pkg}.{op} registration"));
            assert_ne!(entry.schema_hash(), 0, "{pkg}.{op} schema hash must be non-zero");
            let found = video
                .find_registration(op)
                .unwrap_or_else(|| panic!("find_registration({op}) failed"));
            assert_eq!(found.package, pkg);
        }

        let image = crate::image_package();
        let image_reg = image.build_registry().expect("image_package registry");
        let img_gen = image_reg
            .get("_/minimax-h3-image", "generate")
            .expect("missing _/minimax-h3-image.generate");
        assert_ne!(img_gen.schema_hash(), 0);

        let ph3 = crate::p_h3_image_package();
        let ph3_reg = ph3.build_registry().expect("p_h3_image_package registry");
        for op in ["generate", "upscale"] {
            let entry = ph3_reg
                .get("_/p-h3-image", op)
                .unwrap_or_else(|| panic!("missing _/p-h3-image.{op}"));
            assert_ne!(entry.schema_hash(), 0);
        }
    }

    #[test]
    fn prepare_h3_synthesizes_valid_catalog_dispatch_payloads_for_extended_wire_requests() {
        let pkg = video_package();
        let meta = PrepareMeta {
            application: "h3:app".into(),
            variant_name: "minimax-h3".into(),
            block_count: 50,
            ..PrepareMeta::default()
        };

        // Extended generate request with custom width/height + generate_turbo alias.
        let hints = pkg
            .prepare_invocation(
                "generate_turbo",
                json!({
                    "prompt": "A golden retriever running on a sunny beach.",
                    "duration_s": 5,
                    "width": 1344,
                    "height": 768,
                    "seed": 42
                }),
                &meta,
                None,
            )
            .expect("prepare generate_turbo");
        assert_eq!(hints.canonical_entrypoint, "generate");
        assert!(hints.turbo);
        GenerateInput::from_wire_value(hints.payload.clone())
            .expect("dispatch payload must validate as GenerateInput");
        let prepared: MinimaxH3PreparedRequest = serde_json::from_value(
            hints
                .resolved_slot_configs
                .get(H3_PREPARED_REQ_SLOT)
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert!(prepared.is_turbo());

        // Companion Orbit request routed via application = "_/orbit".
        let orbit_meta = PrepareMeta {
            application: "_/orbit".into(),
            variant_name: "minimax-h3".into(),
            block_count: 50,
            ..PrepareMeta::default()
        };
        let orbit_hints = pkg
            .prepare_invocation(
                "orbit",
                json!({
                    "prompt": {
                        "text": "<subject> on a clean studio turntable",
                        "references": [{ "key": "subject", "type": "image", "file": "subj_img" }]
                    },
                    "seed": 7
                }),
                &orbit_meta,
                None,
            )
            .expect("prepare orbit");
        assert_eq!(orbit_hints.canonical_entrypoint, "orbit");
        OrbitInput::from_wire_value(orbit_hints.payload.clone())
            .expect("dispatch payload must validate as OrbitInput");

        // Upscale request with 768p + source_video alias.
        let up_hints = pkg
            .prepare_invocation(
                "upscale",
                json!({
                    "source_video": "clip_id",
                    "to": "768p",
                    "strength": 0.7,
                    "seed": 11
                }),
                &meta,
                None,
            )
            .expect("prepare upscale");
        assert_eq!(up_hints.canonical_entrypoint, "upscale");
        UpscaleInput::from_wire_value(up_hints.payload.clone())
            .expect("dispatch payload must validate as UpscaleInput");

        // Regenerate shot request.
        let reg_hints = pkg
            .prepare_invocation(
                "regenerate_shot",
                json!({
                    "video": "clip_id",
                    "prompt": "crisp daylight",
                    "resolution": "1440p",
                    "strength": 0.7,
                    "seed": 19
                }),
                &meta,
                None,
            )
            .expect("prepare regenerate_shot");
        assert_eq!(reg_hints.canonical_entrypoint, "regenerate_shot");
        RegenerateShotInput::from_wire_value(reg_hints.payload.clone())
            .expect("dispatch payload must validate as RegenerateShotInput");
    }
}
