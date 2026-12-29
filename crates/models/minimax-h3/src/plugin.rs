//! Pure typed `#[entrypoint]` + `TypedEntrypointPackage` implementation for **MiniMax-H3**
//! (`_/minimax-h3` + companion `_/orbit`) on ONE unified host & weight store
//! (ZERO raw request JSON, ZERO `resolved_slot_configs`
//! round-trips, ZERO synthetic JSON dispatch payloads!).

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
use strassen::adapter::ModelWorkload;
use strassen::prelude::*;
use strassen_model::entrypoint_pkg::{
    CompanionSlotSpec, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount,
    SlotMountKind, TypedEntrypointPackage, WarmSessionKeySpec,
};
use strassen_model::{
    BoundaryWirePolicy, ModelError, Result as ModelResult, TextEncodeRequest, TypedPrepareCtx,
    WeightSlots, resolve_prepared_or,
};

use crate::audio_vae::H3_AUDIO_VAE_SLOT;
use crate::checkpoints::{minimax_h3_active_variant_name, resolve_effective_trunk};
use crate::plugin_video_exec::{
    H3_VIDEO_META_RESOURCE_KEY, H3VideoSessionMeta, LATENT_UPSCALER_SLOT, TE_SLOT,
    VAE_DECODER_SLOT, VAE_ENCODER_SLOT, emit_minimax_h3_video_on_request,
    ensure_h3_turbo_overlay_present, execute_minimax_h3_on_request,
    execute_minimax_h3_upscale_on_request, execute_orbit_on_request, mount_h3_latent_upscaler, mount_h3_video_slots,
    resolve_h3_plate_lora_from_weights, resolve_h3_request_adapters, resolve_minimax_h3_vaes,
    resolve_orbit_orb360_lora_from_weights, select_minimax_h3_checkpoints_from_weights,
};
use crate::plugin_video_req::{
    MinimaxH3PreparedRequest, is_orbit_request, prepare_edit_request,
    prepare_fl2va_segment_request, prepare_generate_request, prepare_orbit_request,
    prepare_ref2va_segment_request, prepare_regenerate_shot_request, prepare_retake_request,
    prepare_upscale_request,
};
use crate::{H3_AUDIO_SAMPLING_RATE, MinimaxH3Variant};

pub const TAP_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_LATENT_FINAL: &str = "latent.final";
pub const TAP_AUDIO_LATENT_FINAL: &str = "audio.latent.final";
pub const TAP_VIDEO_FRAMES: &str = "video.frames";
pub const TAP_AUDIO_WAV: &str = "audio.wav";

// ============================================================================
// Pure Typed `#[entrypoint]` Functions (All 7 `_/minimax-h3` + `_/orbit`)
// ============================================================================

fn resolve_h3_prepared(
    req: &Request<'_>,
    entrypoint: &str,
    fallback: impl FnOnce() -> ModelResult<MinimaxH3PreparedRequest>,
) -> AuthorResult<Arc<MinimaxH3PreparedRequest>> {
    resolve_prepared_or(req, &format!("minimax_h3::{entrypoint}"), fallback)
}

async fn dispatch_h3_prepared_request(
    req: &mut Request<'_>,
    prepared: &MinimaxH3PreparedRequest,
) -> AuthorResult<Video> {
    let fallback_variant = req
        .host_resource::<H3VideoSessionMeta>(H3_VIDEO_META_RESOURCE_KEY)
        .map(|m| m.fallback_variant.clone())
        .unwrap_or_else(|| "minimax-h3-fl2va".to_owned());
    match prepared {
        MinimaxH3PreparedRequest::Orbit(orbit_req) => {
            execute_orbit_on_request(req, orbit_req).await
        }
        MinimaxH3PreparedRequest::Upscale(up_req) => {
            let out = execute_minimax_h3_upscale_on_request(req, up_req).await?;
            emit_minimax_h3_video_on_request(req, fallback_variant, out)
        }
        MinimaxH3PreparedRequest::Standard(h3_req) => {
            let trunk = h3_req.target_trunk();
            let out = execute_minimax_h3_on_request(req, h3_req).await?;
            emit_minimax_h3_video_on_request(
                req,
                minimax_h3_active_variant_name(&fallback_variant, trunk),
                out,
            )
        }
    }
}

#[entrypoint(package = "_/minimax-h3", ranks = [1, 2, 4, 7, 8])]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> AuthorResult<Video> {
    let prepared = resolve_h3_prepared(req, "generate", || {
        prepare_generate_request(&input, (None, None))
    })?;
    dispatch_h3_prepared_request(req, &prepared).await
}

#[entrypoint(package = "_/minimax-h3", ranks = [1, 2, 4, 7, 8])]
async fn edit(req: &mut Request<'_>, input: EditInput) -> AuthorResult<Video> {
    let prepared =
        resolve_h3_prepared(req, "edit", || prepare_edit_request(&input, (None, None)))?;
    dispatch_h3_prepared_request(req, &prepared).await
}

#[entrypoint(package = "_/minimax-h3", ranks = [1, 2, 4, 7, 8])]
async fn retake(req: &mut Request<'_>, input: RetakeInput) -> AuthorResult<Video> {
    let prepared = resolve_h3_prepared(req, "retake", || {
        prepare_retake_request(&input, (None, None))
    })?;
    dispatch_h3_prepared_request(req, &prepared).await
}

#[entrypoint(package = "_/minimax-h3", ranks = [1, 2, 4, 7, 8])]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> AuthorResult<Video> {
    let prepared = resolve_h3_prepared(req, "upscale", || prepare_upscale_request(&input))?;
    dispatch_h3_prepared_request(req, &prepared).await
}

#[entrypoint(package = "_/minimax-h3", ranks = [1, 2, 4, 7, 8])]
async fn fl2va_segment(req: &mut Request<'_>, input: Fl2vaSegmentInput) -> AuthorResult<Video> {
    let prepared = resolve_h3_prepared(req, "fl2va_segment", || {
        prepare_fl2va_segment_request(&input, (None, None))
    })?;
    dispatch_h3_prepared_request(req, &prepared).await
}

#[entrypoint(package = "_/minimax-h3", ranks = [1, 2, 4, 7, 8])]
async fn ref2va_segment(req: &mut Request<'_>, input: Ref2vaSegmentInput) -> AuthorResult<Video> {
    let prepared = resolve_h3_prepared(req, "ref2va_segment", || {
        prepare_ref2va_segment_request(&input, (None, None))
    })?;
    dispatch_h3_prepared_request(req, &prepared).await
}

#[entrypoint(package = "_/minimax-h3", ranks = [1, 2, 4, 7, 8])]
async fn regenerate_shot(
    req: &mut Request<'_>,
    input: RegenerateShotInput,
) -> AuthorResult<Video> {
    let prepared = resolve_h3_prepared(req, "regenerate_shot", || {
        prepare_regenerate_shot_request(&input)
    })?;
    dispatch_h3_prepared_request(req, &prepared).await
}

#[entrypoint(package = "_/orbit", ranks = [1, 2, 4, 7, 8])]
async fn orbit(req: &mut Request<'_>, input: OrbitInput) -> AuthorResult<Video> {
    let prepared = resolve_h3_prepared(req, "orbit", || {
        prepare_orbit_request(&input, (None, None))
    })?;
    dispatch_h3_prepared_request(req, &prepared).await
}

// ============================================================================
// Declarative `TypedEntrypointPackage` Wiring (`prepare`, `validate`, `mount_plan`)
// ============================================================================

const H3_COMPANION_SLOTS: &[CompanionSlotSpec] = &[CompanionSlotSpec {
    slot_name: "latent_upscaler",
    component_name: "upscaler",
    fallback_slots: &["latent_upsampler"],
    unbound_leaves: &["latent_upscaler", "latent_upsampler"],
}];

fn resolve_h3_entrypoint_alias(application: &str, entrypoint: &str) -> Option<&'static str> {
    if is_orbit_request(application, entrypoint) {
        return Some("orbit");
    }
    if entrypoint.trim().is_empty() {
        return Some("generate");
    }
    None
}

fn finalize_h3_hints(
    mut req: MinimaxH3PreparedRequest,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    req.populate_hints_features(&mut hints);
    hints.set_feature("block_count", ctx.meta.block_count);
    if let Some(ref mode) = ctx.meta.residency_mode {
        hints.set_feature("residency_mode", mode.clone());
    }

    let geometry = req.denoise_geometry(ctx.meta.profile);
    let counted = geometry.sequence_tokens;
    match &mut req {
        MinimaxH3PreparedRequest::Standard(r) => r.counted_tokens = counted,
        MinimaxH3PreparedRequest::Upscale(r) => r.counted_tokens = counted,
        MinimaxH3PreparedRequest::Orbit(r) => r.counted_tokens = counted,
    }
    hints.geometry = Some(geometry);
    hints.variant_override = match &req {
        MinimaxH3PreparedRequest::Standard(r) => Some(minimax_h3_active_variant_name(
            &ctx.meta.variant_name,
            r.target_trunk(),
        )),
        MinimaxH3PreparedRequest::Orbit(_) => Some(minimax_h3_active_variant_name(
            &ctx.meta.variant_name,
            MinimaxH3Variant::Ref2va,
        )),
        MinimaxH3PreparedRequest::Upscale(_) => None,
    };
    hints.turbo = req.is_turbo();
    hints.default_profile = req.default_profile();
    hints.steps_hint = match &req {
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

    match &req {
        MinimaxH3PreparedRequest::Standard(r) => {
            hints.output_meta.prompt = r.effective_prompt.clone();
            hints.output_meta.width = r.width;
            hints.output_meta.height = r.height;
            hints.output_meta.seed = r.seed;
            if r.generate_audio {
                hints.output_meta.audio_sample_rate = H3_AUDIO_SAMPLING_RATE;
            }
        }
        MinimaxH3PreparedRequest::Orbit(o) => {
            hints.output_meta.prompt = o.prompt.clone();
            hints.output_meta.width = o.width;
            hints.output_meta.height = o.height;
            hints.output_meta.seed = o.seed;
        }
        MinimaxH3PreparedRequest::Upscale(u) => {
            hints.output_meta.prompt = u.prompt.clone();
            hints.output_meta.seed = u.seed;
            hints.output_meta.audio_sample_rate = H3_AUDIO_SAMPLING_RATE;
        }
    }

    hints.set_prepared_state(req);
    Ok(hints)
}

fn prepared_from_hints(hints: &EntrypointPrepareHints) -> ModelResult<Arc<MinimaxH3PreparedRequest>> {
    hints
        .prepared_state::<MinimaxH3PreparedRequest>()
        .ok_or_else(|| {
            ModelError::Execution("missing prepared MinimaxH3PreparedRequest in hints".into())
        })
}

fn validate_h3_before_load(
    hints: &EntrypointPrepareHints,
    weights: &WeightSlots,
) -> ModelResult<()> {
    let req = prepared_from_hints(hints)?;
    match req.as_ref() {
        MinimaxH3PreparedRequest::Standard(h3_req) => {
            let checkpoints =
                select_minimax_h3_checkpoints_from_weights(weights, h3_req.target_trunk());
            ensure_h3_turbo_overlay_present(h3_req.turbo, checkpoints.pdd8_checkpoint.is_some())?;
            let _ = resolve_h3_plate_lora_from_weights(weights, h3_req.plate)?;
            Ok(())
        }
        MinimaxH3PreparedRequest::Orbit(orbit_req) => {
            let checkpoints =
                select_minimax_h3_checkpoints_from_weights(weights, MinimaxH3Variant::Ref2va);
            ensure_h3_turbo_overlay_present(orbit_req.turbo, checkpoints.pdd8_checkpoint.is_some())?;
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
    let prepared = prepared_from_hints(hints)?;
    let (requested_trunk, require_audio_vae, profile) = match prepared.as_ref() {
        MinimaxH3PreparedRequest::Standard(r) => {
            (r.target_trunk(), r.needs_audio_vae(), r.profile)
        }
        // Its sound is computed but never decoded.
        MinimaxH3PreparedRequest::Orbit(o) => (MinimaxH3Variant::Ref2va, false, o.profile),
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
                vck.base_sha256().to_owned(),
                vcomp,
                ack.map_or_else(|| "none".to_owned(), |c| c.base_sha256().to_owned()),
            ),
            Err(_) => (primary_ck.base_sha256().to_owned(), "missing", "none".to_owned()),
        };
        let req_str = match requested_trunk {
            MinimaxH3Variant::Ref2va => "Ref2va",
            MinimaxH3Variant::Fl2va => "Fl2va",
            MinimaxH3Variant::Custom => "Custom",
        };
        let mut key = WarmSessionKeySpec::new()
            .with_primary_sha(primary_ck.base_sha256())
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
        }, EntrypointSlotMount {
            slot_name: LATENT_UPSCALER_SLOT.into(),
            weight_slot: LATENT_UPSCALER_SLOT.into(),
            fallback_weight_slots: Vec::new(),
            required: false,
            kind: SlotMountKind::Custom { mount: Arc::new(|_, store, w, _, resources| mount_h3_latent_upscaler(store, w, resources)) },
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
                .with_layer_indices(vec![49])
                .with_max_layer(50)
                .with_hf_hidden_state_index(false)
                .with_chat_template_tokens(false, true),
        ),
        concurrent_llm_worker: false,
    })
}

/// Declarative pure typed `#[entrypoint]` package for **MiniMax-H3** (`_/minimax-h3`) and
/// companion **Orbit** (`_/orbit`) with ZERO raw request JSON parsing.
pub fn video_package() -> TypedEntrypointPackage {
    fn dims(ctx: &TypedPrepareCtx<'_>) -> (Option<u32>, Option<u32>) {
        (ctx.overrides.width, ctx.overrides.height)
    }
    TypedEntrypointPackage::new(&MINIMAX_H3_SPEC)
        .with_companion_specs(&[&ORBIT_SPEC])
        .with_companion_slots(H3_COMPANION_SLOTS)
        .with_entrypoint(&GENERATE_REGISTRATION, |i, ctx| {
            finalize_h3_hints(prepare_generate_request(i, dims(ctx))?, ctx)
        })
        .with_entrypoint(&EDIT_REGISTRATION, |i, ctx| {
            finalize_h3_hints(prepare_edit_request(i, dims(ctx))?, ctx)
        })
        .with_entrypoint(&RETAKE_REGISTRATION, |i, ctx| {
            finalize_h3_hints(prepare_retake_request(i, dims(ctx))?, ctx)
        })
        .with_entrypoint(&UPSCALE_REGISTRATION, |i, ctx| {
            finalize_h3_hints(prepare_upscale_request(i)?, ctx)
        })
        .with_entrypoint(&FL2VA_SEGMENT_REGISTRATION, |i, ctx| {
            finalize_h3_hints(prepare_fl2va_segment_request(i, dims(ctx))?, ctx)
        })
        .with_entrypoint(&REF2VA_SEGMENT_REGISTRATION, |i, ctx| {
            finalize_h3_hints(prepare_ref2va_segment_request(i, dims(ctx))?, ctx)
        })
        .with_entrypoint(&REGENERATE_SHOT_REGISTRATION, |i, ctx| {
            finalize_h3_hints(prepare_regenerate_shot_request(i)?, ctx)
        })
        .with_entrypoint(&ORBIT_REGISTRATION, |i, ctx| {
            finalize_h3_hints(prepare_orbit_request(i, dims(ctx))?, ctx)
        })
        .with_workload(ModelWorkload::VideoDit)
        .with_wire_policy(BoundaryWirePolicy {
            allow_dimensions: true,
            allow_turbo_steps_override: false,
            enforce_single_image_count: false,
        })
        .with_select_spec(|meta| {
            if is_orbit_request(&meta.application, "") {
                &ORBIT_SPEC
            } else {
                &MINIMAX_H3_SPEC
            }
        })
        .with_resolve_alias(|app, ep, _| resolve_h3_entrypoint_alias(app, ep))
        .with_mount_plan(h3_video_mount_plan)
        .with_validate_before_load(validate_h3_before_load)
        .with_resolve_request_adapters(resolve_h3_request_adapters)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, SchemaError, StagedInputs};
    use serde_json::json;
    use strassen_model::PrepareMeta;

    use super::*;
    use crate::plates::PlateMode;
    use crate::plugin_video_req::MediaSource;
    use crate::upscale::UpscaleResolution;

    /// Cozy keeps and passes on only the outputs an interface declares, and these latents only as `latents`.
    #[test]
    fn latents_are_handed_out_as_every_interface_declares_them() {
        for function in ["generate", "edit", "retake", "fl2va_segment", "ref2va_segment"] {
            let entrypoint = cozy_model_catalog::models::minimax_h3::SPEC.entrypoint(function).unwrap();
            let result: serde_json::Value = serde_json::from_str(entrypoint.result_json.unwrap()).unwrap();
            let declared = result["fields"].as_array().unwrap().iter()
                .find(|field| field["name"] == crate::plugin_video_exec::H3_LATENTS_OUTPUT)
                .unwrap_or_else(|| panic!("{function} declares no {}", crate::plugin_video_exec::H3_LATENTS_OUTPUT));
            assert!(declared["type"].to_string().contains("asset"), "{function}: {declared}");
        }
    }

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
            assert_ne!(
                entry.schema_hash(),
                0,
                "{pkg}.{op} schema hash must be non-zero"
            );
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
    fn typed_boundary_prepares_h3_and_orbit_entrypoints_with_zero_json_roundtrip() {
        let pkg = video_package();
        let meta = PrepareMeta {
            application: "h3:app".into(),
            variant_name: "minimax-h3".into(),
            block_count: 50,
            ..PrepareMeta::default()
        };

        // 1. Default empty entrypoint resolves to `generate`, carries width/height overrides,
        //    decodes once, and passes typed state via `prepared_state` (zero resolved_slot_configs!).
        let hints = pkg
            .prepare_invocation(
                "",
                json!({
                    "prompt": {
                        "text": "A golden retriever <dog> running on a sunny beach.",
                        "references": [{
                            "key": "dog",
                            "type": "image",
                            "file": "dog_img",
                            "asset_type": "character"
                        }]
                    },
                    "duration": 6,
                    "width": 1344,
                    "height": 768,
                    "seed": 42
                }),
                &meta,
                None,
            )
            .expect("prepare generate");
        assert_eq!(hints.canonical_entrypoint, "generate");
        assert!(hints.turbo);
        assert!(hints.resolved_slot_configs.is_empty());
        assert!(hints.decoded_input.is_present());
        let prepared = hints
            .prepared_state::<MinimaxH3PreparedRequest>()
            .expect("typed prepared request");
        match prepared.as_ref() {
            MinimaxH3PreparedRequest::Standard(r) => {
                assert_eq!((r.width, r.height, r.duration_s, r.seed), (1344, 768, 6, 42));
                assert_eq!(r.references.len(), 1);
                assert_eq!(r.target_trunk(), MinimaxH3Variant::Ref2va);
            }
            other => panic!("expected Standard, got {other:?}"),
        }

        // 2. Edit entrypoint resolves `plate` in-place during Stage-2 staged resolution.
        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "plate0",
            MediaKind::Video,
            PathBuf::from("/staged/plate0.mp4"),
        ));
        let edit_hints = pkg
            .prepare_invocation(
                "edit",
                json!({
                    "plate": "plate0",
                    "edit": "style_transfer",
                    "prompt": "Watercolor painting aesthetic",
                    "seed": 9
                }),
                &meta,
                Some(&staged),
            )
            .expect("prepare edit");
        assert_eq!(edit_hints.canonical_entrypoint, "edit");
        assert!(edit_hints.resolved_slot_configs.is_empty());
        match edit_hints
            .prepared_state::<MinimaxH3PreparedRequest>()
            .unwrap()
            .as_ref()
        {
            MinimaxH3PreparedRequest::Standard(r) => {
                assert_eq!(r.plate, Some(PlateMode::StyleTransfer));
                assert_eq!(
                    r.guide_video,
                    Some(MediaSource::Staged(PathBuf::from("/staged/plate0.mp4")))
                );
            }
            other => panic!("expected Standard edit, got {other:?}"),
        }

        // 3. Companion Orbit request routed via application = "_/orbit" AND directly via "orbit".
        let orbit_meta = PrepareMeta {
            application: "_/orbit".into(),
            variant_name: "minimax-h3".into(),
            block_count: 50,
            ..PrepareMeta::default()
        };
        let orbit_payload = json!({
            "prompt": {
                "text": "<subject> on a clean studio turntable",
                "references": [{ "key": "subject", "type": "image", "file": "subj_img" }]
            },
            "seed": 7
        });
        for (ep, m) in [("", &orbit_meta), ("orbit", &meta)] {
            let orbit_hints = pkg
                .prepare_invocation(ep, orbit_payload.clone(), m, None)
                .expect("prepare orbit");
            assert_eq!(orbit_hints.canonical_entrypoint, "orbit");
            assert_eq!(orbit_hints.target_package, Some("_/orbit"));
            assert!(orbit_hints.resolved_slot_configs.is_empty());
            assert!(matches!(
                orbit_hints
                    .prepared_state::<MinimaxH3PreparedRequest>()
                    .unwrap()
                    .as_ref(),
                MinimaxH3PreparedRequest::Orbit(o) if o.subject_mention == "subject" && o.seed == 7
            ));
        }

        // 4. Upscale request with take object + latents (binary application/octet-stream -> Image kind).
        let mut up_staged = StagedInputs::new();
        up_staged.insert(ResolvedStagedMedia::from_path(
            "clip_id",
            MediaKind::Video,
            PathBuf::from("/staged/clip.mp4"),
        ));
        up_staged.insert(ResolvedStagedMedia::from_path(
            "lat_id",
            MediaKind::Image,
            PathBuf::from("/staged/latents.safetensors"),
        ));
        let up_hints = pkg
            .prepare_invocation(
                "upscale",
                json!({
                    "video": { "file": "clip_id", "latents": "lat_id", "own": true },
                    "to": "1440p",
                    "denoise": 0.7
                }),
                &meta,
                Some(&up_staged),
            )
            .expect("prepare upscale");
        assert_eq!(up_hints.canonical_entrypoint, "upscale");
        assert!(up_hints.resolved_slot_configs.is_empty());
        match up_hints
            .prepared_state::<MinimaxH3PreparedRequest>()
            .unwrap()
            .as_ref()
        {
            MinimaxH3PreparedRequest::Upscale(u) => {
                assert_eq!(u.resolution, UpscaleResolution::R1440p);
                assert_eq!(
                    u.video,
                    MediaSource::Staged(PathBuf::from("/staged/clip.mp4"))
                );
                assert_eq!(
                    u.latents,
                    Some(MediaSource::Staged(PathBuf::from(
                        "/staged/latents.safetensors"
                    )))
                );
            }
            other => panic!("expected Upscale, got {other:?}"),
        }

        // 5. Regenerate shot & retake & retired/unknown field fail-fast checks.
        let reg_hints = pkg
            .prepare_invocation(
                "regenerate_shot",
                json!({
                    "video": "clip_id",
                    "prompt": "crisp daylight",
                    "resolution": "1440p",
                    "denoise": 0.7,
                    "seed": 19
                }),
                &meta,
                Some(&up_staged),
            )
            .expect("prepare regenerate_shot");
        assert_eq!(reg_hints.canonical_entrypoint, "regenerate_shot");
        assert!(reg_hints.resolved_slot_configs.is_empty());

        let retake_hints = pkg
            .prepare_invocation(
                "retake",
                json!({
                    "video": { "file": "clip_id" },
                    "start_s": 1.0,
                    "end_s": 3.5,
                    "prompt": "A bird flies across the sky"
                }),
                &meta,
                Some(&up_staged),
            )
            .expect("prepare retake");
        assert_eq!(retake_hints.canonical_entrypoint, "retake");

        for retired in ["instructions", "summary", "beats", "soundscape", "music"] {
            let err = pkg
                .prepare_invocation("generate", json!({ retired: "old" }), &meta, None)
                .unwrap_err();
            assert!(
                matches!(err, ModelError::Schema(SchemaError::RetiredField { ref field, .. }) if field == retired),
                "expected RetiredField for `{retired}`, got {err:?}"
            );
        }
        assert!(matches!(
            pkg.prepare_invocation(
                "generate",
                json!({ "prompt": "hi", "bogus_field": 1 }),
                &meta,
                None
            ),
            Err(ModelError::Schema(SchemaError::UnknownField { .. }))
        ));
    }

    #[test]
    fn typed_image_packages_reuse_staged_sha256_and_defer_raw_paths_without_json_roundtrip() {
        let mut staged = StagedInputs::new();
        let mut item = ResolvedStagedMedia::from_path(
            "img0",
            MediaKind::Image,
            PathBuf::from("/nonexistent/never-hashed.png"),
        );
        item.sha256 = Some("ab".repeat(32));
        staged.insert(item);
        let expected_digest = format!("sha256:{}", "ab".repeat(32));

        // 1. minimax-h3-image ("image" alias -> "generate") reuses precomputed sha256 with zero disk I/O.
        let h3_img = crate::image_package();
        let img_hints = h3_img
            .prepare_invocation(
                "image",
                json!({
                    "prompt": { "text": "Edit <Picture 1>", "references": [{ "key": "p1", "file": "img0", "role": "edit" }] },
                    "seed": 12
                }),
                &PrepareMeta::default(),
                Some(&staged),
            )
            .expect("prepare minimax-h3-image");
        assert_eq!(img_hints.canonical_entrypoint, "generate");
        assert!(img_hints.resolved_slot_configs.is_empty());
        assert!(img_hints.decoded_input.is_present());
        assert_eq!(img_hints.staged_media.len(), 1);
        assert_eq!(img_hints.staged_media[0].artifact_id, "h3_image_ref_0");
        assert_eq!(img_hints.staged_media_digests["h3_image_ref_0"], expected_digest);
        assert_eq!(img_hints.output_meta.references[0].digest, expected_digest);

        // 2. p-h3-image (`generate` & `upscale`) reuses precomputed sha256 and refuses raw worker paths.
        let ph3 = crate::p_h3_image_package();
        let ph3_hints = ph3
            .prepare_invocation(
                "upscale",
                json!({ "image": "img0", "megapixels": 8.0, "denoise": 0.85 }),
                &PrepareMeta::default(),
                Some(&staged),
            )
            .expect("prepare p-h3-image/upscale");
        assert_eq!(ph3_hints.canonical_entrypoint, "upscale");
        assert!(ph3_hints.resolved_slot_configs.is_empty());
        assert_eq!(ph3_hints.staged_media[0].artifact_id, "ph3_ref_0");
        assert_eq!(ph3_hints.staged_media_digests["ph3_ref_0"], expected_digest);

        let mut poisoned = StagedInputs::new();
        poisoned.insert(ResolvedStagedMedia::from_path(
            "/etc/passwd",
            MediaKind::Image,
            PathBuf::from("/etc/passwd"),
        ));
        assert!(
            ph3.prepare_invocation("upscale", json!({ "image": "/etc/passwd" }), &PrepareMeta::default(), None)
                .is_ok()
        );
        assert!(matches!(
            ph3.prepare_invocation(
                "upscale",
                json!({ "image": "/etc/passwd" }),
                &PrepareMeta::default(),
                Some(&poisoned)
            ),
            Err(ModelError::Schema(SchemaError::UnresolvedStagedMedia { ref field, ref id, .. }))
                if field == "image" && id == "/etc/passwd"
        ));
    }

    #[test]
    fn h3_image_and_ph3_mount_plans_route_te_through_host_adapter_without_spurious_vae_role() {
        let weights = WeightSlots::new();
        let hints = EntrypointPrepareHints::typed("generate");

        let img_plan = crate::image_package()
            .build_mount_plan(&weights, &hints)
            .unwrap()
            .expect("minimax-h3-image mount plan");
        assert!(
            img_plan
                .slots
                .iter()
                .all(|s| !matches!(s.kind, SlotMountKind::NativeTextEncoder { .. })),
            "minimax-h3-image must route 32B Qwen3-VL through host NativeTeAdapter, not SlotMountKind::NativeTextEncoder"
        );
        let img_tpl = img_plan
            .text_encode_template
            .as_ref()
            .expect("minimax-h3-image must set text_encode_template");
        assert_eq!(img_tpl.layer_indices, vec![49]);
        assert_eq!(img_tpl.max_layer, Some(50));
        assert!(img_tpl.concat_layers);
        assert!(!img_tpl.add_special_tokens && img_tpl.parse_special);
        assert!(
            !img_plan.declared_roles.iter().any(|r| r == "vae")
                && img_plan.slots.iter().all(|s| s.slot_name != "vae"),
            "minimax-h3-image mount plan must not declare spurious `vae` role: {:?}",
            img_plan.declared_roles
        );
        assert!(img_plan.declared_roles.iter().any(|r| r == "text_encoder"));
        assert!(img_plan.declared_roles.iter().any(|r| r == VAE_DECODER_SLOT));
        assert!(img_plan.declared_roles.iter().any(|r| r == VAE_ENCODER_SLOT));

        let ph3_plan = crate::p_h3_image_package()
            .build_mount_plan(&weights, &hints)
            .unwrap()
            .expect("p-h3-image mount plan");
        assert!(
            ph3_plan
                .slots
                .iter()
                .all(|s| !matches!(s.kind, SlotMountKind::NativeTextEncoder { .. })),
            "p-h3-image must route Qwen3-VL through host NativeTeAdapter, not SlotMountKind::NativeTextEncoder"
        );
        let ph3_tpl = ph3_plan
            .text_encode_template
            .as_ref()
            .expect("p-h3-image must set text_encode_template");
        assert_eq!(ph3_tpl.layer_indices, vec![12, 18, 24, 30]);
        assert!(ph3_tpl.include_final_norm);
        assert!(ph3_tpl.concat_layers);
        assert!(!ph3_tpl.add_special_tokens && ph3_tpl.parse_special);
        assert!(
            !ph3_plan.declared_roles.iter().any(|r| r == "vae")
                && ph3_plan.slots.iter().all(|s| s.slot_name != "vae"),
            "p-h3-image mount plan must not declare spurious `vae` role: {:?}",
            ph3_plan.declared_roles
        );
        assert!(ph3_plan.declared_roles.iter().any(|r| r == "text_encoder"));
        assert!(ph3_plan.declared_roles.iter().any(|r| r == "text_connector"));
        assert!(ph3_plan.declared_roles.iter().any(|r| r == VAE_DECODER_SLOT));
        assert!(ph3_plan.declared_roles.iter().any(|r| r == VAE_ENCODER_SLOT));
    }
}
