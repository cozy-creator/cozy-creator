//! Pure-Rust typed `#[entrypoint]`s (`upscale` and `upscale_image`) + `TypedEntrypointPackage`
//! for `_/seedvr2` (`bytedance-seed/seedvr2-7b@0.1.1`).

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::seedvr2::{SPEC as SEEDVR2_SPEC, UpscaleImageInput, UpscaleInput};
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
use strassen::adapter::ModelWorkload;
use strassen::prelude::*;
use strassen_media::aspect::{ResolutionTier, picture_size};
use strassen_media::color::ColorCorrection;
use strassen_media::image::{
    RgbImage, merge_rgb8_and_alpha_to_rgba8, split_rgba8_to_rgb_and_alpha,
};
use strassen_media::mask::bleed_foreground_rgb_into_transparent;
use strassen_media::resize::{RoundingMode, resize_bilinear_plane_u8};
use strassen_model::{
    BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount,
    ModelError, Result as ModelResult, SlotMountKind, TypedEntrypointPackage, TypedPrepareCtx,
    VideoUpscaleMuxConfig, VideoUpscaleSource, WeightSlots, decode_staged_video_rgb8, media_err,
    probe_video_upscale_prepare, run_streaming_video_mp4,
};
use tensorfs::format::{
    COZY_ARCH_SEEDVR2_CONDITIONING, COZY_ARCH_SEEDVR2_DIT, COZY_ARCH_SEEDVR2_VAE,
};

use crate::config::{
    CONDITIONING_COMPONENT_NAME, DIT_COMPONENT_NAME, SeedVr2Config, SeedVr2DitConfig,
    SeedVr2VaeConfig, VAE_COMPONENT_NAME,
};
use crate::dit::{dit_precompute_static, least_bytes_of_a_block, most_tokens_at_once};
use crate::pipeline::{
    RestoreOptions, restore_window_with_alpha_mask, upscale_video_frames,
};
use crate::vae::VAE_BF16_FALLBACK_SLOT;

const INPUT_IMAGE_ARTIFACT_ID: &str = "input_image";

#[derive(Debug, Clone)]
struct PreparedUpscaleVideo {
    resolution: ResolutionTier,
    aspect_ratio: Option<(u32, u32)>,
    seed: u64,
    batch_size: Option<usize>,
    uniform_batch_size: bool,
    temporal_overlap: usize,
    prepend_frames: usize,
    color_correction: ColorCorrection,
    input_noise_scale: f32,
    latent_noise_scale: f32,
}

#[derive(Debug, Clone)]
struct PreparedUpscaleImage {
    resolution: ResolutionTier,
    seed: u64,
    color_correction: ColorCorrection,
    input_noise_scale: f32,
    latent_noise_scale: f32,
}

/// Typed `#[entrypoint(package = "_/seedvr2")]` video restoration & upscaling entrypoint.
#[entrypoint(package = "_/seedvr2")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> AuthorResult<Video> {
    req.check_cancelled()?;
    let plan = req
        .prepared::<PreparedUpscaleVideo>()
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "seedvr2::upscale".into(),
            detail: "missing PreparedUpscaleVideo prepared state".into(),
        })?;
    let cfg = SeedVr2Config {
        dit: req.config(DIT_COMPONENT_NAME)?,
        vae: req.config(VAE_COMPONENT_NAME)?,
    };
    cfg.validate().map_err(AuthorError::Strassen)?;

    req.stage("decoding video");
    let decoded = decode_staged_video_rgb8(&input.video, None)?;
    let Some(first) = decoded.frames.first() else {
        return Err(AuthorError::InvalidOp {
            op: "seedvr2::upscale".into(),
            detail: "input video contains zero frames".into(),
        });
    };

    let restore_opts = RestoreOptions {
        seed: plan.seed,
        color_correction: plan.color_correction,
        input_noise_scale: plan.input_noise_scale,
        latent_noise_scale: plan.latent_noise_scale,
    };
    run_streaming_video_mp4(
        req,
        VideoUpscaleSource {
            width: first.width,
            height: first.height,
            fps: decoded.fps,
            fps_rational: decoded.fps_rational,
            frames: Some(decoded.frames.len()),
            audio: decoded.audio.as_ref(),
        },
        VideoUpscaleMuxConfig {
            model_name: "seedvr2",
            resolution: plan.resolution,
            aspect_ratio: plan.aspect_ratio,
            fit_by_area: true,
            allow_bypass: false,
            mux_queue_frames: 8,
            seed: plan.seed,
        },
        async |req, push_frame| {
            let (_, _, warnings) = upscale_video_frames(
                req,
                &cfg,
                &decoded.frames,
                plan.resolution,
                plan.aspect_ratio,
                plan.batch_size,
                plan.uniform_batch_size,
                plan.temporal_overlap,
                plan.prepend_frames,
                restore_opts,
                DType::Bf16,
                push_frame,
            )
            .await?;
            Ok(BTreeMap::from([("warnings".into(), json!(warnings))]))
        },
    )
    .await
}

/// Typed `#[entrypoint(package = "_/seedvr2")]` single-image restoration & upscaling entrypoint,
/// preserving RGBA alpha cleanly (`Owner decision 2026-12-23`, `xs-288`).
#[entrypoint(package = "_/seedvr2")]
async fn upscale_image(req: &mut Request<'_>, _input: UpscaleImageInput) -> AuthorResult<Image> {
    req.check_cancelled()?;
    let plan = req
        .prepared::<PreparedUpscaleImage>()
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "seedvr2::upscale_image".into(),
            detail: "missing PreparedUpscaleImage prepared state".into(),
        })?;
    let cfg = SeedVr2Config {
        dit: req.config(DIT_COMPONENT_NAME)?,
        vae: req.config(VAE_COMPONENT_NAME)?,
    };
    cfg.validate().map_err(AuthorError::Strassen)?;

    req.stage("reading picture");
    let img_handle = req.staged_image(INPUT_IMAGE_ARTIFACT_ID)?;
    let host_img = req.open_image(&img_handle).await?;
    let (iw, ih) = (host_img.width() as usize, host_img.height() as usize);
    let rgba_bytes = host_img.to_rgba8()?;
    let (rgb_data, alpha_plane, has_alpha) =
        split_rgba8_to_rgb_and_alpha(&rgba_bytes).map_err(media_err)?;

    let (target_w, target_h) = picture_size(iw, ih, plan.resolution).map_err(media_err)?;
    let raw_src_frame = RgbImage::new(iw, ih, rgb_data).map_err(media_err)?;
    let src_frame = if has_alpha {
        bleed_foreground_rgb_into_transparent(&raw_src_frame, &alpha_plane)
            .map_err(media_err)?
    } else {
        raw_src_frame
    };
    let resized_alpha = has_alpha
        .then(|| {
            resize_bilinear_plane_u8(
                &alpha_plane,
                iw,
                ih,
                target_w,
                target_h,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(media_err)
        })
        .transpose()?;

    let static_state = dit_precompute_static(req, &cfg.dit, DType::Bf16).await?;
    let mut restored = restore_window_with_alpha_mask(
        req,
        &cfg,
        &static_state,
        &[src_frame],
        target_w,
        target_h,
        RestoreOptions {
            seed: plan.seed,
            color_correction: plan.color_correction,
            input_noise_scale: plan.input_noise_scale,
            latent_noise_scale: plan.latent_noise_scale,
        },
        DType::Bf16,
        resized_alpha.as_deref(),
    )
    .await?;
    let out_rgb = restored.pop().ok_or_else(|| {
        AuthorError::Strassen(strassen::Error::Runtime("restore_window returned empty".into()))
    })?;

    req.check_cancelled()?;
    req.stage("saving picture");
    let out_rgba = merge_rgb8_and_alpha_to_rgba8(&out_rgb.data, resized_alpha.as_deref())
        .map_err(media_err)?;

    req.set_output_meta("resolution", json!(plan.resolution.as_str()));
    req.set_output_meta("width", json!(target_w));
    req.set_output_meta("height", json!(target_h));
    req.set_output_meta("seed", json!(plan.seed));

    let host_out = HostImage::from_rgba8(target_w as u32, target_h as u32, out_rgba)?;
    req.image_from_host(host_out, &ImageEncode::rgba_png())
        .await
}

// ============================================================================
// Pure-Rust Typed Preparation & Declarative `TypedEntrypointPackage`
// ============================================================================

/// What the net has on the card at once, for `frames` that go through it together.
fn states_its_tokens(of: DenoiseGeometry, frames: usize) -> DenoiseGeometry {
    let tokens = most_tokens_at_once(frames, of.width as usize, of.height as usize);
    of.with_sequence_tokens(tokens as u32, tokens as u32).with_beside_steps_bytes(least_bytes_of_a_block(tokens))
}

fn prepare_upscale_video(
    input: &UpscaleInput,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let vsr = probe_video_upscale_prepare(
        "seedvr2",
        &input.video,
        &input.resolution,
        None,
        input.aspect_ratio.as_ref().map(|a| a.as_str()),
        true,
    )?;
    let color_correction = ColorCorrection::parse(&input.color_correction).ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "unsupported seedvr2 color_correction {:?}",
            input.color_correction
        ))
    })?;
    let batch_size = input.batch_size.map(|v| v.max(1) as usize);
    let temporal_overlap = input.temporal_overlap.clamp(0, 16) as usize;
    let prepend_frames = input.prepend_frames.clamp(0, 32) as usize;
    let input_noise_scale = (input.input_noise_scale as f32).clamp(0.0, 1.0);
    let latent_noise_scale = (input.latent_noise_scale as f32).clamp(0.0, 1.0);

    let (cw, ch) = vsr.probed.map_or_else(|| vsr.resolution.canvas(), |p| p.canvas);
    let frames_hint = vsr.probed.and_then(|p| p.frame_count).unwrap_or(25).max(1) as u32;
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    // In one go, or a batch at a time; mirrored frames come before the first.
    let at_once = (frames_hint as usize + prepend_frames).min(batch_size.unwrap_or(usize::MAX));
    hints.geometry = Some(states_its_tokens(DenoiseGeometry::video(cw as u32, ch as u32, frames_hint), at_once));
    hints.steps_hint = 1;
    hints.output_meta.width = cw as u32;
    hints.output_meta.height = ch as u32;
    hints.output_meta.seed = input.seed;
    hints.output_meta.extra_doc_fields.insert(
        "resolution".into(),
        Value::String(vsr.resolution.as_str().to_owned()),
    );
    hints.set_feature("resolution", vsr.resolution.as_str());
    hints.set_feature("color_correction", color_correction.as_str());
    hints.set_feature("seed", input.seed);
    hints.set_prepared_state(PreparedUpscaleVideo {
        resolution: vsr.resolution,
        aspect_ratio: vsr.aspect_ratio,
        seed: input.seed,
        batch_size,
        uniform_batch_size: input.uniform_batch_size,
        temporal_overlap,
        prepend_frames,
        color_correction,
        input_noise_scale,
        latent_noise_scale,
    });
    Ok(hints)
}

fn prepare_upscale_image(
    input: &UpscaleImageInput,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let resolution = ResolutionTier::parse(&input.resolution).ok_or_else(|| {
        ModelError::InvalidInput(format!("unsupported seedvr2 resolution {:?}", input.resolution))
    })?;
    let color_correction = ColorCorrection::parse(&input.color_correction).ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "unsupported seedvr2 color_correction {:?}",
            input.color_correction
        ))
    })?;
    let input_noise_scale = (input.input_noise_scale as f32).clamp(0.0, 1.0);
    let latent_noise_scale = (input.latent_noise_scale as f32).clamp(0.0, 1.0);

    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    let (probed_dims, _digest) =
        hints.stage_single_image(ctx.is_staged, INPUT_IMAGE_ARTIFACT_ID, &input.image)?;
    let (gw, gh) = probed_dims
        .and_then(|(w, h)| picture_size(w as usize, h as usize, resolution).ok())
        .unwrap_or_else(|| resolution.canvas());
    hints.geometry = Some(states_its_tokens(DenoiseGeometry::image(gw as u32, gh as u32), 1));
    hints.steps_hint = 1;
    hints.output_meta.width = gw as u32;
    hints.output_meta.height = gh as u32;
    hints.output_meta.seed = input.seed;
    hints.output_meta.format = cozy_plugin_spec::ImageFormat::Png;
    hints.output_meta.has_alpha = true;
    hints.output_meta.single_image_result = true;
    hints.output_meta.extra_doc_fields.insert(
        "resolution".into(),
        Value::String(resolution.as_str().to_owned()),
    );
    hints.set_feature("resolution", resolution.as_str());
    hints.set_feature("color_correction", color_correction.as_str());
    hints.set_feature("seed", input.seed);
    hints.set_prepared_state(PreparedUpscaleImage {
        resolution,
        seed: input.seed,
        color_correction,
        input_noise_scale,
        latent_noise_scale,
    });
    Ok(hints)
}

fn seedvr2_mount_plan(weights: &WeightSlots) -> EntrypointMountPlan {
    EntrypointMountPlan {
        default_slot: DIT_COMPONENT_NAME.into(),
        slots: vec![
            EntrypointSlotMount::checkpoint_component(DIT_COMPONENT_NAME, COZY_ARCH_SEEDVR2_DIT)
                .with_weight_slot("model")
                .with_fallbacks(&["primary", DIT_COMPONENT_NAME])
                .with_align_dense_float(|_| DType::Bf16)
                .with_config_extractor(SeedVr2DitConfig::from_config),
            EntrypointSlotMount::checkpoint_component(VAE_COMPONENT_NAME, COZY_ARCH_SEEDVR2_VAE)
                .with_fallbacks(&["model", "primary"])
                .with_config_extractor(SeedVr2VaeConfig::from_config),
            EntrypointSlotMount {
                slot_name: VAE_BF16_FALLBACK_SLOT.into(),
                weight_slot: VAE_COMPONENT_NAME.into(),
                fallback_weight_slots: vec![],
                required: false,
                kind: SlotMountKind::Custom {
                    mount: Arc::new(|_engine, store, _weights, _slot_configs, _resources| {
                        // Register lazy BF16 fallback BEFORE aligning primary `vae` to F16 so
                        // F32/BF16 checkpoints cast directly on demand without double rounding
                        // (native F16 checkpoints stay zero-copy in `vae`).
                        store
                            .mount_cast_slot(
                                VAE_BF16_FALLBACK_SLOT,
                                VAE_COMPONENT_NAME,
                                strassen::exec::WeightEncoding::Bf16,
                                |_| true,
                            )
                            .map_err(|e| {
                                ModelError::Weights(format!(
                                    "mount SeedVR2 BF16 fallback VAE slot: {e}"
                                ))
                            })?;
                        store
                            .convert_slot(
                                VAE_COMPONENT_NAME,
                                strassen::exec::WeightEncoding::F16,
                                |_| true,
                            )
                            .map_err(|e| {
                                ModelError::Weights(format!(
                                    "align SeedVR2 primary VAE slot to F16: {e}"
                                ))
                            })?;
                        Ok(())
                    }),
                },
            },
            EntrypointSlotMount::checkpoint_component(
                CONDITIONING_COMPONENT_NAME,
                COZY_ARCH_SEEDVR2_CONDITIONING,
            )
            .with_fallbacks(&["model", "primary"])
            .with_align_dense_float(|_| DType::Bf16),
        ],
        declared_roles: vec![
            DIT_COMPONENT_NAME.into(),
            VAE_COMPONENT_NAME.into(),
            CONDITIONING_COMPONENT_NAME.into(),
        ],
        primary_quant_slot: Some(("model".into(), Some(DIT_COMPONENT_NAME.into()))),
        ..EntrypointMountPlan::default()
    }
    .with_warm_key_from_slots(weights)
}

/// Declarative typed [`TypedEntrypointPackage`] registering SeedVR2 7B's `#[entrypoint]`s
/// (`upscale` + `upscale_image`).
pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&SEEDVR2_SPEC)
        .with_entrypoint(&UPSCALE_REGISTRATION, prepare_upscale_video)
        .with_entrypoint(&UPSCALE_IMAGE_REGISTRATION, prepare_upscale_image)
        .with_workload(ModelWorkload::VideoDit)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_alias(|_, ep, _| ep.trim().is_empty().then_some("upscale"))
        .with_mount_plan(|weights, _| Ok(seedvr2_mount_plan(weights)))
}
