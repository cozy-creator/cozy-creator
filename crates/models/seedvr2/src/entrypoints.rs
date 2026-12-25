//! Pure-Rust typed `#[entrypoint]`s (`upscale` and `upscale_image`) + `TypedEntrypointPackage`
//! for `_/seedvr2` (`bytedance-seed/seedvr2-7b@0.1.1`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use cozy_model_catalog::models::seedvr2::{SPEC as SEEDVR2_SPEC, UpscaleImageInput, UpscaleInput};
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
use strassen::adapter::ModelWorkload;
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen_media::aspect::{
    CanvasOrientation, ResolutionTier, fit_video_canvas, parse_reduced_aspect_ratio, picture_size,
};
use strassen_media::async_mux::ThreadedMp4Muxer;
use strassen_media::color::ColorCorrection;
use strassen_media::image::{
    RgbImage, merge_rgb8_and_alpha_to_rgba8, split_rgba8_to_rgb_and_alpha,
};
use strassen_media::mux::Mp4Reader;
use strassen_media::resize::{RoundingMode, resize_lanczos3_plane_u8};
use strassen_model::{
    BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount,
    ModelError, Result as ModelResult, SlotMountKind, TypedEntrypointPackage, TypedPrepareCtx,
    WarmSessionKeySpec, WeightSlots, align_checkpoint_tensors_on_store, decode_staged_video_rgb8,
    emit_mp4_video, resolve_work_dir,
};
use tensorfs::format::{
    COZY_ARCH_SEEDVR2_CONDITIONING, COZY_ARCH_SEEDVR2_DIT, COZY_ARCH_SEEDVR2_VAE,
    Dtype as CozyDtype, V2_REQUIRED_ERROR,
};
use tensorfs::store::Checkpoint;

use crate::config::{
    CONDITIONING_COMPONENT_NAME, DIT_COMPONENT_NAME, SeedVr2Config, SeedVr2DitConfig,
    SeedVr2VaeConfig, VAE_COMPONENT_NAME,
};
use crate::dit::dit_precompute_static;
use crate::pipeline::{RestoreOptions, restore_window, upscale_video_frames};

const INPUT_IMAGE_ARTIFACT_ID: &str = "input_image";

fn media_author_err(err: impl std::fmt::Display) -> AuthorError {
    AuthorError::Strassen(strassen::Error::Runtime(err.to_string()))
}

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
    let cfg: SeedVr2Config = req.config(DIT_COMPONENT_NAME)?;
    cfg.validate().map_err(AuthorError::Strassen)?;

    req.stage("decoding video");
    let decoded = decode_staged_video_rgb8(&input.video, None)?;
    let n_frames = decoded.frames.len();
    if n_frames == 0 {
        return Err(AuthorError::InvalidOp {
            op: "seedvr2::upscale".into(),
            detail: "input video contains zero frames".into(),
        });
    }
    let src_w = decoded.frames[0].width;
    let src_h = decoded.frames[0].height;
    let (_, (canvas_w, canvas_h)) = fit_video_canvas(
        src_w,
        src_h,
        plan.resolution,
        plan.aspect_ratio,
        CanvasOrientation::FixedLandscape,
    )
    .map_err(media_author_err)?;

    let work_dir = resolve_work_dir(req)?;
    let mp4_path = work_dir.join("seedvr2_out.mp4");
    let mut muxer = ThreadedMp4Muxer::start(
        &mp4_path,
        canvas_w as u32,
        canvas_h as u32,
        decoded.fps,
        decoded.fps_rational,
        n_frames,
        decoded.audio.as_ref(),
        8,
    )
    .map_err(media_author_err)?;
    let has_audio = muxer.has_audio();
    let exact_fps = muxer.exact_fps();

    let mut frame_idx = 0usize;
    let restore_opts = RestoreOptions {
        seed: plan.seed,
        color_correction: plan.color_correction,
        input_noise_scale: plan.input_noise_scale,
        latent_noise_scale: plan.latent_noise_scale,
    };

    let (out_w, out_h, warnings) = upscale_video_frames(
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
        |frame| {
            frame_idx += 1;
            muxer.push_rgb8_frame(frame.data).map_err(media_author_err)
        },
    )
    .await?;

    req.check_cancelled()?;
    req.stage("muxing");
    let mp4_bytes = muxer.finish_bytes().map_err(media_author_err)?;
    req.progress(1, 1, "");

    emit_mp4_video(
        req,
        mp4_bytes,
        out_w as u32,
        out_h as u32,
        frame_idx as u32,
        exact_fps,
        decoded.fps_rational,
        has_audio,
        plan.seed,
        BTreeMap::from([
            ("resolution".into(), json!(plan.resolution.as_str())),
            ("warnings".into(), json!(warnings)),
        ]),
    )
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
    let cfg: SeedVr2Config = req.config(DIT_COMPONENT_NAME)?;
    cfg.validate().map_err(AuthorError::Strassen)?;

    req.stage("reading picture");
    let img_handle = req.staged_image(INPUT_IMAGE_ARTIFACT_ID)?;
    let host_img = req.open_image(&img_handle).await?;
    let (iw, ih) = (host_img.width() as usize, host_img.height() as usize);
    let rgba_bytes = host_img.to_rgba8()?;
    let (rgb_data, alpha_plane, has_alpha) =
        split_rgba8_to_rgb_and_alpha(&rgba_bytes).map_err(media_author_err)?;

    let (target_w, target_h) = picture_size(iw, ih, plan.resolution).map_err(media_author_err)?;
    let src_frame = RgbImage::new(iw, ih, rgb_data).map_err(media_author_err)?;

    let static_state = dit_precompute_static(req, &cfg.dit, DType::Bf16).await?;
    let mut restored = restore_window(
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
    )
    .await?;
    let out_rgb = restored.pop().ok_or_else(|| {
        AuthorError::Strassen(strassen::Error::Runtime("restore_window returned empty".into()))
    })?;

    req.check_cancelled()?;
    req.stage("saving picture");
    let resized_alpha = has_alpha
        .then(|| {
            resize_lanczos3_plane_u8(
                &alpha_plane,
                iw,
                ih,
                target_w,
                target_h,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(media_author_err)
        })
        .transpose()?;
    let out_rgba = merge_rgb8_and_alpha_to_rgba8(&out_rgb.data, resized_alpha.as_deref())
        .map_err(media_author_err)?;

    req.set_output_meta("resolution", json!(plan.resolution.as_str()));
    req.set_output_meta("width", json!(target_w));
    req.set_output_meta("height", json!(target_h));
    req.set_output_meta("seed", json!(plan.seed));

    let host_out = HostImage::from_rgba8(target_w as u32, target_h as u32, out_rgba)?;
    req.image_from_host(host_out, &ImageEncode::rgba_png())
        .await
}

// ============================================================================
// Pure-Rust Weight Mounting, Synthetic Weights & Declarative Package
// ============================================================================

fn find_v2_component_by_arch(
    primary: &Arc<Checkpoint>,
    preferred_slot: Option<&Arc<Checkpoint>>,
    all: &[Arc<Checkpoint>],
    preferred_name: &str,
    expected_arch: &str,
) -> ModelResult<Option<(Arc<Checkpoint>, String)>> {
    let check = |ck: &Arc<Checkpoint>| -> ModelResult<Option<String>> {
        if !ck.header().is_v2() {
            return Err(ModelError::Weights(V2_REQUIRED_ERROR.into()));
        }
        if let Some(c) = ck.header().component(preferred_name)
            && ck.header().component_arch(&c.name) == Some(expected_arch)
        {
            return Ok(Some(c.name.clone()));
        }
        Ok(ck
            .header()
            .components()
            .iter()
            .find(|c| ck.header().component_arch(&c.name) == Some(expected_arch))
            .map(|c| c.name.clone()))
    };
    if let Some(ck) = preferred_slot
        && let Some(n) = check(ck)?
    {
        return Ok(Some((Arc::clone(ck), n)));
    }
    if let Some(n) = check(primary)? {
        return Ok(Some((Arc::clone(primary), n)));
    }
    for ck in all {
        if let Some(n) = check(ck)? {
            return Ok(Some((Arc::clone(ck), n)));
        }
    }
    Ok(None)
}

/// Mount `dit` (`F16`/`F32` -> `BF16`, preserving `int8.convrot` quantized weights untouched),
/// `vae` (native `F16`, aligning any `F32`/`BF16` to `F16`), and `conditioning` (`BF16`) onto
/// `store`.
pub fn mount_seedvr2_checkpoints(
    store: &CheckpointWeightStore,
    slots: &WeightSlots,
    slot_configs: &mut BTreeMap<String, Value>,
) -> ModelResult<()> {
    let primary = slots
        .checkpoint("model")
        .or_else(|| slots.checkpoint("dit"))
        .or_else(|| slots.checkpoint("primary"))
        .ok_or_else(|| ModelError::Weights("seedvr2 requires a bound `model` checkpoint".into()))?;
    let all = slots.all_checkpoints();

    let (dit_ck, dit_name) = find_v2_component_by_arch(
        primary,
        slots.checkpoint(DIT_COMPONENT_NAME),
        &all,
        DIT_COMPONENT_NAME,
        COZY_ARCH_SEEDVR2_DIT,
    )?
    .ok_or_else(|| {
        ModelError::Weights(format!(
            "seedvr2 checkpoint missing `{COZY_ARCH_SEEDVR2_DIT}` component"
        ))
    })?;
    let (vae_ck, vae_name) = find_v2_component_by_arch(
        primary,
        slots.checkpoint(VAE_COMPONENT_NAME),
        &all,
        VAE_COMPONENT_NAME,
        COZY_ARCH_SEEDVR2_VAE,
    )?
    .ok_or_else(|| {
        ModelError::Weights(format!(
            "seedvr2 checkpoint missing `{COZY_ARCH_SEEDVR2_VAE}` component"
        ))
    })?;
    let (cond_ck, cond_name) = find_v2_component_by_arch(
        primary,
        slots.checkpoint(CONDITIONING_COMPONENT_NAME),
        &all,
        CONDITIONING_COMPONENT_NAME,
        COZY_ARCH_SEEDVR2_CONDITIONING,
    )?
    .ok_or_else(|| {
        ModelError::Weights(format!(
            "seedvr2 checkpoint missing `{COZY_ARCH_SEEDVR2_CONDITIONING}` component"
        ))
    })?;

    let dit_comp = dit_ck
        .component(&dit_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let vae_comp = vae_ck
        .component(&vae_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;

    let dit_cfg = SeedVr2DitConfig::from_config(dit_comp)?;
    let vae_cfg = SeedVr2VaeConfig::from_config(vae_comp)?;
    let cfg = SeedVr2Config {
        dit: dit_cfg,
        vae: vae_cfg,
    };
    cfg.validate()?;

    store
        .mount_checkpoint(DIT_COMPONENT_NAME, Arc::clone(&dit_ck), &dit_name)
        .map_err(|e| ModelError::Weights(format!("mount seedvr2 dit: {e}")))?;
    align_checkpoint_tensors_on_store(store, DIT_COMPONENT_NAME, &dit_ck, &dit_name, |meta| {
        matches!(meta.dtype, CozyDtype::F32 | CozyDtype::F16).then_some(CozyDtype::BF16)
    })?;

    store
        .mount_checkpoint(VAE_COMPONENT_NAME, Arc::clone(&vae_ck), &vae_name)
        .map_err(|e| ModelError::Weights(format!("mount seedvr2 vae: {e}")))?;
    align_checkpoint_tensors_on_store(store, VAE_COMPONENT_NAME, &vae_ck, &vae_name, |meta| {
        matches!(meta.dtype, CozyDtype::F32 | CozyDtype::BF16).then_some(CozyDtype::F16)
    })?;

    store
        .mount_checkpoint(CONDITIONING_COMPONENT_NAME, Arc::clone(&cond_ck), &cond_name)
        .map_err(|e| ModelError::Weights(format!("mount seedvr2 conditioning: {e}")))?;
    align_checkpoint_tensors_on_store(
        store,
        CONDITIONING_COMPONENT_NAME,
        &cond_ck,
        &cond_name,
        |meta| matches!(meta.dtype, CozyDtype::F32 | CozyDtype::F16).then_some(CozyDtype::BF16),
    )?;

    let cfg_json = serde_json::to_value(&cfg)
        .map_err(|e| ModelError::Weights(format!("serialize SeedVr2Config: {e}")))?;
    slot_configs.insert(DIT_COMPONENT_NAME.to_owned(), cfg_json.clone());
    slot_configs.insert(VAE_COMPONENT_NAME.to_owned(), cfg_json);
    Ok(())
}

fn prepare_upscale_video(
    input: &UpscaleInput,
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
    let aspect_ratio = match &input.aspect_ratio {
        Some(ar) => parse_reduced_aspect_ratio(ar.as_str(), 0.25, 4.0).map_err(|e| {
            ModelError::InvalidInput(format!("invalid seedvr2 `aspect_ratio`: {e}"))
        })?,
        None => None,
    };
    let batch_size = input.batch_size.map(|v| v.max(1) as usize);
    let temporal_overlap = input.temporal_overlap.clamp(0, 16) as usize;
    let prepend_frames = input.prepend_frames.clamp(0, 32) as usize;
    let input_noise_scale = (input.input_noise_scale as f32).clamp(0.0, 1.0);
    let latent_noise_scale = (input.latent_noise_scale as f32).clamp(0.0, 1.0);

    let probed = input
        .video
        .resolved()
        .and_then(|r| r.path())
        .and_then(|p: &Path| Mp4Reader::probe(p).ok());

    let (cw, ch) = probed
        .as_ref()
        .filter(|p| p.width > 0 && p.height > 0)
        .and_then(|p| {
            fit_video_canvas(
                p.width as usize,
                p.height as usize,
                resolution,
                aspect_ratio,
                CanvasOrientation::FixedLandscape,
            )
            .ok()
        })
        .map(|(_, canvas)| canvas)
        .unwrap_or_else(|| resolution.canvas());
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    let frames_hint = probed
        .as_ref()
        .and_then(|p| p.frame_count)
        .unwrap_or(25)
        .max(1) as u32;
    hints.geometry = Some(DenoiseGeometry::video(cw as u32, ch as u32, frames_hint));
    hints.steps_hint = 1;
    hints.output_meta.width = cw as u32;
    hints.output_meta.height = ch as u32;
    hints.output_meta.seed = input.seed;
    hints.output_meta.extra_doc_fields.insert(
        "resolution".into(),
        Value::String(resolution.as_str().to_owned()),
    );
    hints.set_feature("resolution", resolution.as_str());
    hints.set_feature("color_correction", color_correction.as_str());
    hints.set_feature("seed", input.seed);
    hints.set_prepared_state(PreparedUpscaleVideo {
        resolution,
        aspect_ratio,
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
    hints.geometry = Some(DenoiseGeometry::image(gw as u32, gh as u32));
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

fn seedvr2_mount_plan(weights: &WeightSlots) -> ModelResult<EntrypointMountPlan> {
    let primary = weights
        .checkpoint("model")
        .or_else(|| weights.checkpoint("dit"))
        .or_else(|| weights.checkpoint("primary"))
        .ok_or_else(|| ModelError::Weights("seedvr2 requires a bound `model` checkpoint".into()))?;
    let all = weights.all_checkpoints();
    let dit_sha = find_v2_component_by_arch(
        primary,
        weights.checkpoint(DIT_COMPONENT_NAME),
        &all,
        DIT_COMPONENT_NAME,
        COZY_ARCH_SEEDVR2_DIT,
    )?
    .map(|(ck, _)| ck.id().sha256.clone())
    .unwrap_or_else(|| primary.id().sha256.clone());
    let mut warm_key = WarmSessionKeySpec::new().with_primary_sha(dit_sha);
    if let Some((vae_ck, vae_name)) = find_v2_component_by_arch(
        primary,
        weights.checkpoint(VAE_COMPONENT_NAME),
        &all,
        VAE_COMPONENT_NAME,
        COZY_ARCH_SEEDVR2_VAE,
    )? {
        warm_key = warm_key.with_vae_tag(format!("{}:{vae_name}", vae_ck.id().sha256));
    }
    if let Some((cond_ck, cond_name)) = find_v2_component_by_arch(
        primary,
        weights.checkpoint(CONDITIONING_COMPONENT_NAME),
        &all,
        CONDITIONING_COMPONENT_NAME,
        COZY_ARCH_SEEDVR2_CONDITIONING,
    )? {
        warm_key = warm_key.with_flag(
            CONDITIONING_COMPONENT_NAME,
            format!("{}:{cond_name}", cond_ck.id().sha256),
        );
    }

    Ok(EntrypointMountPlan {
        default_slot: DIT_COMPONENT_NAME.into(),
        slots: vec![EntrypointSlotMount {
            slot_name: DIT_COMPONENT_NAME.into(),
            weight_slot: "model".into(),
            fallback_weight_slots: vec!["primary".into(), "dit".into()],
            required: true,
            kind: SlotMountKind::Custom {
                mount: Arc::new(|_engine, store, slots, slot_configs, _resources| {
                    mount_seedvr2_checkpoints(store, slots, slot_configs)
                }),
            },
        }],
        declared_roles: vec![
            DIT_COMPONENT_NAME.into(),
            VAE_COMPONENT_NAME.into(),
            CONDITIONING_COMPONENT_NAME.into(),
        ],
        warm_key: Some(warm_key),
        primary_quant_slot: Some(("model".into(), Some(DIT_COMPONENT_NAME.into()))),
        ..EntrypointMountPlan::default()
    })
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
        .with_mount_plan(|weights, _| seedvr2_mount_plan(weights))
}
