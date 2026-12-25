//! Pure typed `#[entrypoint]` + `TypedEntrypointPackage` implementation of **RelayVSR**
//! (`_/relayvsr`, alias `_/relay-vsr`): ZERO raw request JSON parsing, ZERO legacy
//! `ModelPlugin` / `ModelSession`, unified `"wan"` + `"flash"` `CheckpointWeightStore` mounting,
//! overlapped streaming `Mp4StreamWriter` muxing with stereo AAC audio passthrough.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::relayvsr::{
    SPEC as RELAYVSR_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{ModelInputs as _, StagedMedia};
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
use strassen::adapter::ModelWorkload;
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen_media::aspect::{
    CanvasOrientation, ResolutionTier, fit_video_canvas, parse_reduced_aspect_ratio,
};
use strassen_media::async_mux::ThreadedMp4Muxer;
use strassen_media::mux::Mp4Reader;
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount, SlotMountKind,
    TypedEntrypointPackage, WarmSessionKeySpec,
};
use strassen_model::{
    BoundaryWirePolicy, ModelError, Result as ModelResult, TypedPrepareCtx, WeightSlots,
    align_checkpoint_tensors_on_store, decode_staged_video_rgb8, emit_mp4_video,
    resolve_prepared_or, resolve_work_dir,
};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::config::{
    FLASH_COMPONENT_NAME, FRAME_STRIDE, FlashVsrConfig, RelayVsrConfig, WAN_COMPONENT_NAME,
    WanVsrConfig, looks_like_flash_vsr_component, looks_like_wan_vsr_component,
};
use crate::pipeline::{
    MAX_WINDOW_SIZE, MIN_WINDOW_SIZE, UpscaleOptions, upscale_rgb_frames_streaming,
};

fn media_author_err(err: impl std::fmt::Display) -> AuthorError {
    AuthorError::Strassen(strassen::Error::Runtime(err.to_string()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProbedSource {
    width: u32,
    height: u32,
    frame_count: Option<u64>,
    is_bypass: bool,
}

/// Immutable resolved request parameters prepared once at the runtime boundary and passed
/// directly via `req.prepared::<RelayVsrResolvedRequest>()` with zero JSON round-trip.
#[derive(Debug, Clone)]
pub struct RelayVsrResolvedRequest {
    pub video: StagedMedia,
    pub resolution: ResolutionTier,
    pub aspect_ratio: Option<(u32, u32)>,
    pub window_size: usize,
    pub seed: u64,
    probed: Option<ProbedSource>,
}

impl RelayVsrResolvedRequest {
    fn options(&self) -> UpscaleOptions {
        UpscaleOptions {
            resolution: self.resolution,
            aspect_ratio: self.aspect_ratio,
            window_size: self.window_size,
            seed: self.seed,
        }
    }

    fn planning_geometry(&self) -> DenoiseGeometry {
        let base_win = self.window_size.clamp(MIN_WINDOW_SIZE, MAX_WINDOW_SIZE);
        let eff_win = match self.probed.and_then(|p| p.frame_count) {
            Some(fc) if fc > 0 => (fc as usize).min(base_win).max(1) as u32,
            _ => base_win as u32,
        };
        if let Some(p) = self.probed {
            let scale = FlashVsrConfig::canonical().upscale_factor.max(1);
            let pad = |d: u32| (d as usize).max(1).div_ceil(FRAME_STRIDE) * FRAME_STRIDE;
            return DenoiseGeometry::video(
                u32::try_from(pad(p.width).saturating_mul(scale)).unwrap_or(u32::MAX),
                u32::try_from(pad(p.height).saturating_mul(scale)).unwrap_or(u32::MAX),
                eff_win,
            );
        }
        let (cw, ch) = self.resolution.canvas();
        DenoiseGeometry::video(cw as u32, ch as u32, eff_win)
    }
}

fn resolve_input_to_request(input: &UpscaleInput) -> ModelResult<RelayVsrResolvedRequest> {
    let resolution = if input.resolution.trim().is_empty() {
        ResolutionTier::R1080p
    } else {
        ResolutionTier::parse(&input.resolution).ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "unsupported relayvsr `resolution` {:?} (expected `1080p`, `1440p`, or `2160p`)",
                input.resolution
            ))
        })?
    };
    let aspect_ratio = match &input.aspect_ratio {
        Some(ar) => parse_reduced_aspect_ratio(ar.as_str(), 0.25, 4.0).map_err(|e| {
            ModelError::InvalidInput(format!("invalid relayvsr `aspect_ratio`: {e}"))
        })?,
        None => None,
    };
    let window_size = usize::try_from(input.window_size)
        .ok()
        .filter(|n| (MIN_WINDOW_SIZE..=MAX_WINDOW_SIZE).contains(n))
        .ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "relayvsr `window_size` ({}) must be in {MIN_WINDOW_SIZE}..={MAX_WINDOW_SIZE}",
                input.window_size
            ))
        })?;
    let probed = input
        .video
        .resolved()
        .and_then(|r| r.path())
        .and_then(|p| Mp4Reader::probe(p).ok())
        .filter(|p| p.width > 0 && p.height > 0)
        .map(|p| {
            let fc = p.frame_count.filter(|&n| n > 0).or_else(|| {
                let dur = p.duration_secs.filter(|d| d.is_finite() && *d > 0.0)?;
                let fps = p.fps();
                (fps.is_finite() && fps > 0.0).then(|| (dur * fps).round().max(1.0) as u64)
            });
            let is_bypass = fit_video_canvas(
                p.width as usize,
                p.height as usize,
                resolution,
                aspect_ratio,
                CanvasOrientation::AutoRotate,
            )
            .is_ok_and(|(fitted, canvas)| {
                fitted.0 <= p.width as usize
                    && fitted.1 <= p.height as usize
                    && canvas == fitted
            });
            ProbedSource {
                width: p.width,
                height: p.height,
                frame_count: fc,
                is_bypass,
            }
        });
    Ok(RelayVsrResolvedRequest {
        video: input.video.clone(),
        resolution,
        aspect_ratio,
        window_size,
        seed: input.seed,
        probed,
    })
}

// ============================================================================
// Pure `#[entrypoint]` (`upscale`)
// ============================================================================

#[entrypoint(package = "_/relayvsr")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> AuthorResult<Video> {
    req.check_cancelled()?;
    let plan = resolve_prepared_or(req, "relayvsr::upscale", || {
        let UpscaleInputFields {
            video,
            resolution,
            seed,
            aspect_ratio,
            window_size,
        } = input.into_fields();
        let rebuilt = UpscaleInput {
            video,
            resolution,
            seed,
            aspect_ratio,
            window_size,
        };
        resolve_input_to_request(&rebuilt)
    })?;

    let cfg: RelayVsrConfig = req.config(WAN_COMPONENT_NAME)?;
    cfg.validate().map_err(AuthorError::Strassen)?;

    req.stage("decoding");
    let decoded = decode_staged_video_rgb8(&plan.video, None)?;
    if decoded.frames.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "relayvsr::upscale".into(),
            detail: "input video contains zero decodable frames".into(),
        });
    }
    req.check_cancelled()?;

    let src_w = decoded.frames[0].width;
    let src_h = decoded.frames[0].height;
    let options = plan.options();
    let (fitted, canvas) = fit_video_canvas(
        src_w,
        src_h,
        options.resolution,
        options.aspect_ratio,
        CanvasOrientation::AutoRotate,
    )
    .map_err(media_author_err)?;
    let is_bypass = fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted;
    let (out_w, out_h) = if is_bypass {
        (src_w as u32, src_h as u32)
    } else {
        (canvas.0 as u32, canvas.1 as u32)
    };

    let (work_dir, _tmp_dir) = resolve_work_dir(req)?;
    let mp4_path = work_dir.join("relayvsr_out.mp4");
    let n_frames = decoded.frames.len();
    let taps_enabled = req.tap_enabled();
    let mut first_frame_tap: Option<(usize, usize, Vec<u8>)> = None;
    let mut last_frame_tap: Option<(usize, usize, Vec<u8>)> = None;

    let mut muxer = ThreadedMp4Muxer::start(
        &mp4_path,
        out_w,
        out_h,
        decoded.fps,
        decoded.fps_rational,
        n_frames,
        decoded.audio.as_ref(),
        4,
    )
    .map_err(media_author_err)?;
    let has_audio = muxer.has_audio();
    let exact_fps = muxer.exact_fps();

    req.stage("upscaling");
    let mut frame_idx = 0usize;
    let (keyframes_generated, warnings) = upscale_rgb_frames_streaming(
        req,
        &cfg,
        &decoded.frames,
        &options,
        DType::Bf16,
        |frame| {
            if taps_enabled {
                if frame_idx == 0 {
                    first_frame_tap = Some((frame.width, frame.height, frame.data.clone()));
                }
                if frame_idx + 1 == n_frames {
                    last_frame_tap = Some((frame.width, frame.height, frame.data.clone()));
                }
            }
            muxer.push_rgb8_frame(frame.data).map_err(media_author_err)?;
            frame_idx += 1;
            Ok(())
        },
    )
    .await?;

    req.check_cancelled()?;
    req.stage("muxing");
    let mp4_bytes = muxer.finish_bytes().map_err(media_author_err)?;
    req.progress(1, 1, "");

    if taps_enabled {
        if let Some((fw, fh, rgb)) = first_frame_tap {
            let f32_vals: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
            req.tap_host_f32("video.frame0", Some(0), vec![fh, fw, 3], &f32_vals);
        }
        if let Some((lw, lh, rgb)) = last_frame_tap {
            let f32_vals: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
            req.tap_host_f32(
                "video.frame_last",
                Some(n_frames.saturating_sub(1)),
                vec![lh, lw, 3],
                &f32_vals,
            );
        }
    }

    emit_mp4_video(
        req,
        mp4_bytes,
        out_w,
        out_h,
        n_frames as u32,
        exact_fps,
        decoded.fps_rational,
        has_audio,
        plan.seed,
        BTreeMap::from([
            ("resolution".into(), json!(plan.resolution.as_str())),
            ("keyframes_generated".into(), json!(keyframes_generated)),
            ("warnings".into(), json!(warnings)),
        ]),
    )
}

// ============================================================================
// Pure-Rust Typed Preparation, Weight Mounting & Declarative `TypedEntrypointPackage`
// ============================================================================

/// Locate the FlashVSR component across the primary checkpoint and optional companion checkpoints.
pub fn resolve_relayvsr_flash_component(
    primary_checkpoint: &Arc<Checkpoint>,
    flash_vsr_checkpoint: Option<&Arc<Checkpoint>>,
    extra_checkpoints: &[Arc<Checkpoint>],
) -> ModelResult<(Arc<Checkpoint>, String)> {
    let find_flash = |ck: &Arc<Checkpoint>| -> Option<String> {
        if let Some(c) = ck.header().component(FLASH_COMPONENT_NAME)
            && looks_like_flash_vsr_component(c)
        {
            return Some(c.name.clone());
        }
        ck.header()
            .components()
            .iter()
            .find(|c| looks_like_flash_vsr_component(c))
            .map(|c| c.name.clone())
    };
    if let Some(fck) = flash_vsr_checkpoint {
        let name = find_flash(fck).ok_or_else(|| {
            ModelError::Weights(
                "relayvsr flash binding does not contain a valid `flash` (FlashVSR) component"
                    .into(),
            )
        })?;
        return Ok((Arc::clone(fck), name));
    }
    if let Some(name) = find_flash(primary_checkpoint) {
        return Ok((Arc::clone(primary_checkpoint), name));
    }
    for ck in extra_checkpoints {
        if let Some(name) = find_flash(ck) {
            return Ok((Arc::clone(ck), name));
        }
    }
    Err(ModelError::Weights(
        "relayvsr is missing required companion `flash` (FlashVSR) component in Load.models".into(),
    ))
}

/// Mount both `wan` (834-tensor `WanVSR`) and `flash` (200-tensor `FlashVSR`) checkpoint
/// components onto `store`, aligning any non-BF16 dense float tensors (`F32`/`F16`) to `BF16`
/// once at mount time while preserving quantized (`int8.convrot`) weights untouched.
pub fn mount_relayvsr_checkpoints(
    store: &CheckpointWeightStore,
    slots: &WeightSlots,
    slot_configs: &mut BTreeMap<String, Value>,
) -> ModelResult<()> {
    let primary = slots
        .checkpoint("model")
        .or_else(|| slots.checkpoint("transformer"))
        .or_else(|| slots.checkpoint("primary"))
        .ok_or_else(|| {
            ModelError::Weights("relayvsr requires a bound `model` checkpoint".into())
        })?;
    let wan_comp_name = primary
        .header()
        .component(WAN_COMPONENT_NAME)
        .filter(|c| looks_like_wan_vsr_component(c))
        .or_else(|| {
            primary
                .header()
                .components()
                .iter()
                .find(|c| looks_like_wan_vsr_component(c))
        })
        .map(|c| c.name.clone())
        .ok_or_else(|| {
            ModelError::Weights("relayvsr checkpoint missing `wan` (WanVSR) component".into())
        })?;
    let wan_comp = primary
        .component(&wan_comp_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let wan_cfg = WanVsrConfig::from_component(wan_comp)?;

    let all_ckpts = slots.all_checkpoints();
    let (flash_ck, flash_comp_name) =
        resolve_relayvsr_flash_component(primary, slots.checkpoint(FLASH_COMPONENT_NAME), &all_ckpts)?;
    let flash_comp = flash_ck
        .component(&flash_comp_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let flash_cfg = FlashVsrConfig::from_component(flash_comp)?;

    let cfg = RelayVsrConfig {
        wan: wan_cfg,
        flash: flash_cfg,
    };
    cfg.validate()?;

    store
        .mount_checkpoint(WAN_COMPONENT_NAME, Arc::clone(primary), &wan_comp_name)
        .map_err(|e| ModelError::Weights(format!("mount relayvsr wan: {e}")))?;
    align_checkpoint_tensors_on_store(store, WAN_COMPONENT_NAME, primary, &wan_comp_name, |meta| {
        matches!(meta.dtype, CozyDtype::F32 | CozyDtype::F16).then_some(CozyDtype::BF16)
    })?;

    store
        .mount_checkpoint(FLASH_COMPONENT_NAME, Arc::clone(&flash_ck), &flash_comp_name)
        .map_err(|e| ModelError::Weights(format!("mount relayvsr flash: {e}")))?;
    align_checkpoint_tensors_on_store(
        store,
        FLASH_COMPONENT_NAME,
        &flash_ck,
        &flash_comp_name,
        |meta| matches!(meta.dtype, CozyDtype::F32 | CozyDtype::F16).then_some(CozyDtype::BF16),
    )?;

    let cfg_json = serde_json::to_value(&cfg)
        .map_err(|e| ModelError::Weights(format!("serialize RelayVsrConfig: {e}")))?;
    slot_configs.insert(WAN_COMPONENT_NAME.to_owned(), cfg_json.clone());
    slot_configs.insert(FLASH_COMPONENT_NAME.to_owned(), cfg_json);
    Ok(())
}

fn prepare_upscale(
    input: &UpscaleInput,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let resolved = resolve_input_to_request(input)?;
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    hints.geometry = Some(resolved.planning_geometry());
    hints.steps_hint = resolved
        .probed
        .and_then(|p| p.frame_count)
        .map_or(1, |n| (n as usize).max(1));
    hints.set_feature("resolution", resolved.resolution.as_str());
    hints.set_feature("window_size", resolved.window_size);
    hints.set_feature("seed", resolved.seed);
    if let Some((w, h)) = resolved.aspect_ratio {
        hints.set_feature("aspect_ratio", format!("{w}:{h}"));
    }
    hints.set_feature("block_count", ctx.meta.block_count);
    if let Some(ref mode) = ctx.meta.residency_mode {
        hints.set_feature("residency_mode", mode.clone());
    }
    if let Some(p) = resolved.probed {
        if let Ok((_, canvas)) = fit_video_canvas(
            p.width as usize,
            p.height as usize,
            resolved.resolution,
            resolved.aspect_ratio,
            CanvasOrientation::AutoRotate,
        ) {
            hints.output_meta.width = if p.is_bypass { p.width } else { canvas.0 as u32 };
            hints.output_meta.height = if p.is_bypass { p.height } else { canvas.1 as u32 };
        }
    }
    hints.output_meta.seed = resolved.seed;
    hints.output_meta.extra_doc_fields.insert(
        "resolution".into(),
        Value::String(resolved.resolution.as_str().to_owned()),
    );
    hints.set_prepared_state(resolved);
    Ok(hints)
}

fn relayvsr_mount_plan(weights: &WeightSlots) -> ModelResult<EntrypointMountPlan> {
    let primary = weights
        .checkpoint("model")
        .or_else(|| weights.checkpoint("transformer"))
        .or_else(|| weights.checkpoint("primary"))
        .ok_or_else(|| {
            ModelError::Weights("relayvsr requires a bound `model` checkpoint".into())
        })?;
    let mut warm_key = WarmSessionKeySpec::new().with_primary_sha(primary.id().sha256.clone());
    let all_ckpts = weights.all_checkpoints();
    if let Ok((flash_ck, flash_comp_name)) =
        resolve_relayvsr_flash_component(primary, weights.checkpoint(FLASH_COMPONENT_NAME), &all_ckpts)
    {
        warm_key = warm_key.with_flag(
            FLASH_COMPONENT_NAME,
            format!("{}:{flash_comp_name}", flash_ck.id().sha256),
        );
    }
    let warm_key = Some(warm_key);
    Ok(EntrypointMountPlan {
        default_slot: WAN_COMPONENT_NAME.into(),
        slots: vec![EntrypointSlotMount {
            slot_name: WAN_COMPONENT_NAME.into(),
            weight_slot: "model".into(),
            fallback_weight_slots: vec!["primary".into(), "transformer".into()],
            required: true,
            kind: SlotMountKind::Custom {
                mount: Arc::new(|_engine, store, slots, slot_configs, _resources| {
                    mount_relayvsr_checkpoints(store, slots, slot_configs)
                }),
            },
        }],
        declared_roles: vec![WAN_COMPONENT_NAME.into(), FLASH_COMPONENT_NAME.into()],
        warm_key,
        primary_quant_slot: Some(("model".into(), Some(WAN_COMPONENT_NAME.into()))),
        ..EntrypointMountPlan::default()
    })
}

/// Declarative typed [`TypedEntrypointPackage`] registering RelayVSR's `#[entrypoint]` (`upscale`)
/// with ZERO raw request JSON parsing and ZERO `ModelPlugin` / `ModelSession`.
pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&RELAYVSR_SPEC)
        .with_entrypoint(&UPSCALE_REGISTRATION, prepare_upscale)
        .with_workload(ModelWorkload::VideoDit)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_alias(|_, ep, _| ep.trim().is_empty().then_some("upscale"))
        .with_mount_plan(|weights, _| relayvsr_mount_plan(weights))
}
