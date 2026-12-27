//! Pure typed `#[entrypoint]` + `TypedEntrypointPackage` implementation of **RelayVSR**
//! (`_/relayvsr`, alias `_/relay-vsr`): ZERO raw request JSON parsing, unified `"wan"` + `"flash"` `CheckpointWeightStore` mounting,
//! overlapped streaming `Mp4StreamWriter` muxing with stereo AAC audio passthrough.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use cozy_model_catalog::models::relayvsr::{
    SPEC as RELAYVSR_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{ModelInputs as _, StagedMedia};
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
use strassen::adapter::ModelWorkload;
use strassen::prelude::*;
use strassen_media::aspect::{ResolutionTier, fit_video_canvas, parse_reduced_aspect_ratio};
use strassen_media::async_mux::ThreadedMp4Muxer;
use strassen_media::mux::Mp4Reader;
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount, SlotMountKind,
    TypedEntrypointPackage, slot_config_extractor,
};
use strassen_model::{
    BoundaryWirePolicy, ModelError, Result as ModelResult, TypedPrepareCtx, WeightSlots,
    decode_staged_video_rgb8, emit_mp4_video, resolve_prepared_or, resolve_work_dir,
};
use tensorfs::format::{COZY_ARCH_RELAYVSR_FLASH, COZY_ARCH_RELAYVSR_WAN};

use crate::config::{
    FLASH_COMPONENT_NAME, FRAME_STRIDE, FlashVsrConfig, RelayVsrConfig, WAN_COMPONENT_NAME,
    WanVsrConfig,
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
            let scale = FlashVsrConfig::default().upscale_factor.max(1);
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

/// Check if a staged input video already meets or exceeds `options.resolution` without
/// letterboxing/aspect change (`is_bypass`), and if so stream the untouched container bytes
/// directly into the output artifact without decoding frames or re-encoding (preserving exact
/// quality, audio, and odd dimensions such as `1921x1080`, `cr-711`).
pub(crate) fn try_bypass_staged_video(
    req: &mut Request<'_>,
    video: &StagedMedia,
    options: &UpscaleOptions,
    seed: u64,
) -> AuthorResult<Option<Video>> {
    let Some(resolved) = video.resolved() else {
        return Ok(None);
    };
    let Some(path) = resolved.path() else {
        return Ok(None);
    };
    let Ok(probe) = Mp4Reader::probe(path) else {
        return Ok(None);
    };
    if probe.width == 0 || probe.height == 0 {
        return Ok(None);
    }
    let src_w = probe.width as usize;
    let src_h = probe.height as usize;
    let (fitted, canvas) =
        fit_video_canvas(src_w, src_h, options.resolution, options.aspect_ratio)
            .map_err(media_author_err)?;
    let is_bypass = fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted;
    if !is_bypass {
        return Ok(None);
    }

    let frame_count_u64 = match probe.frame_count {
        Some(0) => 0,
        Some(n) => n,
        None => Mp4Reader::video_frame_times(path)
            .ok()
            .map(|times| times.len() as u64)
            .or_else(|| {
                let dur = probe.duration_secs.filter(|d| d.is_finite() && *d > 0.0)?;
                let fps = probe.fps();
                (fps.is_finite() && fps > 0.0).then(|| (dur * fps).round().max(1.0) as u64)
            })
            .unwrap_or(0),
    };
    if frame_count_u64 == 0 {
        return Err(AuthorError::InvalidOp {
            op: "relayvsr::upscale".into(),
            detail: "input video contains zero decodable frames".into(),
        });
    }
    let frame_count = u32::try_from(frame_count_u64).unwrap_or(u32::MAX);
    let fps_rational =
        (probe.fps_num > 0 && probe.fps_den > 0).then_some((probe.fps_num, probe.fps_den));
    let exact_fps = if probe.fps().is_finite() && probe.fps() > 0.0 {
        probe.fps()
    } else {
        24.0
    };
    let rat_fps = match fps_rational {
        Some((num, den)) => RationalFps::new(num, den),
        None => RationalFps::new(exact_fps.round().clamp(1.0, 240.0) as u32, 1),
    };

    req.check_cancelled()?;
    let bytes = std::fs::read(path).map_err(|e| {
        AuthorError::Strassen(strassen::Error::Runtime(format!(
            "failed to read bypass video {}: {e}",
            path.display()
        )))
    })?;
    req.progress(1, 1, "");

    let media_type = if resolved.media_type.starts_with("video/") {
        resolved.media_type.clone()
    } else {
        "video/mp4".to_owned()
    };
    let warnings = vec![format!(
        "this video is {src_w}x{src_h}, already {}: it comes back as it is",
        options.resolution.as_str()
    )];
    let video_meta = BTreeMap::from([
        ("has_audio".into(), json!(probe.has_audio)),
        ("num_frames".into(), json!(frame_count)),
        ("fps".into(), json!(exact_fps)),
        ("seed".into(), json!(seed)),
    ]);
    let output_meta = BTreeMap::from([
        ("width".into(), json!(probe.width)),
        ("height".into(), json!(probe.height)),
        ("num_frames".into(), json!(frame_count)),
        ("frame_count".into(), json!(frame_count)),
        ("fps".into(), json!(exact_fps)),
        ("seed".into(), json!(seed)),
        ("resolution".into(), json!(options.resolution.as_str())),
        ("keyframes_generated".into(), json!(0usize)),
        ("warnings".into(), json!(warnings)),
    ]);
    let emitted = req.emit_encoded_video(EncodedVideoOutput {
        bytes,
        media_type,
        width: probe.width,
        height: probe.height,
        fps: rat_fps,
        frame_count,
        has_audio: probe.has_audio,
        video_meta,
        output_meta,
        model_override: None,
        sidecars: Vec::new(),
    })?;
    Ok(Some(emitted))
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

    let cfg = RelayVsrConfig {
        wan: req.config(WAN_COMPONENT_NAME)?,
        flash: req.config(FLASH_COMPONENT_NAME)?,
    };
    cfg.validate().map_err(AuthorError::Strassen)?;

    let options = plan.options();
    if let Some(video) = try_bypass_staged_video(req, &plan.video, &options, plan.seed)? {
        return Ok(video);
    }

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
    let (fitted, canvas) = fit_video_canvas(
        src_w,
        src_h,
        options.resolution,
        options.aspect_ratio,
    )
    .map_err(media_author_err)?;
    let is_bypass = fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted;
    let (out_w, out_h) = if is_bypass {
        (src_w as u32, src_h as u32)
    } else {
        (canvas.0 as u32, canvas.1 as u32)
    };

    let work_dir = resolve_work_dir(req)?;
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
// Pure-Rust Typed Preparation & Declarative `TypedEntrypointPackage`
// ============================================================================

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

fn relayvsr_mount_plan(weights: &WeightSlots) -> EntrypointMountPlan {
    EntrypointMountPlan {
        default_slot: WAN_COMPONENT_NAME.into(),
        slots: vec![
            EntrypointSlotMount {
                slot_name: WAN_COMPONENT_NAME.into(),
                weight_slot: "model".into(),
                fallback_weight_slots: vec!["primary".into(), "transformer".into()],
                required: true,
                kind: SlotMountKind::CheckpointComponent {
                    preferred_components: vec![WAN_COMPONENT_NAME.into()],
                    expected_arch: Some(COZY_ARCH_RELAYVSR_WAN),
                    allow_fallback_component: false,
                    align_dense_float_to: Some(WanVsrConfig::dense_weight_dtype),
                    key_filter: None,
                    validate_config_json: None,
                    extract_slot_config: Some(slot_config_extractor(WanVsrConfig::from_config)),
                },
            },
            EntrypointSlotMount {
                slot_name: FLASH_COMPONENT_NAME.into(),
                weight_slot: FLASH_COMPONENT_NAME.into(),
                fallback_weight_slots: vec!["model".into(), "primary".into(), "transformer".into()],
                required: true,
                kind: SlotMountKind::CheckpointComponent {
                    preferred_components: vec![FLASH_COMPONENT_NAME.into()],
                    expected_arch: Some(COZY_ARCH_RELAYVSR_FLASH),
                    allow_fallback_component: false,
                    align_dense_float_to: Some(|_| DType::Bf16),
                    key_filter: None,
                    validate_config_json: None,
                    extract_slot_config: Some(slot_config_extractor(FlashVsrConfig::from_config)),
                },
            },
        ],
        declared_roles: vec![WAN_COMPONENT_NAME.into(), FLASH_COMPONENT_NAME.into()],
        primary_quant_slot: Some(("model".into(), Some(WAN_COMPONENT_NAME.into()))),
        ..EntrypointMountPlan::default()
    }
    .with_warm_key_from_slots(weights)
}

/// Declarative typed [`TypedEntrypointPackage`] registering RelayVSR's `#[entrypoint]` (`upscale`)
/// with ZERO raw request JSON parsing.
pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&RELAYVSR_SPEC)
        .with_entrypoint(&UPSCALE_REGISTRATION, prepare_upscale)
        .with_workload(ModelWorkload::VideoDit)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_alias(|_, ep, _| ep.trim().is_empty().then_some("upscale"))
        .with_mount_plan(|weights, _| Ok(relayvsr_mount_plan(weights)))
}
