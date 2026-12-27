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
use strassen_media::aspect::{ResolutionTier, fit_video_canvas};
use strassen_media::image::RgbImage;
use strassen_media::mux::{Mp4FrameStreamReader, Mp4Reader};
use strassen_media::select_aac_sample_rate;
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount, TypedEntrypointPackage,
};
use strassen_model::{
    BoundaryWirePolicy, ModelError, ProbedVideoUpscaleSource, Result as ModelResult,
    TypedPrepareCtx, VideoUpscaleMuxConfig, VideoUpscaleSource, WeightSlots, emit_mp4_video,
    media_err, probe_video_upscale_prepare, resolve_prepared_or, run_streaming_video_mp4,
};
use tensorfs::format::{COZY_ARCH_RELAYVSR_FLASH, COZY_ARCH_RELAYVSR_WAN};

use crate::config::{
    FLASH_COMPONENT_NAME, FRAME_STRIDE, FlashVsrConfig, RelayVsrConfig, WAN_COMPONENT_NAME,
    WanVsrConfig,
};
use crate::pipeline::{
    MAX_WINDOW_SIZE, MIN_WINDOW_SIZE, UpscaleOptions, upscale_rgb_frames_streaming,
};

/// Immutable resolved request parameters prepared once at the runtime boundary and passed
/// directly via `req.prepared::<RelayVsrResolvedRequest>()` with zero JSON round-trip.
#[derive(Debug, Clone)]
pub struct RelayVsrResolvedRequest {
    pub video: StagedMedia,
    pub resolution: ResolutionTier,
    pub aspect_ratio: Option<(u32, u32)>,
    pub window_size: usize,
    pub seed: u64,
    probed: Option<ProbedVideoUpscaleSource>,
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
    let vsr = probe_video_upscale_prepare(
        "relayvsr",
        &input.video,
        &input.resolution,
        Some(ResolutionTier::R1080p),
        input.aspect_ratio.as_ref().map(|a| a.as_str()),
        false,
    )?;
    let window_size = usize::try_from(input.window_size)
        .ok()
        .filter(|n| (MIN_WINDOW_SIZE..=MAX_WINDOW_SIZE).contains(n))
        .ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "relayvsr `window_size` ({}) must be in {MIN_WINDOW_SIZE}..={MAX_WINDOW_SIZE}",
                input.window_size
            ))
        })?;
    Ok(RelayVsrResolvedRequest {
        video: input.video.clone(),
        resolution: vsr.resolution,
        aspect_ratio: vsr.aspect_ratio,
        window_size,
        seed: input.seed,
        probed: vsr.probed,
    })
}

/// Standard ISO BMFF major/compatible brands representing MP4 containers safe to pass through
/// untouched under `media_type = "video/mp4"` (rejecting QuickTime `qt  `, WebM/MKV EBML,
/// RIFF/AVI, etc.).
const MP4_BRANDS: &[[u8; 4]] = &[
    *b"isom", *b"iso2", *b"iso3", *b"iso4", *b"iso5", *b"iso6", *b"mp41", *b"mp42", *b"avc1",
    *b"M4V ", *b"M4VH", *b"M4VP",
];

/// Return `true` iff `header` starts with an ISO BMFF `ftyp` box carrying a standard MP4 brand
/// (rejecting QuickTime `qt  `, EBML/WebM/MKV, RIFF/AVI, and malformed headers).
pub(crate) fn has_mp4_ftyp_header(header: &[u8]) -> bool {
    if header.len() < 16 || &header[4..8] != b"ftyp" {
        return false;
    }
    let box_size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
    if box_size < 16 || !box_size.is_multiple_of(4) {
        return false;
    }
    let major = &header[8..12];
    if major == b"qt  " {
        return false;
    }
    if MP4_BRANDS.iter().any(|b| b.as_slice() == major) {
        return true;
    }
    let end = box_size.min(header.len());
    header[16..end]
        .chunks_exact(4)
        .any(|brand| MP4_BRANDS.iter().any(|b| b.as_slice() == brand))
}

fn is_mp4_container_file(path: &std::path::Path) -> bool {
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 64];
    let mut read = 0usize;
    while read < buf.len() {
        match std::io::Read::read(&mut file, &mut buf[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    has_mp4_ftyp_header(&buf[..read])
}

#[cfg(test)]
pub(crate) use strassen_model::staged_media::pad_odd_bypass_rgb8;

/// Check if a staged input video is an MP4 container that already meets or exceeds
/// `options.resolution` without letterboxing/aspect change (`is_bypass`), and if so stream the
/// untouched MP4 bytes directly into the output artifact without decoding frames or re-encoding
/// (preserving exact quality, audio, and odd dimensions such as `1921x1080`, `cr-711`).
///
/// Non-MP4 containers (WebM, MKV, MOV/QuickTime, AVI, etc.) return `Ok(None)` so they fall through
/// to clean H.264/MP4 transcoding instead of emitting non-MP4 bytes labeled `video/mp4`.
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
    if !is_mp4_container_file(path) {
        return Ok(None);
    }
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
            .map_err(media_err)?;
    let is_bypass = fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted;
    if !is_bypass {
        return Ok(None);
    }

    let frame_count_u64 = match probe.frame_count {
        Some(n @ 1..) => n,
        Some(0) | None => Mp4Reader::video_frame_times(path)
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

    req.check_cancelled()?;
    let bytes = std::fs::read(path).map_err(|e| {
        AuthorError::Strassen(strassen::Error::Runtime(format!(
            "failed to read bypass video {}: {e}",
            path.display()
        )))
    })?;
    req.progress(1, 1, "");

    let warnings = vec![format!(
        "this video is {src_w}x{src_h}, already {}: it comes back as it is",
        options.resolution.as_str()
    )];
    let emitted = emit_mp4_video(
        req,
        bytes,
        probe.width,
        probe.height,
        frame_count,
        exact_fps,
        fps_rational,
        probe.has_audio,
        seed,
        BTreeMap::from([
            ("resolution".into(), json!(options.resolution.as_str())),
            ("keyframes_generated".into(), json!(0usize)),
            ("warnings".into(), json!(warnings)),
        ]),
    )?;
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
        resolve_input_to_request(&UpscaleInput {
            video,
            resolution,
            seed,
            aspect_ratio,
            window_size,
        })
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
    let path = plan.video.resolved().and_then(|r| r.path()).ok_or_else(|| AuthorError::InvalidOp {
        op: "relayvsr::upscale".into(),
        detail: format!("staged video `{}` has no resolved file path", plan.video.id()),
    })?;
    let unreadable = |e: strassen_media::MediaError| media_err(format!("failed to decode staged video {}: {e}", path.display()));
    // Read as the windows get to it: a minute at 1080p is 9 GB of frames.
    let mut reader = Mp4FrameStreamReader::open(path, None, None, None).map_err(unreadable)?;
    let mut next_frame = || -> AuthorResult<Option<RgbImage>> {
        let mut rgb = Vec::new();
        if !reader.read_next_frame_into(&mut rgb).map_err(unreadable)? {
            return Ok(None);
        }
        RgbImage::new(reader.width() as usize, reader.height() as usize, rgb).map(Some).map_err(unreadable)
    };
    let Some(first) = next_frame()? else {
        return Err(AuthorError::InvalidOp {
            op: "relayvsr::upscale".into(),
            detail: "input video contains zero decodable frames".into(),
        });
    };
    let (src_w, src_h) = (first.width, first.height);
    let (probe, times) = Mp4Reader::probe_frame_times(path).map_err(unreadable)?;
    let audio = if probe.has_audio {
        let rate = select_aac_sample_rate(probe.audio_sample_rate);
        Some(Mp4Reader::read_audio_stereo_f32(path, rate, None, None).map_err(unreadable)?).filter(|a| !a.left.is_empty())
    } else {
        None
    };
    let fps = if probe.fps().is_finite() && probe.fps() > 0.0 { probe.fps() } else { 24.0 };
    let fps_rational = (probe.fps_num > 0 && probe.fps_den > 0).then_some((probe.fps_num, probe.fps_den));
    req.check_cancelled()?;

    let mut first = Some(first);
    run_streaming_video_mp4(
        req,
        VideoUpscaleSource {
            width: src_w,
            height: src_h,
            fps,
            fps_rational,
            frames: Some(times.len()).filter(|&frames| frames > 0),
            audio: audio.as_ref(),
        },
        VideoUpscaleMuxConfig {
            model_name: "relayvsr",
            resolution: plan.resolution,
            aspect_ratio: plan.aspect_ratio,
            fit_by_area: false,
            allow_bypass: true,
            mux_queue_frames: 4,
            seed: plan.seed,
        },
        async |req, push_frame| {
            req.stage("upscaling");
            let (keyframes_generated, warnings) = upscale_rgb_frames_streaming(
                req,
                &cfg,
                || first.take().map_or_else(&mut next_frame, |first| Ok(Some(first))),
                times.len(),
                &options,
                DType::Bf16,
                push_frame,
            )
            .await?;
            Ok(BTreeMap::from([
                ("keyframes_generated".into(), json!(keyframes_generated)),
                ("warnings".into(), json!(warnings)),
            ]))
        },
    )
    .await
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
        hints.output_meta.width = if p.is_bypass { p.width } else { p.canvas.0 as u32 };
        hints.output_meta.height = if p.is_bypass { p.height } else { p.canvas.1 as u32 };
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
            EntrypointSlotMount::checkpoint_component(WAN_COMPONENT_NAME, COZY_ARCH_RELAYVSR_WAN)
                .with_weight_slot("model")
                .with_fallbacks(&["primary", "transformer"])
                .with_align_dense_float(WanVsrConfig::dense_weight_dtype)
                .with_config_extractor(WanVsrConfig::from_config),
            EntrypointSlotMount::checkpoint_component(
                FLASH_COMPONENT_NAME,
                COZY_ARCH_RELAYVSR_FLASH,
            )
            .with_fallbacks(&["model", "primary", "transformer"])
            .with_align_dense_float(|_| DType::Bf16)
            .with_config_extractor(FlashVsrConfig::from_config),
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
