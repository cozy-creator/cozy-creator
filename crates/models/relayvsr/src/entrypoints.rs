//! Pure typed `#[entrypoint]` + `TypedEntrypointPackage` implementation of **RelayVSR**
//! (`_/relayvsr`, alias `_/relay-vsr`): ZERO raw request JSON parsing, ZERO legacy
//! `ModelPlugin` / `ModelSession`, unified `"wan"` + `"flash"` `CheckpointWeightStore` mounting,
//! overlapped streaming `Mp4StreamWriter` muxing with stereo AAC audio passthrough.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

use cozy_model_catalog::models::relayvsr::{
    SPEC as RELAYVSR_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{ModelInputs as _, StagedMedia};
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
use strassen::adapter::ModelWorkload;
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen_media::mux::{
    DecodedAudioStereoF32, Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig,
};
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount, SlotMountKind,
    TypedEntrypointPackage, WarmSessionKeySpec,
};
use strassen_model::{
    BoundaryWirePolicy, ModelError, Result as ModelResult, TypedPrepareCtx, WORK_DIR_RESOURCE_KEY,
    WeightSlots, align_checkpoint_tensors_on_store, resolve_prepared_or,
};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::config::{
    FLASH_COMPONENT_NAME, FRAME_STRIDE, FlashVsrConfig, RelayVsrConfig, WAN_COMPONENT_NAME,
    WanVsrConfig, looks_like_flash_vsr_component, looks_like_wan_vsr_component,
};
use crate::pipeline::{
    AspectRatio, MAX_WINDOW_SIZE, MIN_WINDOW_SIZE, Resolution, RgbFrame, UpscaleOptions,
    output_sizes, upscale_rgb_frames_streaming,
};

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
    pub resolution: Resolution,
    pub aspect_ratio: Option<AspectRatio>,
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
        let (cw, ch) = self.resolution.canvas_size();
        DenoiseGeometry::video(cw as u32, ch as u32, eff_win)
    }
}

fn parse_resolution(raw: &str) -> ModelResult<Resolution> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "1080p" => Ok(Resolution::Hd1080p),
        "1440p" => Ok(Resolution::Qhd1440p),
        "2160p" => Ok(Resolution::Uhd2160p),
        other => Err(ModelError::InvalidInput(format!(
            "unsupported relayvsr `resolution` {other:?} (expected `1080p`, `1440p`, or `2160p`)"
        ))),
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn parse_aspect_ratio(raw: &str) -> ModelResult<Option<AspectRatio>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("preserve") {
        return Ok(None);
    }
    if trimmed == "16:9" {
        return Ok(Some(AspectRatio::Ratio16x9));
    }
    let (aw, ah) = strassen_media::aspect::parse_aspect_pair(trimmed).map_err(|e| {
        ModelError::InvalidInput(format!("invalid relayvsr `aspect_ratio` {raw:?}: {e}"))
    })?;
    let ratio = aw / ah;
    if !ratio.is_finite() || !(0.25..=4.0).contains(&ratio) {
        return Err(ModelError::InvalidInput(format!(
            "unsupported relayvsr `aspect_ratio` {raw:?} (ratio {ratio:.3} must be in 1:4..=4:1)"
        )));
    }
    let (norm_w, norm_h) = if aw <= 10_000.0 && ah <= 10_000.0 {
        (aw, ah)
    } else {
        (ratio, 1.0)
    };
    let w_scaled = (norm_w * 1000.0).round() as u64;
    let h_scaled = (norm_h * 1000.0).round() as u64;
    let g = gcd_u64(w_scaled.max(1), h_scaled.max(1));
    let w_u32 = u32::try_from((w_scaled / g).max(1)).map_err(|_| {
        ModelError::InvalidInput(format!("relayvsr `aspect_ratio` {raw:?} width overflows u32"))
    })?;
    let h_u32 = u32::try_from((h_scaled / g).max(1)).map_err(|_| {
        ModelError::InvalidInput(format!("relayvsr `aspect_ratio` {raw:?} height overflows u32"))
    })?;
    if w_u32 == 16 && h_u32 == 9 {
        Ok(Some(AspectRatio::Ratio16x9))
    } else {
        Ok(Some(AspectRatio::Custom(w_u32, h_u32)))
    }
}

fn select_aac_sample_rate(src_sr: Option<u32>) -> u32 {
    const AAC_RATES: [u32; 9] = [
        8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000,
    ];
    match src_sr {
        Some(sr) if AAC_RATES.contains(&sr) => sr,
        _ => 48_000,
    }
}

fn apply_mux_fps(
    cfg: Mp4StreamWriterConfig,
    fps: f64,
    fps_rational: Option<(u32, u32)>,
) -> (Mp4StreamWriterConfig, f64) {
    if let Some((num, den)) = fps_rational
        && num > 0
        && den > 0
    {
        (cfg.with_fps_rational(num, den), f64::from(num) / f64::from(den))
    } else {
        let video_fps = fps.round().max(1.0) as u32;
        (cfg.with_fps(video_fps), f64::from(video_fps))
    }
}

fn resolve_input_to_request(input: &UpscaleInput) -> ModelResult<RelayVsrResolvedRequest> {
    let resolution = parse_resolution(&input.resolution)?;
    let aspect_ratio = match &input.aspect_ratio {
        Some(ar) => parse_aspect_ratio(ar.as_str())?,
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
            let is_bypass = output_sizes(p.width as usize, p.height as usize, resolution, aspect_ratio)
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

fn decode_staged_video(
    media: &StagedMedia,
) -> AuthorResult<(
    Vec<RgbFrame>,
    f64,
    Option<(u32, u32)>,
    Option<DecodedAudioStereoF32>,
)> {
    let path = media
        .resolved()
        .and_then(|r| r.path())
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "relayvsr::decode_staged_video".into(),
            detail: format!("staged video `{}` has no resolved file path", media.id()),
        })?;
    let (probe, decoded) = Mp4Reader::probe_and_read_video_frames_rgb8(path, 0, None).map_err(|e| {
        AuthorError::Strassen(strassen::Error::Config(format!(
            "failed to decode relayvsr input {}: {e}",
            path.display()
        )))
    })?;
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let frame_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "relayvsr::decode_staged_video".into(),
            detail: format!("decoded frame byte overflow for {}", path.display()),
        })?;
    let mut frames = Vec::with_capacity(decoded.frame_count);
    if frame_bytes > 0 {
        for slice in decoded.data.chunks_exact(frame_bytes) {
            frames.push(RgbFrame::new(w, h, slice.to_vec()).map_err(AuthorError::Strassen)?);
        }
    }
    let fps_rational =
        (probe.fps_num > 0 && probe.fps_den > 0).then_some((probe.fps_num, probe.fps_den));
    let fps = if probe.fps().is_finite() && probe.fps() > 0.0 {
        probe.fps()
    } else {
        24.0
    };
    let audio = if probe.has_audio {
        let sr = select_aac_sample_rate(probe.audio_sample_rate);
        let decoded_audio = Mp4Reader::read_audio_stereo_f32(path, sr, None, None).map_err(|e| {
            AuthorError::Strassen(strassen::Error::Config(format!(
                "failed to decode relayvsr input audio {}: {e}",
                path.display()
            )))
        })?;
        (!decoded_audio.left.is_empty()).then_some(decoded_audio)
    } else {
        None
    };
    Ok((frames, fps, fps_rational, audio))
}

fn mux_frames_mp4(
    mp4_path: &Path,
    frames: &[RgbFrame],
    fps: f64,
    fps_rational: Option<(u32, u32)>,
    audio: Option<&DecodedAudioStereoF32>,
) -> AuthorResult<(Vec<u8>, u32, u32, bool)> {
    let first = frames.first().ok_or_else(|| AuthorError::InvalidOp {
        op: "relayvsr::mux_frames_mp4".into(),
        detail: "cannot mux zero video frames".into(),
    })?;
    let (w, h) = (first.width as u32, first.height as u32);
    let (mut cfg, exact_fps) = apply_mux_fps(
        Mp4StreamWriterConfig::new(mp4_path, w, h).with_preset("ultrafast"),
        fps,
        fps_rational,
    );
    let max_audio_samples = |sample_rate: u32| -> usize {
        ((frames.len() as f64 / exact_fps) * f64::from(sample_rate))
            .round()
            .max(0.0) as usize
    };
    let active_audio = audio.filter(|a| {
        !a.left.is_empty()
            && a.left.len() == a.right.len()
            && max_audio_samples(a.sample_rate) > 0
    });
    cfg = match active_audio {
        Some(a) => cfg.with_audio(Some(Mp4AudioConfig {
            sample_rate: a.sample_rate,
            channels: 2,
            bitrate_kbps: 192,
        })),
        None => cfg.with_silent(),
    };
    let mut writer = Mp4StreamWriter::start(cfg)
        .map_err(|e| AuthorError::Strassen(strassen::Error::Runtime(format!("MP4 mux start: {e}"))))?;
    for frame in frames {
        writer
            .push_rgb8_chunk(&frame.rgb, 1)
            .map_err(|e| AuthorError::Strassen(strassen::Error::Runtime(format!("MP4 mux push: {e}"))))?;
    }
    if let Some(a) = active_audio {
        let clamped_len = a.left.len().min(max_audio_samples(a.sample_rate));
        writer
            .push_audio_stereo_f32(&a.left[..clamped_len], &a.right[..clamped_len])
            .map_err(|e| {
                AuthorError::Strassen(strassen::Error::Runtime(format!("MP4 mux audio push: {e}")))
            })?;
    }
    let _ = writer
        .finish()
        .map_err(|e| AuthorError::Strassen(strassen::Error::Runtime(format!("MP4 mux finish: {e}"))))?;
    let bytes = fs::read(mp4_path).map_err(|e| {
        AuthorError::Strassen(strassen::Error::Runtime(format!(
            "read muxed MP4 {}: {e}",
            mp4_path.display()
        )))
    })?;
    Ok((bytes, w, h, active_audio.is_some()))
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
    let (frames, fps, fps_rational, src_audio) = decode_staged_video(&plan.video)?;
    if frames.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "relayvsr::upscale".into(),
            detail: "input video contains zero decodable frames".into(),
        });
    }
    req.check_cancelled()?;

    let src_w = frames[0].width;
    let src_h = frames[0].height;
    let options = plan.options();
    let (fitted, canvas) = output_sizes(src_w, src_h, options.resolution, options.aspect_ratio)
        .map_err(AuthorError::Strassen)?;
    let is_bypass = fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted;

    let tmp_dir_guard;
    let work_dir: PathBuf = match req.host_resource::<PathBuf>(WORK_DIR_RESOURCE_KEY) {
        Some(dir) => (*dir).clone(),
        None => {
            let td = tempfile::tempdir().map_err(|e| {
                AuthorError::Strassen(strassen::Error::Runtime(format!(
                    "create relayvsr temp work dir: {e}"
                )))
            })?;
            let p = td.path().to_path_buf();
            tmp_dir_guard = Some(td);
            let _ = &tmp_dir_guard;
            p
        }
    };
    let mp4_path = work_dir.join("relayvsr_out.mp4");
    let n_frames = frames.len();
    let taps_enabled = req.tap_enabled();
    let mut first_frame_tap: Option<(usize, usize, Vec<u8>)> = None;
    let mut last_frame_tap: Option<(usize, usize, Vec<u8>)> = None;

    req.stage("upscaling");
    let (mp4_bytes, out_w, out_h, has_audio, keyframes_generated, warnings) = if is_bypass {
        let mut finished = Vec::with_capacity(n_frames);
        let (kf, warns) = upscale_rgb_frames_streaming(
            req,
            &cfg,
            &frames,
            &options,
            DType::Bf16,
            |frame| {
                finished.push(frame);
                Ok(())
            },
        )
        .await?;
        if taps_enabled {
            if let Some(first) = finished.first() {
                first_frame_tap = Some((first.width, first.height, first.rgb.clone()));
            }
            if let Some(last) = finished.last() {
                last_frame_tap = Some((last.width, last.height, last.rgb.clone()));
            }
        }
        req.stage("muxing");
        let (bytes, w, h, has_aud) =
            mux_frames_mp4(&mp4_path, &finished, fps, fps_rational, src_audio.as_ref())?;
        req.progress(1, 1, "");
        (bytes, w, h, has_aud, kf, warns)
    } else {
        let target_w = canvas.0 as u32;
        let target_h = canvas.1 as u32;
        let (mut mux_cfg, exact_fps) = apply_mux_fps(
            Mp4StreamWriterConfig::new(&mp4_path, target_w, target_h).with_preset("ultrafast"),
            fps,
            fps_rational,
        );
        let max_audio_samples = |sample_rate: u32| -> usize {
            ((n_frames as f64 / exact_fps) * f64::from(sample_rate))
                .round()
                .max(0.0) as usize
        };
        let active_audio = src_audio.as_ref().filter(|a| {
            !a.left.is_empty()
                && a.left.len() == a.right.len()
                && max_audio_samples(a.sample_rate) > 0
        });
        let audio_clamped_len =
            active_audio.map(|a| a.left.len().min(max_audio_samples(a.sample_rate)));
        mux_cfg = match active_audio {
            Some(a) => mux_cfg.with_audio(Some(Mp4AudioConfig {
                sample_rate: a.sample_rate,
                channels: 2,
                bitrate_kbps: 192,
            })),
            None => mux_cfg.with_silent(),
        };

        let (tx, rx) = mpsc::sync_channel::<Option<RgbFrame>>(4);
        let mp4_path_worker = mp4_path.clone();
        let worker_audio = active_audio.cloned();
        let mux_handle = std::thread::spawn(move || -> AuthorResult<Vec<u8>> {
            let mut mp4_writer = Mp4StreamWriter::start(mux_cfg).map_err(|e| {
                AuthorError::Strassen(strassen::Error::Runtime(format!("MP4 mux start: {e}")))
            })?;
            let mut commit = false;
            while let Ok(msg) = rx.recv() {
                match msg {
                    Some(frame) => {
                        mp4_writer.push_rgb8_chunk(&frame.rgb, 1).map_err(|e| {
                            AuthorError::Strassen(strassen::Error::Runtime(format!(
                                "MP4 mux push: {e}"
                            )))
                        })?;
                    }
                    None => {
                        commit = true;
                        break;
                    }
                }
            }
            if !commit {
                drop(mp4_writer);
                return Ok(Vec::new());
            }
            if let (Some(a), Some(clamped_len)) = (worker_audio.as_ref(), audio_clamped_len) {
                mp4_writer
                    .push_audio_stereo_f32(&a.left[..clamped_len], &a.right[..clamped_len])
                    .map_err(|e| {
                        AuthorError::Strassen(strassen::Error::Runtime(format!(
                            "MP4 mux audio push: {e}"
                        )))
                    })?;
            }
            let _ = mp4_writer.finish().map_err(|e| {
                AuthorError::Strassen(strassen::Error::Runtime(format!("MP4 mux finish: {e}")))
            })?;
            fs::read(&mp4_path_worker).map_err(|e| {
                AuthorError::Strassen(strassen::Error::Runtime(format!(
                    "read muxed MP4 {}: {e}",
                    mp4_path_worker.display()
                )))
            })
        });

        let mut frame_idx = 0usize;
        let mut send_failed = false;
        let up_res = upscale_rgb_frames_streaming(
            req,
            &cfg,
            &frames,
            &options,
            DType::Bf16,
            |frame| {
                if taps_enabled {
                    if frame_idx == 0 {
                        first_frame_tap = Some((frame.width, frame.height, frame.rgb.clone()));
                    }
                    if frame_idx + 1 == n_frames {
                        last_frame_tap = Some((frame.width, frame.height, frame.rgb.clone()));
                    }
                }
                if tx.send(Some(frame)).is_err() {
                    send_failed = true;
                    return Err(AuthorError::Strassen(strassen::Error::Runtime(
                        "MP4 mux worker terminated early".into(),
                    )));
                }
                frame_idx += 1;
                Ok(())
            },
        )
        .await;

        let (keyframes_generated, warnings) = match up_res {
            Ok(res) => res,
            Err(up_err) => {
                drop(tx);
                let mux_res = mux_handle.join();
                if send_failed
                    && let Ok(Err(mux_err)) = mux_res
                {
                    return Err(mux_err);
                }
                return Err(up_err);
            }
        };

        if let Err(err) = req.check_cancelled() {
            drop(tx);
            let _ = mux_handle.join();
            return Err(err);
        }
        req.stage("muxing");
        let _ = tx.send(None);
        drop(tx);
        let bytes = mux_handle.join().map_err(|_| {
            AuthorError::Strassen(strassen::Error::Runtime("MP4 mux worker panicked".into()))
        })??;
        req.progress(1, 1, "");
        (
            bytes,
            target_w,
            target_h,
            active_audio.is_some(),
            keyframes_generated,
            warnings,
        )
    };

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

    let rat_fps = match fps_rational {
        Some((num, den)) if num > 0 && den > 0 => RationalFps::new(num, den),
        _ => RationalFps::new(fps.round().max(1.0) as u32, 1),
    };
    let total_frames = n_frames as u32;

    let video_meta = BTreeMap::from([
        ("has_audio".into(), json!(has_audio)),
        ("num_frames".into(), json!(total_frames)),
        ("fps".into(), json!(fps)),
        ("seed".into(), json!(plan.seed)),
    ]);
    let output_meta = BTreeMap::from([
        ("resolution".into(), json!(plan.resolution.as_str())),
        ("keyframes_generated".into(), json!(keyframes_generated)),
        ("warnings".into(), json!(warnings)),
        ("width".into(), json!(out_w)),
        ("height".into(), json!(out_h)),
        ("num_frames".into(), json!(total_frames)),
        ("frame_count".into(), json!(total_frames)),
        ("fps".into(), json!(fps)),
        ("seed".into(), json!(plan.seed)),
    ]);

    req.emit_encoded_video(EncodedVideoOutput {
        bytes: mp4_bytes,
        media_type: "video/mp4".into(),
        width: out_w,
        height: out_h,
        fps: rat_fps,
        frame_count: total_frames,
        has_audio,
        video_meta,
        output_meta,
        model_override: None,
        sidecars: Vec::new(),
    })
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

/// Populate deterministic synthetic weights for both `"wan"` and `"flash"` slots into `store` for
/// offline CPU tests and `sm_120` CUDA plan bind verification.
pub fn populate_synthetic_relayvsr_weights(
    store: &CheckpointWeightStore,
    cfg: &RelayVsrConfig,
    dtype: DType,
    seed: u64,
) -> strassen::Result<()> {
    cfg.validate()?;
    let fill_slot = |slot: &str, specs: Vec<(String, Vec<usize>, DType)>, salt: u64| -> strassen::Result<()> {
        for (idx, (key, shape, dt)) in specs.into_iter().enumerate() {
            let numel: usize = shape.iter().product();
            let is_norm = key.contains("norm") && key.ends_with(".weight");
            let vals: Vec<f32> = (0..numel)
                .map(|j| {
                    if is_norm {
                        1.0
                    } else {
                        let mut z = seed
                            .wrapping_add(salt)
                            .wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9))
                            .wrapping_add(j as u64);
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
                        (u - 0.5) * 0.04
                    }
                })
                .collect();
            let res = match dt {
                DType::Bf16 => store.insert_bf16(slot, &key, shape, &vals),
                DType::F32 => store.insert_f32(slot, &key, shape, &vals),
                DType::Fp16 => store.insert_f16(slot, &key, shape, &vals),
                other => {
                    return Err(strassen::Error::Config(format!(
                        "unsupported synthetic relayvsr dtype {other}"
                    )));
                }
            };
            res.map_err(|e| strassen::Error::Runtime(e.to_string()))?;
        }
        Ok(())
    };
    fill_slot(WAN_COMPONENT_NAME, cfg.wan.weight_specs(dtype)?, 0x101)?;
    fill_slot(FLASH_COMPONENT_NAME, cfg.flash.weight_specs(dtype)?, 0x202)?;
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
    if let Some(ar) = resolved.aspect_ratio {
        let label = match ar {
            AspectRatio::Ratio16x9 => "16:9".to_owned(),
            AspectRatio::Custom(w, h) => format!("{w}:{h}"),
        };
        hints.set_feature("aspect_ratio", label);
    }
    hints.set_feature("block_count", ctx.meta.block_count);
    if let Some(ref mode) = ctx.meta.residency_mode {
        hints.set_feature("residency_mode", mode.clone());
    }
    if let Some(p) = resolved.probed {
        if let Ok((_, canvas)) = output_sizes(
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
