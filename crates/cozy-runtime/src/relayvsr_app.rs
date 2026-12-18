//! Real `relayvsr` video super-resolution handler (`xs-238` Tier 2).
//!
//! Wires `cozy-runtime`'s `ModelFamily::RelayVsr` execution to:
//! - [`relayvsr::RelayVsrPipeline`] (`WanVSR` 834-tensor one-step distilled Wan2.2-TI2V-5B
//!   keyframe denoiser with baked `prompt_embeds` — NO `cozy-llama` needed — paired with
//!   `FlashVSR` 200-tensor 32M GQA streaming decoder).
//! - Streaming `1080p` / `1440p` / `2160p` RGB8 video super-resolution with optional `16:9`
//!   letterbox canvas, input MP4 frame decoding + MP4 H.264 muxing (`video-0`), and Engine
//!   spool custody (`result.canonical`).

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use strassen_media::mux::{
    DecodedAudioStereoF32, Mp4AudioConfig, Mp4Probe, Mp4Reader, Mp4StreamWriter,
    Mp4StreamWriterConfig, ffmpeg_input_args,
};
use relayvsr::{
    AspectRatio, DEFAULT_WINDOW_SIZE, FLASH_COMPONENT_NAME, MAX_WINDOW_SIZE, MIN_WINDOW_SIZE,
    RelayVsrPipeline, Resolution, RgbFrame, UpscaleOptions, looks_like_flash_vsr_component,
    output_sizes,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use crate::dispatch::ModelFamily;
use strassen::{DenoiseGeometry, Error, Result};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::llm_client::LlmHiddenStateQuery;
use crate::media_io::{StagedInputError, StagedInputs};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::WarmRunnerKey;

#[cfg(feature = "cuda")]
use relayvsr::{FlashVsrConfig, RelayVsrConfig, WAN_COMPONENT_NAME, WanVsrConfig};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::tensor::DType;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

/// Video input source supporting staged Engine `Invoke.inputs` files or in-process RGB8 frames
/// (for tests; never parsed from untrusted request JSON).
#[derive(Debug, Clone, PartialEq)]
pub enum VideoInputSource {
    /// Unresolved reference parsed during `PrepareRequest` before `Invoke.inputs` arrives.
    Ref { field: String, value: String },
    /// Staged path verified against `Invoke.inputs`.
    Staged(PathBuf),
    /// Internal in-memory frames (tests only; never parsed from request JSON).
    InlineFrames {
        width: u32,
        height: u32,
        fps: f64,
        frames_rgb: Vec<Vec<u8>>,
    },
}

impl VideoInputSource {
    pub fn from_json(
        val: &Value,
        staged_inputs: &StagedInputs,
        field_name: &str,
    ) -> std::result::Result<Self, String> {
        let raw = crate::media_io::parse_staged_ref_str(val, field_name)?;
        if let Ok(resolved) = staged_inputs.resolve(field_name, raw) {
            return Ok(Self::Staged(resolved));
        }
        Ok(Self::Ref {
            field: field_name.to_owned(),
            value: raw.to_owned(),
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        if let Self::Ref { field, value } = self {
            let resolved = staged_inputs.resolve(field, value)?;
            *self = Self::Staged(resolved);
        }
        Ok(())
    }

    pub fn decode_frames(&self) -> Result<(Vec<RgbFrame>, f64)> {
        let (frames, fps, _audio) = self.decode_frames_and_audio()?;
        Ok((frames, fps))
    }

    /// Decode RGB8 video frames, source FPS, and (when the input container carries an audio
    /// track) planar stereo F32 PCM ready for remuxing into the upscaled MP4.
    pub fn decode_frames_and_audio(
        &self,
    ) -> Result<(Vec<RgbFrame>, f64, Option<DecodedAudioStereoF32>)> {
        match self {
            Self::InlineFrames {
                width,
                height,
                fps,
                frames_rgb,
            } => {
                let mut frames = Vec::with_capacity(frames_rgb.len());
                for rgb in frames_rgb {
                    frames.push(RgbFrame::new(*width as usize, *height as usize, rgb.clone())?);
                }
                Ok((frames, *fps, None))
            }
            Self::Ref { field, value } => Err(Error::Config(
                StagedInputError::new(field.clone(), value.clone()).to_string(),
            )),
            Self::Staged(resolved) => {
                let (probe, raw_rgb) = decode_staged_video_and_probe(resolved)?;
                let pixel_count = strassen_media::image::check_pixel_limit(
                    probe.width,
                    probe.height,
                    &resolved.display().to_string(),
                )
                .map_err(|e| {
                    Error::Config(format!("failed to decode relayvsr input {:?}: {e}", resolved))
                })?;
                let frame_bytes = pixel_count.checked_mul(3).ok_or_else(|| {
                    Error::Config(format!(
                        "decoded RGB8 frame size overflow for relayvsr input {:?}",
                        resolved
                    ))
                })?;
                if frame_bytes == 0 || !raw_rgb.len().is_multiple_of(frame_bytes) {
                    return Err(Error::Config(format!(
                        "failed to decode relayvsr input {:?}: decoded RGB8 byte len {} is not a multiple of frame_bytes {frame_bytes}",
                        resolved,
                        raw_rgb.len()
                    )));
                }
                let w = probe.width as usize;
                let h = probe.height as usize;
                let frame_count = raw_rgb.len() / frame_bytes;
                let mut frames = Vec::with_capacity(frame_count);
                for slice in raw_rgb.chunks_exact(frame_bytes) {
                    frames.push(RgbFrame::new(w, h, slice.to_vec())?);
                }
                let fps = if probe.fps().is_finite() && probe.fps() > 0.0 {
                    probe.fps()
                } else {
                    24.0
                };
                let audio = if probe.has_audio {
                    let sr = select_aac_sample_rate(probe.audio_sample_rate);
                    let decoded_audio =
                        Mp4Reader::read_audio_stereo_f32(resolved, sr, None, None).map_err(
                            |e| {
                                Error::Config(format!(
                                    "failed to decode relayvsr input audio {:?}: {e}",
                                    resolved
                                ))
                            },
                        )?;
                    (!decoded_audio.left.is_empty()).then_some(decoded_audio)
                } else {
                    None
                };
                Ok((frames, fps, audio))
            }
        }
    }
}

/// Hard cap on raw RGB8 stdout bytes read during parallel `ffmpeg` decode (4 GiB).
const MAX_RELAYVSR_DECODE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Bounded `ffmpeg` stderr capture cap so stderr pipes can never block or exhaust RAM.
const MAX_FFMPEG_STDERR_BYTES: usize = 64 * 1024;

/// Run `Mp4Reader::probe` (`ffprobe`) and hardened `ffmpeg` raw RGB24 decode concurrently.
///
/// `Mp4Reader::read_video_frames_rgb8` runs a second `ffprobe` internally before spawning
/// `ffmpeg`. Overlapping the single `ffprobe` with `ffmpeg` removes both ~100 ms `ffprobe`
/// process launches from the decode critical path while keeping identical `-max_pixels`,
/// `-protocol_whitelist`, `-format_whitelist`, symlink rejection, and bounded stdout/stderr
/// security invariants.
fn decode_staged_video_and_probe(resolved: &Path) -> Result<(Mp4Probe, Vec<u8>)> {
    let meta = fs::symlink_metadata(resolved).map_err(|e| {
        Error::Config(format!(
            "failed to inspect relayvsr input {:?}: {e}",
            resolved
        ))
    })?;
    if meta.file_type().is_symlink() {
        return Err(Error::Config(format!(
            "refusing to read symlink relayvsr input {:?}",
            resolved
        )));
    }
    let input_args = ffmpeg_input_args(resolved, true, true).map_err(|e| {
        Error::Config(format!(
            "failed to prepare ffmpeg decode args for {:?}: {e}",
            resolved
        ))
    })?;

    std::thread::scope(|scope| {
        let probe_handle = scope.spawn(|| Mp4Reader::probe(resolved));

        let decode_res: Result<Vec<u8>> = (|| {
            let mut cmd = Command::new("ffmpeg");
            cmd.args(["-loglevel", "error", "-nostdin"])
                .args(&input_args)
                .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = cmd.spawn().map_err(|e| {
                Error::Config(format!(
                    "failed to invoke ffmpeg for relayvsr input {:?}: {e}",
                    resolved
                ))
            })?;
            let stdout = child.stdout.take().ok_or_else(|| {
                Error::Config("ffmpeg video decode missing piped stdout".into())
            })?;
            let mut stderr = child.stderr.take().ok_or_else(|| {
                Error::Config("ffmpeg video decode missing piped stderr".into())
            })?;

            let stderr_handle = scope.spawn(move || {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                while let Ok(n) = stderr.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    let remain = MAX_FFMPEG_STDERR_BYTES.saturating_sub(buf.len());
                    if remain > 0 {
                        buf.extend_from_slice(&chunk[..n.min(remain)]);
                    }
                }
                buf
            });

            let mut out = Vec::new();
            let limit = MAX_RELAYVSR_DECODE_BYTES.saturating_add(1);
            let read_res = stdout.take(limit).read_to_end(&mut out);
            if (out.len() as u64) > MAX_RELAYVSR_DECODE_BYTES {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stderr_handle.join();
                return Err(Error::Config(format!(
                    "image_too_large: relayvsr video decode exceeded bounded limit of {MAX_RELAYVSR_DECODE_BYTES} bytes"
                )));
            }
            if let Err(e) = read_res {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stderr_handle.join();
                return Err(Error::Config(format!(
                    "failed reading ffmpeg decode stdout for {:?}: {e}",
                    resolved
                )));
            }
            let status = child.wait().map_err(|e| {
                Error::Config(format!(
                    "failed waiting on ffmpeg decode for {:?}: {e}",
                    resolved
                ))
            })?;
            let stderr_bytes = stderr_handle.join().unwrap_or_default();
            if !status.success() {
                let stderr_text = String::from_utf8_lossy(&stderr_bytes);
                return Err(Error::Config(format!(
                    "failed to decode relayvsr input {:?} ({status}): {}",
                    resolved,
                    stderr_text.trim()
                )));
            }
            Ok(out)
        })();

        let probe = probe_handle
            .join()
            .map_err(|_| Error::Config("ffprobe worker panicked".into()))?
            .map_err(|e| {
                Error::Config(format!("failed to probe relayvsr input {:?}: {e}", resolved))
            })?;
        let raw_rgb = decode_res?;
        Ok((probe, raw_rgb))
    })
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

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn parse_relayvsr_aspect_ratio(raw: &str) -> std::result::Result<AspectRatio, String> {
    let trimmed = raw.trim();
    if trimmed == "16:9" {
        return Ok(AspectRatio::Ratio16x9);
    }
    let (aw, ah) = strassen_media::aspect::parse_aspect_pair(trimmed)
        .map_err(|e| format!("invalid relayvsr `aspect_ratio` {raw:?}: {e}"))?;
    let ratio = aw / ah;
    if !ratio.is_finite() || !(0.25..=4.0).contains(&ratio) {
        return Err(format!(
            "unsupported relayvsr `aspect_ratio` {raw:?} (ratio {ratio:.3} must be in 1:4..=4:1)"
        ));
    }
    let (norm_w, norm_h) = if aw <= 10_000.0 && ah <= 10_000.0 {
        (aw, ah)
    } else {
        (ratio, 1.0)
    };
    let w_scaled = (norm_w * 1000.0).round() as u64;
    let h_scaled = (norm_h * 1000.0).round() as u64;
    let g = gcd_u64(w_scaled.max(1), h_scaled.max(1));
    let w_u32 = u32::try_from((w_scaled / g).max(1))
        .map_err(|_| format!("relayvsr `aspect_ratio` {raw:?} width overflows u32"))?;
    let h_u32 = u32::try_from((h_scaled / g).max(1))
        .map_err(|_| format!("relayvsr `aspect_ratio` {raw:?} height overflows u32"))?;
    if w_u32 == 16 && h_u32 == 9 {
        Ok(AspectRatio::Ratio16x9)
    } else {
        Ok(AspectRatio::Custom(w_u32, h_u32))
    }
}

/// Validated `relayvsr` request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct RelayVsrRequest {
    pub video: VideoInputSource,
    pub resolution: Resolution,
    pub aspect_ratio: Option<AspectRatio>,
    pub window_size: usize,
    pub seed: u64,
    pub fps_override: Option<f64>,
}

impl RelayVsrRequest {
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let obj = payload
            .as_object()
            .ok_or_else(|| "relayvsr request payload must be a JSON object".to_owned())?;

        let vid_val = obj
            .get("video")
            .or_else(|| obj.get("input"))
            .filter(|v| !v.is_null())
            .ok_or_else(|| "relayvsr requires an input video (`video` or `input`)".to_owned())?;
        let video = VideoInputSource::from_json(vid_val, staged_inputs, "video")?;

        let resolution = match obj.get("resolution").and_then(Value::as_str) {
            None | Some("") | Some("1080p") | Some("hd") | Some("fhd") => Resolution::Hd1080p,
            Some("1440p") | Some("2k") | Some("qhd") => Resolution::Qhd1440p,
            Some("2160p") | Some("4k") | Some("uhd") => Resolution::Uhd2160p,
            Some(other) => {
                return Err(format!(
                    "unsupported relayvsr `resolution` {other:?} (expected `1080p`, `1440p`, or `2160p`)"
                ));
            }
        };

        let aspect_ratio = match obj.get("aspect_ratio") {
            None | Some(Value::Null) => None,
            Some(Value::String(s))
                if s.trim().is_empty() || s.trim().eq_ignore_ascii_case("preserve") =>
            {
                None
            }
            Some(Value::String(s)) => Some(parse_relayvsr_aspect_ratio(s)?),
            Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\" or \"9:16\"".into()),
        };

        let window_size = match obj.get("window_size").filter(|v| !v.is_null()) {
            None => DEFAULT_WINDOW_SIZE,
            Some(v) => {
                let n = v
                    .as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| "`window_size` must be a positive integer".to_owned())?;
                if !(MIN_WINDOW_SIZE..=MAX_WINDOW_SIZE).contains(&n) {
                    return Err(format!(
                        "relayvsr `window_size` ({n}) must be in {MIN_WINDOW_SIZE}..={MAX_WINDOW_SIZE}"
                    ));
                }
                n
            }
        };

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };

        let fps_override = match obj.get("fps").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let f = v
                    .as_f64()
                    .filter(|f| f.is_finite() && *f > 0.0 && *f <= 240.0)
                    .ok_or_else(|| "`fps` must be a finite number in (0, 240]".to_owned())?;
                Some(f)
            }
        };

        Ok(Self {
            video,
            resolution,
            aspect_ratio,
            window_size,
            seed,
            fps_override,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        self.video.resolve_inputs(staged_inputs)
    }

    pub fn options(&self) -> UpscaleOptions {
        UpscaleOptions {
            resolution: self.resolution,
            aspect_ratio: self.aspect_ratio,
            window_size: self.window_size,
            seed: self.seed,
        }
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("resolution".into(), Value::from(self.resolution.as_str()));
        f.insert("window_size".into(), Value::from(self.window_size));
        f.insert("seed".into(), Value::from(self.seed));
        if let Some(ar) = self.aspect_ratio {
            let label = match ar {
                AspectRatio::Ratio16x9 => "16:9".to_owned(),
                AspectRatio::Custom(w, h) => format!("{w}:{h}"),
            };
            f.insert("aspect_ratio".into(), Value::from(label));
        }
        f
    }
}

/// Output produced by `relayvsr`.
#[derive(Debug, Clone)]
pub struct RelayVsrOutput {
    pub mp4_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub keyframes_generated: usize,
    pub warnings: Vec<String>,
    pub seed: u64,
    pub cancelled: bool,
    pub peak_vram_bytes: u64,
}

fn mux_relayvsr_mp4(
    work_dir: &Path,
    frames: &[RgbFrame],
    fps: f64,
    audio: Option<&DecodedAudioStereoF32>,
) -> Result<(Vec<u8>, u32, u32)> {
    let first = frames
        .first()
        .ok_or_else(|| Error::Config("relayvsr cannot mux zero video frames".into()))?;
    let w = first.width as u32;
    let h = first.height as u32;
    let mp4_path = work_dir.join("relayvsr_out.mp4");
    let video_fps = fps.round().max(1.0) as u32;
    let max_audio_samples = |sample_rate: u32| -> usize {
        ((frames.len() as f64 / f64::from(video_fps)) * f64::from(sample_rate))
            .round()
            .max(0.0) as usize
    };
    let active_audio = audio.filter(|a| {
        !a.left.is_empty()
            && a.left.len() == a.right.len()
            && max_audio_samples(a.sample_rate) > 0
    });
    let mut cfg = Mp4StreamWriterConfig::new(&mp4_path, w, h).with_preset("ultrafast");
    cfg.fps = video_fps;
    cfg = match active_audio {
        Some(a) => cfg.with_audio(Some(Mp4AudioConfig {
            sample_rate: a.sample_rate,
            channels: 2,
            bitrate_kbps: 192,
        })),
        None => cfg.with_silent(),
    };
    let mut writer =
        Mp4StreamWriter::start(cfg).map_err(|e| Error::Kernel(format!("MP4 mux start: {e}")))?;
    for frame in frames {
        writer
            .push_rgb8_chunk(&frame.rgb, 1)
            .map_err(|e| Error::Kernel(format!("MP4 mux push: {e}")))?;
    }
    if let Some(a) = active_audio {
        let clamped_len = a.left.len().min(max_audio_samples(a.sample_rate));
        writer
            .push_audio_stereo_f32(&a.left[..clamped_len], &a.right[..clamped_len])
            .map_err(|e| Error::Kernel(format!("MP4 mux audio push: {e}")))?;
    }
    let _summary = writer
        .finish()
        .map_err(|e| Error::Kernel(format!("MP4 mux finish: {e}")))?;
    let bytes = fs::read(&mp4_path)?;
    Ok((bytes, w, h))
}

/// Execute `relayvsr` against a pre-loaded [`RelayVsrPipeline`] (works on both CPU and CUDA).
#[allow(clippy::too_many_arguments)]
pub fn execute_relayvsr_with_pipeline<W: Write + ?Sized>(
    request_id: &str,
    req: &RelayVsrRequest,
    pipeline: &mut RelayVsrPipeline,
    ctx: &mut StepCtx,
    work_dir: &Path,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<RelayVsrOutput> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(RelayVsrOutput {
            mp4_bytes: Vec::new(),
            width: 0,
            height: 0,
            num_frames: 0,
            fps: req.fps_override.unwrap_or(24.0),
            keyframes_generated: 0,
            warnings: Vec::new(),
            seed: req.seed,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    let (frames, src_fps, src_audio) = req.video.decode_frames_and_audio()?;
    let fps = req.fps_override.unwrap_or(src_fps);
    let options = req.options();

    // Determine whether we can pre-spawn `Mp4StreamWriter` and overlap `ffmpeg`/`libx264`
    // startup + frame encoding with GPU `WanVSR` + `FlashVSR` inference.
    // Empty inputs and resolution-bypass inputs (which emit source-sized frames untouched) fall
    // back to the sequential path.
    let stream_target: Option<(u32, u32)> = if let Some(first) = frames.first() {
        let (fitted, canvas) = output_sizes(
            first.width,
            first.height,
            options.resolution,
            options.aspect_ratio,
        )?;
        let is_bypass = fitted.0 <= first.width && fitted.1 <= first.height && canvas == fitted;
        if is_bypass {
            None
        } else {
            Some((canvas.0 as u32, canvas.1 as u32))
        }
    } else {
        None
    };

    let Some((out_w, out_h)) = stream_target else {
        send_progress_frame(writer, request_id, "upscaling", 0, 2, 0.0, 0)?;

        let t0 = Instant::now();
        let up = pipeline.upscale_rgb_frames(ctx, &frames, &options)?;
        let up_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if cancel_flag.load(Ordering::Acquire) {
            return Ok(RelayVsrOutput {
                mp4_bytes: Vec::new(),
                width: 0,
                height: 0,
                num_frames: 0,
                fps,
                keyframes_generated: up.keyframes_generated,
                warnings: up.warnings,
                seed: req.seed,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        send_progress_frame(writer, request_id, "upscaling", 1, 2, up_ms, 1)?;

        // Emit `"muxing"` BEFORE `mux_relayvsr_mp4` so stage telemetry separates upscaling from MP4 muxing.
        send_progress_frame(writer, request_id, "muxing", 1, 2, 0.0, 1)?;
        let mux_t0 = Instant::now();
        let (mp4_bytes, width, height) =
            mux_relayvsr_mp4(work_dir, &up.frames, fps, src_audio.as_ref())?;
        let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(writer, request_id, "muxing", 2, 2, mux_ms, 2)?;
        let peak_vram_bytes = ctx.engine().mem_info().map_or(0, |(used, _)| used);

        return Ok(RelayVsrOutput {
            mp4_bytes,
            width,
            height,
            num_frames: up.frames.len() as u32,
            fps,
            keyframes_generated: up.keyframes_generated,
            warnings: up.warnings,
            seed: req.seed,
            cancelled: false,
            peak_vram_bytes,
        });
    };

    let mp4_path = work_dir.join("relayvsr_out.mp4");
    let video_fps = fps.round().max(1.0) as u32;
    let total_frames = frames.len();
    let max_audio_samples = |sample_rate: u32| -> usize {
        ((total_frames as f64 / f64::from(video_fps)) * f64::from(sample_rate))
            .round()
            .max(0.0) as usize
    };
    let active_audio = src_audio.as_ref().filter(|a| {
        !a.left.is_empty()
            && a.left.len() == a.right.len()
            && max_audio_samples(a.sample_rate) > 0
    });
    let audio_clamped_len = active_audio.map(|a| a.left.len().min(max_audio_samples(a.sample_rate)));

    let mut mux_cfg = Mp4StreamWriterConfig::new(&mp4_path, out_w, out_h).with_preset("ultrafast");
    mux_cfg.fps = video_fps;
    mux_cfg = match active_audio {
        Some(a) => mux_cfg.with_audio(Some(Mp4AudioConfig {
            sample_rate: a.sample_rate,
            channels: 2,
            bitrate_kbps: 192,
        })),
        None => mux_cfg.with_silent(),
    };

    std::thread::scope(|scope| {
        // Keep `tx` inside the scope closure so any early `?` return drops `tx` before
        // `std::thread::scope` joins `mux_handle`, preventing a channel-recv deadlock.
        let (tx, rx) = mpsc::sync_channel::<Option<RgbFrame>>(4);
        let mux_handle = scope.spawn(move || -> Result<Vec<u8>> {
            let mut mp4_writer = Mp4StreamWriter::start(mux_cfg)
                .map_err(|e| Error::Kernel(format!("MP4 mux start: {e}")))?;
            let mut commit = false;
            while let Ok(msg) = rx.recv() {
                match msg {
                    Some(frame) => {
                        mp4_writer
                            .push_rgb8_chunk(&frame.rgb, 1)
                            .map_err(|e| Error::Kernel(format!("MP4 mux push: {e}")))?;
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
            if let (Some(a), Some(clamped_len)) = (active_audio, audio_clamped_len) {
                mp4_writer
                    .push_audio_stereo_f32(&a.left[..clamped_len], &a.right[..clamped_len])
                    .map_err(|e| Error::Kernel(format!("MP4 mux audio push: {e}")))?;
            }
            let _summary = mp4_writer
                .finish()
                .map_err(|e| Error::Kernel(format!("MP4 mux finish: {e}")))?;
            Ok(fs::read(&mp4_path)?)
        });

        send_progress_frame(writer, request_id, "upscaling", 0, 2, 0.0, 0)?;

        let t0 = Instant::now();
        let mut send_failed = false;
        let up_res = pipeline.upscale_rgb_frames_streaming(ctx, &frames, &options, |frame| {
            if tx.send(Some(frame)).is_err() {
                send_failed = true;
                return Err(Error::Kernel("MP4 mux worker terminated early".into()));
            }
            Ok(())
        });
        let up_ms = t0.elapsed().as_secs_f64() * 1000.0;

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

        if cancel_flag.load(Ordering::Acquire) {
            drop(tx);
            let _ = mux_handle.join();
            return Ok(RelayVsrOutput {
                mp4_bytes: Vec::new(),
                width: 0,
                height: 0,
                num_frames: 0,
                fps,
                keyframes_generated,
                warnings,
                seed: req.seed,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        send_progress_frame(writer, request_id, "upscaling", 1, 2, up_ms, 1)?;

        // Emit `"muxing"` BEFORE flushing/finishing `Mp4StreamWriter` so stage telemetry preserves
        // the exact `upscaling` -> `muxing` stage contract.
        send_progress_frame(writer, request_id, "muxing", 1, 2, 0.0, 1)?;
        let mux_t0 = Instant::now();
        let _ = tx.send(None);
        drop(tx);
        let mp4_bytes = mux_handle
            .join()
            .map_err(|_| Error::Kernel("MP4 mux worker panicked".into()))??;
        let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(writer, request_id, "muxing", 2, 2, mux_ms, 2)?;
        let peak_vram_bytes = ctx.engine().mem_info().map_or(0, |(used, _)| used);

        Ok(RelayVsrOutput {
            mp4_bytes,
            width: out_w,
            height: out_h,
            num_frames: total_frames as u32,
            fps,
            keyframes_generated,
            warnings,
            seed: req.seed,
            cancelled: false,
            peak_vram_bytes,
        })
    })
}

/// Build the exact [`WarmRunnerKey`] for RelayVSR (`WanVSR` + `FlashVSR`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_relayvsr_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    flash_sha256: &str,
    flash_comp_name: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::RelayVsr,
        device,
        vram_budget_bytes,
        primary_sha256,
        flash_sha256,
        quant_policy,
    )
    .with_companion("flash_comp", flash_comp_name)
}

/// Resident GPU runner for `ModelFamily::RelayVsr` cached across warm invokes.
///
/// Field declaration order is safety-critical: `pipeline` (cached `StepGraph`s + fixed-VA
/// staging tensors) drops BEFORE `ctx` (shared scratch arena) and `engine`.
pub struct WarmRelayVsrRunner {
    #[cfg(feature = "cuda")]
    pipeline: RelayVsrPipeline,
    #[cfg(feature = "cuda")]
    ctx: Option<StepCtx>,
    #[cfg(feature = "cuda")]
    engine: Arc<Engine>,
}

impl Runner for WarmRelayVsrRunner {
    fn engines(&self) -> Vec<Arc<Engine>> {
        #[cfg(feature = "cuda")]
        {
            vec![Arc::clone(&self.engine)]
        }
        #[cfg(not(feature = "cuda"))]
        {
            Vec::new()
        }
    }

    fn supports_host_ram_demotion(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.engine.use_vmm_streaming()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn release_ephemera(&mut self) {
        #[cfg(feature = "cuda")]
        {
            if self.engine.is_cuda() {
                let _ = self.engine.sync_compute();
            }
            self.pipeline.clear_ephemera();
            self.ctx = None;
            self.engine.release_ephemeral_buffers();
            self.engine.reclaim_own_vmm_weights();
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

fn resolve_relayvsr_flash_component(
    primary_checkpoint: &Arc<Checkpoint>,
    flash_vsr_checkpoint: Option<&Arc<Checkpoint>>,
) -> Result<(Arc<Checkpoint>, String)> {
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
            Error::Config(
                "relayvsr flash binding does not contain a valid `flash` (FlashVSR) component"
                    .into(),
            )
        })?;
        Ok((Arc::clone(fck), name))
    } else if let Some(name) = find_flash(primary_checkpoint) {
        Ok((Arc::clone(primary_checkpoint), name))
    } else {
        Err(Error::Config(
            "relayvsr is missing required companion `flash` (FlashVSR) component in Load.models"
                .into(),
        ))
    }
}

/// Strict serde wire schema for `relay-vsr` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RelayVsrWireRequest {
    #[serde(default)]
    video: Option<Value>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    resolution: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    window_size: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    fps: Option<Value>,
}

impl<'de> Deserialize<'de> for RelayVsrRequest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let sanitized = strip_unconsumed_host_fields(&normalized, &[]);
        let _wire: RelayVsrWireRequest =
            serde_json::from_value(sanitized.clone()).map_err(serde::de::Error::custom)?;
        Self::from_payload(&sanitized, "upscale", &StagedInputs::empty())
            .map_err(serde::de::Error::custom)
    }
}

/// `ModelApp` implementation for `relay-vsr` (`cr-362`).
pub struct RelayVsrApp;

const RELAYVSR_FIELDS: &[&str] = &[
    "video",
    "input",
    "resolution",
    "aspect_ratio",
    "window_size",
    "seed",
    "fps",
];

const RELAYVSR_ENTRYPOINTS: &[EntrypointSchema] = &[EntrypointSchema {
    name: "upscale",
    aliases: &[""],
    fields: RELAYVSR_FIELDS,
}];

impl ModelApp for RelayVsrApp {
    const FAMILY: &'static str = "relay-vsr";
    type Request = RelayVsrRequest;
    type Runner = WarmRelayVsrRunner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: RELAYVSR_ENTRYPOINTS,
            supports_host_ram_demotion: true,
            parallel_degrees: &[1],
            latent_space: None,
        }
    }

    fn parse_request(
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        _meta: &PrepareMeta<'_>,
    ) -> std::result::Result<(Self::Request, Vec<Value>, Option<LlmHiddenStateQuery>), String> {
        let normalized = if payload.is_null() {
            json!({})
        } else {
            payload.clone()
        };
        let _wire: RelayVsrWireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid relay-vsr request: {e}"))?;
        let req = RelayVsrRequest::from_payload(&normalized, entrypoint, staged)?;
        Ok((req, Vec::new(), None))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.resolve_inputs(staged)
    }

    fn denoise_geometry(_req: &Self::Request) -> Option<DenoiseGeometry> {
        Some(DenoiseGeometry::image_1024())
    }

    fn summary_features(req: &Self::Request, meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
        let mut features = req.summary_features();
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features
    }

    fn key(bind: &AppBinding<'_>, _req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        match resolve_relayvsr_flash_component(
            &bind.primary_checkpoint,
            bind.flash_vsr_checkpoint.as_ref(),
        ) {
            Ok((flash_ck, flash_comp_name)) => build_relayvsr_warm_key(
                ctx.device,
                ctx.vram_budget_bytes,
                &bind.primary_checkpoint.id().sha256,
                &flash_ck.id().sha256,
                &flash_comp_name,
                QuantPolicy::auto(),
            ),
            Err(_) => build_relayvsr_warm_key(
                ctx.device,
                ctx.vram_budget_bytes,
                &bind.primary_checkpoint.id().sha256,
                &bind.primary_checkpoint.id().sha256,
                "missing",
                QuantPolicy::auto(),
            ),
        }
    }

    fn load(bind: &AppBinding<'_>, _key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            // Fail fast on missing companion `flash` (FlashVSR) BEFORE allocating WanVSR GPU VRAM.
            let (flash_ck, flash_comp_name) = resolve_relayvsr_flash_component(
                &bind.primary_checkpoint,
                bind.flash_vsr_checkpoint.as_ref(),
            )?;

            let wan_comp = bind
                .primary_checkpoint
                .component(WAN_COMPONENT_NAME)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let wan_cfg = WanVsrConfig::from_component(wan_comp)?;

            let flash_comp = flash_ck
                .component(&flash_comp_name)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let flash_cfg = FlashVsrConfig::from_component(flash_comp)?;

            let cfg = RelayVsrConfig {
                wan: wan_cfg,
                flash: flash_cfg,
            };
            cfg.validate()?;

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let quant_policy = QuantPolicy::auto();

            let wan_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&bind.primary_checkpoint),
                WAN_COMPONENT_NAME,
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let flash_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                flash_ck,
                &flash_comp_name,
                QuantPolicy::force_bf16(),
            )?;

            let pipeline = RelayVsrPipeline::load(&wan_loader, &flash_loader, &cfg, DType::Bf16)?;
            Ok(WarmRelayVsrRunner {
                pipeline,
                ctx: None,
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, ctx);
            Err(Error::Unsupported(
                "relay-vsr requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }

    fn run(
        runner: &mut Self::Runner,
        req: Self::Request,
        ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs> {
        #[cfg(feature = "cuda")]
        {
            let work_dir = ctx.create_work_dir()?;
            let request_id = ctx.request_id().to_owned();
            let cancel_flag = ctx.cancel_token();
            let step_ctx = match runner.ctx.as_mut() {
                Some(existing) => {
                    existing.set_cancel(Arc::clone(&cancel_flag));
                    existing.begin_step();
                    existing
                }
                None => {
                    // Pre-size scratch to 256 MiB so `FlashVSR`'s 4x bicubic decode never grows
                    // the scratch arena mid-run and invalidates `WanVSR`'s captured `StepGraph`s
                    // on subsequent warm invokes.
                    let fresh =
                        StepCtx::with_engine(Arc::clone(&runner.engine), 256 * 1024 * 1024)?
                            .with_cancel(Arc::clone(&cancel_flag));
                    runner.ctx.insert(fresh)
                }
            };
            let out = execute_relayvsr_with_pipeline(
                &request_id,
                &req,
                &mut runner.pipeline,
                step_ctx,
                work_dir.path(),
                &cancel_flag,
                ctx.writer_mut(),
            )?;
            if out.cancelled {
                return Ok(AppOutputs::Cancelled {
                    peak_vram_bytes: out.peak_vram_bytes,
                });
            }
            let mut video_fields = BTreeMap::new();
            video_fields.insert("num_frames".into(), json!(out.num_frames));
            video_fields.insert("fps".into(), json!(out.fps));
            video_fields.insert("seed".into(), json!(out.seed));

            let mut extra_doc_fields = BTreeMap::new();
            extra_doc_fields.insert("resolution".into(), json!(req.resolution.as_str()));
            extra_doc_fields.insert("keyframes_generated".into(), json!(out.keyframes_generated));
            extra_doc_fields.insert("warnings".into(), json!(out.warnings));
            extra_doc_fields.insert("width".into(), json!(out.width));
            extra_doc_fields.insert("height".into(), json!(out.height));
            extra_doc_fields.insert("num_frames".into(), json!(out.num_frames));
            extra_doc_fields.insert("fps".into(), json!(out.fps));
            extra_doc_fields.insert("seed".into(), json!(out.seed));

            Ok(AppOutputs::Video {
                bytes: out.mp4_bytes,
                media_type: "video/mp4",
                width: out.width,
                height: out.height,
                model_override: None,
                video_fields,
                sidecars: Vec::new(),
                extra_doc_fields,
                peak_vram_bytes: out.peak_vram_bytes,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (runner, req, ctx);
            Err(Error::Unsupported(
                "relay-vsr requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

/// Write `relayvsr` MP4 artifact into `<spool>/video-0` and canonical `result.canonical`,
/// matching Engine's wire contract.
pub fn write_relayvsr_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    req: &RelayVsrRequest,
    out: &RelayVsrOutput,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir_pub(&invoke.spool)?;
    let size_bytes = out.mp4_bytes.len() as u64;
    if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "relayvsr MP4 bytes ({size_bytes}) exceed max_output_bytes ({})",
                invoke.max_output_bytes
            ),
        ));
    }

    let asset_ref = format!("attempt:{}/video/0", invoke.request_id);
    let spool_file = invoke.spool.join("video-0");
    write_spool_file_checked_pub(&spool_file, &out.mp4_bytes)?;

    let mp4_digest = format!("sha256:{}", hex_digest(&out.mp4_bytes));
    let outputs = vec![Output {
        output_id: "video".into(),
        asset_ref: asset_ref.clone(),
        kind: "video".into(),
        media_type: "video/mp4".into(),
        size_bytes: Some(size_bytes),
    }];

    let doc = json!({
        "video": {
            "asset_ref": asset_ref,
            "kind": "video",
            "media_type": "video/mp4",
            "width": out.width,
            "height": out.height,
            "num_frames": out.num_frames,
            "fps": out.fps,
            "digest": mp4_digest,
            "length": size_bytes,
            "seed": out.seed,
        },
        "model": variant_name,
        "resolution": req.resolution.as_str(),
        "keyframes_generated": out.keyframes_generated,
        "warnings": out.warnings,
        "width": out.width,
        "height": out.height,
        "num_frames": out.num_frames,
        "fps": out.fps,
        "seed": out.seed,
    });
    let doc_bytes = serde_json::to_vec(&doc)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    write_spool_file_checked_pub(&invoke.spool.join(RESULT_DOCUMENT), &doc_bytes)?;

    let result_ref = ResultRef {
        digest: format!("sha256:{}", hex_digest(&doc_bytes)),
        length: doc_bytes.len() as u64,
    };
    Ok((result_ref, outputs))
}

#[cfg(test)]
mod tests {
    use strassen_media::mux::ffmpeg_available;
    use relayvsr::{RelayVsrConfig, RelayVsrPipeline};
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};
    use strassen::tensor::DType;
    use strassen::weights::WeightLoader;

    use super::*;

    #[test]
    fn relayvsr_request_validation_and_real_tiny_cpu_upscale() {
        let frame_rgb = vec![96u8; 8 * 8 * 3];
        // Inline base64 frames in JSON are refused; staged refs parse cleanly.
        assert!(
            RelayVsrRequest::from_payload(
                &json!({
                    "video": {
                        "width": 8,
                        "height": 8,
                        "fps": 24.0,
                        "frames_rgb_base64": ["AAAA"],
                    },
                    "resolution": "1080p",
                }),
                "upscale",
                &StagedInputs::empty(),
            )
            .is_err()
        );

        let mut parsed = RelayVsrRequest::from_payload(
            &json!({
                "video": "video",
                "resolution": "1080p",
                "window_size": 4,
                "seed": 19,
            }),
            "upscale",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(parsed.resolution, Resolution::Hd1080p);
        assert_eq!(parsed.window_size, 4);
        assert_eq!(parsed.seed, 19);
        let err = parsed.resolve_inputs(&StagedInputs::empty()).unwrap_err();
        assert_eq!(err.code(), executor_api::INPUT_NOT_STAGED_CODE);

        let req = RelayVsrRequest {
            video: VideoInputSource::InlineFrames {
                width: 8,
                height: 8,
                fps: 24.0,
                frames_rgb: vec![frame_rgb.clone(), frame_rgb],
            },
            resolution: Resolution::Hd1080p,
            aspect_ratio: None,
            window_size: 4,
            seed: 19,
            fps_override: None,
        };

        // Refuses missing video / out-of-range window_size / unknown resolution loudly.
        assert!(
            RelayVsrRequest::from_payload(&json!({}), "upscale", &StagedInputs::empty()).is_err()
        );
        assert!(
            RelayVsrRequest::from_payload(
                &json!({"video": "in.mp4", "resolution": "720p"}),
                "upscale",
                &StagedInputs::empty()
            )
            .is_err()
        );
        assert!(
            RelayVsrRequest::from_payload(
                &json!({"video": "in.mp4", "window_size": 1}),
                "upscale",
                &StagedInputs::empty()
            )
            .is_err()
        );

        // Real tiny RelayVsrPipeline (WanVSR + FlashVSR) CPU execution (pure Rust, no ffmpeg needed).
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = RelayVsrConfig::tiny_test();
        let wan_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 71);
        let flash_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 73);
        let mut pipe = RelayVsrPipeline::load(&wan_wl, &flash_wl, &cfg, DType::F32).unwrap();
        let mut ctx = StepCtx::with_engine(engine, 64 * 1024 * 1024).unwrap();
        let f0 = RgbFrame::new(8, 8, vec![80u8; 8 * 8 * 3]).unwrap();
        let f1 = RgbFrame::new(8, 8, vec![120u8; 8 * 8 * 3]).unwrap();
        let t0 = relayvsr::frame_rgb8_to_padded_tensor(&ctx, &f0, DType::F32).unwrap();
        let t1 = relayvsr::frame_rgb8_to_padded_tensor(&ctx, &f1, DType::F32).unwrap();
        let (padded, kfs) = pipe
            .upscale_padded_tensors(
                &mut ctx,
                &[t0, t1],
                &UpscaleOptions {
                    window_size: 4,
                    seed: 19,
                    ..UpscaleOptions::default()
                },
            )
            .unwrap();
        assert_eq!(padded.len(), 2);
        assert_eq!(kfs, 2);
        assert_eq!(padded[0].shape(), &[1, 3, 32, 32]);
        assert!(
            pipe.has_warm_caches(),
            "RelayVsrPipeline must retain warm caches after upscale"
        );
        pipe.clear_ephemera();
        assert!(!pipe.has_warm_caches());

        // Optional MP4 mux smoke test strictly guarded by `ffmpeg_available()` BEFORE any work.
        if !ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();

        // Verify `execute_relayvsr_with_pipeline` emits `"upscaling"` (0/2) before upscaling and
        // `"muxing"` (1/2) before `mux_relayvsr_mp4` (separating decode, upscale, and mux stages).
        let mut live_sink = Vec::new();
        let live_out = execute_relayvsr_with_pipeline(
            "req-rvsr-live",
            &req,
            &mut pipe,
            &mut ctx,
            dir.path(),
            &AtomicBool::new(false),
            &mut live_sink,
        )
        .unwrap();
        assert!(!live_out.cancelled);
        let mut cur = std::io::Cursor::new(live_sink);
        let mut progress_stages: Vec<(String, Option<u64>, Option<u64>)> = Vec::new();
        while let Some(raw) = executor_api::read_frame(&mut cur).unwrap() {
            let frame: executor_api::Frame = serde_json::from_slice(&raw).unwrap();
            if frame.event == Some(executor_api::Event::Progress) {
                progress_stages.push((frame.stage, frame.position, frame.total));
            }
        }
        assert_eq!(
            progress_stages,
            vec![
                ("upscaling".to_owned(), Some(0), Some(2)),
                ("upscaling".to_owned(), Some(1), Some(2)),
                ("muxing".to_owned(), Some(1), Some(2)),
                ("muxing".to_owned(), Some(2), Some(2)),
            ]
        );
    }

    #[test]
    fn relayvsr_accepts_non_16x9_aspect_ratios_and_preserves_source_audio() {
        use strassen_media::mux::ffprobe_available;

        // 1. Non-16:9 aspect ratios parse cleanly without forced 16:9 lock.
        let r916 = RelayVsrRequest::from_payload(
            &json!({"video": "in.mp4", "aspect_ratio": "9:16"}),
            "upscale",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(r916.aspect_ratio, Some(AspectRatio::Custom(9, 16)));
        assert_eq!(
            r916.summary_features().get("aspect_ratio").and_then(Value::as_str),
            Some("9:16")
        );

        let r11 = RelayVsrRequest::from_payload(
            &json!({"video": "in.mp4", "aspect_ratio": "1:1"}),
            "upscale",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(r11.aspect_ratio, Some(AspectRatio::Custom(1, 1)));

        let r_pres = RelayVsrRequest::from_payload(
            &json!({"video": "in.mp4", "aspect_ratio": "preserve"}),
            "upscale",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(r_pres.aspect_ratio, None);

        // Huge finite ratio pairs normalize cleanly via `ratio` without u64 saturation.
        let r_huge = RelayVsrRequest::from_payload(
            &json!({"video": "in.mp4", "aspect_ratio": "1e20:2e20"}),
            "upscale",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(r_huge.aspect_ratio, Some(AspectRatio::Custom(1, 2)));

        assert!(
            RelayVsrRequest::from_payload(
                &json!({"video": "in.mp4", "aspect_ratio": "10:1"}),
                "upscale",
                &StagedInputs::empty(),
            )
            .is_err()
        );

        // 2. Live MP4 audio passthrough (preserved when input has audio, bounded to video
        //    duration so audio never freezes the last frame; silent when input is silent).
        if !ffmpeg_available() || !ffprobe_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let src_av = dir.path().join("src_with_audio.mp4");
        let (w, h) = (16u32, 16u32);
        let frame_bytes = (w * h * 3) as usize;
        let mut sw = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&src_av, w, h)
                .with_preset("ultrafast")
                .with_audio(Some(Mp4AudioConfig {
                    sample_rate: 32_000,
                    channels: 2,
                    bitrate_kbps: 192,
                })),
        )
        .unwrap();
        sw.push_rgb8_chunk(&vec![100u8; 4 * frame_bytes], 4).unwrap();
        // Deliberately write 1.0 s of audio for a 4-frame (~0.167 s) clip to verify duration clamping.
        let tone = vec![0.15f32; 32_000];
        sw.push_audio_stereo_f32(&tone, &tone).unwrap();
        sw.finish().unwrap();

        let mut staged_av = StagedInputs::empty();
        staged_av.insert("video", src_av.clone());
        let av_req = RelayVsrRequest::from_payload(
            &json!({"video": "video", "resolution": "1080p"}),
            "upscale",
            &staged_av,
        )
        .unwrap();
        let (av_frames, av_fps, av_audio) = av_req.video.decode_frames_and_audio().unwrap();
        let (av_mp4, _, _) =
            mux_relayvsr_mp4(dir.path(), &av_frames, av_fps, av_audio.as_ref()).unwrap();
        let av_out_path = dir.path().join("verified_av.mp4");
        fs::write(&av_out_path, &av_mp4).unwrap();
        let out_probe = Mp4Reader::probe(&av_out_path).unwrap();
        assert!(
            out_probe.has_audio,
            "relayvsr must preserve the input video's audio track"
        );
        let out_audio = Mp4Reader::read_audio_stereo_f32(&av_out_path, 32_000, None, None).unwrap();
        assert!(!out_audio.left.is_empty());
        assert!(
            out_audio.left.len() < 16_000,
            "relayvsr must clamp remuxed audio to video duration (got {} samples)",
            out_audio.left.len()
        );

        // Silent input MP4 stays silent.
        let src_silent = dir.path().join("src_silent.mp4");
        let mut ssw = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&src_silent, w, h)
                .with_preset("ultrafast")
                .with_silent(),
        )
        .unwrap();
        ssw.push_rgb8_chunk(&vec![120u8; 4 * frame_bytes], 4).unwrap();
        ssw.finish().unwrap();

        let mut staged_silent = StagedInputs::empty();
        staged_silent.insert("video", src_silent.clone());
        let silent_req = RelayVsrRequest::from_payload(
            &json!({"video": "video", "resolution": "1080p"}),
            "upscale",
            &staged_silent,
        )
        .unwrap();
        let (silent_frames, silent_fps, silent_audio) =
            silent_req.video.decode_frames_and_audio().unwrap();
        let (silent_mp4, _, _) =
            mux_relayvsr_mp4(dir.path(), &silent_frames, silent_fps, silent_audio.as_ref())
                .unwrap();
        let silent_out_path = dir.path().join("verified_silent.mp4");
        fs::write(&silent_out_path, &silent_mp4).unwrap();
        let silent_probe = Mp4Reader::probe(&silent_out_path).unwrap();
        assert!(
            !silent_probe.has_audio,
            "relayvsr must remain silent when source video has no audio track"
        );
    }
}
