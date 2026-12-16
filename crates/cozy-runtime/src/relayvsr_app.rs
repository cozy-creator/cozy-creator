//! Real `relayvsr` video super-resolution handler (`xs-238` Tier 2).
//!
//! Wires `cozy-runtime`'s `ModelFamily::RelayVsr` execution to:
//! - [`relayvsr::RelayVsrPipeline`] (`WanVSR` 834-tensor one-step distilled Wan2.2-TI2V-5B
//!   keyframe denoiser with baked `prompt_embeds` — NO `cozy-llama` needed — paired with
//!   `FlashVSR` 200-tensor 32M GQA streaming decoder).
//! - Streaming `1080p` / `1440p` / `2160p` RGB8 video super-resolution with optional `16:9`
//!   letterbox canvas, input MP4 frame decoding + MP4 H.264 muxing (`video-0`), and Engine
//!   spool custody (`result.canonical`).

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use strassen_media::mux::{
    DecodedAudioStereoF32, Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig,
};
use relayvsr::{
    AspectRatio, DEFAULT_WINDOW_SIZE, MAX_WINDOW_SIZE, MIN_WINDOW_SIZE, RelayVsrPipeline,
    Resolution, RgbFrame, UpscaleOptions, output_sizes,
};
use serde_json::{Value, json};
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use crate::dispatch::ModelFamily;
use strassen::{Error, Result};
use tensorfs::sha256::hex_digest;

use crate::llm_client::decode_base64;
use crate::minimax_h3_app::resize_rgb8;
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

#[cfg(feature = "cuda")]
use relayvsr::{
    FLASH_COMPONENT_NAME, FlashVsrConfig, RelayVsrConfig, WAN_COMPONENT_NAME, WanVsrConfig,
    looks_like_flash_vsr_component,
};
#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::tensor::DType;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

/// Video input source supporting Engine `Invoke.inputs` paths or inline RGB8 frames (for tests).
#[derive(Debug, Clone, PartialEq)]
pub enum VideoInputSource {
    Path(PathBuf),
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
        inputs_map: &BTreeMap<String, PathBuf>,
        field_name: &str,
    ) -> std::result::Result<Self, String> {
        if let Some(s) = val.as_str() {
            if s.trim().is_empty() {
                return Err(format!("`{field_name}` path must not be empty"));
            }
            let resolved = crate::media_io::resolve_media_input_path(
                Path::new(s),
                Some(inputs_map),
                None,
            );
            return Ok(Self::Path(resolved));
        }
        let obj = val
            .as_object()
            .ok_or_else(|| format!("`{field_name}` must be a path string or JSON object"))?;

        if let Some(arr) = obj.get("frames_rgb_base64").and_then(Value::as_array) {
            if arr.is_empty() {
                return Err(format!("`{field_name}.frames_rgb_base64` must not be empty"));
            }
            let width = obj
                .get("width")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("inline `{field_name}` requires positive `width`"))?;
            let height = obj
                .get("height")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("inline `{field_name}` requires positive `height`"))?;
            let fps = obj
                .get("fps")
                .and_then(Value::as_f64)
                .filter(|f| f.is_finite() && *f > 0.0)
                .unwrap_or(24.0);
            let expected = (width as usize) * (height as usize) * 3;
            let mut frames_rgb = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let b64 = item.as_str().ok_or_else(|| {
                    format!("`{field_name}.frames_rgb_base64[{idx}]` must be a base64 string")
                })?;
                let bytes = decode_base64(b64).map_err(|e| {
                    format!("invalid `{field_name}.frames_rgb_base64[{idx}]`: {e}")
                })?;
                if bytes.len() != expected {
                    return Err(format!(
                        "`{field_name}.frames_rgb_base64[{idx}]` bytes ({}) != {width}x{height}x3 ({expected})",
                        bytes.len()
                    ));
                }
                frames_rgb.push(bytes);
            }
            return Ok(Self::InlineFrames {
                width,
                height,
                fps,
                frames_rgb,
            });
        }

        let path_str = obj
            .get("path")
            .or_else(|| obj.get("asset_ref"))
            .or_else(|| obj.get("sha256"))
            .or_else(|| obj.get("digest"))
            .or_else(|| obj.get("file"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                format!(
                    "`{field_name}` object requires `path`, `asset_ref`, `sha256`, `digest`, `file`, or `frames_rgb_base64`"
                )
            })?;
        let resolved = crate::media_io::resolve_media_input_path(
            Path::new(path_str),
            Some(inputs_map),
            None,
        );
        Ok(Self::Path(resolved))
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Self::Path(p) = self {
            *p = crate::media_io::resolve_media_input_path(p, Some(inputs_map), None);
        }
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
            Self::Path(path) => {
                let resolved = crate::media_io::resolve_media_input_path(path, None, None);
                let probe = Mp4Reader::probe(&resolved).map_err(|e| {
                    Error::Config(format!("failed to probe relayvsr input {:?}: {e}", resolved))
                })?;
                let decoded = Mp4Reader::read_video_frames_rgb8(&resolved, 0, None).map_err(|e| {
                    Error::Config(format!("failed to decode relayvsr input {:?}: {e}", resolved))
                })?;
                let w = decoded.width as usize;
                let h = decoded.height as usize;
                let frame_bytes = w * h * 3;
                let mut frames = Vec::with_capacity(decoded.frame_count);
                for idx in 0..decoded.frame_count {
                    let start = idx * frame_bytes;
                    let slice = &decoded.data[start..start + frame_bytes];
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
                        Mp4Reader::read_audio_stereo_f32(&resolved, sr, None, None).map_err(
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
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let obj = payload
            .as_object()
            .ok_or_else(|| "relayvsr request payload must be a JSON object".to_owned())?;

        let vid_val = obj
            .get("video")
            .or_else(|| obj.get("input"))
            .filter(|v| !v.is_null())
            .ok_or_else(|| "relayvsr requires an input video (`video` or `input`)".to_owned())?;
        let video = VideoInputSource::from_json(vid_val, inputs_map, "video")?;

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

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        self.video.resolve_inputs(inputs_map);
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
pub fn execute_relayvsr_with_pipeline<W: Write>(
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
    let (mp4_bytes, width, height) = mux_relayvsr_mp4(work_dir, &up.frames, fps, src_audio.as_ref())?;
    let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(writer, request_id, "muxing", 2, 2, mux_ms, 2)?;
    let peak_vram_bytes = ctx.engine().mem_info().map_or(0, |(used, _)| used);

    Ok(RelayVsrOutput {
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
#[cfg(feature = "cuda")]
pub(crate) struct WarmRelayVsrRunner {
    pipeline: RelayVsrPipeline,
    ctx: Option<StepCtx>,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl WarmRelayVsrRunner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        if self.engine.is_cuda() {
            let _ = self.engine.sync_compute();
        }
        self.pipeline.clear_ephemera();
        self.ctx = None;
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }
}

/// Live CUDA GPU execution for `ModelFamily::RelayVsr`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_relayvsr_real_gpu_pipeline<W: Write>(
    request_id: &str,
    req: &RelayVsrRequest,
    primary_checkpoint: Arc<Checkpoint>,
    flash_vsr_checkpoint: Option<Arc<Checkpoint>>,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<RelayVsrOutput> {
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

    let (flash_ck, flash_comp_name) = if let Some(fck) = flash_vsr_checkpoint {
        let name = find_flash(&fck).ok_or_else(|| {
            Error::Config(
                "relayvsr flash binding does not contain a valid `flash` (FlashVSR) component"
                    .into(),
            )
        })?;
        (fck, name)
    } else if let Some(name) = find_flash(&primary_checkpoint) {
        (Arc::clone(&primary_checkpoint), name)
    } else {
        return Err(Error::Config(
            "relayvsr is missing required companion `flash` (FlashVSR) component in Load.models"
                .into(),
        ));
    };

    let quant_policy = QuantPolicy::auto();
    let warm_key = build_relayvsr_warm_key(
        device,
        vram_budget_bytes,
        &primary_checkpoint.id().sha256,
        &flash_ck.id().sha256,
        &flash_comp_name,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::RelayVsr(runner)) => *runner,
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;

            let wan_comp = primary_checkpoint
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

            let wan_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&primary_checkpoint),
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
            WarmRelayVsrRunner {
                pipeline,
                ctx: None,
                engine,
            }
        }
    };

    let ctx = match warm.ctx.as_mut() {
        Some(existing) => {
            existing.set_cancel(Arc::clone(&cancel_flag));
            existing.begin_step();
            existing
        }
        None => {
            let fresh = StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?
                .with_cancel(Arc::clone(&cancel_flag));
            warm.ctx.insert(fresh)
        }
    };
    let res = execute_relayvsr_with_pipeline(
        request_id,
        req,
        &mut warm.pipeline,
        ctx,
        work_dir,
        &cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::RelayVsr(Box::new(warm)));
    }
    res
}

/// Explicit opt-in CPU smoke/contract execution for `ServerConfig.cpu_smoke_mode` (never used in
/// production GPU mode).
pub fn run_relayvsr_synthetic_pipeline<W: Write>(
    request_id: &str,
    req: &RelayVsrRequest,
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
    let first = frames
        .first()
        .ok_or_else(|| Error::Config("relayvsr input video contains zero frames".into()))?;
    let (_fitted, _canvas) = output_sizes(first.width, first.height, req.resolution, req.aspect_ratio)?;

    // Keep CPU smoke fast and bounded (max 128px side, even for H.264 yuv420p).
    let out_w = ((first.width * 2).clamp(16, 128) & !1) as u32;
    let out_h = ((first.height * 2).clamp(16, 128) & !1) as u32;
    let mut up_frames = Vec::with_capacity(frames.len());
    for f in &frames {
        let resized = resize_rgb8(&f.rgb, f.width as u32, f.height as u32, out_w, out_h);
        up_frames.push(RgbFrame::new(out_w as usize, out_h as usize, resized)?);
    }
    send_progress_frame(writer, request_id, "upscaling", 1, 2, 0.5, 1)?;
    send_progress_frame(writer, request_id, "muxing", 1, 2, 0.0, 1)?;
    let (mp4_bytes, width, height) = mux_relayvsr_mp4(work_dir, &up_frames, fps, src_audio.as_ref())?;
    send_progress_frame(writer, request_id, "muxing", 2, 2, 0.5, 2)?;

    Ok(RelayVsrOutput {
        mp4_bytes,
        width,
        height,
        num_frames: up_frames.len() as u32,
        fps,
        keyframes_generated: 1,
        warnings: Vec::new(),
        seed: req.seed,
        cancelled: false,
        peak_vram_bytes: 0,
    })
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
    use crate::llm_client::encode_base64;

    #[test]
    fn relayvsr_request_validation_and_real_tiny_cpu_upscale() {
        let frame_rgb = vec![96u8; 8 * 8 * 3];
        let payload = json!({
            "video": {
                "width": 8,
                "height": 8,
                "fps": 24.0,
                "frames_rgb_base64": [encode_base64(&frame_rgb), encode_base64(&frame_rgb)],
            },
            "resolution": "1080p",
            "window_size": 4,
            "seed": 19,
        });
        let req = RelayVsrRequest::from_payload(&payload, "upscale", &BTreeMap::new()).unwrap();
        assert_eq!(req.resolution, Resolution::Hd1080p);
        assert_eq!(req.window_size, 4);
        assert_eq!(req.seed, 19);

        // Refuses missing video / out-of-range window_size / unknown resolution loudly.
        assert!(RelayVsrRequest::from_payload(&json!({}), "upscale", &BTreeMap::new()).is_err());
        assert!(
            RelayVsrRequest::from_payload(
                &json!({"video": "in.mp4", "resolution": "720p"}),
                "upscale",
                &BTreeMap::new()
            )
            .is_err()
        );
        assert!(
            RelayVsrRequest::from_payload(
                &json!({"video": "in.mp4", "window_size": 1}),
                "upscale",
                &BTreeMap::new()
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
        let mut sink = Vec::new();
        let out = run_relayvsr_synthetic_pipeline(
            "req-rvsr-1",
            &req,
            dir.path(),
            &AtomicBool::new(false),
            &mut sink,
        )
        .unwrap();
        assert!(!out.cancelled);
        assert_eq!(out.num_frames, 2);
        assert_eq!((out.width, out.height), (16, 16));
        assert!(out.mp4_bytes.len() > 32);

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
            &BTreeMap::new(),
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
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(r11.aspect_ratio, Some(AspectRatio::Custom(1, 1)));

        let r_pres = RelayVsrRequest::from_payload(
            &json!({"video": "in.mp4", "aspect_ratio": "preserve"}),
            "upscale",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(r_pres.aspect_ratio, None);

        // Huge finite ratio pairs normalize cleanly via `ratio` without u64 saturation.
        let r_huge = RelayVsrRequest::from_payload(
            &json!({"video": "in.mp4", "aspect_ratio": "1e20:2e20"}),
            "upscale",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(r_huge.aspect_ratio, Some(AspectRatio::Custom(1, 2)));

        assert!(
            RelayVsrRequest::from_payload(
                &json!({"video": "in.mp4", "aspect_ratio": "10:1"}),
                "upscale",
                &BTreeMap::new(),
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

        let av_req = RelayVsrRequest::from_payload(
            &json!({"video": src_av.to_string_lossy(), "resolution": "1080p"}),
            "upscale",
            &BTreeMap::new(),
        )
        .unwrap();
        let mut sink = Vec::new();
        let av_out = run_relayvsr_synthetic_pipeline(
            "req-rvsr-av",
            &av_req,
            dir.path(),
            &AtomicBool::new(false),
            &mut sink,
        )
        .unwrap();
        let av_out_path = dir.path().join("verified_av.mp4");
        fs::write(&av_out_path, &av_out.mp4_bytes).unwrap();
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

        let silent_req = RelayVsrRequest::from_payload(
            &json!({"video": src_silent.to_string_lossy(), "resolution": "1080p"}),
            "upscale",
            &BTreeMap::new(),
        )
        .unwrap();
        let silent_out = run_relayvsr_synthetic_pipeline(
            "req-rvsr-silent",
            &silent_req,
            dir.path(),
            &AtomicBool::new(false),
            &mut sink,
        )
        .unwrap();
        let silent_out_path = dir.path().join("verified_silent.mp4");
        fs::write(&silent_out_path, &silent_out.mp4_bytes).unwrap();
        let silent_probe = Mp4Reader::probe(&silent_out_path).unwrap();
        assert!(
            !silent_probe.has_audio,
            "relayvsr must remain silent when source video has no audio track"
        );
    }
}
