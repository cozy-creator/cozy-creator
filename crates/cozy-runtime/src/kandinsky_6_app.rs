//! Real prompt-conditioned Kandinsky 6.0 native 44.1 kHz Audio+Video handler (`#4315`).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Kandinsky6` execution to:
//! - Live `cozy-llama` IPC `Qwen2.5-VL-7B` `FinalNorm` (`hidden_states[-1][:, 129:]`, `[1, S, 3584]`)
//!   extraction via [`crate::llm_client::resolve_kandinsky6_qwen25vl_hidden_states_cached`]
//!   (reusing [`crate::llm_client::SharedLlmClientCache`]) or precomputed `.safetensors` override
//!   (refusing silent fallback!).
//! - In-process [`kandinsky_6::ClipTextEncoder`] (`CLIP ViT-L/14`, `pooler_output` `[1, 768]`)
//! - [`kandinsky_6::Kandinsky6Pipeline`] (`Kandinsky6Dit` with `StreamedBlocks` + `StepGraph`,
//!   `AutoencoderKLHunyuanVideo`, `MmaudioVae`, `MmaudioBigVganVocoder`, `MelConverter44k`)
//!   supporting T2AV, T2V, I2AV, FLF2AV, A2V lip-sync, and V2A foley across Lite 3B & Pro 29B
//!   (Base 50-step CFG & PiFlow 10-step CFG-free).
//! - Streaming BT.709 H.264 + 44.1 kHz AAC MP4 muxing via [`strassen_media::mux::Mp4StreamWriter`]
//!   and canonical `result.canonical` + `ResultRef` spooling.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "cuda")]
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use kandinsky_6::{
    KANDINSKY6_AUDIO_SAMPLE_RATE, KANDINSKY6_DEFAULT_FRAMES, KANDINSKY6_DEFAULT_HEIGHT,
    KANDINSKY6_DEFAULT_WIDTH, KANDINSKY6_FPS, KANDINSKY6_SPATIAL_STRIDE, Kandinsky6Mode,
    snap_video_frames,
};
use serde_json::{Value, json};
use strassen::adapter::QuantPolicy;
use strassen::models::ModelFamily;
use strassen::{Error, Result};
use strassen_media::mux::{Mp4AudioConfig, Mp4StreamWriter, Mp4StreamWriterConfig};
use tensorfs::sha256::hex_digest;

use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, SharedLlmClientCache,
    resolve_kandinsky6_qwen25vl_hidden_states_cached,
};
use crate::media_io::ImageInputSource;
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::WarmRunnerKey;

#[cfg(feature = "cuda")]
use crate::minimax_h3_app::resize_rgb8;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};
#[cfg(feature = "cuda")]
use kandinsky_6::{
    AutoencoderKLHunyuanVideo, ClipTextConfig, ClipTextEncoder, ClipTokenizer,
    HunyuanVideoVaeConfig, KANDINSKY6_DEFAULT_SHIFT, Kandinsky6ConditioningMedia,
    Kandinsky6Config, Kandinsky6Dit, Kandinsky6GenerateParams, Kandinsky6Pipeline,
    Kandinsky6TextConditioning, MelConverter44k, MmaudioBigVganVocoder, MmaudioVae,
    MmaudioVaeConfig, MmaudioVocoderConfig,
};
#[cfg(feature = "cuda")]
use strassen::v1::ctx::StepCtx;
#[cfg(feature = "cuda")]
use strassen::v1::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::v1::tensor::Tensor;
#[cfg(feature = "cuda")]
use strassen::v1::weights::WeightLoader;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

/// Minimum allowed duration (seconds) for Kandinsky 6.0 generation.
pub const KANDINSKY6_MIN_DURATION_SECS: f64 = 1.0;
/// Maximum allowed duration (seconds) for Kandinsky 6.0 generation.
pub const KANDINSKY6_MAX_DURATION_SECS: f64 = 10.0;

/// Validated Kandinsky 6.0 request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct Kandinsky6Request {
    pub prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub steps: Option<usize>,
    pub guidance_scale: Option<f32>,
    pub seed: u64,
    pub generate_audio: bool,
    pub first_frame: Option<ImageInputSource>,
    pub last_frame: Option<ImageInputSource>,
    pub audio_input: Option<PathBuf>,
    pub video_input: Option<PathBuf>,
    pub hidden_states_path: Option<PathBuf>,
    pub aspect_ratio: Option<String>,
}

fn resolve_media_path_field(
    val: &Value,
    inputs_map: &BTreeMap<String, PathBuf>,
    field_name: &str,
) -> std::result::Result<PathBuf, String> {
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(format!("`{field_name}` path cannot be empty"));
        }
        if let Some(mapped) = inputs_map.get(trimmed) {
            return Ok(mapped.clone());
        }
        return Ok(PathBuf::from(trimmed));
    }
    if let Some(obj) = val.as_object() {
        for key in ["path", "ref", "id", "input", "asset"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                if let Some(mapped) = inputs_map.get(s) {
                    return Ok(mapped.clone());
                }
                if !s.trim().is_empty() {
                    return Ok(PathBuf::from(s.trim()));
                }
            }
        }
    }
    Err(format!(
        "`{field_name}` must be a file path string or input asset reference"
    ))
}

/// Resolve Kandinsky 6.0 canvas dimensions from an optional aspect ratio pair (`16`-pixel aligned).
pub fn resolve_kandinsky6_dimensions(aspect: Option<(f64, f64)>) -> (u32, u32) {
    let Some((aw, ah)) = aspect else {
        return (KANDINSKY6_DEFAULT_WIDTH, KANDINSKY6_DEFAULT_HEIGHT);
    };
    if !aw.is_finite() || !ah.is_finite() || aw <= 0.0 || ah <= 0.0 {
        return (KANDINSKY6_DEFAULT_WIDTH, KANDINSKY6_DEFAULT_HEIGHT);
    }
    let area = f64::from(KANDINSKY6_DEFAULT_WIDTH) * f64::from(KANDINSKY6_DEFAULT_HEIGHT);
    let ratio = aw / ah;
    let raw_w = (area * ratio).sqrt();
    let raw_h = (area / ratio).sqrt();
    let align = KANDINSKY6_SPATIAL_STRIDE;
    let w = (((raw_w / f64::from(align)).round() as u32) * align).clamp(256, 2048);
    let h = (((raw_h / f64::from(align)).round() as u32) * align).clamp(256, 2048);
    (w, h)
}

impl Kandinsky6Request {
    /// Determine the active [`Kandinsky6Mode`] from supplied conditioning inputs and audio toggle.
    pub fn inferred_mode(&self) -> Kandinsky6Mode {
        if self.video_input.is_some() {
            Kandinsky6Mode::V2a
        } else if self.audio_input.is_some() {
            Kandinsky6Mode::A2v
        } else if self.first_frame.is_some() && self.last_frame.is_some() {
            Kandinsky6Mode::Flf2av
        } else if self.first_frame.is_some() {
            Kandinsky6Mode::I2av
        } else if self.generate_audio {
            Kandinsky6Mode::T2av
        } else {
            Kandinsky6Mode::T2v
        }
    }

    /// Parse and validate a Kandinsky 6.0 request payload.
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("Kandinsky 6.0 request payload must be a JSON object".into()),
        };

        let extracted_prompt = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
        let prompt = extracted_prompt.text;
        let negative_prompt = match obj.get("negative_prompt") {
            None | Some(Value::Null) => String::new(),
            Some(v) => crate::media_io::extract_prompt_value_text(v, "negative_prompt")?,
        };

        let aspect_ratio = match obj.get("aspect_ratio") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            Some(Value::String(_)) => None,
            Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\"".into()),
        };

        let (default_w, default_h) = if let Some(ref ar) = aspect_ratio {
            let (aw, ah) =
                strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| e.to_string())?;
            resolve_kandinsky6_dimensions(Some((aw, ah)))
        } else {
            resolve_kandinsky6_dimensions(None)
        };

        let width = match obj.get("width").filter(|v| !v.is_null()) {
            None => default_w,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`width` must be a positive integer".to_owned())?,
        };
        let height = match obj.get("height").filter(|v| !v.is_null()) {
            None => default_h,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`height` must be a positive integer".to_owned())?,
        };
        if width < KANDINSKY6_SPATIAL_STRIDE
            || height < KANDINSKY6_SPATIAL_STRIDE
            || width > 4096
            || height > 4096
        {
            return Err(format!(
                "Kandinsky 6.0 dimensions ({width}x{height}) must be within {}..=4096",
                KANDINSKY6_SPATIAL_STRIDE
            ));
        }
        if !width.is_multiple_of(KANDINSKY6_SPATIAL_STRIDE)
            || !height.is_multiple_of(KANDINSKY6_SPATIAL_STRIDE)
        {
            return Err(format!(
                "Kandinsky 6.0 dimensions ({width}x{height}) must be multiples of {}",
                KANDINSKY6_SPATIAL_STRIDE
            ));
        }

        let fps = match obj.get("fps").filter(|v| !v.is_null()) {
            None => KANDINSKY6_FPS,
            Some(v) => {
                let f = v
                    .as_f64()
                    .ok_or_else(|| "`fps` must be a positive number".to_owned())?;
                if !f.is_finite() || f <= 0.0 || f > 120.0 {
                    return Err(format!("`fps` ({f}) must be finite and in (0, 120]"));
                }
                f
            }
        };

        let num_frames = if let Some(nf_val) = obj.get("num_frames").filter(|v| !v.is_null()) {
            let nf = nf_val
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| (5..=245).contains(&n))
                .ok_or_else(|| "`num_frames` must be an integer in 5..=245".to_owned())?;
            snap_video_frames(nf)
        } else {
            let duration = match obj
                .get("duration")
                .or_else(|| obj.get("duration_s"))
                .filter(|v| !v.is_null())
            {
                None => return_default_duration(),
                Some(v) => {
                    let d = v
                        .as_f64()
                        .ok_or_else(|| "`duration` must be a number in seconds".to_owned())?;
                    if !d.is_finite()
                        || d < KANDINSKY6_MIN_DURATION_SECS
                        || d > KANDINSKY6_MAX_DURATION_SECS
                    {
                        return Err(format!(
                            "Kandinsky 6.0 `duration` ({d}s) must be within {}..={}s",
                            KANDINSKY6_MIN_DURATION_SECS, KANDINSKY6_MAX_DURATION_SECS
                        ));
                    }
                    d
                }
            };
            let raw_frames = (duration * fps).round().max(5.0) as u32;
            snap_video_frames(raw_frames)
        };

        let steps = match obj
            .get("steps")
            .or_else(|| obj.get("num_inference_steps"))
            .filter(|v| !v.is_null())
        {
            None => None,
            Some(v) => {
                let s = v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| (1..=200).contains(&n))
                    .ok_or_else(|| "`steps` must be an integer in 1..=200".to_owned())?;
                Some(s)
            }
        };

        let guidance_scale = match obj.get("guidance_scale").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let g = v
                    .as_f64()
                    .ok_or_else(|| "`guidance_scale` must be a finite number".to_owned())?;
                if !g.is_finite() || g < 0.0 || g > 30.0 {
                    return Err(format!("`guidance_scale` ({g}) must be in [0.0, 30.0]"));
                }
                Some(g as f32)
            }
        };

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };

        let generate_audio = obj
            .get("audio")
            .or_else(|| obj.get("decode_audio"))
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let first_frame = obj
            .get("first_frame")
            .or_else(|| obj.get("image"))
            .or_else(|| obj.get("init_image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "first_frame"))
            .transpose()?;

        let last_frame = obj
            .get("last_frame")
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "last_frame"))
            .transpose()?;

        let audio_input = obj
            .get("audio_input")
            .or_else(|| obj.get("audio_path"))
            .filter(|v| !v.is_null())
            .map(|v| resolve_media_path_field(v, inputs_map, "audio_input"))
            .transpose()?;

        let video_input = obj
            .get("video_input")
            .or_else(|| obj.get("video_path"))
            .filter(|v| !v.is_null())
            .map(|v| resolve_media_path_field(v, inputs_map, "video_input"))
            .transpose()?;

        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        Ok(Self {
            prompt,
            negative_prompt,
            width,
            height,
            num_frames,
            fps,
            steps,
            guidance_scale,
            seed,
            generate_audio,
            first_frame,
            last_frame,
            audio_input,
            video_input,
            hidden_states_path,
            aspect_ratio,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Some(ref mut src) = self.first_frame {
            src.resolve_inputs(inputs_map);
        }
        if let Some(ref mut src) = self.last_frame {
            src.resolve_inputs(inputs_map);
        }
        if let Some(ref mut path) = self.audio_input
            && let Some(key) = path.to_str()
            && let Some(mapped) = inputs_map.get(key)
        {
            *path = mapped.clone();
        }
        if let Some(ref mut path) = self.video_input
            && let Some(key) = path.to_str()
            && let Some(mapped) = inputs_map.get(key)
        {
            *path = mapped.clone();
        }
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(self.width));
        features.insert("height".into(), Value::from(self.height));
        features.insert("num_frames".into(), Value::from(self.num_frames));
        features.insert("fps".into(), Value::from(self.fps));
        features.insert("seed".into(), Value::from(self.seed));
        features.insert("audio".into(), Value::from(self.generate_audio));
        features.insert(
            "mode".into(),
            serde_json::to_value(self.inferred_mode()).unwrap_or(Value::String("t2av".into())),
        );
        if let Some(s) = self.steps {
            features.insert("steps".into(), Value::from(s));
        }
        features
    }
}

fn return_default_duration() -> f64 {
    f64::from(KANDINSKY6_DEFAULT_FRAMES - 1) / KANDINSKY6_FPS
}

/// Completed Kandinsky 6.0 output ready for spooling and `ResultRef` emission.
#[derive(Debug, Clone)]
pub struct Kandinsky6Output {
    pub mp4_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub has_audio: bool,
    pub audio_sample_rate: u32,
    pub seed: u64,
    pub prompt: String,
    pub cancelled: bool,
    pub peak_vram_bytes: u64,
}

/// Companion checkpoints resolved from `Load.models` for `ModelFamily::Kandinsky6`.
#[cfg(feature = "cuda")]
pub(crate) struct Kandinsky6Checkpoints {
    pub primary: Arc<Checkpoint>,
    pub video_vae: Option<Arc<Checkpoint>>,
    pub audio_vae: Option<Arc<Checkpoint>>,
    pub vocoder: Option<Arc<Checkpoint>>,
    pub clip: Option<Arc<Checkpoint>>,
    pub tokenizer_2: Option<Arc<Checkpoint>>,
}

/// Resolve Kandinsky 6.0 Qwen2.5-VL-7B `FinalNorm` hidden states via `cozy-llama` IPC (or
/// precomputed `.safetensors` override).
pub fn prepare_kandinsky6_qwen_conditioning_cached(
    prompt: &str,
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    resolve_kandinsky6_qwen25vl_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        prompt,
        expected_hidden_dim,
    )
}

/// Build the exact [`WarmRunnerKey`] for Kandinsky 6.0 (`transformer` + `vae` + `audio_vae` +
/// `vocoder` + `text_encoder_2` CLIP).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_kandinsky6_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    video_vae_sha256: &str,
    video_vae_comp: &str,
    audio_vae_tag: &str,
    vocoder_tag: &str,
    clip_tag: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Kandinsky6,
        device,
        vram_budget_bytes,
        primary_sha256,
        video_vae_sha256,
        quant_policy,
    )
    .with_companion("video_vae_comp", video_vae_comp)
    .with_companion("audio_vae", audio_vae_tag)
    .with_companion("vocoder", vocoder_tag)
    .with_companion("clip", clip_tag)
}

fn mux_kandinsky6_mp4(
    work_dir: &Path,
    width: u32,
    height: u32,
    fps: u32,
    num_frames: u32,
    rgb_all: &[u8],
    audio_mono_f32: Option<(&[f32], u32)>,
) -> Result<Vec<u8>> {
    let mp4_path = work_dir.join("kandinsky6_out.mp4");
    let mut cfg = Mp4StreamWriterConfig::new(&mp4_path, width, height).with_preset("ultrafast");
    cfg.fps = fps.max(1);
    cfg.audio = audio_mono_f32.map(|(_, sr)| Mp4AudioConfig {
        sample_rate: sr,
        channels: 2,
        bitrate_kbps: 192,
    });
    let mut writer =
        Mp4StreamWriter::start(cfg).map_err(|e| Error::Kernel(format!("MP4 mux start: {e}")))?;
    writer
        .push_rgb8_chunk(rgb_all, num_frames as usize)
        .map_err(|e| Error::Kernel(format!("MP4 mux video push: {e}")))?;
    if let Some((mono, _sr)) = audio_mono_f32 {
        writer
            .push_audio_stereo_f32(mono, mono)
            .map_err(|e| Error::Kernel(format!("MP4 mux 44.1 kHz audio push: {e}")))?;
    }
    let _summary = writer
        .finish()
        .map_err(|e| Error::Kernel(format!("MP4 mux finish: {e}")))?;
    let bytes = fs::read(&mp4_path)?;
    Ok(bytes)
}

/// Minimal pure-Rust RIFF/WAVE reader (PCM16 or IEEE float32, mono or stereo) resampled linearly
/// to 44.1 kHz mono F32 in `[-1.0, 1.0]` for A2V lip-sync conditioning.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub fn load_wav_mono_44k(path: &Path) -> Result<Vec<f32>> {
    let data = fs::read(path)?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(Error::Config(format!(
            "unsupported audio_input {}: expected RIFF/WAVE PCM16 or IEEE float32 WAV",
            path.display()
        )));
    }
    let mut offset = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut pcm_bytes: Option<&[u8]> = None;

    while offset + 8 <= data.len() {
        let id = &data[offset..offset + 4];
        let size = u32::from_le_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start.saturating_add(size).min(data.len());
        let chunk = &data[payload_start..payload_end];
        if id == b"fmt " && chunk.len() >= 16 {
            audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
        } else if id == b"data" {
            pcm_bytes = Some(chunk);
        }
        offset = payload_start.saturating_add(size + (size & 1));
    }

    let raw = pcm_bytes.ok_or_else(|| Error::Config("WAV file missing data chunk".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(Error::Config("WAV file missing valid fmt chunk".into()));
    }
    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frames = raw.len() / (2 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 2;
                    let s = i16::from_le_bytes([raw[i], raw[i + 1]]);
                    acc += f32::from(s) / 32768.0;
                }
                out.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
            out
        }
        (3, 32) => {
            let frames = raw.len() / (4 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 4;
                    let s = f32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]);
                    acc += s;
                }
                out.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
            out
        }
        _ => {
            return Err(Error::Config(format!(
                "unsupported WAV format={audio_format} bits={bits_per_sample} (expected PCM16 or float32)"
            )));
        }
    };

    if sample_rate == KANDINSKY6_AUDIO_SAMPLE_RATE || mono.is_empty() {
        return Ok(mono);
    }
    let ratio = f64::from(KANDINSKY6_AUDIO_SAMPLE_RATE) / f64::from(sample_rate);
    let out_len = ((mono.len() as f64) * ratio).round().max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = (i as f64) / ratio;
        let idx = (src.floor() as usize).min(mono.len() - 1);
        let next = (idx + 1).min(mono.len() - 1);
        let frac = (src - src.floor()) as f32;
        resampled.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    Ok(resampled)
}

#[cfg(feature = "cuda")]
fn rgb8_frames_to_5d_tensor(
    ctx: &StepCtx,
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
) -> Result<Tensor> {
    let t = frames.len();
    let w = width as usize;
    let h = height as usize;
    let hw = w * h;
    let thw = t * hw;
    let mut ncthw = vec![0.0f32; 3 * thw];
    for (ti, rgb) in frames.iter().enumerate() {
        for y in 0..h {
            for x in 0..w {
                let src = (y * w + x) * 3;
                let dst = ti * hw + y * w + x;
                ncthw[dst] = f32::from(rgb[src]) / 127.5 - 1.0;
                ncthw[thw + dst] = f32::from(rgb[src + 1]) / 127.5 - 1.0;
                ncthw[2 * thw + dst] = f32::from(rgb[src + 2]) / 127.5 - 1.0;
            }
        }
    }
    if ctx.engine().is_cuda() {
        ctx.from_host_f32_as_bf16(&ncthw, [1, 3, t, h, w])
    } else {
        ctx.from_host_f32(&ncthw, [1, 3, t, h, w])
    }
}

/// Resident GPU runner for `ModelFamily::Kandinsky6` cached across warm invokes.
#[cfg(feature = "cuda")]
pub(crate) struct WarmKandinsky6Runner {
    engine: Arc<Engine>,
    pipeline: Kandinsky6Pipeline,
    clip: Option<ClipTextEncoder>,
    clip_tokenizer: Option<ClipTokenizer>,
}

#[cfg(feature = "cuda")]
impl WarmKandinsky6Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }
}

#[cfg(feature = "cuda")]
fn load_mel_converter_from_checkpoint(ck: &Checkpoint, comp_name: &str) -> MelConverter44k {
    let parse_f32_le = |raw: &[u8]| -> Option<Vec<f32>> {
        if raw.len() % 4 != 0 {
            return None;
        }
        Some(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    };
    if let (Ok(win_raw), Ok(mel_raw)) = (
        ck.read(comp_name, "mel_converter.hann_window"),
        ck.read(comp_name, "mel_converter.mel_basis"),
    ) && let (Some(hann), Some(basis)) = (parse_f32_le(&win_raw), parse_f32_le(&mel_raw))
        && let Ok(conv) = MelConverter44k::from_buffers(hann, basis, 2048, 512, 128)
    {
        return conv;
    }
    MelConverter44k::analytical_44k()
}

#[cfg(feature = "cuda")]
fn load_clip_tokenizer_from_checkpoint(ck: &Checkpoint) -> Option<ClipTokenizer> {
    let comp = ck
        .header()
        .component("tokenizer_2")
        .or_else(|| ck.header().component("text_encoder_2"))?;
    let mut vocab_bytes: Option<Vec<u8>> = None;
    let mut merges_bytes: Option<Vec<u8>> = None;
    let mut tokenizer_json_bytes: Option<Vec<u8>> = None;
    for (key, _obj) in &comp.assets {
        if key.ends_with("tokenizer.json")
            && let Ok(b) = ck.asset(&comp.name, key)
        {
            tokenizer_json_bytes = Some(b);
        } else if key.ends_with("vocab.json")
            && let Ok(b) = ck.asset(&comp.name, key)
        {
            vocab_bytes = Some(b);
        } else if key.ends_with("merges.txt")
            && let Ok(b) = ck.asset(&comp.name, key)
        {
            merges_bytes = Some(b);
        }
    }
    if let Some(raw) = tokenizer_json_bytes
        && let Ok(tok) = ClipTokenizer::from_tokenizer_json(&raw)
    {
        return Some(tok);
    }
    ClipTokenizer::from_vocab_and_merges(&vocab_bytes?, &merges_bytes?).ok()
}

/// Live CUDA GPU execution for `ModelFamily::Kandinsky6`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_kandinsky6_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    req: &Kandinsky6Request,
    checkpoints: &Kandinsky6Checkpoints,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Kandinsky6Output> {
    let find_opt_comp = |opt_ck: Option<&Arc<Checkpoint>>, names: &[&str]| -> Option<(Arc<Checkpoint>, String)> {
        if let Some(ck) = opt_ck {
            for &name in names {
                if ck.header().component(name).is_some() {
                    return Some((Arc::clone(ck), name.to_owned()));
                }
            }
        }
        for &name in names {
            if checkpoints.primary.header().component(name).is_some() {
                return Some((Arc::clone(&checkpoints.primary), name.to_owned()));
            }
        }
        None
    };

    let (vvae_ck, vvae_name) = find_opt_comp(checkpoints.video_vae.as_ref(), &["vae", "video_vae"])
        .ok_or_else(|| {
            Error::Config(
                "Kandinsky 6.0 is missing required `vae` (HunyuanVideo 3D VAE) component in Load.models"
                    .into(),
            )
        })?;
    let avae_pair = find_opt_comp(checkpoints.audio_vae.as_ref(), &["audio_vae"]);
    let voc_pair = find_opt_comp(checkpoints.vocoder.as_ref(), &["vocoder"]);
    let clip_pair = find_opt_comp(checkpoints.clip.as_ref(), &["text_encoder_2", "clip"]);

    let audio_vae_tag = avae_pair
        .as_ref()
        .map(|(ck, n)| format!("{}:{n}", ck.id().sha256))
        .unwrap_or_else(|| "none".to_owned());
    let vocoder_tag = voc_pair
        .as_ref()
        .map(|(ck, n)| format!("{}:{n}", ck.id().sha256))
        .unwrap_or_else(|| "none".to_owned());
    let clip_tag = clip_pair
        .as_ref()
        .map(|(ck, n)| format!("{}:{n}", ck.id().sha256))
        .unwrap_or_else(|| "none".to_owned());

    let tok2_tag = checkpoints
        .tokenizer_2
        .as_ref()
        .map(|ck| ck.id().sha256.clone())
        .unwrap_or_else(|| "primary".to_owned());
    let quant_policy = QuantPolicy::auto();
    let warm_key = build_kandinsky6_warm_key(
        device,
        vram_budget_bytes,
        &checkpoints.primary.id().sha256,
        &vvae_ck.id().sha256,
        &vvae_name,
        &audio_vae_tag,
        &vocoder_tag,
        &format!("{clip_tag}|{tok2_tag}"),
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::Kandinsky6(runner)) => *runner,
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_vmm_streaming(true)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;

            let dit_comp = checkpoints
                .primary
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = Kandinsky6Config::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&checkpoints.primary),
                "transformer",
                quant_policy.clone(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let dit = Kandinsky6Dit::load(&dit_cfg, dit_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let vvae_comp = vvae_ck
                .component(&vvae_name)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let vvae_cfg = HunyuanVideoVaeConfig::from_component(vvae_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let vvae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                vvae_ck,
                &vvae_name,
                QuantPolicy::force_bf16(),
            )?;
            let video_vae = AutoencoderKLHunyuanVideo::load(&vvae_cfg, vvae_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let mut mel = MelConverter44k::analytical_44k();
            let audio_vae = if let Some((ck, name)) = avae_pair {
                let avae_comp = ck
                    .component(&name)
                    .map_err(|e| Error::Weights(e.to_string()))?;
                let avae_cfg =
                    MmaudioVaeConfig::from_component(avae_comp, dit_cfg.audio_vae_scaling_factor)
                        .map_err(|e| Error::Config(e.to_string()))?;
                mel = load_mel_converter_from_checkpoint(&ck, &name);
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    ck,
                    &name,
                    QuantPolicy::force_bf16(),
                )?;
                Some(
                    MmaudioVae::load(&avae_cfg, loader)
                        .map_err(|e| Error::Config(e.to_string()))?,
                )
            } else {
                None
            };

            let vocoder = if let Some((ck, name)) = voc_pair {
                let voc_comp = ck
                    .component(&name)
                    .map_err(|e| Error::Weights(e.to_string()))?;
                let voc_cfg = MmaudioVocoderConfig::from_component(voc_comp)
                    .map_err(|e| Error::Config(e.to_string()))?;
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    ck,
                    &name,
                    QuantPolicy::force_bf16(),
                )?;
                Some(
                    MmaudioBigVganVocoder::load(&voc_cfg, loader)
                        .map_err(|e| Error::Config(e.to_string()))?,
                )
            } else {
                None
            };

            let (clip, clip_tokenizer) = if let Some((ck, name)) = clip_pair {
                let tok = checkpoints
                    .tokenizer_2
                    .as_deref()
                    .and_then(load_clip_tokenizer_from_checkpoint)
                    .or_else(|| load_clip_tokenizer_from_checkpoint(&ck))
                    .or_else(|| load_clip_tokenizer_from_checkpoint(&checkpoints.primary));
                if tok.is_none() {
                    return Err(Error::Config(
                        "Kandinsky 6.0 CLIP `text_encoder_2` is loaded but `tokenizer_2` assets (`tokenizer.json` or `vocab.json` + `merges.txt`) are missing; refusing silent dummy token fallback"
                            .into(),
                    ));
                }
                let clip_comp = ck
                    .component(&name)
                    .map_err(|e| Error::Weights(e.to_string()))?;
                let clip_cfg = ClipTextConfig::from_component(clip_comp)
                    .map_err(|e| Error::Config(e.to_string()))?;
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    ck,
                    &name,
                    QuantPolicy::force_bf16(),
                )?;
                let enc = ClipTextEncoder::load(&clip_cfg, loader)
                    .map_err(|e| Error::Config(e.to_string()))?;
                (Some(enc), tok)
            } else {
                (None, None)
            };

            let pipeline =
                Kandinsky6Pipeline::new(dit, Some(video_vae), audio_vae, vocoder, Some(mel), true);
            WarmKandinsky6Runner {
                engine,
                pipeline,
                clip,
                clip_tokenizer,
            }
        }
    };

    // Register the active engine while held out of `warm_cache` so `ensure_vram_for_llm_load` and
    // `LlmClientCheckout::drop` account for its live VRAM across `cozy-llama` calls.
    let _incoming_engine_guard =
        llm_cache.map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&warm.engine)));

    let res = execute_kandinsky6_with_runner(
        request_id,
        req,
        &mut warm,
        llm_cfg,
        llm_cache,
        work_dir,
        cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::Kandinsky6(Box::new(warm)));
    }
    res
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn execute_kandinsky6_with_runner<W: Write + Send>(
    request_id: &str,
    req: &Kandinsky6Request,
    warm: &mut WarmKandinsky6Runner,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Kandinsky6Output> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(Kandinsky6Output {
            mp4_bytes: Vec::new(),
            width: req.width,
            height: req.height,
            num_frames: req.num_frames,
            fps: req.fps,
            has_audio: false,
            audio_sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
            seed: req.seed,
            prompt: req.prompt.clone(),
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    let cfg = warm.pipeline.dit.config().clone();
    let steps = req.steps.unwrap_or_else(|| cfg.variant.default_steps());
    let guidance_scale = req
        .guidance_scale
        .unwrap_or_else(|| cfg.variant.default_guidance());
    let mode = req.inferred_mode();

    let encode_t0 = Instant::now();
    let qwen_hs = prepare_kandinsky6_qwen_conditioning_cached(
        &req.prompt,
        cfg.in_text_dim,
        llm_cfg,
        llm_cache,
        req.hidden_states_path.as_deref(),
    )?;
    let neg_qwen_hs = if !cfg.is_piflow() && guidance_scale > 1.0 {
        Some(prepare_kandinsky6_qwen_conditioning_cached(
            &req.negative_prompt,
            cfg.in_text_dim,
            llm_cfg,
            llm_cache,
            None,
        )?)
    } else {
        None
    };

    let mut ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 256 * 1024 * 1024)?;

    let qwen_embeds = ctx.from_host_bf16(
        &qwen_hs.hidden_states_bf16,
        [1, qwen_hs.seq_len, qwen_hs.hidden_dim],
    )?;
    let attention_mask = qwen_hs
        .attention_mask
        .map(|m| vec![m.into_iter().map(|v| v != 0).collect::<Vec<bool>>()]);
    let (neg_qwen_embeds, neg_attention_mask) = match neg_qwen_hs {
        Some(nhs) => {
            let t = ctx.from_host_bf16(
                &nhs.hidden_states_bf16,
                [1, nhs.seq_len, nhs.hidden_dim],
            )?;
            let m = nhs
                .attention_mask
                .map(|mask| vec![mask.into_iter().map(|v| v != 0).collect::<Vec<bool>>()]);
            (Some(t), m)
        }
        None => (None, None),
    };

    let encode_clip = |text: &str, ctx: &StepCtx| -> Result<Tensor> {
        if let Some(ref clip) = warm.clip {
            let tok = warm.clip_tokenizer.as_ref().ok_or_else(|| {
                Error::Config(
                    "Kandinsky 6.0 CLIP `text_encoder_2` requires `tokenizer_2` assets; refusing silent dummy token fallback"
                        .into(),
                )
            })?;
            let (ids, eos_idx) = tok.encode(text);
            let (_last_hidden, pooled) = clip
                .forward(ctx, &[ids], Some(&[eos_idx]))
                .map_err(|e| Error::Kernel(e.to_string()))?;
            Ok(pooled)
        } else {
            ctx.from_host_f32(&vec![0.0f32; cfg.in_text_dim2], [1, cfg.in_text_dim2])
        }
    };
    let clip_pooled = encode_clip(&req.prompt, &ctx)?;
    let neg_clip_pooled = if neg_qwen_embeds.is_some() {
        Some(encode_clip(&req.negative_prompt, &ctx)?)
    } else {
        None
    };

    send_progress_frame(
        writer,
        request_id,
        "encoding",
        1,
        1,
        encode_t0.elapsed().as_secs_f64() * 1000.0,
        0,
    )?;

    let mut media = Kandinsky6ConditioningMedia::default();
    if let Some(ref ff) = req.first_frame {
        let (iw, ih, irgb) = ff.decode_rgb()?;
        let mut frames = vec![resize_rgb8(&irgb, iw, ih, req.width, req.height)];
        if let Some(ref lf) = req.last_frame {
            let (lw, lh, lrgb) = lf.decode_rgb()?;
            frames.push(resize_rgb8(&lrgb, lw, lh, req.width, req.height));
        }
        media.ref_images_rgb = Some(rgb8_frames_to_5d_tensor(&ctx, &frames, req.width, req.height)?);
    }
    if let Some(ref wav_path) = req.audio_input {
        media.ref_audio_waveform = Some(load_wav_mono_44k(wav_path)?);
    }
    if let Some(ref vid_path) = req.video_input {
        let decoded = strassen_media::mux::Mp4Reader::read_video_frames_rgb8(
            vid_path,
            0,
            Some(req.num_frames as usize),
        )
        .map_err(|e| {
            Error::Kernel(format!(
                "failed to decode Kandinsky 6.0 V2A `video_input` {}: {e}",
                vid_path.display()
            ))
        })?;
        if decoded.frame_count == 0 {
            return Err(Error::Config(format!(
                "Kandinsky 6.0 V2A `video_input` {} contained zero decodable frames",
                vid_path.display()
            )));
        }
        let snapped = snap_video_frames(decoded.frame_count as u32) as usize;
        let frame_bytes = (decoded.width as usize) * (decoded.height as usize) * 3;
        let mut frames = Vec::with_capacity(snapped);
        for i in 0..snapped {
            let src_idx = i.min(decoded.frame_count - 1);
            let src = &decoded.data[src_idx * frame_bytes..(src_idx + 1) * frame_bytes];
            frames.push(resize_rgb8(
                src,
                decoded.width,
                decoded.height,
                req.width,
                req.height,
            ));
        }
        media.ref_video_rgb = Some(rgb8_frames_to_5d_tensor(&ctx, &frames, req.width, req.height)?);
    }

    let text = Kandinsky6TextConditioning {
        qwen_embeds,
        clip_pooled,
        attention_mask,
        neg_qwen_embeds,
        neg_clip_pooled,
        neg_attention_mask,
    };
    let params = Kandinsky6GenerateParams {
        mode,
        width: req.width,
        height: req.height,
        num_frames: req.num_frames,
        fps: req.fps,
        steps,
        guidance_scale,
        shift: KANDINSKY6_DEFAULT_SHIFT,
        seed: req.seed,
        decode_video: true,
        decode_audio: req.generate_audio && mode != Kandinsky6Mode::T2v,
    };

    let gen_t0 = Instant::now();
    let mut step_io_err: Option<io::Error> = None;
    let out = warm
        .pipeline
        .generate(&mut ctx, &params, &text, &media, |step_idx, total| {
            if step_io_err.is_none()
                && !cancel_flag.load(Ordering::Acquire)
                && let Err(e) = send_progress_frame(
                    writer,
                    request_id,
                    "denoising",
                    step_idx as u64,
                    total as u64,
                    gen_t0.elapsed().as_secs_f64() * 1000.0,
                    step_idx as u64,
                )
            {
                step_io_err = Some(e);
            }
        })
        .map_err(|e| Error::Kernel(e.to_string()))?;
    if let Some(io_err) = step_io_err {
        return Err(Error::Io(io_err));
    }
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(Kandinsky6Output {
            mp4_bytes: Vec::new(),
            width: req.width,
            height: req.height,
            num_frames: req.num_frames,
            fps: req.fps,
            has_audio: false,
            audio_sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
            seed: req.seed,
            prompt: req.prompt.clone(),
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    let rgb_all = out
        .video_rgb8
        .ok_or_else(|| Error::Kernel("Kandinsky 6.0 pipeline produced no decoded RGB frames".into()))?;
    let peak_vram_bytes = warm.engine.mem_info().map_or(0, |(used, _)| used);
    let mux_t0 = Instant::now();
    let audio_tuple = out
        .audio_pcm_f32
        .as_deref()
        .map(|pcm| (pcm, out.audio_sample_rate));
    let has_audio = audio_tuple.is_some();
    let mp4_bytes = mux_kandinsky6_mp4(
        work_dir,
        out.video_width,
        out.video_height,
        req.fps.round() as u32,
        out.video_frames,
        &rgb_all,
        audio_tuple,
    )?;
    send_progress_frame(
        writer,
        request_id,
        "muxing",
        1,
        1,
        mux_t0.elapsed().as_secs_f64() * 1000.0,
        steps as u64 + 1,
    )?;

    Ok(Kandinsky6Output {
        mp4_bytes,
        width: out.video_width,
        height: out.video_height,
        num_frames: out.video_frames,
        fps: req.fps,
        has_audio,
        audio_sample_rate: out.audio_sample_rate,
        seed: req.seed,
        prompt: req.prompt.clone(),
        cancelled: false,
        peak_vram_bytes,
    })
}

/// Explicit opt-in CPU smoke/contract execution for `ServerConfig.cpu_smoke_mode` (never used in
/// production GPU mode).
pub fn run_kandinsky6_synthetic_pipeline<W: Write + Send>(
    request_id: &str,
    req: &Kandinsky6Request,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Kandinsky6Output> {
    let _hs = prepare_kandinsky6_qwen_conditioning_cached(
        &req.prompt,
        3584,
        llm_cfg,
        llm_cache,
        req.hidden_states_path.as_deref(),
    )?;

    let total_steps = req.steps.unwrap_or(10).max(1) as u64;
    for s in 1..=total_steps {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(Kandinsky6Output {
                mp4_bytes: Vec::new(),
                width: req.width,
                height: req.height,
                num_frames: req.num_frames,
                fps: req.fps,
                has_audio: false,
                audio_sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
                seed: req.seed,
                prompt: req.prompt.clone(),
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        send_progress_frame(writer, request_id, "denoising", s, total_steps, 0.2, s)?;
    }

    let smoke_w = req.width.clamp(64, 128) & !1;
    let smoke_h = req.height.clamp(64, 128) & !1;
    let smoke_frames = req.num_frames.clamp(5, 9);
    let mut rgb_all =
        vec![0u8; (smoke_frames as usize) * (smoke_w as usize) * (smoke_h as usize) * 3];
    for f in 0..(smoke_frames as usize) {
        let base = f * (smoke_w as usize) * (smoke_h as usize) * 3;
        let v = ((req.seed as usize + f * 29) % 256) as u8;
        for px in rgb_all[base..base + (smoke_w as usize) * (smoke_h as usize) * 3]
            .as_chunks_mut::<3>()
            .0
        {
            px[0] = v;
            px[1] = v.wrapping_add(48);
            px[2] = v.wrapping_add(112);
        }
    }
    let samples = ((f64::from(smoke_frames) / req.fps.max(1.0))
        * f64::from(KANDINSKY6_AUDIO_SAMPLE_RATE))
    .round()
    .max(1024.0) as usize;
    let mono = vec![0.0f32; samples];
    let want_audio = req.generate_audio && req.inferred_mode() != Kandinsky6Mode::T2v;
    let audio = want_audio.then_some((mono.as_slice(), KANDINSKY6_AUDIO_SAMPLE_RATE));

    let mp4_bytes = mux_kandinsky6_mp4(
        work_dir,
        smoke_w,
        smoke_h,
        req.fps.round() as u32,
        smoke_frames,
        &rgb_all,
        audio,
    )?;
    send_progress_frame(
        writer,
        request_id,
        "muxing",
        1,
        1,
        1.0,
        total_steps + 1,
    )?;

    Ok(Kandinsky6Output {
        mp4_bytes,
        width: smoke_w,
        height: smoke_h,
        num_frames: smoke_frames,
        fps: req.fps,
        has_audio: want_audio,
        audio_sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
        seed: req.seed,
        prompt: req.prompt.clone(),
        cancelled: false,
        peak_vram_bytes: 0,
    })
}

/// Write Kandinsky 6.0 MP4 artifact into `<spool>/video-0` and canonical `result.canonical`,
/// returning `(ResultRef, Vec<Output>)` matching Engine's wire contract.
pub fn write_kandinsky6_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    out: &Kandinsky6Output,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir_pub(&invoke.spool)?;
    let size_bytes = out.mp4_bytes.len() as u64;
    if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Kandinsky 6.0 MP4 bytes ({size_bytes}) exceed max_output_bytes ({})",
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

    let result_doc = json!({
        "video": {
            "asset_ref": asset_ref,
            "kind": "video",
            "media_type": "video/mp4",
            "width": out.width,
            "height": out.height,
            "num_frames": out.num_frames,
            "fps": out.fps,
            "has_audio": out.has_audio,
            "audio_sample_rate": out.audio_sample_rate,
            "digest": mp4_digest,
            "length": size_bytes,
            "seed": out.seed,
        },
        "model": variant_name,
        "width": out.width,
        "height": out.height,
        "fps": out.fps,
        "frame_count": out.num_frames,
        "seed": out.seed,
        "prompt": out.prompt,
        "has_audio": out.has_audio,
        "audio_sample_rate": out.audio_sample_rate,
    });
    let result_bytes = serde_json::to_vec(&result_doc)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    write_spool_file_checked_pub(&invoke.spool.join(RESULT_DOCUMENT), &result_bytes)?;
    let result_ref = ResultRef {
        digest: format!("sha256:{}", hex_digest(&result_bytes)),
        length: result_bytes.len() as u64,
    };
    Ok((result_ref, outputs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_client::LlmHiddenStateQuery;

    #[test]
    fn kandinsky6_request_parsing_modes_and_qwen25vl_query() {
        let empty = BTreeMap::new();
        let t2av = Kandinsky6Request::from_payload(
            &json!({
                "prompt": "rain falling on neon Tokyo street",
                "aspect_ratio": "16:9",
                "duration_s": 5.0,
                "seed": 77
            }),
            "generate",
            &empty,
        )
        .expect("valid T2AV request");
        assert_eq!(t2av.inferred_mode(), Kandinsky6Mode::T2av);
        assert_eq!(t2av.num_frames, 121);
        assert!(t2av.width.is_multiple_of(16));
        assert!(t2av.height.is_multiple_of(16));

        let t2v = Kandinsky6Request::from_payload(
            &json!({ "prompt": "silent clouds", "audio": false }),
            "generate",
            &empty,
        )
        .expect("valid T2V request");
        assert_eq!(t2v.inferred_mode(), Kandinsky6Mode::T2v);

        let a2v = Kandinsky6Request::from_payload(
            &json!({ "prompt": "person speaking", "audio_input": "/tmp/speech.wav" }),
            "generate",
            &empty,
        )
        .expect("valid A2V request");
        assert_eq!(a2v.inferred_mode(), Kandinsky6Mode::A2v);

        let v2a = Kandinsky6Request::from_payload(
            &json!({ "prompt": "footsteps on gravel", "video_input": "/tmp/clip.mp4" }),
            "generate",
            &empty,
        )
        .expect("valid V2A request");
        assert_eq!(v2a.inferred_mode(), Kandinsky6Mode::V2a);

        // Reject non-16-aligned dimensions.
        assert!(
            Kandinsky6Request::from_payload(
                &json!({ "prompt": "bad", "width": 500, "height": 480 }),
                "generate",
                &empty,
            )
            .is_err()
        );

        // Verify Qwen2.5-VL query preserves upstream prompt spelling and 129-token crop.
        let q = LlmHiddenStateQuery::kandinsky6_qwen25vl("a violin solo", Some(3584));
        assert!(q.prompt.contains("You are a promt engineer"));
        assert!(q.prompt.contains("scren content"));
        assert!(q.prompt.ends_with("a violin solo<|im_end|>"));
        assert_eq!(q.drop_idx, 129);
        assert_eq!(q.max_length, Some(1024 + 129));
        assert!(q.layers.is_empty());
        assert!(!q.include_final_norm);
        assert!(q.parse_special);
        assert!(!q.add_special_tokens);
    }
}
