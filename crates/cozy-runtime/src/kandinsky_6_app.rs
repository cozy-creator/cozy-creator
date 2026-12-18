//! Real prompt-conditioned Kandinsky 6.0 native 44.1 kHz Audio+Video handler (`#4315`).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Kandinsky6` execution to:
//! - Live `cozy-llama` IPC `Qwen2.5-VL-7B` `FinalNorm` (`hidden_states[-1][:, 129:]`, `[1, S, 3584]`)
//!   extraction via [`crate::llm_client::resolve_hidden_states_cached`]
//!   (reusing [`crate::llm_client::SharedLlmClientCache`]) or precomputed `.safetensors` override
//!   (refusing silent fallback!).
//! - In-process [`kandinsky_6::ClipTextEncoder`] (`CLIP ViT-L/14`, `pooler_output` `[1, 768]`)
//! - [`kandinsky_6::Kandinsky6Pipeline`] (`Kandinsky6Dit` with `StreamedBlocks` + `StepGraph`,
//!   `AutoencoderKLHunyuanVideo`, `MmaudioVae`, `MmaudioBigVganVocoder`, `MelConverter44k`)
//!   supporting T2AV, T2V, I2AV, FLF2AV, A2V lip-sync, and V2A foley across Lite 3B & Pro 29B
//!   (Base 50-step CFG & PiFlow 10-step CFG-free).
//! - Streaming BT.709 H.264 + 44.1 kHz AAC MP4 muxing via [`strassen_media::mux::Mp4StreamWriter`]
//!   and canonical `result.canonical` + `ResultRef` spooling.

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
#[cfg(any(feature = "cuda", test))]
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "cuda")]
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use kandinsky_6::{
    KANDINSKY6_AUDIO_SAMPLE_RATE, KANDINSKY6_DEFAULT_FRAMES, KANDINSKY6_DEFAULT_HEIGHT,
    KANDINSKY6_DEFAULT_WIDTH, KANDINSKY6_FPS, KANDINSKY6_SPATIAL_STRIDE,
    KANDINSKY6_SR_DEFAULT_LQ_NOISE_SCALE, KANDINSKY6_SR_DEFAULT_MIN_OVERLAP,
    KANDINSKY6_SR_DEFAULT_SCALE, KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT, Kandinsky6ExpandMode,
    Kandinsky6Mode, format_kandinsky6_expand_prompt, looks_like_kandinsky6_sr_component,
    snap_video_frames,
};
#[cfg(feature = "cuda")]
use kandinsky_6::KANDINSKY6_SR_DEFAULT_STEPS;
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{LoraSet, QuantPolicy};
use strassen::engine::Engine;
use crate::dispatch::ModelFamily;
use strassen::{DenoiseGeometry, Error, Result};
use strassen_media::mux::{Mp4AudioConfig, Mp4StreamWriter, Mp4StreamWriterConfig};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, LlmRgbImage,
    SharedLlmClientCache, resolve_hidden_states_cached, resolve_kandinsky6_expanded_prompt,
};
use crate::media_io::{ImageInputSource, StagedFileRef, StagedInputError, StagedInputs};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::WarmRunnerKey;

#[cfg(feature = "cuda")]
use crate::ulysses_runtime::{FollowerDitRunner, UlyssesRuntime};
#[cfg(feature = "cuda")]
use crate::warm_cache::WarmAdapterKey;
#[cfg(feature = "cuda")]
use kandinsky_6::{
    AutoencoderKLHunyuanVideo, ClipTextConfig, ClipTextEncoder, ClipTokenizer,
    HunyuanVideoVaeConfig, KANDINSKY6_DEFAULT_SHIFT, Kandinsky6ConditioningMedia, Kandinsky6Config,
    Kandinsky6Dit, Kandinsky6GenerateParams, Kandinsky6Pipeline, Kandinsky6SRConfig,
    Kandinsky6SRLatentUpscalerBank, Kandinsky6SRLatentUpscalerConfig, Kandinsky6SRParams,
    Kandinsky6SRPipeline, Kandinsky6SRTransformer3DModel, Kandinsky6SRVAE, Kandinsky6SRVaeConfig,
    Kandinsky6TextConditioning, MelConverter44k, MmaudioBigVganVocoder, MmaudioVae,
    MmaudioVaeConfig, MmaudioVocoderConfig,
};
#[cfg(feature = "cuda")]
use strassen::ctx::StepCtx;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::tensor::Tensor;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

/// Minimum allowed duration (seconds) for Kandinsky 6.0 generation.
pub const KANDINSKY6_MIN_DURATION_SECS: f64 = 1.0;
/// Maximum allowed duration (seconds) for Kandinsky 6.0 generation.
pub const KANDINSKY6_MAX_DURATION_SECS: f64 = 10.0;
/// Hard cap on raw RGB8 input bytes decoded by Kandinsky 6.0 VSR (4 GiB, matching RelayVSR).
#[cfg(feature = "cuda")]
const KANDINSKY6_VSR_MAX_DECODE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Maximum input video duration (seconds) accepted by Kandinsky 6.0 VSR.
#[cfg(feature = "cuda")]
const KANDINSKY6_VSR_MAX_DURATION_SECS: f64 = 30.0;
/// Maximum input frame count accepted by Kandinsky 6.0 VSR (`30 s` at `24 fps`).
#[cfg(feature = "cuda")]
const KANDINSKY6_VSR_MAX_FRAMES: usize = 720;
/// Target peak host FP32 Hann-blend accumulator budget per streamed VSR temporal window (`2 GiB`).
#[cfg(feature = "cuda")]
const KANDINSKY6_VSR_TARGET_WINDOW_ACC_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Maximum frames per streamed VSR temporal window (`1 + 16 * 4 = 65` frames).
#[cfg(feature = "cuda")]
const KANDINSKY6_VSR_MAX_WINDOW_FRAMES: usize = 65;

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
    pub expand_prompts: bool,
    pub upscale: bool,
    pub resolution_scale: f64,
    pub lq_noise_scale: f64,
    pub min_overlap: f64,
    pub first_frame: Option<ImageInputSource>,
    pub last_frame: Option<ImageInputSource>,
    pub audio_input: Option<StagedFileRef>,
    pub video_input: Option<StagedFileRef>,
    pub aspect_ratio: Option<String>,
    pub explicit_dimensions: bool,
    pub warnings: Vec<String>,
}

/// Resolve Kandinsky 6.0 canvas dimensions from an optional aspect ratio pair or first-frame
/// dimensions (`16`-pixel aligned) via [`strassen_media::fit::video_canvas`] (`cr-357`).
pub fn resolve_kandinsky6_canvas(
    aspect: Option<(f64, f64)>,
    first_frame: Option<(u32, u32)>,
) -> (u32, u32) {
    let rule = strassen_media::fit::VideoCanvasRule::new(
        strassen_media::fit::SizeRule::new(KANDINSKY6_SPATIAL_STRIDE, 256, 2048),
        KANDINSKY6_DEFAULT_WIDTH,
        KANDINSKY6_DEFAULT_HEIGHT,
    );
    strassen_media::fit::video_canvas(rule, aspect, first_frame)
}
/// Resolve Kandinsky 6.0 canvas dimensions from an optional aspect ratio pair (`16`-pixel aligned).
pub fn resolve_kandinsky6_dimensions(aspect: Option<(f64, f64)>) -> (u32, u32) {
    resolve_kandinsky6_canvas(aspect, None)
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
        entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("Kandinsky 6.0 request payload must be a JSON object".into()),
        };

        let extracted_prompt = crate::media_io::extract_prompt_and_references(obj, staged)?;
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

        let first_frame = obj
            .get("first_frame")
            .or_else(|| obj.get("image"))
            .or_else(|| obj.get("init_image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged, "first_frame"))
            .transpose()?;
        let first_frame_wh = first_frame.as_ref().and_then(ImageInputSource::probe_dimensions);

        let (default_w, default_h) = if let Some(ref ar) = aspect_ratio {
            let (aw, ah) =
                strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| e.to_string())?;
            resolve_kandinsky6_canvas(Some((aw, ah)), first_frame_wh)
        } else {
            resolve_kandinsky6_canvas(None, first_frame_wh)
        };

        let explicit_w = match obj.get("width").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let n = v
                    .as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`width` must be a positive integer".to_owned())?;
                Some(n)
            }
        };
        let explicit_h = match obj.get("height").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let n = v
                    .as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`height` must be a positive integer".to_owned())?;
                Some(n)
            }
        };
        let explicit_dimensions =
            explicit_w.is_some() || explicit_h.is_some() || aspect_ratio.is_some();
        let mut warnings = Vec::new();
        let (width, height) = if explicit_w.is_some() || explicit_h.is_some() {
            let rule = strassen_media::fit::SizeRule::new(
                KANDINSKY6_SPATIAL_STRIDE,
                KANDINSKY6_SPATIAL_STRIDE,
                4096,
            );
            let (w, h, warn) = rule.snap_explicit_size(
                explicit_w.unwrap_or(u64::from(default_w)),
                explicit_h.unwrap_or(u64::from(default_h)),
            );
            if let Some(msg) = warn {
                tracing::warn!(model = "kandinsky-6", "{msg}");
                warnings.push(msg);
            }
            (w, h)
        } else {
            (default_w, default_h)
        };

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

        let expand_prompts = match obj
            .get("expand_prompts")
            .or_else(|| obj.get("prompt_upsampling"))
        {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err("`expand_prompts` must be a boolean".into()),
        };

        let upscale = entrypoint.to_ascii_lowercase().contains("upscale")
            || match obj.get("upscale") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => return Err("`upscale` must be a boolean".into()),
            };

        let resolution_scale = match obj
            .get("resolution_scale")
            .or_else(|| obj.get("scale"))
            .filter(|v| !v.is_null())
        {
            None => KANDINSKY6_SR_DEFAULT_SCALE,
            Some(v) => {
                let s = v
                    .as_f64()
                    .ok_or_else(|| "`resolution_scale` must be 2, 2.25, or 4".to_owned())?;
                if (s - 2.0).abs() >= 1e-6
                    && (s - 2.25).abs() >= 1e-6
                    && (s - 4.0).abs() >= 1e-6
                {
                    return Err(format!(
                        "Kandinsky 6.0 VSR `resolution_scale` ({s}) must be 2, 2.25, or 4"
                    ));
                }
                s
            }
        };

        let lq_noise_scale = match obj.get("lq_noise_scale").filter(|v| !v.is_null()) {
            None => KANDINSKY6_SR_DEFAULT_LQ_NOISE_SCALE,
            Some(v) => {
                let s = v
                    .as_f64()
                    .ok_or_else(|| "`lq_noise_scale` must be a finite number in (0, 1]".to_owned())?;
                if !s.is_finite() || s <= 0.0 || s > 1.0 {
                    return Err(format!("`lq_noise_scale` ({s}) must be in (0, 1]"));
                }
                s
            }
        };

        let min_overlap = match obj.get("min_overlap").filter(|v| !v.is_null()) {
            None => KANDINSKY6_SR_DEFAULT_MIN_OVERLAP,
            Some(v) => {
                let m = v
                    .as_f64()
                    .ok_or_else(|| "`min_overlap` must be a finite number in [0, 1)".to_owned())?;
                if !m.is_finite() || !(0.0..1.0).contains(&m) {
                    return Err(format!("`min_overlap` ({m}) must be in [0, 1)"));
                }
                m
            }
        };

        let last_frame = obj
            .get("last_frame")
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged, "last_frame"))
            .transpose()?;

        let audio_input = obj
            .get("audio_input")
            .filter(|v| !v.is_null())
            .map(|v| StagedFileRef::from_json(v, staged, "audio_input"))
            .transpose()?;

        let video_input = obj
            .get("video_input")
            .or_else(|| obj.get("video"))
            .filter(|v| !v.is_null())
            .map(|v| StagedFileRef::from_json(v, staged, "video_input"))
            .transpose()?;

        if upscale && video_input.is_none() {
            return Err(
                "Kandinsky 6.0 VSR `upscale` requires a `video` (or `video_input`) staged input"
                    .into(),
            );
        }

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
            expand_prompts,
            upscale,
            resolution_scale,
            lq_noise_scale,
            min_overlap,
            first_frame,
            last_frame,
            audio_input,
            video_input,
            aspect_ratio,
            explicit_dimensions,
            warnings,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        if let Some(ref mut src) = self.first_frame {
            src.resolve_inputs(staged)?;
            if !self.explicit_dimensions
                && let Some(wh) = src.probe_dimensions()
            {
                let (w, h) = resolve_kandinsky6_canvas(None, Some(wh));
                self.width = w;
                self.height = h;
            }
        }
        if let Some(ref mut src) = self.last_frame {
            src.resolve_inputs(staged)?;
        }
        if let Some(ref mut audio) = self.audio_input {
            audio.resolve(staged)?;
        }
        if let Some(ref mut video) = self.video_input {
            video.resolve(staged)?;
        }
        Ok(())
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(self.width));
        features.insert("height".into(), Value::from(self.height));
        features.insert("num_frames".into(), Value::from(self.num_frames));
        features.insert("fps".into(), Value::from(self.fps));
        features.insert("seed".into(), Value::from(self.seed));
        features.insert("audio".into(), Value::from(self.generate_audio));
        features.insert("expand_prompts".into(), Value::from(self.expand_prompts));
        features.insert("upscale".into(), Value::from(self.upscale));
        if self.upscale {
            features.insert("resolution_scale".into(), Value::from(self.resolution_scale));
        }
        features.insert(
            "mode".into(),
            if self.upscale {
                Value::String("vsr".into())
            } else {
                serde_json::to_value(self.inferred_mode()).unwrap_or(Value::String("t2av".into()))
            },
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
pub(crate) struct Kandinsky6Checkpoints {
    pub primary: Arc<Checkpoint>,
    pub video_vae: Option<Arc<Checkpoint>>,
    pub audio_vae: Option<Arc<Checkpoint>>,
    pub vocoder: Option<Arc<Checkpoint>>,
    pub clip: Option<Arc<Checkpoint>>,
    pub tokenizer_2: Option<Arc<Checkpoint>>,
    pub latent_upscaler: Option<Arc<Checkpoint>>,
}

fn resolve_kandinsky6_checkpoints_from_binding(bind: &AppBinding<'_>) -> Kandinsky6Checkpoints {
    let clip = bind
        .active_slots()
        .find(|(_, ck)| {
            ck.header().component("text_encoder_2").is_some()
                || ck.header().component("clip").is_some()
        })
        .map(|(_, ck)| Arc::clone(ck));
    let tokenizer_2 = bind
        .active_slots()
        .find(|(_, ck)| ck.header().component("tokenizer_2").is_some())
        .map(|(_, ck)| Arc::clone(ck));
    let latent_upscaler = if bind.is_slot_leaf_unbound("latent_upscaler")
        || bind.is_slot_leaf_unbound("latent_upsampler")
    {
        None
    } else {
        bind.latent_upsampler_checkpoint.clone().or_else(|| {
            bind.active_slots()
                .find(|(_, ck)| {
                    ck.header()
                        .component(KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT)
                        .is_some()
                })
                .map(|(_, ck)| Arc::clone(ck))
        })
    };
    Kandinsky6Checkpoints {
        primary: Arc::clone(&bind.primary_checkpoint),
        video_vae: bind.vae_checkpoint.clone(),
        audio_vae: bind.audio_vae_checkpoint.clone(),
        vocoder: bind.vocoder_checkpoint.clone(),
        clip,
        tokenizer_2,
        latent_upscaler,
    }
}

fn find_kandinsky6_opt_comp(
    primary: &Arc<Checkpoint>,
    opt_ck: Option<&Arc<Checkpoint>>,
    names: &[&str],
) -> Option<(Arc<Checkpoint>, String)> {
    if let Some(ck) = opt_ck {
        for &name in names {
            if ck.header().component(name).is_some() {
                return Some((Arc::clone(ck), name.to_owned()));
            }
        }
    }
    for &name in names {
        if primary.header().component(name).is_some() {
            return Some((Arc::clone(primary), name.to_owned()));
        }
    }
    None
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
    resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        &LlmHiddenStateQuery::kandinsky6_qwen25vl(prompt, Some(expected_hidden_dim)),
        "Kandinsky 6.0 Qwen2.5-VL hidden states",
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
    audio_stereo_f32: Option<(&[f32], &[f32], u32)>,
) -> Result<Vec<u8>> {
    let mp4_path = work_dir.join("kandinsky6_out.mp4");
    let mut cfg = Mp4StreamWriterConfig::new(&mp4_path, width, height).with_preset("ultrafast");
    cfg.fps = fps.max(1);
    cfg.audio = audio_stereo_f32.map(|(_, _, sr)| Mp4AudioConfig {
        sample_rate: sr,
        channels: 2,
        bitrate_kbps: 192,
    });
    let mut writer =
        Mp4StreamWriter::start(cfg).map_err(|e| Error::Kernel(format!("MP4 mux start: {e}")))?;
    writer
        .push_rgb8_chunk(rgb_all, num_frames as usize)
        .map_err(|e| Error::Kernel(format!("MP4 mux video push: {e}")))?;
    if let Some((left, right, _sr)) = audio_stereo_f32 {
        writer
            .push_audio_stereo_f32(left, right)
            .map_err(|e| Error::Kernel(format!("MP4 mux audio push: {e}")))?;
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

#[cfg(feature = "cuda")]
fn packed_rgb8_to_5d_tensor(
    ctx: &StepCtx,
    packed_rgb: &[u8],
    frame_count: usize,
    snapped_frames: usize,
    width: u32,
    height: u32,
) -> Result<Tensor> {
    let w = width as usize;
    let h = height as usize;
    let hw = w
        .checked_mul(h)
        .ok_or_else(|| Error::Config("VSR frame spatial size overflow".into()))?;
    let frame_bytes = hw
        .checked_mul(3)
        .ok_or_else(|| Error::Config("VSR RGB8 frame byte size overflow".into()))?;
    let thw = snapped_frames
        .checked_mul(hw)
        .ok_or_else(|| Error::Config("VSR temporal tensor size overflow".into()))?;
    let total_elems = thw
        .checked_mul(3)
        .ok_or_else(|| Error::Config("VSR tensor element count overflow".into()))?;
    let mut ncthw = vec![0.0f32; total_elems];
    for ti in 0..snapped_frames {
        let src_idx = ti.min(frame_count.saturating_sub(1));
        let rgb = &packed_rgb[src_idx * frame_bytes..(src_idx + 1) * frame_bytes];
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
        ctx.from_host_f32_as_bf16(&ncthw, [1, 3, snapped_frames, h, w])
    } else {
        ctx.from_host_f32(&ncthw, [1, 3, snapped_frames, h, w])
    }
}

/// Expand a Kandinsky 6.0 prompt using the already-loaded `Qwen2.5-VL-7B` text encoder via
/// `cozy-llama` IPC (`kandinskylab/kandinsky-6` `beautifier_qwen25.py` verbatim templates).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn maybe_expand_kandinsky6_prompt<W: Write + Send + ?Sized>(
    request_id: &str,
    req: &Kandinsky6Request,
    mode: Kandinsky6Mode,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    writer: &mut W,
) -> Result<String> {
    if !req.expand_prompts || req.prompt.trim().is_empty() {
        return Ok(req.prompt.clone());
    }
    let t0 = std::time::Instant::now();
    let (expand_mode, images) = if let Some(ref ff) = req.first_frame {
        let (width, height, rgb) = ff.decode_rgb()?;
        (
            Kandinsky6ExpandMode::I2va,
            vec![LlmRgbImage::new(width, height, rgb)?],
        )
    } else if req.generate_audio && mode != Kandinsky6Mode::T2v {
        (Kandinsky6ExpandMode::T2va, Vec::new())
    } else {
        (Kandinsky6ExpandMode::T2v, Vec::new())
    };
    let chat_prompt = format_kandinsky6_expand_prompt(&req.prompt, expand_mode, !images.is_empty());
    let expanded = match resolve_kandinsky6_expanded_prompt(
        llm_cfg,
        llm_cache,
        &chat_prompt,
        &images,
        req.seed,
    ) {
        Ok(Some(text)) if !text.trim().is_empty() => text,
        Ok(_) => {
            tracing::warn!(
                "kandinsky-6 expand_prompts returned empty caption; rendering prompt as written"
            );
            req.prompt.clone()
        }
        Err(Error::Cancelled) => return Err(Error::Cancelled),
        Err(err) => {
            tracing::warn!(
                "kandinsky-6 expand_prompts failed ({err}); rendering prompt as written"
            );
            req.prompt.clone()
        }
    };
    send_progress_frame(
        writer,
        request_id,
        "expanding prompt",
        1,
        1,
        t0.elapsed().as_secs_f64() * 1000.0,
        0,
    )?;
    Ok(expanded)
}

#[cfg(feature = "cuda")]
enum Kandinsky6WarmInner {
    Ti2va {
        pipeline: Kandinsky6Pipeline,
        clip: Option<ClipTextEncoder>,
        clip_tokenizer: Option<ClipTokenizer>,
        active_adapters: Vec<WarmAdapterKey>,
    },
    Sr {
        pipeline: Kandinsky6SRPipeline,
    },
}

/// Resident GPU runner for `ModelFamily::Kandinsky6` (both TI2VA generation and VSR 2.0
/// super-resolution) cached across warm invokes.
pub struct WarmKandinsky6Runner {
    #[cfg(feature = "cuda")]
    engine: Arc<Engine>,
    #[cfg(feature = "cuda")]
    inner: Kandinsky6WarmInner,
}

impl Runner for WarmKandinsky6Runner {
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

    fn set_loras(&mut self, set: Option<Arc<LoraSet>>) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            if let Kandinsky6WarmInner::Ti2va {
                ref mut pipeline, ..
            } = self.inner
            {
                pipeline.set_loras(set.unwrap_or_else(LoraSet::empty_arc));
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = set;
        }
        Ok(())
    }

    fn release_ephemera(&mut self) {
        #[cfg(feature = "cuda")]
        {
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

#[cfg(feature = "cuda")]
fn build_kandinsky6_follower_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Kandinsky6,
        device,
        vram_budget_bytes,
        primary_sha256,
        "dit-only",
        quant_policy,
    )
}

#[cfg(feature = "cuda")]
fn kandinsky6_err_to_strassen(err: kandinsky_6::Kandinsky6Error) -> Error {
    match err {
        kandinsky_6::Kandinsky6Error::Strassen(e) => e,
        kandinsky_6::Kandinsky6Error::Config(m) => Error::Config(m),
        other => Error::Kernel(other.to_string()),
    }
}

#[cfg(feature = "cuda")]
struct Kandinsky6UlyssesFollowerSpec {
    target_devices: Vec<i32>,
    ulysses_runtime: Arc<UlyssesRuntime>,
    primary_checkpoint: Arc<Checkpoint>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: PathBuf,
    quant_policy: QuantPolicy,
}

/// Execute Kandinsky 6.0 VSR 2.0 upscale against an already-leased [`WarmKandinsky6Runner`],
/// preserving the source video's original stereo audio track cleanly in the upscaled MP4.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn execute_kandinsky6_sr_with_runner<W: Write + Send + ?Sized>(
    request_id: &str,
    req: &Kandinsky6Request,
    warm: &mut WarmKandinsky6Runner,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Kandinsky6Output> {
    let vid_path = req
        .video_input
        .as_ref()
        .ok_or_else(|| {
            Error::Config(
                "Kandinsky 6.0 VSR `upscale` requires a `video` (or `video_input`) staged input"
                    .into(),
            )
        })?
        .staged_path()?;

    let probe = strassen_media::mux::Mp4Reader::probe(vid_path).map_err(|e| {
        Error::Kernel(format!(
            "failed to probe Kandinsky 6.0 VSR input video {}: {e}",
            vid_path.display()
        ))
    })?;
    if probe.width == 0 || probe.height == 0 {
        return Err(Error::Config(format!(
            "Kandinsky 6.0 VSR input video {} has invalid dimensions {}x{}",
            vid_path.display(),
            probe.width,
            probe.height
        )));
    }
    if let Some(dur) = probe.duration_secs
        && dur.is_finite()
        && dur > KANDINSKY6_VSR_MAX_DURATION_SECS + 0.5
    {
        return Err(Error::Config(format!(
            "Kandinsky 6.0 VSR input video duration ({dur:.1}s) exceeds maximum supported {KANDINSKY6_VSR_MAX_DURATION_SECS:.0}s"
        )));
    }
    let frame_bytes = u64::from(probe.width)
        .checked_mul(u64::from(probe.height))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::Config("Kandinsky 6.0 VSR input frame size overflow".into()))?;
    let max_frames_by_bytes =
        usize::try_from(KANDINSKY6_VSR_MAX_DECODE_BYTES / frame_bytes).unwrap_or(usize::MAX);
    let max_allowed_frames = KANDINSKY6_VSR_MAX_FRAMES.min(max_frames_by_bytes);
    if max_allowed_frames == 0 {
        return Err(Error::Config(format!(
            "image_too_large: Kandinsky 6.0 VSR input frame ({}x{}) exceeds bounded decode limit of {KANDINSKY6_VSR_MAX_DECODE_BYTES} bytes",
            probe.width, probe.height
        )));
    }
    if let Some(fc) = probe.frame_count {
        let fc_usize = usize::try_from(fc).unwrap_or(usize::MAX);
        if fc_usize > KANDINSKY6_VSR_MAX_FRAMES {
            return Err(Error::Config(format!(
                "Kandinsky 6.0 VSR input video has {fc} frames, exceeding maximum supported {KANDINSKY6_VSR_MAX_FRAMES} frames ({KANDINSKY6_VSR_MAX_DURATION_SECS:.0}s)"
            )));
        }
        let total_decode_bytes = fc.saturating_mul(frame_bytes);
        if total_decode_bytes > KANDINSKY6_VSR_MAX_DECODE_BYTES {
            return Err(Error::Config(format!(
                "image_too_large: Kandinsky 6.0 VSR input decode ({total_decode_bytes} bytes) exceeds bounded limit of {KANDINSKY6_VSR_MAX_DECODE_BYTES} bytes"
            )));
        }
    }

    // Validate output scale/dimensions and choose a bounded temporal decode window before
    // decoding any video frames so high-resolution / 4× clips cannot OOM-abort the process.
    let snap = kandinsky_6::KANDINSKY6_SR_VAE_SPATIAL_STRIDE as usize;
    let t_stride = kandinsky_6::KANDINSKY6_SR_VAE_TEMPORAL_STRIDE as usize;
    let (_tiling_scale, _work_h, _work_w, est_out_h, est_out_w) =
        kandinsky_6::resolve_sr_output_geometry(
            probe.width as usize,
            probe.height as usize,
            req.resolution_scale,
            snap,
        )
        .map_err(|e| Error::Config(e.to_string()))?;
    let out_frame_acc_bytes = est_out_w
        .checked_mul(est_out_h)
        .and_then(|v| v.checked_mul(3))
        .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| {
            Error::Config("Kandinsky 6.0 VSR output frame accumulator size overflow".into())
        })?;
    if out_frame_acc_bytes == 0
        || out_frame_acc_bytes > kandinsky_6::KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES
    {
        return Err(Error::Config(format!(
            "Kandinsky 6.0 VSR output frame ({est_out_w}x{est_out_h}, {out_frame_acc_bytes} B f32) exceeds bounded window limit of {} bytes",
            kandinsky_6::KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES
        )));
    }
    let max_frames_for_window =
        (KANDINSKY6_VSR_TARGET_WINDOW_ACC_BYTES / out_frame_acc_bytes).max(1);
    let window_frames = if max_frames_for_window >= 1 + t_stride {
        (1 + ((max_frames_for_window - 1) / t_stride) * t_stride)
            .min(KANDINSKY6_VSR_MAX_WINDOW_FRAMES)
    } else {
        1
    };

    let fps = if probe.fps().is_finite() && probe.fps() > 0.0 {
        probe.fps()
    } else {
        req.fps
    };
    let audio_sr = probe
        .audio_sample_rate
        .unwrap_or(KANDINSKY6_AUDIO_SAMPLE_RATE);
    let preserved_audio = if probe.has_audio {
        let aud = strassen_media::mux::Mp4Reader::read_audio_stereo_f32(
            vid_path,
            audio_sr,
            None,
            None,
        )
        .map_err(|e| {
            Error::Kernel(format!(
                "failed to extract original audio from {}: {e}",
                vid_path.display()
            ))
        })?;
        if aud.left.is_empty() || aud.right.is_empty() {
            None
        } else {
            Some(aud)
        }
    } else {
        None
    };

    let mut ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 256 * 1024 * 1024)?
        .with_cancel(Arc::clone(&cancel_flag));
    let steps = req.steps.unwrap_or(KANDINSKY6_SR_DEFAULT_STEPS);

    let sr_t0 = Instant::now();
    let mut step_io_err: Option<io::Error> = None;
    let Kandinsky6WarmInner::Sr { ref mut pipeline } = warm.inner else {
        return Err(Error::Config(
            "internal error: expected Kandinsky 6.0 VSR warm runner".into(),
        ));
    };

    let mp4_path = work_dir.join("kandinsky6_out.mp4");
    let mut mp4_writer: Option<Mp4StreamWriter> = None;
    let mut out_width = est_out_w as u32;
    let mut out_height = est_out_h as u32;
    let mut total_written_frames: u32 = 0;
    let mut total_steps_done: u64 = 0;
    let mut start_frame: usize = 0;
    let est_total_windows = probe
        .frame_count
        .and_then(|fc| usize::try_from(fc).ok())
        .filter(|&fc| fc > 0)
        .map(|fc| fc.div_ceil(window_frames))
        .unwrap_or(1);
    let mut window_idx: usize = 0;

    loop {
        if cancel_flag.load(Ordering::Acquire) {
            drop(mp4_writer);
            return Ok(Kandinsky6Output {
                mp4_bytes: Vec::new(),
                width: out_width,
                height: out_height,
                num_frames: total_written_frames,
                fps,
                has_audio: false,
                audio_sample_rate: audio_sr,
                seed: req.seed,
                prompt: req.prompt.clone(),
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        let remaining_allowed = max_allowed_frames.saturating_sub(start_frame);
        let fetch_limit = if remaining_allowed == 0 {
            1
        } else {
            window_frames.min(remaining_allowed.saturating_add(1))
        };
        let decoded = strassen_media::mux::Mp4Reader::read_video_frames_rgb8(
            vid_path,
            start_frame,
            Some(fetch_limit),
        )
        .map_err(|e| {
            Error::Kernel(format!(
                "failed to decode Kandinsky 6.0 VSR input video {}: {e}",
                vid_path.display()
            ))
        })?;
        if decoded.frame_count == 0 {
            break;
        }
        if decoded.frame_count > remaining_allowed {
            drop(mp4_writer);
            return Err(Error::Config(format!(
                "Kandinsky 6.0 VSR input video exceeded bounded limit ({max_allowed_frames} frames / {KANDINSKY6_VSR_MAX_DECODE_BYTES} bytes)"
            )));
        }
        let actual_frames = decoded.frame_count;
        let snapped = snap_video_frames(actual_frames as u32) as usize;
        let video_t = packed_rgb8_to_5d_tensor(
            &ctx,
            &decoded.data,
            actual_frames,
            snapped,
            decoded.width,
            decoded.height,
        )?;
        drop(decoded);

        let sr_params = Kandinsky6SRParams {
            resolution_scale: req.resolution_scale,
            num_inference_steps: steps,
            lq_noise_scale: req.lq_noise_scale,
            min_overlap: req.min_overlap,
            seed: req.seed.wrapping_add((window_idx as u64).wrapping_mul(1009)),
        };
        let tot_wins = est_total_windows.max(window_idx + 1);
        let base_steps = total_steps_done;
        let mut last_win_total = 0u64;
        let sr_out = match pipeline.upscale(&mut ctx, &video_t, &sr_params, |done, total| {
            last_win_total = total as u64;
            let global_done = base_steps + (done as u64).max(1);
            let global_total = (total as u64)
                .saturating_mul(tot_wins as u64)
                .max(global_done);
            if step_io_err.is_none()
                && !cancel_flag.load(Ordering::Acquire)
                && let Err(e) = send_progress_frame(
                    writer,
                    request_id,
                    "upscaling",
                    global_done,
                    global_total,
                    sr_t0.elapsed().as_secs_f64() * 1000.0,
                    global_done,
                )
            {
                step_io_err = Some(e);
            }
        }) {
            Ok(out) => out,
            Err(kandinsky_6::Kandinsky6Error::Strassen(Error::Cancelled)) => {
                drop(mp4_writer);
                return Ok(Kandinsky6Output {
                    mp4_bytes: Vec::new(),
                    width: out_width,
                    height: out_height,
                    num_frames: total_written_frames,
                    fps,
                    has_audio: false,
                    audio_sample_rate: audio_sr,
                    seed: req.seed,
                    prompt: req.prompt.clone(),
                    cancelled: true,
                    peak_vram_bytes: 0,
                });
            }
            Err(_) if cancel_flag.load(Ordering::Acquire) => {
                drop(mp4_writer);
                return Ok(Kandinsky6Output {
                    mp4_bytes: Vec::new(),
                    width: out_width,
                    height: out_height,
                    num_frames: total_written_frames,
                    fps,
                    has_audio: false,
                    audio_sample_rate: audio_sr,
                    seed: req.seed,
                    prompt: req.prompt.clone(),
                    cancelled: true,
                    peak_vram_bytes: 0,
                });
            }
            Err(e) => {
                drop(mp4_writer);
                return Err(Error::Kernel(e.to_string()));
            }
        };
        if let Some(io_err) = step_io_err.take() {
            drop(mp4_writer);
            return Err(Error::Io(io_err));
        }
        total_steps_done =
            total_steps_done.saturating_add(last_win_total.max((sr_out.tile_count * steps) as u64));

        if mp4_writer.is_none() {
            out_width = sr_out.width;
            out_height = sr_out.height;
            let mut cfg = Mp4StreamWriterConfig::new(&mp4_path, out_width, out_height)
                .with_preset("ultrafast");
            cfg.fps = fps.round().max(1.0) as u32;
            cfg.audio = preserved_audio.as_ref().map(|a| Mp4AudioConfig {
                sample_rate: a.sample_rate,
                channels: 2,
                bitrate_kbps: 192,
            });
            mp4_writer = Some(
                Mp4StreamWriter::start(cfg)
                    .map_err(|e| Error::Kernel(format!("MP4 mux start: {e}")))?,
            );
        }

        // Trim any tail padding we added for the final short window so audio and video stay aligned.
        let keep_frames = (actual_frames as u32).min(sr_out.num_frames) as usize;
        let out_frame_bytes = (sr_out.width as usize) * (sr_out.height as usize) * 3;
        let rgb_trimmed = &sr_out.video_rgb8[..keep_frames * out_frame_bytes];
        mp4_writer
            .as_mut()
            .expect("mp4_writer initialized")
            .push_rgb8_chunk(rgb_trimmed, keep_frames)
            .map_err(|e| Error::Kernel(format!("MP4 mux video push: {e}")))?;
        total_written_frames = total_written_frames.saturating_add(keep_frames as u32);
        start_frame = start_frame.saturating_add(actual_frames);
        window_idx += 1;

        if actual_frames < window_frames {
            break;
        }
    }

    if total_written_frames == 0 {
        return Err(Error::Config(format!(
            "Kandinsky 6.0 VSR input video {} contained zero decodable frames",
            vid_path.display()
        )));
    }
    if cancel_flag.load(Ordering::Acquire) {
        drop(mp4_writer);
        return Ok(Kandinsky6Output {
            mp4_bytes: Vec::new(),
            width: out_width,
            height: out_height,
            num_frames: total_written_frames,
            fps,
            has_audio: false,
            audio_sample_rate: audio_sr,
            seed: req.seed,
            prompt: req.prompt.clone(),
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    let peak_vram_bytes = warm.engine.mem_info().map_or(0, |(used, _)| used);
    let mux_t0 = Instant::now();
    let mut writer_mp4 = mp4_writer.expect("non-zero frames initialized mp4_writer");
    let has_audio = preserved_audio.is_some();
    if let Some(ref aud) = preserved_audio {
        writer_mp4
            .push_audio_stereo_f32(&aud.left, &aud.right)
            .map_err(|e| Error::Kernel(format!("MP4 mux audio push: {e}")))?;
    }
    let _summary = writer_mp4
        .finish()
        .map_err(|e| Error::Kernel(format!("MP4 mux finish: {e}")))?;
    let mp4_bytes = fs::read(&mp4_path)?;
    send_progress_frame(
        writer,
        request_id,
        "muxing",
        1,
        1,
        mux_t0.elapsed().as_secs_f64() * 1000.0,
        total_steps_done + 1,
    )?;

    Ok(Kandinsky6Output {
        mp4_bytes,
        width: out_width,
        height: out_height,
        num_frames: total_written_frames,
        fps,
        has_audio,
        audio_sample_rate: audio_sr,
        seed: req.seed,
        prompt: req.prompt.clone(),
        cancelled: false,
        peak_vram_bytes,
    })
}

/// Strict serde wire schema for `kandinsky-6` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Kandinsky6WireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    negative_prompt: Option<Value>,
    #[serde(default)]
    first_frame: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    init_image: Option<Value>,
    #[serde(default)]
    last_frame: Option<Value>,
    #[serde(default)]
    audio_input: Option<Value>,
    #[serde(default)]
    video_input: Option<Value>,
    #[serde(default)]
    video: Option<Value>,
    #[serde(default)]
    duration_s: Option<Value>,
    #[serde(default)]
    duration: Option<Value>,
    #[serde(default)]
    num_frames: Option<Value>,
    #[serde(default)]
    fps: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    steps: Option<Value>,
    #[serde(default)]
    num_inference_steps: Option<Value>,
    #[serde(default)]
    guidance_scale: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    audio: Option<Value>,
    #[serde(default)]
    decode_audio: Option<Value>,
    #[serde(default)]
    expand_prompts: Option<Value>,
    #[serde(default)]
    prompt_upsampling: Option<Value>,
    #[serde(default)]
    upscale: Option<Value>,
    #[serde(default)]
    resolution_scale: Option<Value>,
    #[serde(default)]
    scale: Option<Value>,
    #[serde(default)]
    lq_noise_scale: Option<Value>,
    #[serde(default)]
    min_overlap: Option<Value>,
}

impl<'de> Deserialize<'de> for Kandinsky6Request {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let sanitized = strip_unconsumed_host_fields(&normalized, &[]);
        let _wire: Kandinsky6WireRequest =
            serde_json::from_value(sanitized.clone()).map_err(serde::de::Error::custom)?;
        Self::from_payload(&sanitized, "generate", &StagedInputs::empty())
            .map_err(serde::de::Error::custom)
    }
}

/// `ModelApp` implementation for `kandinsky-6` (`cr-362`).
pub struct Kandinsky6App;

const KANDINSKY6_GENERATE_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "negative_prompt",
    "first_frame",
    "image",
    "init_image",
    "last_frame",
    "audio_input",
    "video_input",
    "video",
    "duration_s",
    "duration",
    "num_frames",
    "fps",
    "aspect_ratio",
    "width",
    "height",
    "steps",
    "num_inference_steps",
    "guidance_scale",
    "seed",
    "audio",
    "decode_audio",
    "expand_prompts",
    "prompt_upsampling",
    "upscale",
    "resolution_scale",
    "scale",
    "lq_noise_scale",
    "min_overlap",
];

const KANDINSKY6_UPSCALE_FIELDS: &[&str] = &[
    "video",
    "video_input",
    "resolution_scale",
    "scale",
    "steps",
    "num_inference_steps",
    "lq_noise_scale",
    "min_overlap",
    "seed",
    "fps",
    "prompt",
];

const KANDINSKY6_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: KANDINSKY6_GENERATE_FIELDS,
    },
    EntrypointSchema {
        name: "upscale",
        aliases: &[],
        fields: KANDINSKY6_UPSCALE_FIELDS,
    },
];

impl ModelApp for Kandinsky6App {
    const FAMILY: &'static str = "kandinsky-6";
    type Request = Kandinsky6Request;
    type Runner = WarmKandinsky6Runner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: KANDINSKY6_ENTRYPOINTS,
            supports_host_ram_demotion: true,
            parallel_degrees: &[1, 2, 3, 4, 7, 8],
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
        let _wire: Kandinsky6WireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid kandinsky-6 request: {e}"))?;
        let req = Kandinsky6Request::from_payload(&normalized, entrypoint, staged)?;
        Ok((req, Vec::new(), None))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.resolve_inputs(staged)
    }

    fn denoise_geometry(req: &Self::Request) -> Option<DenoiseGeometry> {
        Some(
            DenoiseGeometry::video(req.width, req.height, req.num_frames).with_reference_tokens(
                u32::from(req.first_frame.is_some()) + u32::from(req.last_frame.is_some()),
            ),
        )
    }

    fn summary_features(req: &Self::Request, meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
        let mut features = req.summary_features();
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features
    }

    fn key(bind: &AppBinding<'_>, req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let checkpoints = resolve_kandinsky6_checkpoints_from_binding(bind);
        let is_sr_checkpoint = checkpoints
            .primary
            .component("transformer")
            .ok()
            .is_some_and(looks_like_kandinsky6_sr_component);
        let quant_policy = QuantPolicy::auto();
        if req.upscale || is_sr_checkpoint {
            let (vae_sha, vae_name) = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.video_vae.as_ref(),
                &["vae", "video_vae"],
            )
            .map(|(ck, n)| (ck.id().sha256.clone(), n))
            .unwrap_or_else(|| (checkpoints.primary.id().sha256.clone(), "missing".to_owned()));
            let lu_tag = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.latent_upscaler.as_ref(),
                &[KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT],
            )
            .map(|(ck, n)| format!("{}:{n}", ck.id().sha256))
            .unwrap_or_else(|| "none".to_owned());
            let tiling_scale = if (req.resolution_scale - 4.0).abs() < 1e-6 {
                4usize
            } else {
                2usize
            };
            build_kandinsky6_warm_key(
                ctx.device,
                ctx.vram_budget_bytes,
                &checkpoints.primary.id().sha256,
                &vae_sha,
                &vae_name,
                &format!("sr:{lu_tag}:scale{tiling_scale}"),
                "sr",
                "sr",
                quant_policy,
            )
            .with_flag("mode", "sr")
            .with_flag("tiling_scale", tiling_scale.to_string())
        } else {
            let (vvae_sha, vvae_name) = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.video_vae.as_ref(),
                &["vae", "video_vae"],
            )
            .map(|(ck, n)| (ck.id().sha256.clone(), n))
            .unwrap_or_else(|| (checkpoints.primary.id().sha256.clone(), "missing".to_owned()));
            let audio_vae_tag = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.audio_vae.as_ref(),
                &["audio_vae"],
            )
            .map(|(ck, n)| format!("{}:{n}", ck.id().sha256))
            .unwrap_or_else(|| "none".to_owned());
            let vocoder_tag = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.vocoder.as_ref(),
                &["vocoder"],
            )
            .map(|(ck, n)| format!("{}:{n}", ck.id().sha256))
            .unwrap_or_else(|| "none".to_owned());
            let clip_tag = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.clip.as_ref(),
                &["text_encoder_2", "clip"],
            )
            .map(|(ck, n)| format!("{}:{n}", ck.id().sha256))
            .unwrap_or_else(|| "none".to_owned());
            let tok2_tag = checkpoints
                .tokenizer_2
                .as_ref()
                .map(|ck| ck.id().sha256.clone())
                .unwrap_or_else(|| "primary".to_owned());
            build_kandinsky6_warm_key(
                ctx.device,
                ctx.vram_budget_bytes,
                &checkpoints.primary.id().sha256,
                &vvae_sha,
                &vvae_name,
                &audio_vae_tag,
                &vocoder_tag,
                &format!("{clip_tag}|{tok2_tag}"),
                quant_policy,
            )
            .with_flag("mode", "ti2va")
        }
    }

    fn load(bind: &AppBinding<'_>, key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let checkpoints = resolve_kandinsky6_checkpoints_from_binding(bind);
            let is_sr_mode = key
                .extra_flags
                .iter()
                .find(|(k, _)| k == "mode")
                .is_some_and(|(_, v)| v == "sr");
            let is_sr_checkpoint = checkpoints
                .primary
                .component("transformer")
                .ok()
                .is_some_and(looks_like_kandinsky6_sr_component);
            let quant_policy = QuantPolicy::auto();

            if is_sr_mode {
                if !is_sr_checkpoint {
                    return Err(Error::Config(
                        "Kandinsky 6.0 `upscale` requires a Kandinsky-6.0-VSR-2.0 checkpoint (`Kandinsky6SRTransformer3DModel`), not a base TI2VA checkpoint"
                            .into(),
                    ));
                }
                let (vae_ck, vae_name) = find_kandinsky6_opt_comp(
                    &checkpoints.primary,
                    checkpoints.video_vae.as_ref(),
                    &["vae", "video_vae"],
                )
                .ok_or_else(|| {
                    Error::Config(
                        "Kandinsky 6.0 VSR 2.0 is missing required `vae` (K-VAE f16t4) component in Load.models"
                            .into(),
                    )
                })?;
                let lu_pair = find_kandinsky6_opt_comp(
                    &checkpoints.primary,
                    checkpoints.latent_upscaler.as_ref(),
                    &[KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT],
                );
                let tiling_scale = key
                    .extra_flags
                    .iter()
                    .find(|(k, _)| k == "tiling_scale")
                    .and_then(|(_, v)| v.parse::<usize>().ok())
                    .unwrap_or(2);

                let engine = Engine::cuda(
                    EngineConfig::new()
                        .with_device(ctx.device)
                        .with_sidecar_path(ctx.sidecar_path)
                        .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
                )?;

                let dit_comp = checkpoints
                    .primary
                    .component("transformer")
                    .map_err(|e| Error::Weights(e.to_string()))?;
                let dit_cfg = Kandinsky6SRConfig::from_component(dit_comp)
                    .map_err(|e| Error::Config(e.to_string()))?;
                let dit_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&checkpoints.primary),
                    "transformer",
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                let dit = Kandinsky6SRTransformer3DModel::load(&dit_cfg, dit_loader)
                    .map_err(|e| Error::Config(e.to_string()))?;

                let vae_comp = vae_ck
                    .component(&vae_name)
                    .map_err(|e| Error::Weights(e.to_string()))?;
                let vae_cfg = Kandinsky6SRVaeConfig::from_component(vae_comp)
                    .map_err(|e| Error::Config(e.to_string()))?;
                let vae_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    vae_ck,
                    &vae_name,
                    QuantPolicy::force_bf16(),
                )?;
                let vae = Kandinsky6SRVAE::load(&vae_cfg, vae_loader)
                    .map_err(|e| Error::Config(e.to_string()))?;

                let latent_upscaler = if let Some((ck, name)) = lu_pair {
                    let lu_comp = ck
                        .component(&name)
                        .map_err(|e| Error::Weights(e.to_string()))?;
                    let lu_cfg = Kandinsky6SRLatentUpscalerConfig::from_component(lu_comp)
                        .map_err(|e| Error::Config(e.to_string()))?;
                    if lu_cfg.is_empty() {
                        tracing::warn!(
                            component = %name,
                            "Kandinsky 6.0 VSR latent_upscaler component has neither x2 nor x4 weights; falling back to bilinear pixel upscale + K-VAE re-encode"
                        );
                    }
                    let lu_loader = WeightLoader::from_checkpoint_live(
                        Arc::clone(&engine),
                        ck,
                        &name,
                        QuantPolicy::force_bf16(),
                    )?;
                    let bank = Kandinsky6SRLatentUpscalerBank::load_for_scale(
                        &lu_cfg,
                        &lu_loader,
                        tiling_scale,
                    )
                    .map_err(|e| Error::Config(e.to_string()))?;
                    if !bank.supports_scale(tiling_scale) {
                        tracing::warn!(
                            tiling_scale,
                            "Kandinsky 6.0 VSR latent_upscaler missing {tiling_scale}x branch; falling back to bilinear pixel upscale + K-VAE re-encode"
                        );
                    }
                    Some(bank)
                } else {
                    None
                };

                let pipeline = Kandinsky6SRPipeline::new(dit, vae, latent_upscaler);
                return Ok(WarmKandinsky6Runner {
                    engine,
                    inner: Kandinsky6WarmInner::Sr { pipeline },
                });
            }

            // Fail fast on missing required `vae` and CLIP `tokenizer_2` assets BEFORE allocating
            // DiT GPU VRAM.
            let (vvae_ck, vvae_name) = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.video_vae.as_ref(),
                &["vae", "video_vae"],
            )
            .ok_or_else(|| {
                Error::Config(
                    "Kandinsky 6.0 is missing required `vae` (HunyuanVideo 3D VAE) component in Load.models"
                        .into(),
                )
            })?;
            let avae_pair = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.audio_vae.as_ref(),
                &["audio_vae"],
            );
            let voc_pair = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.vocoder.as_ref(),
                &["vocoder"],
            );
            let clip_pair = find_kandinsky6_opt_comp(
                &checkpoints.primary,
                checkpoints.clip.as_ref(),
                &["text_encoder_2", "clip"],
            );
            let clip_tok = if let Some((ref ck, _)) = clip_pair {
                let tok = checkpoints
                    .tokenizer_2
                    .as_deref()
                    .and_then(load_clip_tokenizer_from_checkpoint)
                    .or_else(|| load_clip_tokenizer_from_checkpoint(ck))
                    .or_else(|| load_clip_tokenizer_from_checkpoint(&checkpoints.primary));
                if tok.is_none() {
                    return Err(Error::Config(
                        "Kandinsky 6.0 CLIP `text_encoder_2` is loaded but `tokenizer_2` assets (`tokenizer.json` or `vocab.json` + `merges.txt`) are missing; refusing silent dummy token fallback"
                            .into(),
                    ));
                }
                tok
            } else {
                None
            };

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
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
                quant_policy,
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
                (Some(enc), clip_tok)
            } else {
                (None, None)
            };

            let pipeline =
                Kandinsky6Pipeline::new(dit, Some(video_vae), audio_vae, vocoder, Some(mel), true);
            Ok(WarmKandinsky6Runner {
                engine,
                inner: Kandinsky6WarmInner::Ti2va {
                    pipeline,
                    clip,
                    clip_tokenizer,
                    active_adapters: Vec::new(),
                },
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, key, ctx);
            Err(Error::Unsupported(
                "kandinsky-6 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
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
            let bind = ctx.binding();
            let llm_cache = ctx.llm_cache();
            let _incoming_engine_guard = llm_cache
                .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&runner.engine)));

            let work_dir = ctx.create_work_dir()?;
            let request_id = ctx.request_id().to_owned();
            let cancel_flag = ctx.cancel_token();

            let out = match runner.inner {
                Kandinsky6WarmInner::Sr { .. } => execute_kandinsky6_sr_with_runner(
                    &request_id,
                    &req,
                    runner,
                    work_dir.path(),
                    cancel_flag,
                    ctx.writer_mut(),
                )?,
                Kandinsky6WarmInner::Ti2va { .. } => {
                    let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
                        &bind.primary_checkpoint,
                        bind.active_slots().filter(|(k, _)| {
                            !matches!(k.rsplit('.').next().unwrap_or(k), "full" | "model")
                        }),
                    );
                    let requested_adapters =
                        crate::lora_slots::transformer_adapter_keys(&lora_slots);
                    if let Kandinsky6WarmInner::Ti2va {
                        ref mut pipeline,
                        ref mut active_adapters,
                        ..
                    } = runner.inner
                        && *active_adapters != requested_adapters
                    {
                        let t_swap = Instant::now();
                        let lora_set = crate::lora_slots::load_transformer_lora_set(
                            "Kandinsky 6.0",
                            &lora_slots,
                        )?;
                        pipeline.set_loras(lora_set);
                        *active_adapters = requested_adapters;
                        tracing::info!(
                            lora_slots = lora_slots.len(),
                            swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                            "Kandinsky 6.0 warm runner hot-swapped transformer LoRAs"
                        );
                    }

                    let llm_cfg = ctx
                        .llm_cfg()
                        .ok_or_else(|| Error::Config("kandinsky-6 RunCtx missing llm_cfg".into()))?
                        .clone();
                    let policies = ctx.policies().clone();
                    let target_devices = ctx.target_devices();
                    let effective_devices: Vec<i32> = if target_devices.is_empty() {
                        vec![policies.device]
                    } else {
                        target_devices.to_vec()
                    };
                    let ulysses_spec = if effective_devices.len() > 1 {
                        ctx.ulysses_runtime().map(|rt| Kandinsky6UlyssesFollowerSpec {
                            target_devices: effective_devices,
                            ulysses_runtime: rt,
                            primary_checkpoint: Arc::clone(&bind.primary_checkpoint),
                            vram_budget_bytes: policies.vram_budget_bytes,
                            vram_cap_bytes: policies.vram_cap_bytes,
                            sidecar_path: policies.sidecar_path.clone(),
                            quant_policy: QuantPolicy::auto(),
                        })
                    } else {
                        None
                    };
                    execute_kandinsky6_with_runner(
                        &request_id,
                        &req,
                        runner,
                        ulysses_spec.as_ref(),
                        &llm_cfg,
                        llm_cache,
                        work_dir.path(),
                        cancel_flag,
                        ctx.writer_mut(),
                    )?
                }
            };

            if out.cancelled {
                return Ok(AppOutputs::Cancelled {
                    peak_vram_bytes: out.peak_vram_bytes,
                });
            }

            let mut video_fields = BTreeMap::new();
            video_fields.insert("num_frames".into(), json!(out.num_frames));
            video_fields.insert("fps".into(), json!(out.fps));
            video_fields.insert("has_audio".into(), json!(out.has_audio));
            video_fields.insert("audio_sample_rate".into(), json!(out.audio_sample_rate));
            video_fields.insert("seed".into(), json!(out.seed));

            let mut extra_doc_fields = BTreeMap::new();
            extra_doc_fields.insert("width".into(), json!(out.width));
            extra_doc_fields.insert("height".into(), json!(out.height));
            extra_doc_fields.insert("fps".into(), json!(out.fps));
            extra_doc_fields.insert("frame_count".into(), json!(out.num_frames));
            extra_doc_fields.insert("seed".into(), json!(out.seed));
            extra_doc_fields.insert("prompt".into(), json!(out.prompt));
            extra_doc_fields.insert("has_audio".into(), json!(out.has_audio));
            extra_doc_fields.insert("audio_sample_rate".into(), json!(out.audio_sample_rate));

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
                "kandinsky-6 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn execute_kandinsky6_with_runner<W: Write + Send + ?Sized>(
    request_id: &str,
    req: &Kandinsky6Request,
    warm: &mut WarmKandinsky6Runner,
    ulysses_spec: Option<&Kandinsky6UlyssesFollowerSpec>,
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

    let Kandinsky6WarmInner::Ti2va {
        ref mut pipeline,
        ref clip,
        ref clip_tokenizer,
        ..
    } = warm.inner
    else {
        return Err(Error::Config(
            "internal error: expected Kandinsky 6.0 TI2VA warm runner".into(),
        ));
    };

    let cfg = pipeline.dit.config().clone();
    let steps = req.steps.unwrap_or_else(|| cfg.variant.default_steps());
    let guidance_scale = req
        .guidance_scale
        .unwrap_or_else(|| cfg.variant.default_guidance());
    let mode = req.inferred_mode();

    let effective_prompt =
        maybe_expand_kandinsky6_prompt(request_id, req, mode, llm_cfg, llm_cache, writer)?;

    let encode_t0 = Instant::now();
    let qwen_hs = prepare_kandinsky6_qwen_conditioning_cached(
        &effective_prompt,
        cfg.in_text_dim,
        llm_cfg,
        llm_cache,
        None,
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

    let mut ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 256 * 1024 * 1024)?
        .with_cancel(Arc::clone(&cancel_flag));

    let qwen_seq_len = qwen_hs.seq_len;
    let qwen_hidden_dim = qwen_hs.hidden_dim;
    let qwen_embeds = ctx.from_host_bf16(
        &qwen_hs.hidden_states_bf16,
        [1, qwen_seq_len, qwen_hidden_dim],
    )?;
    let attention_mask = qwen_hs
        .attention_mask
        .as_ref()
        .map(|m| vec![m.iter().map(|&v| v != 0).collect::<Vec<bool>>()]);
    let neg_qwen_host = neg_qwen_hs
        .as_ref()
        .map(|nhs| (nhs.hidden_states_bf16.clone(), nhs.seq_len, nhs.hidden_dim));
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
        if let Some(clip) = clip {
            let tok = clip_tokenizer.as_ref().ok_or_else(|| {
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
    let clip_pooled = encode_clip(&effective_prompt, &ctx)?;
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
        let mut frames = vec![
            strassen_media::fit::cover(&irgb, iw, ih, req.width, req.height)
                .map_err(|e| Error::Media(format!("Kandinsky 6.0 first_frame cover-crop: {e}")))?,
        ];
        if let Some(ref lf) = req.last_frame {
            let (lw, lh, lrgb) = lf.decode_rgb()?;
            frames.push(
                strassen_media::fit::cover(&lrgb, lw, lh, req.width, req.height)
                    .map_err(|e| Error::Media(format!("Kandinsky 6.0 last_frame cover-crop: {e}")))?,
            );
        }
        media.ref_images_rgb = Some(rgb8_frames_to_5d_tensor(&ctx, &frames, req.width, req.height)?);
    }
    if let Some(ref audio_ref) = req.audio_input {
        let wav_path = audio_ref.staged_path()?;
        media.ref_audio_waveform = Some(load_wav_mono_44k(wav_path)?);
    }
    if let Some(ref video_ref) = req.video_input {
        let vid_path = video_ref.staged_path()?;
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
            frames.push(
                strassen_media::fit::cover(
                    src,
                    decoded.width,
                    decoded.height,
                    req.width,
                    req.height,
                )
                .map_err(|e| Error::Media(format!("Kandinsky 6.0 V2A cover-crop: {e}")))?,
            );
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
    let gen_res = if let Some(spec) = ulysses_spec {
        // Pre-encode any conditioning media ONCE on rank 0 using rank 0's VAEs so follower
        // GPUs stay strictly DiT-only (zero Video VAE / Audio VAE / Vocoder / CLIP).
        let mut ref_img_lat_host: Option<(Vec<f32>, [usize; 5])> = None;
        if matches!(mode, Kandinsky6Mode::I2av | Kandinsky6Mode::Flf2av)
            && media.ref_image_latents.is_none()
            && let Some(ref rgb) = media.ref_images_rgb
        {
            let vae = pipeline.video_vae.as_ref().ok_or_else(|| {
                Error::Config(
                    "I2AV/FLF2AV requires video_vae to encode ref_images_rgb on rank 0".into(),
                )
            })?;
            let r = rgb.dim(2)?;
            let mut stacked = Vec::new();
            let mut lat_shape = [1usize, r, 0, 0, 0];
            for idx in 0..r {
                let single = rgb.narrow(2, idx, 1)?.contiguous(&ctx)?;
                let enc = vae.encode(&ctx, &single).map_err(kandinsky6_err_to_strassen)?;
                let thwc = enc.permute(&[0, 2, 3, 4, 1])?.contiguous(&ctx)?;
                lat_shape = [1, r, thwc.dim(2)?, thwc.dim(3)?, thwc.dim(4)?];
                stacked.extend_from_slice(&ctx.to_host_f32(&thwc)?);
            }
            media.ref_image_latents = Some(ctx.from_host_f32(&stacked, lat_shape)?);
            media.ref_images_rgb = None;
            ref_img_lat_host = Some((stacked, lat_shape));
        }

        let mut ref_vid_lat_host: Option<(Vec<f32>, [usize; 5])> = None;
        if mode == Kandinsky6Mode::V2a
            && media.ref_video_latent.is_none()
            && let Some(ref rgb) = media.ref_video_rgb
        {
            let vae = pipeline.video_vae.as_ref().ok_or_else(|| {
                Error::Config("V2A requires video_vae to encode ref_video_rgb on rank 0".into())
            })?;
            let enc = vae.encode(&ctx, rgb).map_err(kandinsky6_err_to_strassen)?;
            let thwc = enc.permute(&[0, 2, 3, 4, 1])?.contiguous(&ctx)?;
            let lat_shape = [1, thwc.dim(1)?, thwc.dim(2)?, thwc.dim(3)?, thwc.dim(4)?];
            let host = ctx.to_host_f32(&thwc)?;
            media.ref_video_latent = Some(thwc);
            media.ref_video_rgb = None;
            ref_vid_lat_host = Some((host, lat_shape));
        }

        let mut ref_aud_lat_host: Option<(Vec<f32>, [usize; 3])> = None;
        if mode == Kandinsky6Mode::A2v
            && media.ref_audio_latent.is_none()
            && let Some(ref wav) = media.ref_audio_waveform
        {
            let avae = pipeline.audio_vae.as_ref().ok_or_else(|| {
                Error::Config(
                    "A2V requires audio_vae to encode ref_audio_waveform on rank 0".into(),
                )
            })?;
            let mel_conv = pipeline
                .mel_converter
                .as_ref()
                .cloned()
                .unwrap_or_else(MelConverter44k::analytical_44k);
            let (mel_vals, t_mel) = mel_conv
                .waveform_to_log_mel(wav)
                .map_err(kandinsky6_err_to_strassen)?;
            let mel_t = ctx.from_host_f32(&mel_vals, [1, mel_conv.num_mels, t_mel])?;
            let lat = avae
                .encode_mel(&ctx, &mel_t)
                .map_err(kandinsky6_err_to_strassen)?;
            let lat_shape = [1, lat.dim(1)?, lat.dim(2)?];
            let host = ctx.to_host_f32(&lat)?;
            media.ref_audio_latent = Some(lat);
            media.ref_audio_waveform = None;
            ref_aud_lat_host = Some((host, lat_shape));
        }

        let clip_pooled_f32 = Arc::new(ctx.to_host_f32(&text.clip_pooled)?);
        let clip_pooled_dim = text.clip_pooled.dim(1)?;
        let neg_clip_pooled_f32 = match text.neg_clip_pooled {
            Some(ref t) => Some(Arc::new(ctx.to_host_f32(t)?)),
            None => None,
        };
        let qwen_bf16_f = Arc::new(qwen_hs.hidden_states_bf16.clone());
        let attn_mask_f = Arc::new(text.attention_mask.clone());
        let neg_qwen_host_f = Arc::new(neg_qwen_host);
        let neg_attn_mask_f = Arc::new(text.neg_attention_mask.clone());
        let ref_img_lat_f = Arc::new(ref_img_lat_host);
        let ref_vid_lat_f = Arc::new(ref_vid_lat_host);
        let ref_aud_lat_f = Arc::new(ref_aud_lat_host);
        let active_loras = Arc::clone(pipeline.loras());
        let mut params_follower = params.clone();
        params_follower.decode_video = false;
        params_follower.decode_audio = false;

        let ulysses_for_f = Arc::clone(&spec.ulysses_runtime);
        let primary_for_f = Arc::clone(&spec.primary_checkpoint);
        let sidecar_for_f = spec.sidecar_path.clone();
        let vram_budget = spec.vram_budget_bytes;
        let vram_cap = spec.vram_cap_bytes;
        let qp_for_f = spec.quant_policy.clone();
        let cancel_for_r0 = Arc::clone(&cancel_flag);
        let cancel_for_f = Arc::clone(&cancel_flag);

        tracing::info!(
            target_devices = ?spec.target_devices,
            world_size = spec.target_devices.len(),
            "Kandinsky 6.0 launching multi-GPU Ulysses Sequence Parallelism"
        );

        let writer_r0: &mut W = &mut *writer;
        let step_io_err_r0 = &mut step_io_err;
        spec.ulysses_runtime.run_rank0_and_followers(
            &spec.target_devices,
            Arc::clone(&cancel_flag),
            move |_dev0, pg0| {
                ctx.engine().make_current()?;
                let mut r0_ctx = ctx.with_dist(pg0);
                pipeline
                    .generate(&mut r0_ctx, &params, &text, &media, |step_idx, total| {
                        if step_io_err_r0.is_none()
                            && !cancel_for_r0.load(Ordering::Acquire)
                            && let Err(e) = send_progress_frame(
                                writer_r0,
                                request_id,
                                "denoising",
                                step_idx as u64,
                                total as u64,
                                gen_t0.elapsed().as_secs_f64() * 1000.0,
                                step_idx as u64,
                            )
                        {
                            *step_io_err_r0 = Some(e);
                        }
                    })
                    .map_err(kandinsky6_err_to_strassen)
            },
            move |_rank, f_dev, f_pg| {
                let f_cache = ulysses_for_f.follower_warm_cache(f_dev, ModelFamily::Kandinsky6);
                let f_key = build_kandinsky6_follower_warm_key(
                    f_dev,
                    vram_budget,
                    &primary_for_f.id().sha256,
                    qp_for_f.clone(),
                );
                let (cached, evicted_dev) = f_cache.take_matching_or_evict(&f_key);
                if let Some(ev_dev) = evicted_dev {
                    let _ = crate::vram_authority::reclaim_after_eviction(ev_dev);
                }
                let (f_engine, mut f_pipeline) = match cached {
                    Some(FollowerDitRunner::Kandinsky6 { engine, pipeline }) => (engine, pipeline),
                    _ => {
                        let engine = Engine::cuda(
                            EngineConfig::new()
                                .with_device(f_dev)
                                .with_sidecar_path(&sidecar_for_f)
                                .with_optional_vram_budget_bytes(vram_cap),
                        )?;
                        let dit_comp = primary_for_f
                            .component("transformer")
                            .map_err(|e| Error::Weights(e.to_string()))?;
                        let dit_cfg = Kandinsky6Config::from_component(dit_comp)
                            .map_err(|e| Error::Config(e.to_string()))?;
                        let dit_loader = WeightLoader::from_checkpoint_live(
                            Arc::clone(&engine),
                            Arc::clone(&primary_for_f),
                            "transformer",
                            qp_for_f.clone(),
                        )?
                        .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                        let dit = Kandinsky6Dit::load(&dit_cfg, dit_loader)
                            .map_err(|e| Error::Config(e.to_string()))?;
                        let p = Kandinsky6Pipeline::new(dit, None, None, None, None, false);
                        (engine, Box::new(p))
                    }
                };
                f_engine.make_current()?;
                f_pipeline.set_loras(Arc::clone(&active_loras));

                let mut f_ctx =
                    StepCtx::with_engine(Arc::clone(&f_engine), 256 * 1024 * 1024)?
                        .with_cancel(Arc::clone(&cancel_for_f))
                        .with_dist(f_pg);
                let f_qwen_embeds = f_ctx.from_host_bf16(
                    &qwen_bf16_f,
                    [1, qwen_seq_len, qwen_hidden_dim],
                )?;
                let f_clip_pooled =
                    f_ctx.from_host_f32(&clip_pooled_f32, [1, clip_pooled_dim])?;
                let f_neg_qwen_embeds = match neg_qwen_host_f.as_ref() {
                    Some((bytes, sl, hd)) => Some(f_ctx.from_host_bf16(bytes, [1, *sl, *hd])?),
                    None => None,
                };
                let f_neg_clip_pooled = match neg_clip_pooled_f32.as_ref() {
                    Some(vals) => Some(f_ctx.from_host_f32(vals, [1, clip_pooled_dim])?),
                    None => None,
                };
                let f_text = Kandinsky6TextConditioning {
                    qwen_embeds: f_qwen_embeds,
                    clip_pooled: f_clip_pooled,
                    attention_mask: (*attn_mask_f).clone(),
                    neg_qwen_embeds: f_neg_qwen_embeds,
                    neg_clip_pooled: f_neg_clip_pooled,
                    neg_attention_mask: (*neg_attn_mask_f).clone(),
                };
                let f_media = Kandinsky6ConditioningMedia {
                    ref_image_latents: match ref_img_lat_f.as_ref() {
                        Some((vals, shape)) => Some(f_ctx.from_host_f32(vals, *shape)?),
                        None => None,
                    },
                    ref_video_latent: match ref_vid_lat_f.as_ref() {
                        Some((vals, shape)) => Some(f_ctx.from_host_f32(vals, *shape)?),
                        None => None,
                    },
                    ref_audio_latent: match ref_aud_lat_f.as_ref() {
                        Some((vals, shape)) => Some(f_ctx.from_host_f32(vals, *shape)?),
                        None => None,
                    },
                    ..Kandinsky6ConditioningMedia::default()
                };

                let res = f_pipeline
                    .generate(&mut f_ctx, &params_follower, &f_text, &f_media, |_, _| {})
                    .map(|_| ())
                    .map_err(kandinsky6_err_to_strassen);
                f_engine.release_ephemeral_buffers();
                if res.is_ok() {
                    f_cache.insert(
                        f_key,
                        FollowerDitRunner::Kandinsky6 {
                            engine: f_engine,
                            pipeline: f_pipeline,
                        },
                    );
                }
                res
            },
        )
    } else {
        pipeline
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
            .map_err(kandinsky6_err_to_strassen)
    };
    let out = match gen_res {
        Ok(out) => out,
        Err(Error::Cancelled) => {
            return Ok(Kandinsky6Output {
                mp4_bytes: Vec::new(),
                width: req.width,
                height: req.height,
                num_frames: req.num_frames,
                fps: req.fps,
                has_audio: false,
                audio_sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
                seed: req.seed,
                prompt: effective_prompt,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        Err(_) if cancel_flag.load(Ordering::Acquire) => {
            return Ok(Kandinsky6Output {
                mp4_bytes: Vec::new(),
                width: req.width,
                height: req.height,
                num_frames: req.num_frames,
                fps: req.fps,
                has_audio: false,
                audio_sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
                seed: req.seed,
                prompt: effective_prompt,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        Err(e) => return Err(e),
    };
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
        .map(|pcm| (pcm, pcm, out.audio_sample_rate));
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
        prompt: effective_prompt,
        cancelled: false,
        peak_vram_bytes,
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

    #[test]
    fn kandinsky6_request_parsing_modes_and_qwen25vl_query() {
        let empty = StagedInputs::empty();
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
            &json!({ "prompt": "person speaking", "audio_input": "audio_input" }),
            "generate",
            &empty,
        )
        .expect("valid A2V request");
        assert_eq!(a2v.inferred_mode(), Kandinsky6Mode::A2v);

        let v2a = Kandinsky6Request::from_payload(
            &json!({ "prompt": "footsteps on gravel", "video_input": "video_input" }),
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

    #[test]
    fn kandinsky6_expand_prompts_and_vsr_upscale_parsing() {
        let empty = StagedInputs::empty();
        let exp = Kandinsky6Request::from_payload(
            &json!({ "prompt": "a dog barking", "expand_prompts": true }),
            "generate",
            &empty,
        )
        .expect("expand_prompts valid");
        assert!(exp.expand_prompts);
        assert!(!exp.upscale);

        // Non-boolean expand_prompts fails loudly.
        assert!(
            Kandinsky6Request::from_payload(
                &json!({ "prompt": "hi", "expand_prompts": "yes" }),
                "generate",
                &empty,
            )
            .is_err()
        );

        // VSR upscale entrypoint requires `video` and validates scale in {2, 2.25, 4}.
        assert!(
            Kandinsky6Request::from_payload(&json!({}), "upscale", &empty).is_err()
        );
        let staged = StagedInputs::from_pairs([("video_input", PathBuf::from("/staged/in.mp4"))]);
        let vsr = Kandinsky6Request::from_payload(
            &json!({ "video": "video_input", "resolution_scale": 2.25, "steps": 2 }),
            "upscale",
            &staged,
        )
        .expect("valid VSR upscale request");
        assert!(vsr.upscale);
        assert!((vsr.resolution_scale - 2.25).abs() < 1e-6);
        assert_eq!(vsr.steps, Some(2));
        assert_eq!(
            vsr.video_input.as_ref().and_then(|r| r.staged_path().ok()),
            Some(Path::new("/staged/in.mp4"))
        );

        // Raw filesystem paths outside StagedInputs are refused with `input_not_staged`.
        let mut raw_vsr = Kandinsky6Request::from_payload(
            &json!({ "video": "/etc/passwd", "resolution_scale": 2.0 }),
            "upscale",
            &empty,
        )
        .unwrap();
        assert_eq!(
            raw_vsr.resolve_inputs(&staged).unwrap_err().code(),
            crate::media_io::INPUT_NOT_STAGED_CODE
        );

        assert!(
            Kandinsky6Request::from_payload(
                &json!({ "video": "video_input", "resolution_scale": 3.0 }),
                "upscale",
                &staged,
            )
            .is_err()
        );

        // Verbatim upstream Qwen2.5-VL prompt expander formatting.
        let p_t2v = format_kandinsky6_expand_prompt("ocean waves", Kandinsky6ExpandMode::T2v, false);
        assert!(p_t2v.contains("IImportantly!"));
        assert!(p_t2v.contains("ocean waves"));
        assert!(p_t2v.ends_with("<|im_start|>assistant\n"));
        let p_t2va =
            format_kandinsky6_expand_prompt("ocean waves", Kandinsky6ExpandMode::T2va, false);
        assert!(p_t2va.contains("<AUDCAP>"));
        assert!(p_t2va.contains("ocean waves"));
        let p_i2va = format_kandinsky6_expand_prompt("pan left", Kandinsky6ExpandMode::I2va, true);
        assert!(p_i2va.contains("<__media__>"));
        assert!(p_i2va.contains("pan left"));
    }

    #[test]
    fn cr357_kandinsky6_portrait_first_frame_resolves_portrait_canvas_without_aspect_ratio() {
        let dir = tempfile::tempdir().unwrap();
        let portrait_png = dir.path().join("portrait_1080x1920.png");
        let rgb = vec![40u8; 1080 * 1920 * 3];
        let png_bytes = strassen_media::image::encode_png_rgb(&rgb, 1080, 1920).unwrap();
        std::fs::write(&portrait_png, png_bytes).unwrap();

        let mut inputs = StagedInputs::empty();
        inputs.insert("first_frame", portrait_png);

        let req = Kandinsky6Request::from_payload(
            &json!({
                "prompt": "slow camera push in",
                "first_frame": "first_frame"
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert!(
            req.height > req.width,
            "1080x1920 first_frame with no aspect_ratio must resolve to portrait canvas, got {}x{}",
            req.width,
            req.height
        );
        assert_eq!(req.width % 16, 0);
        assert_eq!(req.height % 16, 0);
        let ratio = f64::from(req.width) / f64::from(req.height);
        assert!(
            (ratio - (9.0 / 16.0)).abs() < 0.03,
            "expected ~9:16 portrait canvas, got {}x{} (ratio={ratio:.4})",
            req.width,
            req.height
        );

        // Late Invoke-time asset staging also updates canvas from first_frame.
        let mut deferred = Kandinsky6Request::from_payload(
            &json!({
                "prompt": "slow camera push in",
                "first_frame": "first_frame"
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert!(deferred.width > deferred.height);
        deferred.resolve_inputs(&inputs).unwrap();
        assert_eq!((deferred.width, deferred.height), (req.width, req.height));
    }
}
