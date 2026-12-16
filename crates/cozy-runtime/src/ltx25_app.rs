//! Real prompt-conditioned LTX-2.5 Audio+Video handler (`xs-238` Tier 1).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Ltx25` execution to:
//! - Live `cozy-llama` IPC Gemma-3/4 49-layer (`gemma4_all_layers = 48`,
//!   `packing = "gemma_ltx2_normalized"`) hidden-state extraction via [`crate::llm_client`]
//!   or precomputed `.safetensors` override (refusing silent fallback!).
//! - [`ltx_2_5::Ltx25TextConnectors`] -> [`ltx_2_5::runner::Ltx25Pipeline`] (Stage 1) ->
//!   [`ltx_2_5::LTX2LatentUpsamplerModel`] -> [`ltx_2_5::runner::Ltx25Pipeline`] (Stage 2 refine) ->
//!   [`ltx_2_5::AutoencoderKLLTX2Video`] + [`ltx_2_5::AutoencoderKLLTX2Audio`] +
//!   [`ltx_2_5::LTX2VocoderWithBWE`] (48 kHz stereo) via [`ltx_2_5::run_two_stage_av`].
//! - Streaming BT.709 H.264 + 48 kHz stereo AAC MP4 muxing via [`strassen_media::mux::Mp4StreamWriter`]
//!   and canonical `result.canonical` + `ResultRef` spooling.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use ltx_2_5::runner::Ltx25Pipeline;
use ltx_2_5::{
    AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS,
    LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR, LTX25_DISTILLED_SIGMAS, LTX25_FPS,
    LTX25_MAX_DURATION_SECS, LTX25_MIN_DURATION_SECS, LTX25_REFINE_SIGMAS,
    LTX25_TWO_STAGE_SPATIAL_ALIGN, LTX25_VAE_SPATIAL_STRIDE, LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
    LTX2LatentUpsamplerModel, LTX2VocoderWithBWE, Ltx25LatentGrid, Ltx25Resolution,
    Ltx25TextConnectors, Ltx25TwoStagePlan, Ltx25TwoStageRequest, resolve_canvas_dimensions,
    run_two_stage_av, snap_duration_frames,
};
use strassen_media::image::RgbImage;
use strassen_media::mux::{Mp4AudioConfig, Mp4StreamWriter, Mp4StreamWriterConfig};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, QuantPolicy};
use strassen::ctx::StepCtx;
use crate::dispatch::ModelFamily;
use strassen::tensor::Tensor;
use strassen::{Error, Result};
use tensorfs::sha256::hex_digest;

use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityMode, apply_video_face_identity_post_pass_flat_rgb,
};
use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, SharedLlmClientCache,
    resolve_hidden_states_cached,
};
use crate::media_io::{ImageInputSource, IpcStepCallbacks};
use crate::minimax_h3_app::resize_rgb8;
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

#[cfg(feature = "cuda")]
use ltx_2_5::runner::Ltx25Weights;
#[cfg(feature = "cuda")]
use ltx_2_5::{
    Ltx25AudioVaeConfig, Ltx25Config, Ltx25ConnectorsConfig, Ltx25LatentUpsamplerConfig,
    Ltx25VideoVaeConfig, Ltx25VocoderWithBweConfig,
};
#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

/// Default Gemma transformer layer count (`48` transformer layers + embedding = `49` stacked layers).
pub const LTX25_GEMMA_NUM_LAYERS: usize = LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR - 1;
/// Default maximum Gemma prompt token length for LTX-2.5.
pub const LTX25_GEMMA_MAX_TOKENS: usize = 1024;

/// Validated LTX-2.5 request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct Ltx25Request {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub stage1_steps: usize,
    pub stage2_steps: usize,
    pub seed: u64,
    pub decode_audio: bool,
    pub first_frame: Option<ImageInputSource>,
    /// Optional face reference images (from structured prompt `<name>` mentions or
    /// `references`/`pictures` arrays) used when `face_identity` is enabled.
    pub face_references: Vec<ImageInputSource>,
    /// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
    pub face_identity: FaceIdentityMode,
    pub hidden_states_path: Option<PathBuf>,
    pub aspect_ratio: Option<String>,
}

impl Ltx25Request {
    /// Parse and validate an LTX-2.5 request payload (`prompt`, `aspect_ratio`/`resolution` or
    /// `width`/`height`, `duration`/`num_frames`, `fps`, `seed`, `first_frame`/`image`,
    /// `decode_audio`, `hidden_states_path`).
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("LTX-2.5 request payload must be a JSON object".into()),
        };

        let extracted_prompt = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
        let prompt = extracted_prompt.text;
        // LTX-2.5 (`lightricks/ltx-2.5`) is strictly CFG-free distilled (single forward pass per
        // step, zero negative conditioning); refuse non-empty `negative_prompt` explicitly instead
        // of silently ignoring it.
        if let Some(v) = obj.get("negative_prompt").filter(|v| !v.is_null()) {
            let neg = crate::media_io::extract_prompt_value_text(v, "negative_prompt")?;
            if !neg.trim().is_empty() {
                return Err(
                    "LTX-2.5 is a CFG-free distilled model and does not support `negative_prompt`"
                        .into(),
                );
            }
        }
        let mut face_references: Vec<ImageInputSource> = extracted_prompt
            .image_references
            .into_iter()
            .map(|(_, src)| src)
            .collect();
        if face_references.is_empty()
            && let Some(arr_val) = obj
                .get("references")
                .or_else(|| obj.get("pictures"))
                .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`references` must be a JSON array".to_owned())?;
            for (idx, item) in arr.iter().enumerate() {
                face_references.push(ImageInputSource::from_json(
                    item,
                    inputs_map,
                    &format!("references[{idx}]"),
                )?);
            }
        }
        let face_identity = FaceIdentityMode::parse_field(obj)?;

        let resolution = match obj.get("resolution").and_then(Value::as_str) {
            None | Some("") | Some("720p") | Some("hd") => Ltx25Resolution::P720,
            Some("1080p") | Some("fhd") => Ltx25Resolution::P1080,
            Some(other) => {
                return Err(format!(
                    "unsupported LTX-2.5 `resolution` {other:?} (expected `720p` or `1080p`)"
                ));
            }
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
            resolve_canvas_dimensions(resolution, Some((aw, ah)), None)
        } else {
            resolve_canvas_dimensions(resolution, None, None)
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
        if width < LTX25_TWO_STAGE_SPATIAL_ALIGN
            || height < LTX25_TWO_STAGE_SPATIAL_ALIGN
            || width > 4096
            || height > 4096
        {
            return Err(format!(
                "LTX-2.5 dimensions ({width}x{height}) must be within {}..=4096",
                LTX25_TWO_STAGE_SPATIAL_ALIGN
            ));
        }
        if !width.is_multiple_of(LTX25_TWO_STAGE_SPATIAL_ALIGN)
            || !height.is_multiple_of(LTX25_TWO_STAGE_SPATIAL_ALIGN)
        {
            return Err(format!(
                "LTX-2.5 two-stage dimensions ({width}x{height}) must be multiples of {}",
                LTX25_TWO_STAGE_SPATIAL_ALIGN
            ));
        }

        let fps = match obj.get("fps").filter(|v| !v.is_null()) {
            None => LTX25_FPS,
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
                .filter(|&n| (9..=481).contains(&n))
                .ok_or_else(|| "`num_frames` must be an integer in 9..=481".to_owned())?;
            Ltx25LatentGrid::snap_frames_up(nf)
        } else {
            let duration = match obj
                .get("duration")
                .or_else(|| obj.get("duration_s"))
                .filter(|v| !v.is_null())
            {
                None => 5.0,
                Some(v) => {
                    let d = v
                        .as_f64()
                        .ok_or_else(|| "`duration` must be a number in seconds".to_owned())?;
                    if !d.is_finite()
                        || d < LTX25_MIN_DURATION_SECS
                        || d > LTX25_MAX_DURATION_SECS
                    {
                        return Err(format!(
                            "LTX-2.5 `duration` ({d}s) must be within {}..={}s",
                            LTX25_MIN_DURATION_SECS, LTX25_MAX_DURATION_SECS
                        ));
                    }
                    d
                }
            };
            snap_duration_frames(duration, fps)
        };

        let stage1_steps = match obj
            .get("steps")
            .or_else(|| obj.get("num_inference_steps"))
            .filter(|v| !v.is_null())
        {
            None => LTX25_DISTILLED_SIGMAS.len().saturating_sub(1),
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| (1..=100).contains(&n))
                .ok_or_else(|| "`steps` must be an integer in 1..=100".to_owned())?,
        };
        let stage2_steps = LTX25_REFINE_SIGMAS.len().saturating_sub(1).max(1);

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };

        let decode_audio = obj
            .get("decode_audio")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let first_frame = obj
            .get("first_frame")
            .or_else(|| obj.get("image"))
            .or_else(|| obj.get("init_image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "first_frame"))
            .transpose()?;

        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        Ok(Self {
            prompt,
            width,
            height,
            num_frames,
            fps,
            stage1_steps,
            stage2_steps,
            seed,
            decode_audio,
            first_frame,
            face_references,
            face_identity,
            hidden_states_path,
            aspect_ratio,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Some(ref mut src) = self.first_frame {
            src.resolve_inputs(inputs_map);
        }
        for src in &mut self.face_references {
            src.resolve_inputs(inputs_map);
        }
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("width".into(), Value::from(self.width));
        f.insert("height".into(), Value::from(self.height));
        f.insert("num_frames".into(), Value::from(self.num_frames));
        f.insert("fps".into(), Value::from(self.fps));
        f.insert("stage1_steps".into(), Value::from(self.stage1_steps));
        f.insert("stage2_steps".into(), Value::from(self.stage2_steps));
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("i2v".into(), Value::from(self.first_frame.is_some()));
        f.insert("decode_audio".into(), Value::from(self.decode_audio));
        if let Some(ref ar) = self.aspect_ratio {
            f.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        f
    }
}

/// Output produced by an LTX-2.5 generation pass.
#[derive(Debug, Clone)]
pub struct Ltx25Output {
    pub mp4_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub has_audio: bool,
    pub audio_sample_rate: u32,
    pub seed: u64,
    pub cancelled: bool,
    pub peak_vram_bytes: u64,
}

/// Companion checkpoint bindings for live CUDA LTX-2.5 execution.
#[cfg(feature = "cuda")]
pub(crate) struct Ltx25Checkpoints {
    pub primary: Arc<Checkpoint>,
    pub connectors: Option<Arc<Checkpoint>>,
    pub latent_upsampler: Option<Arc<Checkpoint>>,
    pub video_vae: Option<Arc<Checkpoint>>,
    pub audio_vae: Option<Arc<Checkpoint>>,
    pub vocoder: Option<Arc<Checkpoint>>,
}

/// Fetch and validate real LTX-2.5 Gemma-3/4 packed hidden states (`[S, text_encoder_dim]`) via
/// `cozy-llama` IPC or precomputed `.safetensors` override (refusing silent fallback!).
#[allow(clippy::too_many_arguments)]
pub fn prepare_ltx25_conditioning_cached(
    prompt: &str,
    num_transformer_layers: usize,
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let hs = resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        &LlmHiddenStateQuery::ltx25_gemma(
            prompt,
            num_transformer_layers,
            LTX25_GEMMA_MAX_TOKENS,
            Some(expected_hidden_dim),
        ),
        "LTX-2.5 Gemma hidden states",
    )?;
    if hs.hidden_dim != expected_hidden_dim {
        return Err(Error::Config(format!(
            "LTX-2.5 Gemma hidden_dim ({}) != expected ({expected_hidden_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn lcm_usize(a: usize, b: usize) -> usize {
    let a = a.max(1);
    let b = b.max(1);
    (a / gcd_usize(a, b)).saturating_mul(b)
}

/// Resolve the target sequence length for LTX-2.5 `LTX2TextConnectors`, matching Diffusers
/// `LTX2Pipeline._get_gemma_prompt_embeds` (`padding="max_length", max_sequence_length=1024`):
/// - For canonical LTX-2.5 (`num_learnable_registers == Some(128)`), always targets `max_seq_len`
///   (`1024 = 8 * 128`) so `LTX2TextConnectors` tiles the exact same 8×128 register positions as
///   Diffusers and `packages/ltx-2.5/ltx_2_5/model.py`.
/// - For non-canonical custom/test configs (`reg_align != 128`), rounds `seq_len` up to the next
///   multiple of `lcm(video_regs, audio_regs)` (capped at `max_seq_len`).
pub fn resolve_ltx25_padded_seq_len(
    seq_len: usize,
    video_regs: Option<usize>,
    audio_regs: Option<usize>,
    max_seq_len: usize,
) -> usize {
    let reg_align = lcm_usize(video_regs.unwrap_or(1), audio_regs.unwrap_or(1));
    if reg_align <= 1 {
        return seq_len.clamp(1, max_seq_len.max(1));
    }
    if video_regs == Some(LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS)
        || audio_regs == Some(LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS)
    {
        let aligned_max = (max_seq_len / reg_align) * reg_align;
        return aligned_max.max(reg_align);
    }
    let aligned_max = ((max_seq_len / reg_align) * reg_align).max(reg_align);
    let clamped = seq_len.clamp(1, aligned_max);
    clamped.div_ceil(reg_align).saturating_mul(reg_align).min(aligned_max)
}

/// Left-pad (or truncate) Gemma extracted hidden states and attention mask to `target_seq_len`,
/// matching Diffusers `LTX2Pipeline._get_gemma_prompt_embeds` (`tokenizer.padding_side = "left"`,
/// `padding = "max_length"`, `truncation = True`).
///
/// Because Gemma is a causal decoder with attention masking, running `cozy-llama` on only the
/// `real_len` prompt tokens yields mathematically identical hidden states for valid tokens while
/// avoiding ~360 MiB of zero-row IPC transfer; left-padding `[false; pad_len] + real_mask` with
/// zero BF16 rows then feeds `Ltx25TextConnectors` with exact Diffusers layout so
/// `replace_padded_with_learnable_registers` packs valid tokens to `0..real_len` and fills
/// `real_len..target_seq_len` from tiled `learnable_registers`.
pub fn left_pad_ltx25_hidden_states(
    hs: &ExtractedHiddenStates,
    target_seq_len: usize,
) -> Result<(Vec<u8>, Vec<bool>, usize)> {
    if hs.seq_len == 0 || hs.hidden_dim == 0 || target_seq_len == 0 {
        return Err(Error::Config(format!(
            "invalid LTX-2.5 Gemma hidden-state padding dims: seq_len={}, hidden_dim={}, target_seq_len={target_seq_len}",
            hs.seq_len, hs.hidden_dim
        )));
    }
    let row_bytes = hs
        .hidden_dim
        .checked_mul(2)
        .ok_or_else(|| Error::Config("LTX-2.5 hidden_dim BF16 byte-width overflow".into()))?;
    let expected_bytes = hs
        .seq_len
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::Config("LTX-2.5 hidden_states byte length overflow".into()))?;
    if hs.hidden_states_bf16.len() != expected_bytes {
        return Err(Error::Config(format!(
            "LTX-2.5 Gemma hidden_states_bf16 byte len ({}) != seq_len ({}) * hidden_dim ({}) * 2 ({expected_bytes})",
            hs.hidden_states_bf16.len(),
            hs.seq_len,
            hs.hidden_dim
        )));
    }
    let raw_mask: Vec<bool> = match hs.attention_mask {
        Some(ref mask) => {
            if mask.len() != hs.seq_len {
                return Err(Error::Config(format!(
                    "LTX-2.5 Gemma attention_mask length ({}) != seq_len ({})",
                    mask.len(),
                    hs.seq_len
                )));
            }
            mask.iter().map(|&b| b != 0).collect()
        }
        None => vec![true; hs.seq_len],
    };

    if hs.seq_len == target_seq_len {
        return Ok((hs.hidden_states_bf16.clone(), raw_mask, target_seq_len));
    }
    if hs.seq_len > target_seq_len {
        let keep_bytes = target_seq_len * row_bytes;
        return Ok((
            hs.hidden_states_bf16[..keep_bytes].to_vec(),
            raw_mask[..target_seq_len].to_vec(),
            target_seq_len,
        ));
    }

    let pad_len = target_seq_len - hs.seq_len;
    let total_bytes = target_seq_len
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::Config("LTX-2.5 padded hidden_states byte length overflow".into()))?;
    let pad_bytes = pad_len * row_bytes;
    let mut padded_bf16 = vec![0u8; total_bytes];
    padded_bf16[pad_bytes..].copy_from_slice(&hs.hidden_states_bf16);

    let mut padded_mask = Vec::with_capacity(target_seq_len);
    padded_mask.resize(pad_len, false);
    padded_mask.extend_from_slice(&raw_mask);
    Ok((padded_bf16, padded_mask, target_seq_len))
}

fn rgb8_to_5d_tensor(
    ctx: &StepCtx,
    rgb: &[u8],
    width: u32,
    height: u32,
) -> Result<Tensor> {
    let w = width as usize;
    let h = height as usize;
    let hw = w * h;
    let mut ncthw = vec![0.0f32; 3 * hw];
    for y in 0..h {
        for x in 0..w {
            let src = (y * w + x) * 3;
            let dst = y * w + x;
            ncthw[dst] = f32::from(rgb[src]) / 127.5 - 1.0;
            ncthw[hw + dst] = f32::from(rgb[src + 1]) / 127.5 - 1.0;
            ncthw[2 * hw + dst] = f32::from(rgb[src + 2]) / 127.5 - 1.0;
        }
    }
    if ctx.engine().is_cuda() {
        ctx.from_host_f32_as_bf16(&ncthw, [1, 3, 1, h, w])
    } else {
        ctx.from_host_f32(&ncthw, [1, 3, 1, h, w])
    }
}

fn decoded_video_f32_to_rgb8_frames(
    decoded: &[f32],
    shape: [usize; 5],
) -> Result<(u32, u32, u32, Vec<u8>)> {
    let [b, c, f, h, w] = shape;
    if b != 1 || c != 3 || f == 0 || h == 0 || w == 0 {
        return Err(Error::Kernel(format!(
            "unexpected LTX-2.5 decoded video shape {shape:?}"
        )));
    }
    let hw = h * w;
    let fhw = f * hw;
    let mut rgb_all = Vec::with_capacity(f * hw * 3);
    for t in 0..f {
        for y in 0..h {
            for x in 0..w {
                let idx = t * hw + y * w + x;
                for ch in 0..3 {
                    let v = decoded[ch * fhw + idx];
                    if !v.is_finite() {
                        return Err(Error::Kernel(format!(
                            "LTX-2.5 decoded video contains non-finite pixel at frame={t} ({x},{y}) ch={ch}"
                        )));
                    }
                    let u = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    rgb_all.push(u);
                }
            }
        }
    }
    Ok((f as u32, w as u32, h as u32, rgb_all))
}

fn mux_ltx25_mp4(
    work_dir: &Path,
    width: u32,
    height: u32,
    fps: u32,
    num_frames: u32,
    rgb_all: &[u8],
    audio_waveform: Option<(&[f32], [usize; 3], u32)>,
) -> Result<Vec<u8>> {
    let mp4_path = work_dir.join("ltx25_out.mp4");
    let mut cfg = Mp4StreamWriterConfig::new(&mp4_path, width, height).with_preset("ultrafast");
    cfg.fps = fps.max(1);
    cfg.audio = audio_waveform.map(|(_, _shape, sr)| Mp4AudioConfig {
        sample_rate: sr,
        channels: 2,
        bitrate_kbps: 192,
    });
    let mut writer =
        Mp4StreamWriter::start(cfg).map_err(|e| Error::Kernel(format!("MP4 mux start: {e}")))?;
    writer
        .push_rgb8_chunk(rgb_all, num_frames as usize)
        .map_err(|e| Error::Kernel(format!("MP4 mux video push: {e}")))?;
    if let Some((wav, shape, _sr)) = audio_waveform {
        let channels = shape[1];
        let samples = shape[2];
        if channels == 2 && wav.len() >= 2 * samples {
            let (left, right) = wav[..2 * samples].split_at(samples);
            writer
                .push_audio_stereo_f32(left, right)
                .map_err(|e| Error::Kernel(format!("MP4 mux audio push: {e}")))?;
        } else if channels == 1 && wav.len() >= samples {
            let mono = &wav[..samples];
            writer
                .push_audio_stereo_f32(mono, mono)
                .map_err(|e| Error::Kernel(format!("MP4 mux mono audio push: {e}")))?;
        }
    }
    let _summary = writer
        .finish()
        .map_err(|e| Error::Kernel(format!("MP4 mux finish: {e}")))?;
    let bytes = fs::read(&mp4_path)?;
    Ok(bytes)
}

/// Execute LTX-2.5 two-stage Audio+Video end-to-end against pre-built Strassen v1 components
/// (works identically on both CPU and CUDA engines!).
#[allow(clippy::too_many_arguments)]
pub fn execute_ltx25_with_components<W: Write + Send>(
    request_id: &str,
    req: &Ltx25Request,
    connectors: &mut Ltx25TextConnectors,
    pipeline: &mut Ltx25Pipeline,
    upsampler: &LTX2LatentUpsamplerModel,
    video_vae: &AutoencoderKLLTX2Video,
    audio_vae: &AutoencoderKLLTX2Audio,
    vocoder: &LTX2VocoderWithBWE,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Ltx25Output> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(Ltx25Output {
            mp4_bytes: Vec::new(),
            width: req.width,
            height: req.height,
            num_frames: req.num_frames,
            fps: req.fps,
            has_audio: false,
            audio_sample_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
            seed: req.seed,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    let text_encoder_dim = connectors.config.text_encoder_dim();
    let num_gemma_layers = connectors.config.text_proj_in_factor.saturating_sub(1).max(1);
    let text_hs = prepare_ltx25_conditioning_cached(
        &req.prompt,
        num_gemma_layers,
        text_encoder_dim,
        llm_cfg,
        llm_cache,
        req.hidden_states_path.as_deref(),
    )?;

    let plan = Ltx25TwoStagePlan::for_canvas_two_stage(
        req.num_frames,
        req.height,
        req.width,
        req.fps,
    )
    .map_err(|e| Error::Config(e.to_string()))?;

    let total_steps = plan.total_steps().max(1) as u64;
    let target_seq_len = resolve_ltx25_padded_seq_len(
        text_hs.seq_len,
        connectors.config.video_connector_num_learnable_registers,
        connectors.config.audio_connector_num_learnable_registers,
        LTX25_GEMMA_MAX_TOKENS,
    );
    let (padded_text_bf16, text_mask, padded_seq_len) =
        left_pad_ltx25_hidden_states(&text_hs, target_seq_len)?;

    let engine = Arc::clone(pipeline.engine());
    let input_scratch = padded_text_bf16
        .len()
        .saturating_add(16 * 1024 * 1024)
        .max(64 * 1024 * 1024);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), input_scratch)?;

    let text_tensor = ctx.from_host_bf16(
        &padded_text_bf16,
        [1, padded_seq_len, text_encoder_dim],
    )?;
    // Free ~367 MiB host staging buffer now that `text_tensor` is uploaded.
    drop(padded_text_bf16);
    drop(text_hs);

    let (first_low, first_full) = if let Some(ref src) = req.first_frame {
        let (iw, ih, irgb) = src.decode_rgb()?;
        let low_w = (plan.stage1_grid.latent_width as u32) * LTX25_VAE_SPATIAL_STRIDE;
        let low_h = (plan.stage1_grid.latent_height as u32) * LTX25_VAE_SPATIAL_STRIDE;
        let low_rgb = resize_rgb8(&irgb, iw, ih, low_w, low_h);
        let full_rgb = resize_rgb8(&irgb, iw, ih, req.width, req.height);
        (
            Some(rgb8_to_5d_tensor(&ctx, &low_rgb, low_w, low_h)?),
            Some(rgb8_to_5d_tensor(&ctx, &full_rgb, req.width, req.height)?),
        )
    } else {
        (None, None)
    };

    let mut ts_req = Ltx25TwoStageRequest::new(plan, req.seed);
    ts_req.i2v = req.first_frame.is_some();
    ts_req.decode_audio = req.decode_audio;
    ts_req.quant_policy = QuantPolicy::auto();
    ts_req.attn_policy = AttentionPolicy::auto();

    let mut cbs = IpcStepCallbacks::new(
        request_id,
        "denoising",
        0,
        Some(total_steps),
        Arc::clone(&cancel_flag),
        writer,
    );
    let ts_res = run_two_stage_av(
        connectors,
        pipeline,
        upsampler,
        video_vae,
        audio_vae,
        vocoder,
        &text_tensor,
        &text_mask,
        first_low.as_ref(),
        first_full.as_ref(),
        &ts_req,
        &mut cbs,
    );
    if let Some(io_err) = cbs.take_io_error() {
        return Err(Error::Io(io_err));
    }
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(Ltx25Output {
            mp4_bytes: Vec::new(),
            width: req.width,
            height: req.height,
            num_frames: req.num_frames,
            fps: req.fps,
            has_audio: false,
            audio_sample_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
            seed: req.seed,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }
    let ts_out = ts_res.map_err(|err| Error::Config(err.to_string()))?;

    let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
    let mux_t0 = Instant::now();
    let (decoded_frames, decoded_w, decoded_h, mut rgb_all) =
        decoded_video_f32_to_rgb8_frames(&ts_out.decoded_video_f32, ts_out.decoded_video_shape)?;
    if req.face_identity.is_enabled() {
        let mut face_refs = Vec::new();
        if !req.face_references.is_empty() {
            for src in &req.face_references {
                let (rw, rh, rrgb) = src.decode_rgb()?;
                face_refs.push(
                    RgbImage::new(rw as usize, rh as usize, rrgb)
                        .map_err(|e| Error::Media(format!("ltx-2.5 face reference: {e}")))?,
                );
            }
        } else if let Some(ref first) = req.first_frame {
            let (rw, rh, rrgb) = first.decode_rgb()?;
            face_refs.push(
                RgbImage::new(rw as usize, rh as usize, rrgb)
                    .map_err(|e| Error::Media(format!("ltx-2.5 first_frame face ref: {e}")))?,
            );
        }
        rgb_all = apply_video_face_identity_post_pass_flat_rgb(
            req.face_identity,
            rgb_all,
            decoded_frames,
            decoded_w,
            decoded_h,
            &face_refs,
            face_identity_bindings,
            Some(Arc::clone(&engine)),
            "ltx-2.5",
        )?;
    }
    let audio_tuple = match (
        ts_out.decoded_audio_waveform_f32.as_deref(),
        ts_out.decoded_audio_shape,
    ) {
        (Some(wav), Some(shape)) if req.decode_audio => {
            Some((wav, shape, ts_out.audio_output_sample_rate))
        }
        _ => None,
    };
    let has_audio = audio_tuple.is_some();
    let mp4_bytes = mux_ltx25_mp4(
        work_dir,
        decoded_w,
        decoded_h,
        req.fps.round() as u32,
        decoded_frames,
        &rgb_all,
        audio_tuple,
    )?;
    let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(
        writer,
        request_id,
        "muxing",
        1,
        1,
        mux_ms,
        total_steps + 1,
    )?;

    Ok(Ltx25Output {
        mp4_bytes,
        width: decoded_w,
        height: decoded_h,
        num_frames: decoded_frames,
        fps: req.fps,
        has_audio,
        audio_sample_rate: ts_out.audio_output_sample_rate,
        seed: req.seed,
        cancelled: false,
        peak_vram_bytes,
    })
}

/// Build the exact [`WarmRunnerKey`] for LTX-2.5 (`Ltx25Pipeline` + connectors + latent upsampler
/// + video VAE + audio VAE + vocoder).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_ltx25_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    connectors_sha256: &str,
    connectors_comp: &str,
    upsampler_sha256: &str,
    upsampler_comp: &str,
    video_vae_sha256: &str,
    video_vae_comp: &str,
    audio_vae_sha256: &str,
    audio_vae_comp: &str,
    vocoder_sha256: &str,
    vocoder_comp: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Ltx25,
        device,
        vram_budget_bytes,
        primary_sha256,
        video_vae_sha256,
        quant_policy,
    )
    .with_companion("connectors", format!("{connectors_sha256}:{connectors_comp}"))
    .with_companion("latent_upsampler", format!("{upsampler_sha256}:{upsampler_comp}"))
    .with_companion("video_vae_comp", video_vae_comp)
    .with_companion("audio_vae", format!("{audio_vae_sha256}:{audio_vae_comp}"))
    .with_companion("vocoder", format!("{vocoder_sha256}:{vocoder_comp}"))
}

/// Resident GPU runner for `ModelFamily::Ltx25` cached across warm invokes.
#[cfg(feature = "cuda")]
pub(crate) struct WarmLtx25Runner {
    connectors: Ltx25TextConnectors,
    pipeline: Ltx25Pipeline,
    upsampler: LTX2LatentUpsamplerModel,
    video_vae: AutoencoderKLLTX2Video,
    audio_vae: AutoencoderKLLTX2Audio,
    vocoder: LTX2VocoderWithBWE,
}

#[cfg(feature = "cuda")]
impl WarmLtx25Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.pipeline.deactivate_plan();
        self.pipeline.engine().release_ephemeral_buffers();
        self.pipeline.engine().reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.pipeline.engine())]
    }
}

/// Live CUDA GPU execution for `ModelFamily::Ltx25`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ltx25_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    req: &Ltx25Request,
    checkpoints: &Ltx25Checkpoints,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Ltx25Output> {
    let find_comp = |opt_ck: Option<&Arc<Checkpoint>>, names: &[&str], label: &str| -> Result<(Arc<Checkpoint>, String)> {
        if let Some(ck) = opt_ck {
            for &name in names {
                if ck.header().component(name).is_some() {
                    return Ok((Arc::clone(ck), name.to_owned()));
                }
            }
        }
        for &name in names {
            if checkpoints.primary.header().component(name).is_some() {
                return Ok((Arc::clone(&checkpoints.primary), name.to_owned()));
            }
        }
        Err(Error::Config(format!(
            "LTX-2.5 is missing required `{label}` component ({names:?}) in Load.models"
        )))
    };

    let (conn_ck, conn_name) = find_comp(
        checkpoints.connectors.as_ref(),
        &["connectors", "text_connectors"],
        "connectors",
    )?;
    let (up_ck, up_name) = find_comp(
        checkpoints.latent_upsampler.as_ref(),
        &["latent_upsampler", "upsampler"],
        "latent_upsampler",
    )?;
    let (vvae_ck, vvae_name) = find_comp(
        checkpoints.video_vae.as_ref(),
        &["vae", "video_vae"],
        "video_vae",
    )?;
    let (avae_ck, avae_name) = find_comp(
        checkpoints.audio_vae.as_ref(),
        &["audio_vae"],
        "audio_vae",
    )?;
    let (voc_ck, voc_name) = find_comp(checkpoints.vocoder.as_ref(), &["vocoder"], "vocoder")?;

    let quant_policy = QuantPolicy::auto();
    let warm_key = build_ltx25_warm_key(
        device,
        vram_budget_bytes,
        &checkpoints.primary.id().sha256,
        &conn_ck.id().sha256,
        &conn_name,
        &up_ck.id().sha256,
        &up_name,
        &vvae_ck.id().sha256,
        &vvae_name,
        &avae_ck.id().sha256,
        &avae_name,
        &voc_ck.id().sha256,
        &voc_name,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::Ltx25(runner)) => *runner,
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
            let dit_cfg =
                Ltx25Config::from_component(dit_comp).map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&checkpoints.primary),
                "transformer",
                quant_policy.clone(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let dit_weights = Ltx25Weights::load(&dit_cfg, &dit_loader)?;
            let pipeline = Ltx25Pipeline::new(Arc::clone(&engine), dit_weights, true);

            let conn_cfg = Ltx25ConnectorsConfig::from_component(
                conn_ck
                    .component(&conn_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let conn_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                conn_ck,
                &conn_name,
                quant_policy,
            )?;
            let connectors = Ltx25TextConnectors::load(conn_cfg, &conn_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let up_cfg = Ltx25LatentUpsamplerConfig::from_component(
                up_ck
                    .component(&up_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let up_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                up_ck,
                &up_name,
                QuantPolicy::force_bf16(),
            )?;
            let upsampler = LTX2LatentUpsamplerModel::load(up_cfg, &up_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let vvae_cfg = Ltx25VideoVaeConfig::from_component(
                vvae_ck
                    .component(&vvae_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let vvae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                vvae_ck,
                &vvae_name,
                QuantPolicy::force_bf16(),
            )?;
            let video_vae = AutoencoderKLLTX2Video::load(vvae_cfg, &vvae_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let avae_cfg = Ltx25AudioVaeConfig::from_component(
                avae_ck
                    .component(&avae_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let avae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                avae_ck,
                &avae_name,
                QuantPolicy::force_bf16(),
            )?;
            let audio_vae = AutoencoderKLLTX2Audio::load(avae_cfg, &avae_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let voc_cfg = Ltx25VocoderWithBweConfig::from_component(
                voc_ck
                    .component(&voc_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let voc_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                voc_ck,
                &voc_name,
                QuantPolicy::force_bf16(),
            )?;
            let vocoder = LTX2VocoderWithBWE::load(voc_cfg, &voc_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            WarmLtx25Runner {
                connectors,
                pipeline,
                upsampler,
                video_vae,
                audio_vae,
                vocoder,
            }
        }
    };

    // Register the active engine while held out of `warm_cache` so `ensure_vram_for_llm_load` and
    // `LlmClientCheckout::drop` account for its live VRAM across `cozy-llama` calls.
    let _incoming_engine_guard = llm_cache
        .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(warm.pipeline.engine())));

    let res = execute_ltx25_with_components(
        request_id,
        req,
        &mut warm.connectors,
        &mut warm.pipeline,
        &warm.upsampler,
        &warm.video_vae,
        &warm.audio_vae,
        &warm.vocoder,
        face_identity_bindings,
        llm_cfg,
        llm_cache,
        work_dir,
        cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::Ltx25(Box::new(warm)));
    }
    res
}

/// Explicit opt-in CPU smoke/contract execution for `ServerConfig.cpu_smoke_mode` (never used in
/// production GPU mode).
pub fn run_ltx25_synthetic_pipeline<W: Write + Send>(
    request_id: &str,
    req: &Ltx25Request,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Ltx25Output> {
    // Exercise the real `cozy-llama` conditioning path (respecting `allow_synthetic_fallback`
    // only when explicitly opted in for CPU smoke).
    let _hs = prepare_ltx25_conditioning_cached(
        &req.prompt,
        LTX25_GEMMA_NUM_LAYERS,
        LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR * ltx_2_5::LTX25_CONNECTORS_CAPTION_CHANNELS,
        llm_cfg,
        llm_cache,
        req.hidden_states_path.as_deref(),
    )?;

    let total_steps = (req.stage1_steps + req.stage2_steps).max(1) as u64;
    for s in 1..=total_steps {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(Ltx25Output {
                mp4_bytes: Vec::new(),
                width: req.width,
                height: req.height,
                num_frames: req.num_frames,
                fps: req.fps,
                has_audio: false,
                audio_sample_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
                seed: req.seed,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        send_progress_frame(writer, request_id, "denoising", s, total_steps, 0.2, s)?;
    }

    let smoke_w = req.width.clamp(64, 128) & !1;
    let smoke_h = req.height.clamp(64, 128) & !1;
    let smoke_frames = req.num_frames.clamp(2, 9);
    let mut rgb_all = vec![0u8; (smoke_frames as usize) * (smoke_w as usize) * (smoke_h as usize) * 3];
    for f in 0..(smoke_frames as usize) {
        let base = f * (smoke_w as usize) * (smoke_h as usize) * 3;
        let v = ((req.seed as usize + f * 23) % 256) as u8;
        for px in rgb_all[base..base + (smoke_w as usize) * (smoke_h as usize) * 3]
            .as_chunks_mut::<3>()
            .0
        {
            px[0] = v;
            px[1] = v.wrapping_add(64);
            px[2] = v.wrapping_add(128);
        }
    }
    let samples = ((f64::from(smoke_frames) / req.fps.max(1.0)) * f64::from(LTX25_VOCODER_OUTPUT_SAMPLE_RATE))
        .round()
        .max(1024.0) as usize;
    let stereo = vec![0.0f32; 2 * samples];
    let audio = req
        .decode_audio
        .then_some((stereo.as_slice(), [1, 2, samples], LTX25_VOCODER_OUTPUT_SAMPLE_RATE));

    let mp4_bytes = mux_ltx25_mp4(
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

    Ok(Ltx25Output {
        mp4_bytes,
        width: smoke_w,
        height: smoke_h,
        num_frames: smoke_frames,
        fps: req.fps,
        has_audio: req.decode_audio,
        audio_sample_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
        seed: req.seed,
        cancelled: false,
        peak_vram_bytes: 0,
    })
}

/// Write LTX-2.5 MP4 artifact into `<spool>/video-0` and canonical `result.canonical`,
/// returning `(ResultRef, Vec<Output>)` matching Engine's wire contract.
pub fn write_ltx25_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    out: &Ltx25Output,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir_pub(&invoke.spool)?;
    let size_bytes = out.mp4_bytes.len() as u64;
    if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "LTX-2.5 MP4 bytes ({size_bytes}) exceed max_output_bytes ({})",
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
            "has_audio": out.has_audio,
            "audio_sample_rate": out.audio_sample_rate,
            "digest": mp4_digest,
            "length": size_bytes,
            "seed": out.seed,
        },
        "model": variant_name,
        "width": out.width,
        "height": out.height,
        "num_frames": out.num_frames,
        "fps": out.fps,
        "has_audio": out.has_audio,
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
    use platform::ipc::LocalListener;

    use super::*;

    #[test]
    fn ltx25_request_validation_and_cozy_llama_gemma_conditioning() {
        let req = Ltx25Request::from_payload(
            &json!({
                "prompt": "ocean waves crashing under moonlight",
                "aspect_ratio": "16:9",
                "resolution": "720p",
                "duration": 5.0,
                "seed": 77
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(req.width % LTX25_TWO_STAGE_SPATIAL_ALIGN, 0);
        assert_eq!(req.height % LTX25_TWO_STAGE_SPATIAL_ALIGN, 0);
        assert_eq!((req.num_frames - 1) % 8, 0);
        assert_eq!(req.seed, 77);
        assert!(req.decode_audio);

        // Reject misaligned dimensions loudly.
        assert!(
            Ltx25Request::from_payload(
                &json!({"width": 100, "height": 100}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );

        // LTX-2.5 is CFG-free distilled: non-empty `negative_prompt` must fail loudly instead of
        // silently being ignored, while empty/null `negative_prompt` is accepted cleanly.
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "ocean waves", "negative_prompt": "blurry, watermark"}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "ocean waves", "negative_prompt": ""}),
                "generate",
                &BTreeMap::new()
            )
            .is_ok()
        );
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "ocean waves", "negative_prompt": null}),
                "generate",
                &BTreeMap::new()
            )
            .is_ok()
        );

        // Universal `face_identity` and `face_references` parse cleanly and reject invalid modes.
        let face_req = Ltx25Request::from_payload(
            &json!({
                "prompt": "close-up portrait",
                "face_identity": "lock",
                "references": ["/tmp/alice.png"]
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(face_req.face_identity, FaceIdentityMode::Lock);
        assert_eq!(face_req.face_references.len(), 1);
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "portrait", "face_identity": "unknown"}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );

        // Live cozy-llama Gemma conditioning round-trip.
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("ltx25-gemma.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            196,
            6,
            vec![1; 6],
            vec![],
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let hs = prepare_ltx25_conditioning_cached(
            "ocean waves",
            48,
            196,
            &llm_cfg,
            None,
            None,
        )
        .unwrap();
        srv.join().unwrap();
        assert_eq!(hs.seq_len, 6);
        assert_eq!(hs.hidden_dim, 196);

        // Refuses silent fallback when no endpoint / precomputed file is configured.
        assert!(
            prepare_ltx25_conditioning_cached(
                "missing gemma",
                48,
                196,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn ltx25_short_20_token_gemma_left_pads_to_1024_and_passes_connectors() {
        use ltx_2_5::Ltx25ConnectorsConfig;
        use strassen::engine::Engine;
        use strassen::{QuantLane, SmArch};
        use strassen::scheduler::f32_to_bf16_bits;
        use strassen::weights::WeightLoader;

        // Tiny-width connectors with the EXACT canonical 128 learnable registers (matching Pass 4).
        let mut cfg = Ltx25ConnectorsConfig::ltx25();
        cfg.caption_channels = 4;
        cfg.text_proj_in_factor = 2; // text_encoder_dim = 8
        cfg.video_hidden_dim = 8;
        cfg.video_connector_num_attention_heads = 2;
        cfg.video_connector_attention_head_dim = 4;
        cfg.video_connector_num_layers = 1;
        cfg.video_connector_num_learnable_registers = Some(128);
        cfg.audio_hidden_dim = 8;
        cfg.audio_connector_num_attention_heads = 2;
        cfg.audio_connector_attention_head_dim = 4;
        cfg.audio_connector_num_layers = 1;
        cfg.audio_connector_num_learnable_registers = Some(128);
        cfg.mlp_ratio = 2;
        cfg.validate().unwrap();

        let text_dim = cfg.text_encoder_dim();
        let raw_seq = 20usize; // Exact seq_len that failed in Pass 4!
        let mut raw_bf16 = Vec::with_capacity(raw_seq * text_dim * 2);
        for t in 0..raw_seq {
            for d in 0..text_dim {
                let v = ((t + 1) as f32) * 0.05 + (d as f32) * 0.01;
                raw_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        let hs = ExtractedHiddenStates {
            hidden_states_bf16: raw_bf16.clone(),
            seq_len: raw_seq,
            hidden_dim: text_dim,
            token_tags: vec![1; raw_seq],
            attention_mask: Some(vec![1; raw_seq]),
            image_pad_mask: None,
            captured_layers: vec!["gemma_interleaved".into()],
        };

        // 1. Canonical 128-register config resolves target_seq_len = 1024 (Diffusers parity).
        let target_len = resolve_ltx25_padded_seq_len(
            hs.seq_len,
            cfg.video_connector_num_learnable_registers,
            cfg.audio_connector_num_learnable_registers,
            LTX25_GEMMA_MAX_TOKENS,
        );
        assert_eq!(target_len, 1024);

        let (padded_bf16, padded_mask, padded_len) =
            left_pad_ltx25_hidden_states(&hs, target_len).unwrap();
        assert_eq!(padded_len, 1024);
        assert_eq!(padded_mask.len(), 1024);
        let pad_len = 1024 - raw_seq;
        assert!(padded_mask[..pad_len].iter().all(|&m| !m));
        assert!(padded_mask[pad_len..].iter().all(|&m| m));
        assert!(padded_bf16[..pad_len * text_dim * 2].iter().all(|&b| b == 0));
        assert_eq!(&padded_bf16[pad_len * text_dim * 2..], raw_bf16.as_slice());

        // 2. Truncation when seq_len > 1024 preserves leading 1024 tokens.
        let long_hs = ExtractedHiddenStates {
            hidden_states_bf16: vec![1u8; 1100 * text_dim * 2],
            seq_len: 1100,
            hidden_dim: text_dim,
            token_tags: vec![1; 1100],
            attention_mask: Some(vec![1; 1100]),
            image_pad_mask: None,
            captured_layers: vec!["gemma_interleaved".into()],
        };
        let (trunc_bf16, trunc_mask, trunc_len) =
            left_pad_ltx25_hidden_states(&long_hs, 1024).unwrap();
        assert_eq!(trunc_len, 1024);
        assert_eq!(trunc_mask.len(), 1024);
        assert_eq!(trunc_bf16.len(), 1024 * text_dim * 2);

        // 3. Forward through BOTH video_connector and audio_connector succeeds without error!
        let engine = Engine::cpu(SmArch::Sm120);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let mut connectors = Ltx25TextConnectors::load(cfg, &loader).unwrap();
        let mut ctx = StepCtx::with_engine(engine, 16 * 1024 * 1024).unwrap();
        let text_tensor = ctx
            .from_host_bf16(&padded_bf16, [1, padded_len, text_dim])
            .unwrap();
        let out = connectors
            .forward(&mut ctx, &text_tensor, &padded_mask)
            .expect("20-token Gemma output left-padded to 1024 must pass Ltx25TextConnectors");
        assert_eq!(out.video_embeds.shape(), &[1, 1024, 8]);
        assert_eq!(out.audio_embeds.shape(), &[1, 1024, 8]);
        assert_eq!(out.attention_mask.len(), 1024);
        assert!(out.attention_mask.iter().all(|&m| m));
        let v_vals = ctx.to_host_f32(&out.video_embeds).unwrap();
        let a_vals = ctx.to_host_f32(&out.audio_embeds).unwrap();
        assert!(v_vals.iter().all(|v| v.is_finite()));
        assert!(a_vals.iter().all(|v| v.is_finite()));
    }
}
