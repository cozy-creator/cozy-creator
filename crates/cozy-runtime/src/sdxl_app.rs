//! Real prompt-conditioned SDXL handler (`xs-238` Track E).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Sdxl` execution directly to:
//! - [`sdxl::clip::SdxlPromptEncoder`] (Dual CLIP ViT-L + OpenCLIP ViT-bigG + exact zero-uncond CFG)
//! - [`sdxl::scheduler::DpmSolverMultistepScheduler`] (30-step DPM++ 2M Karras + img2img `add_noise`)
//! - [`sdxl::vae::VaeEncoder`] (img2img latent encoding with `scaling_factor = 0.13025`)
//! - [`sdxl::vae::VaeDecoder::decode_tiled`] + [`sdxl::vae::check_finite_rgb`] integrity gate!

use std::collections::BTreeMap;
#[cfg(feature = "cuda")]
use std::io::Write;
#[cfg(feature = "cuda")]
use std::path::Path;
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use sdxl::clip::{ClipTextConfig, ClipTextEncoder, SdxlClipTokenizerPair};
use sdxl::clip::{
    CLIP_1_PAD_TOKEN_ID, CLIP_2_PAD_TOKEN_ID, SdxlPromptEncoder, load_clip_bpe_tokenizer,
};
use sdxl::png::{encode_png_rgb, f32_chw_to_rgb_u8};
use sdxl::scheduler::{
    DpmSolverMultistepScheduler, SDXL_DPMPP_DEFAULT_STEPS, sdxl_pack_add_embedding_input_bf16,
    sdxl_time_ids,
};
#[cfg(feature = "cuda")]
use sdxl::scheduler::{SdxlSchedulerConfig, build_sdxl_schedule};
#[cfg(feature = "cuda")]
use sdxl::vae::VaeConfig;
use sdxl::vae::{VaeDecoder, VaeEncoder, VaeTileConfig};
#[cfg(test)]
use sdxl::vae::check_finite_rgb;
#[cfg(feature = "cuda")]
use sdxl::SDXL_DEFAULT_TEXT_TOKENS;
use sdxl::SDXL_LATENT_SCALE;
use serde_json::Value;
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
#[cfg(feature = "cuda")]
use strassen::engine::Engine;
use strassen::models::ModelFamily;
use strassen::tokenizer::Tokenizer;
use strassen::v1::tensor::{Layout, Tensor};
#[cfg(feature = "cuda")]
use strassen::v1::weights::WeightLoader;
use strassen::{Error, Result};
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

use crate::minimax_h3_app::MediaSource;
#[cfg(feature = "cuda")]
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

/// Exact power-of-2 timestep delta used when extracting raw CFG-blended UNet noise prediction
/// `pred` from `SdxlUnet::denoise_step(..., sigma = 0.0, sigma_next = 256.0)` for
/// `DpmSolverMultistepScheduler` without precision loss in BF16.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const DPM_PRED_EXTRACT_DT: f64 = 256.0;

/// SDXL sampling scheduler choice parsed from the request payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SdxlSchedulerKind {
    /// Diffusers `DPMSolverMultistepScheduler` (2nd-order DPM++ 2M Karras, 30 steps default).
    #[default]
    Dpmpp2mKarras,
    /// `EulerDiscreteScheduler` (linear sigma schedule).
    Euler,
    /// `EulerDiscreteScheduler` with Karras sigmas.
    EulerKarras,
}

impl SdxlSchedulerKind {
    pub fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "dpmpp_2m_karras" | "dpm++" | "dpmpp" | "dpm_solver_multistep" => {
                Ok(Self::Dpmpp2mKarras)
            }
            "euler" | "euler_discrete" => Ok(Self::Euler),
            "euler_karras" => Ok(Self::EulerKarras),
            other => Err(format!(
                "unsupported SDXL scheduler {other:?} (expected `dpmpp_2m_karras`, `euler`, or `euler_karras`)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dpmpp2mKarras => "dpmpp_2m_karras",
            Self::Euler => "euler",
            Self::EulerKarras => "euler_karras",
        }
    }

    pub const fn default_steps(self) -> usize {
        match self {
            Self::Dpmpp2mKarras => SDXL_DPMPP_DEFAULT_STEPS,
            Self::Euler | Self::EulerKarras => sdxl::scheduler::SDXL_DEFAULT_STEPS,
        }
    }
}

/// SDXL-specific request extensions (`scheduler`, img2img `init_image` + `strength`).
#[derive(Debug, Clone)]
pub struct SdxlRequestExtras {
    pub scheduler: SdxlSchedulerKind,
    pub init_image: Option<MediaSource>,
    pub strength: f64,
}

impl Default for SdxlRequestExtras {
    fn default() -> Self {
        Self {
            scheduler: SdxlSchedulerKind::Dpmpp2mKarras,
            init_image: None,
            strength: 0.75,
        }
    }
}

impl SdxlRequestExtras {
    /// Parse SDXL-specific fields (`scheduler`, `image`/`init_image`, `strength`) from a request payload.
    pub fn from_payload(
        payload: &Value,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let Some(obj) = payload.as_object() else {
            return Ok(Self::default());
        };
        let scheduler = match obj.get("scheduler").and_then(Value::as_str) {
            Some(s) => SdxlSchedulerKind::parse(s)?,
            None => SdxlSchedulerKind::Dpmpp2mKarras,
        };
        let strength = match obj.get("strength").filter(|v| !v.is_null()) {
            None => 0.75,
            Some(v) => {
                let s = v
                    .as_f64()
                    .ok_or_else(|| "`strength` must be a number in (0.0, 1.0]".to_owned())?;
                if !s.is_finite() || s <= 0.0 || s > 1.0 {
                    return Err(format!("`strength` ({s}) must be finite and in (0.0, 1.0]"));
                }
                s
            }
        };
        let init_image = obj
            .get("init_image")
            .or_else(|| obj.get("image"))
            .filter(|v| !v.is_null())
            .map(|v| parse_sdxl_init_image(v, inputs_map))
            .transpose()?;
        Ok(Self {
            scheduler,
            init_image,
            strength,
        })
    }

    /// Resolve any `init_image` asset references against Engine's `Invoke.inputs` path map.
    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Some(ref mut src) = self.init_image {
            src.resolve_inputs(inputs_map);
        }
    }
}

fn parse_sdxl_init_image(
    val: &Value,
    inputs_map: &BTreeMap<String, PathBuf>,
) -> std::result::Result<MediaSource, String> {
    if let Some(s) = val.as_str() {
        let resolved = crate::media_io::resolve_media_input_path(
            std::path::Path::new(s),
            Some(inputs_map),
            None,
        );
        return Ok(MediaSource::Path(resolved));
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "`init_image`/`image` must be a path string or JSON object".to_owned())?;
    if let Some(b64) = obj.get("rgb_base64").and_then(Value::as_str) {
        let width = obj
            .get("width")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "inline `init_image` requires integer `width`".to_owned())?;
        let height = obj
            .get("height")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "inline `init_image` requires integer `height`".to_owned())?;
        let rgb = crate::llm_client::decode_base64(b64)
            .map_err(|e| format!("invalid `init_image.rgb_base64`: {e}"))?;
        let expected = (width as usize) * (height as usize) * 3;
        if rgb.len() != expected {
            return Err(format!(
                "`init_image` rgb_base64 bytes ({}) != {width}x{height}x3 ({expected})",
                rgb.len()
            ));
        }
        return Ok(MediaSource::InlineRgb { width, height, rgb });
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
            "`init_image` object requires `path`, `asset_ref`, `sha256`, `digest`, `file`, or `rgb_base64`".to_owned()
        })?;
    let resolved = crate::media_io::resolve_media_input_path(
        std::path::Path::new(path_str),
        Some(inputs_map),
        None,
    );
    Ok(MediaSource::Path(resolved))
}

/// Host-ready dual-CLIP conditioning buffers produced by [`encode_sdxl_conditioning`].
#[derive(Debug, Clone)]
pub struct SdxlHostConditioning {
    pub batch: usize,
    pub seq_len: usize,
    pub prompt_embeds_f32: Vec<f32>,
    pub pooled_embeds_f32: Vec<f32>,
    pub add_emb_in_bf16: Vec<u8>,
    pub used_zero_uncond: bool,
    pub clip_passes_executed: usize,
}

/// Encode `prompt` + optional `negative_prompt` through a real [`SdxlPromptEncoder`] (Dual CLIP
/// ViT-L + OpenCLIP ViT-bigG + exact zero-uncond CFG rule) and pack `add_emb_in` with SDXL
/// `time_ids(height, width)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_sdxl_conditioning(
    encoder: &SdxlPromptEncoder,
    ctx: &StepCtx,
    prompt: &str,
    negative_prompt: &str,
    guidance: f32,
    width: u32,
    height: u32,
    addition_time_embed_dim: usize,
) -> Result<SdxlHostConditioning> {
    let neg_opt = (!negative_prompt.trim().is_empty()).then_some(negative_prompt);
    let cond = encoder.encode_for_cfg(ctx, prompt, neg_opt, guidance)?;
    let seq_len = cond.prompt_embeds.dim(1)?;
    let prompt_embeds_f32 = ctx.to_host_f32(&cond.prompt_embeds)?;
    let pooled_embeds_f32 = ctx.to_host_f32(&cond.pooled_embeds)?;
    let pooled_dim = encoder.pooled_embed_dim();
    let time_ids = sdxl_time_ids(height, width);
    let mut add_emb_in_bf16 =
        Vec::with_capacity(cond.batch * (pooled_dim + 6 * addition_time_embed_dim) * 2);
    for b in 0..cond.batch {
        let slice = &pooled_embeds_f32[b * pooled_dim..(b + 1) * pooled_dim];
        add_emb_in_bf16.extend_from_slice(&sdxl_pack_add_embedding_input_bf16(
            slice,
            time_ids,
            addition_time_embed_dim,
        ));
    }
    Ok(SdxlHostConditioning {
        batch: cond.batch,
        seq_len,
        prompt_embeds_f32,
        pooled_embeds_f32,
        add_emb_in_bf16,
        used_zero_uncond: cond.used_zero_uncond,
        clip_passes_executed: cond.clip_passes_executed,
    })
}

/// Discover dual CLIP towers (`text_encoder` + `text_encoder_2`) and tokenizers from loaded
/// checkpoints and build a live [`SdxlPromptEncoder`].
#[cfg(feature = "cuda")]
pub fn try_load_sdxl_prompt_encoder(
    engine: Arc<Engine>,
    checkpoints: &[Arc<Checkpoint>],
    fallback_tokenizer_1: Option<Arc<Tokenizer>>,
    fallback_tokenizer_2: Option<Arc<Tokenizer>>,
) -> Result<Option<SdxlPromptEncoder>> {
    let mut te1_ck: Option<Arc<Checkpoint>> = None;
    let mut te2_ck: Option<Arc<Checkpoint>> = None;
    let mut tok1: Option<Tokenizer> = None;
    let mut tok2: Option<Tokenizer> = None;

    for ck in checkpoints {
        if te1_ck.is_none() && ck.header().component("text_encoder").is_some() {
            te1_ck = Some(Arc::clone(ck));
        }
        if te2_ck.is_none() && ck.header().component("text_encoder_2").is_some() {
            te2_ck = Some(Arc::clone(ck));
        }
        if tok1.is_none() {
            tok1 = load_component_tokenizer(ck, "tokenizer");
        }
        if tok2.is_none() {
            tok2 = load_component_tokenizer(ck, "tokenizer_2");
        }
    }

    let (Some(ck1), Some(ck2)) = (te1_ck, te2_ck) else {
        return Ok(None);
    };

    let t1 = tok1
        .or_else(|| fallback_tokenizer_1.as_deref().cloned())
        .ok_or_else(|| {
            Error::Config(
                "SDXL checkpoint contains `text_encoder` + `text_encoder_2` but is missing `tokenizer`"
                    .into(),
            )
        })?;
    let t2 = tok2
        .or_else(|| fallback_tokenizer_2.as_deref().cloned())
        .unwrap_or_else(|| t1.clone());

    let pair = SdxlClipTokenizerPair::from_tokenizers(t1, t2);
    let cfg1 = ClipTextConfig::from_component(
        ck1.component("text_encoder")
            .map_err(|e| Error::Weights(e.to_string()))?,
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    let cfg2 = ClipTextConfig::from_component(
        ck2.component("text_encoder_2")
            .map_err(|e| Error::Weights(e.to_string()))?,
    )
    .map_err(|e| Error::Config(e.to_string()))?;

    let w1 = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        ck1,
        "text_encoder",
        QuantPolicy::force_bf16(),
    )?;
    let w2 = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        ck2,
        "text_encoder_2",
        QuantPolicy::force_bf16(),
    )?;
    let enc1 = ClipTextEncoder::load(cfg1, &w1)?;
    let enc2 = ClipTextEncoder::load(cfg2, &w2)?;

    SdxlPromptEncoder::new(pair, enc1, enc2)
        .map(Some)
        .map_err(|e| Error::Config(e.to_string()))
}

fn parse_pad_token_from_json(bytes: &[u8]) -> Option<String> {
    let val: Value = serde_json::from_slice(bytes).ok()?;
    let pad = val.get("pad_token")?;
    if let Some(s) = pad.as_str() {
        return Some(s.to_owned());
    }
    pad.get("content")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// Load a CLIP [`Tokenizer`] from a checkpoint component's assets:
/// 1. Prefers `tokenizer.json` (or `*/tokenizer.json`) when present.
/// 2. Falls back to standard HuggingFace CLIP BPE `vocab.json` + `merges.txt` (the layout stored
///    in TensorFS `stabilityai/sdxl` `tokenizer` and `tokenizer_2` components), reading `pad_token`
///    from `special_tokens_map.json` / `tokenizer_config.json` when present.
pub fn load_clip_tokenizer_from_assets<F>(
    asset_names: &[&str],
    comp_name: &str,
    mut read_asset: F,
) -> Option<Tokenizer>
where
    F: FnMut(&str) -> Option<Vec<u8>>,
{
    let find_suffix = |suffix: &str| -> Option<&str> {
        let slashed = format!("/{suffix}");
        asset_names
            .iter()
            .copied()
            .find(|&name| name == suffix || name.ends_with(&slashed))
    };

    if let Some(tok_json_name) = find_suffix("tokenizer.json")
        && let Some(bytes) = read_asset(tok_json_name)
        && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
    {
        return Some(tok);
    }

    let vocab_name = find_suffix("vocab.json")?;
    let merges_name = find_suffix("merges.txt")?;
    let vocab_bytes = read_asset(vocab_name)?;
    let merges_bytes = read_asset(merges_name)?;

    let is_tok2 = comp_name.ends_with("_2");
    let default_pad_id = if is_tok2 {
        CLIP_2_PAD_TOKEN_ID
    } else {
        CLIP_1_PAD_TOKEN_ID
    };
    let default_pad_token = if is_tok2 { "!" } else { "<|endoftext|>" };

    let pad_token = find_suffix("special_tokens_map.json")
        .and_then(&mut read_asset)
        .and_then(|b| parse_pad_token_from_json(&b))
        .or_else(|| {
            find_suffix("tokenizer_config.json")
                .and_then(&mut read_asset)
                .and_then(|b| parse_pad_token_from_json(&b))
        })
        .unwrap_or_else(|| default_pad_token.to_owned());

    load_clip_bpe_tokenizer(&vocab_bytes, &merges_bytes, &pad_token, default_pad_id).ok()
}

#[cfg(feature = "cuda")]
fn load_component_tokenizer(ck: &Checkpoint, comp_name: &str) -> Option<Tokenizer> {
    let comp = ck.header().component(comp_name)?;
    let names: Vec<&str> = comp.assets.keys().map(String::as_str).collect();
    load_clip_tokenizer_from_assets(&names, comp_name, |asset_name| {
        ck.asset(&comp.name, asset_name).ok()
    })
}

/// Convert interleaved RGB8 `[H, W, 3]` pixels into `[-1, 1]` NCHW FP32 `[1, 3, H, W]` for
/// [`sdxl::vae::VaeEncoder::encode_nchw`].
pub fn rgb8_to_nchw_neg1_1(rgb: &[u8], width: u32, height: u32) -> Result<Vec<f32>> {
    strassen_media::image::rgb8_to_nchw_neg1_1(rgb, width, height)
        .map_err(|e| Error::Config(e.to_string()))
}

/// Upload a 4D NCHW FP32 host tensor to the VAE's device using BF16 on CUDA (matching Strassen
/// CUDA `Conv2d`'s BF16 requirement) and F32 on CPU.
pub(crate) fn upload_nchw_for_vae(
    ctx: &StepCtx,
    data: &[f32],
    shape: [usize; 4],
) -> Result<Tensor> {
    let t = if ctx.engine().is_cuda() {
        ctx.from_host_f32_as_bf16(data, shape)?
    } else {
        ctx.from_host_f32(data, shape)?
    };
    Ok(t.with_layout(Layout::Nchw))
}

/// Aspect-ratio-preserving center-crop + bilinear resize (`RoundingMode::HalfAwayFromZero`) for
/// SDXL `img2img` reference images so non-square inputs are never stretched or distorted.
pub fn center_crop_and_resize_rgb8(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::Config("SDXL init_image dimensions overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || rgb.len() != expected {
        return Err(Error::Config(format!(
            "SDXL init_image invalid buffer: len={} for {src_w}x{src_h}x3 -> {dst_w}x{dst_h}",
            rgb.len()
        )));
    }

    let lhs = u64::from(src_w) * u64::from(dst_h);
    let rhs = u64::from(dst_w) * u64::from(src_h);
    let (crop_w, crop_h) = if lhs > rhs {
        // Source is wider than target aspect ratio -> crop width symmetrically.
        let cw = ((u64::from(src_h) * u64::from(dst_w) + u64::from(dst_h) / 2) / u64::from(dst_h))
            .clamp(1, u64::from(src_w)) as u32;
        (cw, src_h)
    } else if lhs < rhs {
        // Source is taller than target aspect ratio -> crop height symmetrically.
        let ch = ((u64::from(src_w) * u64::from(dst_h) + u64::from(dst_w) / 2) / u64::from(dst_w))
            .clamp(1, u64::from(src_h)) as u32;
        (src_w, ch)
    } else {
        (src_w, src_h)
    };

    let cropped = if crop_w != src_w || crop_h != src_h {
        strassen_media::resize::center_crop_rgb_u8(rgb, src_w, src_h, crop_w, crop_h)
            .map_err(|e| Error::Config(format!("SDXL init_image center-crop failed: {e}")))?
    } else {
        rgb.to_vec()
    };

    strassen_media::resize::resize_bilinear_rgb8(
        &cropped,
        crop_w as usize,
        crop_h as usize,
        dst_w as usize,
        dst_h as usize,
        strassen_media::resize::RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| Error::Config(format!("SDXL init_image resize failed: {e}")))
}

fn validate_and_log_encoded_latent(clean_f32: &[f32], width: u32, height: u32) -> Result<()> {
    strassen_media::image::check_finite_rgb(clean_f32)
        .map_err(|e| Error::Kernel(format!("SDXL img2img encoded latent: {e}")))?;
    let n = clean_f32.len().max(1) as f64;
    let mean = clean_f32.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = (clean_f32
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n)
        .max(0.0);
    let std = var.sqrt();
    tracing::info!(
        width,
        height,
        elems = clean_f32.len(),
        mean,
        std,
        "SDXL img2img VAE encoded latent stats"
    );
    Ok(())
}

/// Encode an RGB8 `init_image` through [`VaeEncoder`] (`scaling_factor = 0.13025`) and forward-noise
/// to `start_step = sched.img2img_start_step(strength)` using [`DpmSolverMultistepScheduler::add_noise`].
#[allow(clippy::too_many_arguments)]
pub fn prepare_sdxl_img2img_latent(
    vae_encoder: &VaeEncoder,
    ctx: &StepCtx,
    init_rgb: &[u8],
    init_w: u32,
    init_h: u32,
    target_w: u32,
    target_h: u32,
    noise_f32: &[f32],
    sched: &DpmSolverMultistepScheduler,
    strength: f64,
) -> Result<(Vec<f32>, usize)> {
    let resized = center_crop_and_resize_rgb8(init_rgb, init_w, init_h, target_w, target_h)?;
    let nchw = rgb8_to_nchw_neg1_1(&resized, target_w, target_h)?;
    let rgb_tensor =
        upload_nchw_for_vae(ctx, &nchw, [1, 3, target_h as usize, target_w as usize])?;
    let clean_t = vae_encoder.encode_nchw(ctx, &rgb_tensor, true)?;
    let clean_f32 = ctx.to_host_f32(&clean_t)?;
    validate_and_log_encoded_latent(&clean_f32, target_w, target_h)?;
    let start_step = sched.img2img_start_step(strength);
    let noisy = sched.add_noise(&clean_f32, noise_f32, start_step);
    Ok((noisy, start_step))
}

/// Decode `[1, 4, H/8, W/8]` SDXL latents via [`VaeDecoder::decode_tiled`], run [`check_finite_rgb`],
/// and encode PNG RGB bytes!
pub fn decode_sdxl_latent_tiled_to_png(
    vae_decoder: &VaeDecoder,
    ctx: &StepCtx,
    latent_f32: &[f32],
    width: u32,
    height: u32,
    tile: VaeTileConfig,
) -> Result<Vec<u8>> {
    let h_lat = (height / SDXL_LATENT_SCALE) as usize;
    let w_lat = (width / SDXL_LATENT_SCALE) as usize;
    let z = upload_nchw_for_vae(ctx, latent_f32, [1, 4, h_lat, w_lat])?;
    let rgb_chw_f32 = vae_decoder.decode_tiled_to_host_f32(ctx, &z, true, tile)?;
    let (rgb_u8, _stats) = f32_chw_to_rgb_u8(&rgb_chw_f32, width, height)
        .map_err(|e| Error::Kernel(e.to_string()))?;
    encode_png_rgb(&rgb_u8, width, height).map_err(|e| Error::Kernel(e.to_string()))
}

/// Deterministic Box-Muller standard Gaussian `N(0, 1)` F32 noise vector.
pub fn deterministic_gaussian_f32(seed: u64, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    if state == 0 {
        state = 0x517c_c1b7_2722_0a95;
    }
    let mut next_u01 = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let s = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (((s >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    };
    while out.len() < count {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < count {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

#[cfg(feature = "cuda")]
struct WarmSdxlStepCache {
    batch: usize,
    h0: usize,
    w0: usize,
    seq_len: usize,
    ctx: StepCtx,
    state: sdxl::SdxlStepState,
    graph: strassen::v1::graph::StepGraph,
}

/// Build the exact [`WarmRunnerKey`] for SDXL (`SdxlPromptEncoder` + `SdxlUnet` + `VaeDecoder` +
/// lazy `VaeEncoder` + `StepGraph`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sdxl_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    text_encoder_1_sha256: Option<&str>,
    text_encoder_2_sha256: Option<&str>,
    allow_synthetic_conditioning: bool,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    let mut key = WarmRunnerKey::new(
        ModelFamily::Sdxl,
        device,
        vram_budget_bytes,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
    .with_flag(
        "allow_synthetic_conditioning",
        allow_synthetic_conditioning.to_string(),
    );
    if let Some(sha) = text_encoder_1_sha256 {
        key = key.with_companion("text_encoder", sha);
    }
    if let Some(sha) = text_encoder_2_sha256 {
        key = key.with_companion("text_encoder_2", sha);
    }
    key
}

/// Cached resident SDXL GPU runner held on `LoadedConstruction` across warm invokes
/// (`Engine` + `SdxlPromptEncoder` + `SdxlUnet` + `VaeDecoder` + lazy `VaeEncoder` + step graph).
#[cfg(feature = "cuda")]
pub(crate) struct WarmSdxlRunner {
    engine: Arc<Engine>,
    model_cfg: sdxl::SdxlConfig,
    vae_cfg: VaeConfig,
    prompt_encoder: Option<SdxlPromptEncoder>,
    unet: sdxl::SdxlUnet,
    vae_decoder: VaeDecoder,
    vae_encoder: Option<VaeEncoder>,
    vae_decoder_primed: bool,
    vae_encoder_primed_hw: Option<(u32, u32)>,
    vae_ctx: Option<StepCtx>,
    step_cache: Option<WarmSdxlStepCache>,
}

#[cfg(feature = "cuda")]
impl WarmSdxlRunner {
    /// Drop cached GPU step activation tensors and ephemeral scratch slabs before reclaiming VRAM
    /// on `Map(Level::Ram)`.
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.step_cache = None;
        self.vae_ctx = None;
        self.engine.release_ephemeral_buffers();
    }
}

#[cfg(feature = "cuda")]
struct SdxlDenoiseBatch {
    latents: Vec<(u64, Vec<f32>)>,
    cancelled: bool,
    global_step: u64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_sdxl_denoise_loop<W: Write>(
    request_id: &str,
    engine: &Engine,
    unet: &mut sdxl::SdxlUnet,
    ctx: &mut StepCtx,
    state: &mut sdxl::SdxlStepState,
    graph: &mut strassen::v1::graph::StepGraph,
    params: &GenerationParams,
    extras: &SdxlRequestExtras,
    img2img_clean_latent: Option<&[f32]>,
    h0: usize,
    w0: usize,
    cancel_flag: &AtomicBool,
    writer: &mut W,
    peak_vram_bytes: &mut u64,
) -> Result<SdxlDenoiseBatch> {
    let num_images = params.num_images.max(1);
    let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
    let mut global_step = 0u64;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(SdxlDenoiseBatch {
                latents: Vec::new(),
                cancelled: true,
                global_step,
            });
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let noise_f32 = deterministic_gaussian_f32(img_seed, 4 * h0 * w0);

        match extras.scheduler {
            SdxlSchedulerKind::Dpmpp2mKarras => {
                let mut sched = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(params.steps);
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let s = sched.img2img_start_step(extras.strength);
                    (sched.add_noise(clean, &noise_f32, s), s)
                } else {
                    (noise_f32, 0usize)
                };
                sched.set_begin_index(start_step);
                let total_steps = sched.timesteps().len().saturating_sub(start_step) as u64
                    * u64::from(num_images);

                for step_idx in start_step..sched.timesteps().len() {
                    if cancel_flag.load(Ordering::Acquire) {
                        return Ok(SdxlDenoiseBatch {
                            latents: Vec::new(),
                            cancelled: true,
                            global_step,
                        });
                    }
                    let step_t0 = Instant::now();
                    ctx.upload_f32_as_bf16_into(&mut state.latent_x, &latent_f32)?;
                    let t_val = sched.timesteps()[step_idx];
                    // `sigma = 0.0` sets `scale_model_input_factor(0.0) == 1.0` (exact DPM++ VP-SDE
                    // identity) and `sigma_next = 256.0` extracts `pred = (after - before) / 256.0`
                    // with exact power-of-2 exponent scaling.
                    unet.denoise_step(
                        ctx,
                        state,
                        Some(graph),
                        t_val,
                        0.0,
                        DPM_PRED_EXTRACT_DT,
                        params.guidance_scale,
                    )?;
                    engine.sync_compute()?;
                    let after_f32 = ctx.to_host_f32(&state.latent_x)?;
                    let inv_dt = (1.0 / DPM_PRED_EXTRACT_DT) as f32;
                    let pred_f32: Vec<f32> = after_f32
                        .iter()
                        .zip(latent_f32.iter())
                        .map(|(&a, &b)| (a - b) * inv_dt)
                        .collect();
                    sched.step_in_place(&mut latent_f32, &pred_f32, step_idx);

                    if let Some((used, _)) = engine.mem_info() {
                        *peak_vram_bytes = (*peak_vram_bytes).max(used);
                    }
                    global_step += 1;
                    let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                    send_progress_frame(
                        writer,
                        request_id,
                        "denoising",
                        global_step,
                        total_steps.max(1),
                        step_ms,
                        global_step,
                    )?;
                }
                denoised_latents.push((img_seed, latent_f32));
            }
            SdxlSchedulerKind::Euler | SdxlSchedulerKind::EulerKarras => {
                let scfg = if extras.scheduler == SdxlSchedulerKind::EulerKarras {
                    SdxlSchedulerConfig::sdxl_karras()
                } else {
                    SdxlSchedulerConfig::sdxl_base()
                };
                let sched = build_sdxl_schedule(&scfg, params.steps);
                let (init_latent, start_step) = if let Some(clean) = img2img_clean_latent {
                    let n_steps = sched.timesteps.len();
                    let s_idx = ((1.0 - extras.strength) * (n_steps as f64))
                        .round()
                        .clamp(0.0, n_steps.saturating_sub(1) as f64)
                        as usize;
                    let sigma_start = sched.sigmas[s_idx] as f32;
                    let noisy: Vec<f32> = clean
                        .iter()
                        .zip(noise_f32.iter())
                        .map(|(&c, &n)| c + n * sigma_start)
                        .collect();
                    (noisy, s_idx)
                } else {
                    let init_sigma = sched.init_noise_sigma as f32;
                    (noise_f32.iter().map(|&x| x * init_sigma).collect(), 0usize)
                };
                ctx.upload_f32_as_bf16_into(&mut state.latent_x, &init_latent)?;
                let total_steps = (sched.timesteps.len().saturating_sub(start_step) as u64)
                    * u64::from(num_images);

                for step_idx in start_step..sched.timesteps.len() {
                    let t_val = sched.timesteps[step_idx];
                    if cancel_flag.load(Ordering::Acquire) {
                        return Ok(SdxlDenoiseBatch {
                            latents: Vec::new(),
                            cancelled: true,
                            global_step,
                        });
                    }
                    let step_t0 = Instant::now();
                    unet.denoise_step(
                        ctx,
                        state,
                        Some(graph),
                        t_val,
                        sched.sigmas[step_idx],
                        sched.sigmas[step_idx + 1],
                        params.guidance_scale,
                    )?;
                    engine.sync_compute()?;
                    if let Some((used, _)) = engine.mem_info() {
                        *peak_vram_bytes = (*peak_vram_bytes).max(used);
                    }
                    global_step += 1;
                    let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                    send_progress_frame(
                        writer,
                        request_id,
                        "denoising",
                        global_step,
                        total_steps.max(1),
                        step_ms,
                        global_step,
                    )?;
                }
                let final_lat = ctx.to_host_f32(&state.latent_x)?;
                denoised_latents.push((img_seed, final_lat));
            }
        }
    }

    Ok(SdxlDenoiseBatch {
        latents: denoised_latents,
        cancelled: false,
        global_step,
    })
}

#[cfg(feature = "cuda")]
fn build_synthetic_sdxl_conditioning(
    model_cfg: &sdxl::SdxlConfig,
    params: &GenerationParams,
) -> SdxlHostConditioning {
    let batch = if params.guidance_scale > 1.0 { 2 } else { 1 };
    let seq_len = SDXL_DEFAULT_TEXT_TOKENS as usize;
    let text_dim = model_cfg.cross_attention_dim as usize;
    let pooled_dim = (model_cfg.add_embed_in_dim as usize)
        .saturating_sub(6 * model_cfg.addition_time_embed_dim);
    let prompt_embeds_f32 =
        deterministic_gaussian_f32(params.seed ^ 0x5344_584c_0001, batch * seq_len * text_dim);
    let pooled_embeds_f32 =
        deterministic_gaussian_f32(params.seed ^ 0x5344_584c_0002, batch * pooled_dim);
    let time_ids = sdxl_time_ids(params.height, params.width);
    let mut add_emb_in_bf16 =
        Vec::with_capacity(batch * (model_cfg.add_embed_in_dim as usize) * 2);
    for b in 0..batch {
        add_emb_in_bf16.extend_from_slice(&sdxl_pack_add_embedding_input_bf16(
            &pooled_embeds_f32[b * pooled_dim..(b + 1) * pooled_dim],
            time_ids,
            model_cfg.addition_time_embed_dim,
        ));
    }
    SdxlHostConditioning {
        batch,
        seq_len,
        prompt_embeds_f32,
        pooled_embeds_f32,
        add_emb_in_bf16,
        used_zero_uncond: false,
        clip_passes_executed: 0,
    }
}

/// Live CUDA GPU execution for SDXL using real [`SdxlPromptEncoder`],
/// [`DpmSolverMultistepScheduler`] (30-step DPM++ 2M Karras), [`VaeEncoder`] (img2img), and
/// [`VaeDecoder::decode_tiled`] + [`check_finite_rgb`], with warm runner residency caching on
/// `LoadedConstruction` when VRAM permits co-residency.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sdxl_real_gpu_pipeline<W: Write>(
    request_id: &str,
    primary_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    all_checkpoints: &[Arc<Checkpoint>],
    fallback_tokenizer_1: Option<Arc<Tokenizer>>,
    fallback_tokenizer_2: Option<Arc<Tokenizer>>,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &SdxlRequestExtras,
    allow_synthetic_conditioning: bool,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    use sdxl::options::sdxl_unet_default_quant_policy;
    use sdxl::{SdxlConfig, SdxlModel, SdxlStepState, SdxlUnet};
    use strassen::engine::EngineConfig;
    use strassen::v1::graph::StepGraph;

    // Dual CLIP + SDXL UNet + VAE fit comfortably co-resident in >= 10 GiB VRAM.
    const SDXL_CORESIDENT_MIN_VRAM: u64 = 10 * 1024 * 1024 * 1024;

    let vae_source = vae_checkpoint
        .clone()
        .or_else(|| {
            primary_checkpoint
                .header()
                .component("vae")
                .is_some()
                .then(|| Arc::clone(&primary_checkpoint))
        })
        .ok_or_else(|| {
            Error::Config(
                "SDXL checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                    .into(),
            )
        })?;

    let mut peak_vram_bytes = 0u64;
    let h0 = (params.height / SDXL_LATENT_SCALE) as usize;
    let w0 = (params.width / SDXL_LATENT_SCALE) as usize;
    let num_images = params.num_images.max(1);

    if vram_budget_bytes >= SDXL_CORESIDENT_MIN_VRAM {
        let te1_sha = all_checkpoints
            .iter()
            .find(|ck| ck.header().component("text_encoder").is_some())
            .map(|ck| ck.id().sha256.as_str());
        let te2_sha = all_checkpoints
            .iter()
            .find(|ck| ck.header().component("text_encoder_2").is_some())
            .map(|ck| ck.id().sha256.as_str());
        let quant_policy = sdxl_unet_default_quant_policy();
        let warm_key = build_sdxl_warm_key(
            device,
            vram_budget_bytes,
            &primary_checkpoint.id().sha256,
            &vae_source.id().sha256,
            te1_sha,
            te2_sha,
            allow_synthetic_conditioning,
            quant_policy.clone(),
        );
        let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
        if let Some(ev_dev) = evicted_device {
            let _ = strassen::alloc::reclaim_idle(ev_dev, true);
        }
        let mut warm = match cached {
            Some(WarmRunner::Sdxl(runner)) => *runner,
            _ => {
                let engine = Engine::cuda(
                    EngineConfig::new()
                        .with_device(device)
                        .with_sidecar_path(sidecar_path)
                        .with_vmm_streaming(true)
                        .with_optional_vram_budget_bytes(vram_cap_bytes),
                )?;
                let model_cfg = SdxlConfig::from_component(
                    primary_checkpoint
                        .component("unet")
                        .map_err(|e| Error::Weights(e.to_string()))?,
                )
                .map_err(|e| Error::Config(e.to_string()))?;
                let vae_cfg = VaeConfig::from_component(
                    vae_source
                        .component("vae")
                        .map_err(|e| Error::Weights(e.to_string()))?,
                )
                .unwrap_or_else(|_| VaeConfig::sdxl());
                let prompt_encoder = try_load_sdxl_prompt_encoder(
                    Arc::clone(&engine),
                    all_checkpoints,
                    fallback_tokenizer_1,
                    fallback_tokenizer_2,
                )?;
                if prompt_encoder.is_none() && !allow_synthetic_conditioning {
                    return Err(Error::Config(
                        "SDXL prompt conditioning requires `text_encoder` + `text_encoder_2` weights and tokenizers; refusing silent fallback to random embeddings".into(),
                    ));
                }
                let act_est = SdxlModel::new(model_cfg.clone()).estimate_activation_bytes_for(
                    params.width.max(1024),
                    params.height.max(1024),
                    2,
                );
                let unet_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&primary_checkpoint),
                    "unet",
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), act_est);
                let unet = SdxlUnet::load(model_cfg.clone(), &unet_loader)?;
                let vae_dec_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&vae_source),
                    "vae",
                    QuantPolicy::force_bf16(),
                )?;
                let vae_decoder = VaeDecoder::load(vae_cfg.clone(), &vae_dec_loader)?;
                // Pre-warm cuDNN 9 NHWC Graph Conv2d scratch for the largest default VAE decoder tile
                // (`1×256×512×512 -> 128, 3×3, pad=1, stride=1`) so first VAE decode never triggers a
                // post-capture cuDNN scratch reallocation underneath resident UNet CUDA graphs.
                let _ = engine.prepare_cudnn_conv2d(1, 256, 512, 512, 128, 3, 3, 1, 1, 1, 1);
                WarmSdxlRunner {
                    engine,
                    model_cfg,
                    vae_cfg,
                    prompt_encoder,
                    unet,
                    vae_decoder,
                    vae_encoder: None,
                    vae_decoder_primed: false,
                    vae_encoder_primed_hw: None,
                    vae_ctx: None,
                    step_cache: None,
                }
            }
        };

        let run_res = (|| -> Result<(Vec<GeneratedImage>, bool, u64)> {
            // Phase 1: Dual-CLIP prompt conditioning on resident `SdxlPromptEncoder`.
            let conditioning = if let Some(ref prompt_encoder) = warm.prompt_encoder {
                let clip_ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?;
                let cond = encode_sdxl_conditioning(
                    prompt_encoder,
                    &clip_ctx,
                    &params.prompt,
                    &params.negative_prompt,
                    params.guidance_scale,
                    params.width,
                    params.height,
                    warm.model_cfg.addition_time_embed_dim,
                )?;
                if let Some((used, _)) = warm.engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }
                cond
            } else {
                build_synthetic_sdxl_conditioning(&warm.model_cfg, params)
            };

            // Phase 2 (optional img2img): Lazily load `VaeEncoder` and encode center-cropped `init_image`.
            let img2img_clean_latent: Option<Vec<f32>> = if let Some(ref src) = extras.init_image {
                let (iw, ih, irgb) = decode_sdxl_media_rgb(src)?;
                if warm.vae_encoder.is_none() {
                    let vae_enc_loader = WeightLoader::from_checkpoint_live(
                        Arc::clone(&warm.engine),
                        Arc::clone(&vae_source),
                        "vae",
                        QuantPolicy::force_bf16(),
                    )?;
                    warm.vae_encoder =
                        Some(VaeEncoder::load(warm.vae_cfg.clone(), &vae_enc_loader)?);
                }
                let vae_enc = warm
                    .vae_encoder
                    .as_ref()
                    .expect("SDXL VaeEncoder initialized above");
                let enc_ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?;
                let resized =
                    center_crop_and_resize_rgb8(&irgb, iw, ih, params.width, params.height)?;
                let nchw = rgb8_to_nchw_neg1_1(&resized, params.width, params.height)?;
                let rgb_t = upload_nchw_for_vae(
                    &enc_ctx,
                    &nchw,
                    [1, 3, params.height as usize, params.width as usize],
                )?;
                let clean = vae_enc.encode_nchw(&enc_ctx, &rgb_t, true)?;
                let enc_hw = (params.width, params.height);
                if warm.vae_encoder_primed_hw != Some(enc_hw) {
                    warm.vae_encoder_primed_hw = Some(enc_hw);
                    // Defense-in-depth for older sidecars without `strassen_cudnn_scratch_generation`:
                    // invalidate resident UNet graphs after `VaeEncoder` runs at a new resolution.
                    if !warm.engine.has_cudnn_scratch_generation()
                        && let Some(ref mut sc) = warm.step_cache
                    {
                        sc.graph.invalidate_all();
                    }
                }
                let clean_f32 = enc_ctx.to_host_f32(&clean)?;
                validate_and_log_encoded_latent(&clean_f32, params.width, params.height)?;
                Some(clean_f32)
            } else {
                None
            };

            // Phase 3: Reuse resident UNet & step state/graph when `(batch, h0, w0, seq_len)` matches.
            let reuse_step = warm.step_cache.as_ref().is_some_and(|sc| {
                sc.batch == conditioning.batch
                    && sc.h0 == h0
                    && sc.w0 == w0
                    && sc.seq_len == conditioning.seq_len
            });
            if !reuse_step {
                warm.step_cache = None;
                let ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?;
                let state = SdxlStepState::allocate(
                    &ctx,
                    &warm.model_cfg,
                    conditioning.batch,
                    h0,
                    w0,
                    conditioning.seq_len,
                )?;
                warm.step_cache = Some(WarmSdxlStepCache {
                    batch: conditioning.batch,
                    h0,
                    w0,
                    seq_len: conditioning.seq_len,
                    ctx,
                    state,
                    graph: StepGraph::new(true),
                });
            }
            let step_cache = warm
                .step_cache
                .as_mut()
                .expect("SDXL step_cache initialized above");
            step_cache.ctx.upload_f32_as_bf16_into(
                &mut step_cache.state.prompt_embeds,
                &conditioning.prompt_embeds_f32,
            )?;
            step_cache.ctx.upload_bf16_into(
                &mut step_cache.state.add_emb_in,
                &conditioning.add_emb_in_bf16,
            )?;

            let SdxlDenoiseBatch {
                latents: denoised_latents,
                cancelled,
                global_step,
            } = run_sdxl_denoise_loop(
                request_id,
                &warm.engine,
                &mut warm.unet,
                &mut step_cache.ctx,
                &mut step_cache.state,
                &mut step_cache.graph,
                params,
                extras,
                img2img_clean_latent.as_deref(),
                h0,
                w0,
                cancel_flag,
                writer,
                &mut peak_vram_bytes,
            )?;
            if cancelled {
                return Ok((Vec::new(), true, peak_vram_bytes));
            }

            // Phase 5: Tiled VAE decode on resident `VaeDecoder` + `check_finite_rgb` (reusing persistent `vae_ctx`).
            if warm.vae_ctx.is_none() {
                warm.vae_ctx = Some(StepCtx::with_engine(
                    Arc::clone(&warm.engine),
                    64 * 1024 * 1024,
                )?);
            }
            let dec_ctx = warm.vae_ctx.as_ref().expect("SDXL vae_ctx initialized above");
            let tile_cfg = VaeTileConfig::for_vram(warm.engine.vram_budget_bytes());
            let mut images = Vec::with_capacity(denoised_latents.len());
            for (img_idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok((Vec::new(), true, peak_vram_bytes));
                }
                dec_ctx.begin_step();
                let decode_t0 = Instant::now();
                let png_bytes = decode_sdxl_latent_tiled_to_png(
                    &warm.vae_decoder,
                    dec_ctx,
                    &latent_f32,
                    params.width,
                    params.height,
                    tile_cfg,
                )?;
                if !warm.vae_decoder_primed {
                    warm.vae_decoder_primed = true;
                    // Defense-in-depth for older sidecars without `strassen_cudnn_scratch_generation`:
                    // invalidate resident UNet graphs after the first `VaeDecoder` run.
                    if !warm.engine.has_cudnn_scratch_generation()
                        && let Some(ref mut sc) = warm.step_cache
                    {
                        sc.graph.invalidate_all();
                    }
                }
                if let Some((used, _)) = warm.engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }
                let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
                send_progress_frame(
                    writer,
                    request_id,
                    "decoding",
                    (img_idx as u64) + 1,
                    u64::from(num_images),
                    decode_ms,
                    global_step + (img_idx as u64) + 1,
                )?;
                images.push(GeneratedImage {
                    png_bytes,
                    width: params.width,
                    height: params.height,
                    seed: img_seed,
                });
            }
            Ok((images, false, peak_vram_bytes))
        })();

        if run_res.is_ok() {
            warm_cache.insert(warm_key, WarmRunner::Sdxl(Box::new(warm)));
        }
        return run_res;
    }

    // Constrained-VRAM fallback (< 10 GiB): drop each phase before loading the next.
    if let Some(ev_dev) = warm_cache.clear() {
        let _ = strassen::alloc::reclaim_idle(ev_dev, true);
    }
    let engine = Engine::cuda(
        EngineConfig::new()
            .with_device(device)
            .with_sidecar_path(sidecar_path)
            .with_vmm_streaming(true)
            .with_optional_vram_budget_bytes(vram_cap_bytes),
    )?;
    let model_cfg = SdxlConfig::from_component(
        primary_checkpoint
            .component("unet")
            .map_err(|e| Error::Weights(e.to_string()))?,
    )
    .map_err(|e| Error::Config(e.to_string()))?;

    // Phase 1: Real dual-CLIP prompt conditioning (`SdxlPromptEncoder` + zero-uncond CFG).
    let conditioning = if let Some(prompt_encoder) = try_load_sdxl_prompt_encoder(
        Arc::clone(&engine),
        all_checkpoints,
        fallback_tokenizer_1,
        fallback_tokenizer_2,
    )? {
        let clip_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
        let cond = encode_sdxl_conditioning(
            &prompt_encoder,
            &clip_ctx,
            &params.prompt,
            &params.negative_prompt,
            params.guidance_scale,
            params.width,
            params.height,
            model_cfg.addition_time_embed_dim,
        )?;
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }
        // Release dual-CLIP weights before loading UNet so VRAM stays bounded.
        drop(prompt_encoder);
        let _ = strassen::alloc::reclaim_idle(device, true);
        cond
    } else if allow_synthetic_conditioning {
        build_synthetic_sdxl_conditioning(&model_cfg, params)
    } else {
        return Err(Error::Config(
            "SDXL prompt conditioning requires `text_encoder` + `text_encoder_2` weights and tokenizers; refusing silent fallback to random embeddings".into(),
        ));
    };

    // Phase 2 (optional img2img): Encode `init_image` via `VaeEncoder::encode_nchw(..., true)`.
    let img2img_clean_latent: Option<Vec<f32>> = if let Some(ref src) = extras.init_image {
        let (iw, ih, irgb) = decode_sdxl_media_rgb(src)?;
        let vae_cfg = VaeConfig::from_component(
            vae_source
                .component("vae")
                .map_err(|e| Error::Weights(e.to_string()))?,
        )
        .unwrap_or_else(|_| VaeConfig::sdxl());
        let vae_loader = WeightLoader::from_checkpoint_live(
            Arc::clone(&engine),
            Arc::clone(&vae_source),
            "vae",
            QuantPolicy::force_bf16(),
        )?;
        let vae_enc = VaeEncoder::load(vae_cfg, &vae_loader)?;
        let enc_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
        let resized = center_crop_and_resize_rgb8(&irgb, iw, ih, params.width, params.height)?;
        let nchw = rgb8_to_nchw_neg1_1(&resized, params.width, params.height)?;
        let rgb_t =
            upload_nchw_for_vae(&enc_ctx, &nchw, [1, 3, params.height as usize, params.width as usize])?;
        let clean = vae_enc.encode_nchw(&enc_ctx, &rgb_t, true)?;
        let clean_f32 = enc_ctx.to_host_f32(&clean)?;
        validate_and_log_encoded_latent(&clean_f32, params.width, params.height)?;
        drop(vae_enc);
        let _ = strassen::alloc::reclaim_idle(device, true);
        Some(clean_f32)
    } else {
        None
    };

    // Phase 3: Load SDXL UNet and denoise all requested batch images.
    let act_est = SdxlModel::new(model_cfg.clone()).estimate_activation_bytes_for(
        params.width,
        params.height,
        conditioning.batch as u32,
    );
    let unet_loader = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        Arc::clone(&primary_checkpoint),
        "unet",
        sdxl_unet_default_quant_policy(),
    )?
    .with_vram_budget(engine.vram_budget_bytes(), act_est);
    let mut unet = SdxlUnet::load(model_cfg.clone(), &unet_loader)?;
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
    let mut state = SdxlStepState::allocate(
        &ctx,
        &model_cfg,
        conditioning.batch,
        h0,
        w0,
        conditioning.seq_len,
    )?;
    ctx.upload_f32_as_bf16_into(&mut state.prompt_embeds, &conditioning.prompt_embeds_f32)?;
    ctx.upload_bf16_into(&mut state.add_emb_in, &conditioning.add_emb_in_bf16)?;
    let mut graph = StepGraph::new(true);

    let SdxlDenoiseBatch {
        latents: denoised_latents,
        cancelled,
        global_step,
    } = run_sdxl_denoise_loop(
        request_id,
        &engine,
        &mut unet,
        &mut ctx,
        &mut state,
        &mut graph,
        params,
        extras,
        img2img_clean_latent.as_deref(),
        h0,
        w0,
        cancel_flag,
        writer,
        &mut peak_vram_bytes,
    )?;
    if cancelled {
        return Ok((Vec::new(), true, peak_vram_bytes));
    }

    // Phase 4: Release UNet weights & reclaim driver pages BEFORE tiled VAE decode.
    drop(graph);
    drop(state);
    drop(ctx);
    drop(unet);
    let _ = strassen::alloc::reclaim_idle(device, true);

    // Phase 5: Tiled VAE decode (`VaeDecoder::decode_tiled`) + `check_finite_rgb` integrity gate.
    let vae_cfg = VaeConfig::from_component(
        vae_source
            .component("vae")
            .map_err(|e| Error::Weights(e.to_string()))?,
    )
    .unwrap_or_else(|_| VaeConfig::sdxl());
    let vae_loader = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        vae_source,
        "vae",
        QuantPolicy::force_bf16(),
    )?;
    let vae_decoder = VaeDecoder::load(vae_cfg, &vae_loader)?;
    let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;

    let mut images = Vec::with_capacity(denoised_latents.len());
    for (img_idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        let decode_t0 = Instant::now();
        let png_bytes = decode_sdxl_latent_tiled_to_png(
            &vae_decoder,
            &dec_ctx,
            &latent_f32,
            params.width,
            params.height,
            VaeTileConfig::for_vram(engine.vram_budget_bytes()),
        )?;
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(
            writer,
            request_id,
            "decoding",
            (img_idx as u64) + 1,
            u64::from(num_images),
            decode_ms,
            global_step + (img_idx as u64) + 1,
        )?;
        images.push(GeneratedImage {
            png_bytes,
            width: params.width,
            height: params.height,
            seed: img_seed,
        });
    }

    Ok((images, false, peak_vram_bytes))
}

#[cfg(feature = "cuda")]
fn decode_sdxl_media_rgb(src: &MediaSource) -> Result<(u32, u32, Vec<u8>)> {
    match src {
        MediaSource::InlineRgb { width, height, rgb } => {
            let expected = (*width as usize)
                .checked_mul(*height as usize)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| Error::Config("SDXL inline init_image dimensions overflow".into()))?;
            if *width == 0 || *height == 0 || rgb.len() != expected {
                return Err(Error::Config(format!(
                    "SDXL inline init_image buffer length {} != {width}x{height}x3 ({expected})",
                    rgb.len()
                )));
            }
            Ok((*width, *height, rgb.clone()))
        }
        MediaSource::Path(path) => strassen_media::image::decode_image_file_rgb(path)
            .map_err(|e| Error::Config(format!("SDXL init_image decode failed: {e}"))),
        _ => Err(Error::Config(
            "SDXL `init_image` must be a file path or inline RGB buffer".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use sdxl::clip::{
        CLIP_BOS_TOKEN_ID, CLIP_EOS_TOKEN_ID, ClipActivation, ClipTextConfig, ClipTextEncoder,
        SdxlClipTokenizerPair,
    };
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::kernels::QuantLane;
    use strassen::tokenizer::Tokenizer;
    use strassen::v1::weights::WeightLoader;

    use super::*;

    fn tiny_clip_tokenizer() -> Tokenizer {
        let doc = json!({
            "version": "1.0",
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 49406, "content": "<|startoftext|>", "special": true },
                { "id": 49407, "content": "<|endoftext|>", "special": true }
            ],
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false },
            "model": {
                "type": "BPE",
                "vocab": {
                    "<pad>": 0,
                    "a": 1, "b": 2, "c": 3, "t": 4, "Ġ": 5,
                    "Ġc": 6, "Ġca": 7, "Ġcat": 8,
                    "<|startoftext|>": CLIP_BOS_TOKEN_ID,
                    "<|endoftext|>": CLIP_EOS_TOKEN_ID
                },
                "merges": ["Ġ c", "Ġc a", "Ġca t"]
            }
        });
        Tokenizer::from_json_bytes(doc.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn sdxl_real_dual_clip_zero_uncond_dpmpp_2m_karras_img2img_and_tiled_vae_decode() {
        let engine = Engine::cpu(strassen::kernels::SmArch::Sm120);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();

        // 1. Real `SdxlPromptEncoder` (tiny dual CLIP ViT-L + ViT-bigG) with zero-uncond CFG rule!
        let mut cfg1 = ClipTextConfig::sdxl_vit_l();
        cfg1.vocab_size = 49408;
        cfg1.hidden_size = 16;
        cfg1.intermediate_size = 32;
        cfg1.num_hidden_layers = 1;
        cfg1.num_attention_heads = 2;
        cfg1.max_position_embeddings = 8;
        cfg1.projection_dim = 16;
        cfg1.activation = ClipActivation::QuickGelu;
        cfg1.with_projection = false;

        let mut cfg2 = ClipTextConfig::sdxl_vit_bigg();
        cfg2.vocab_size = 49408;
        cfg2.hidden_size = 24;
        cfg2.intermediate_size = 48;
        cfg2.num_hidden_layers = 1;
        cfg2.num_attention_heads = 2;
        cfg2.max_position_embeddings = 8;
        cfg2.projection_dim = 24;
        cfg2.with_projection = true;

        let w1 = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 11);
        let w2 = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 22);
        let enc1 = ClipTextEncoder::load(cfg1, &w1).unwrap();
        let enc2 = ClipTextEncoder::load(cfg2, &w2).unwrap();
        let pair = SdxlClipTokenizerPair::from_tokenizers(tiny_clip_tokenizer(), tiny_clip_tokenizer())
            .with_max_len(8)
            .unwrap();
        let prompt_enc = SdxlPromptEncoder::new(pair, enc1, enc2).unwrap();

        // Empty negative prompt + guidance 7.5 => zero-uncond CFG (`used_zero_uncond == true`, 1 pass).
        let cond_zero = encode_sdxl_conditioning(
            &prompt_enc,
            &ctx,
            "a cat",
            "",
            7.5,
            1024,
            1024,
            16,
        )
        .unwrap();
        assert_eq!(cond_zero.batch, 2);
        assert_eq!(cond_zero.seq_len, 8);
        assert!(cond_zero.used_zero_uncond);
        assert_eq!(cond_zero.clip_passes_executed, 1);
        assert_eq!(cond_zero.prompt_embeds_f32.len(), 2 * 8 * (16 + 24));
        // Batch slot 0 (negative) must be all zeros!
        assert!(cond_zero.prompt_embeds_f32[..8 * 40].iter().all(|&v| v == 0.0));
        assert!(cond_zero.pooled_embeds_f32[..24].iter().all(|&v| v == 0.0));

        // Non-empty negative prompt => 2 CLIP passes (`used_zero_uncond == false`).
        let cond_neg = encode_sdxl_conditioning(
            &prompt_enc,
            &ctx,
            "a cat",
            "a b",
            7.5,
            1024,
            1024,
            16,
        )
        .unwrap();
        assert!(!cond_neg.used_zero_uncond);
        assert_eq!(cond_neg.clip_passes_executed, 2);

        // 2. Real 30-step DPM++ 2M Karras scheduler + img2img `VaeEncoder` + tiled `VaeDecoder` + `check_finite_rgb`!
        let mut vae_cfg = sdxl::vae::VaeConfig::sdxl();
        vae_cfg.block_out_channels = vec![8, 8];
        vae_cfg.layers_per_block = 1;
        vae_cfg.norm_num_groups = 4;
        // Scale factor is 2^(len-1) = 2 for 2 blocks -> 16x16 image -> 8x8 latent.
        let vw = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 33);
        let vae_enc = VaeEncoder::load(vae_cfg.clone(), &vw).unwrap();
        let vae_dec = VaeDecoder::load(vae_cfg, &vw).unwrap();

        let sched = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(SDXL_DPMPP_DEFAULT_STEPS);
        assert_eq!(sched.num_inference_steps(), 30);

        let init_rgb = vec![140u8; 16 * 16 * 3];
        let noise = deterministic_gaussian_f32(77, 4 * 8 * 8);
        let (noisy_lat, start_step) = prepare_sdxl_img2img_latent(
            &vae_enc, &ctx, &init_rgb, 16, 16, 16, 16, &noise, &sched, 0.5,
        )
        .unwrap();
        assert_eq!(start_step, 15);
        assert_eq!(noisy_lat.len(), 4 * 8 * 8);

        // Run a real 2nd-order DPM++ 2M step over the img2img latent.
        let mut sched_mut = sched;
        let mut sample = noisy_lat;
        let zero_pred = vec![0.0f32; sample.len()];
        sched_mut.step_in_place(&mut sample, &zero_pred, start_step);
        assert!(sample.iter().all(|v| v.is_finite()));

        // Decode with `VaeDecoder::decode_tiled` (`tile = 6`, `overlap = 2` -> 2x2 tiles over 8x8 latent)
        // and verify `check_finite_rgb` + valid PNG!
        let z = ctx.from_host_f32(&sample, [1, 4, 8, 8]).unwrap();
        let decoded = vae_dec
            .decode_tiled(&ctx, &z, true, VaeTileConfig::new(6, 2).unwrap())
            .unwrap();
        let rgb_chw = ctx.to_host_f32(&decoded).unwrap();
        check_finite_rgb(&rgb_chw).unwrap();
        let (rgb_u8, _) = f32_chw_to_rgb_u8(&rgb_chw, 16, 16).unwrap();
        let png = encode_png_rgb(&rgb_u8, 16, 16).unwrap();
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // 3. Request extras parsing (`dpmpp_2m_karras` default, `strength` validation).
        let extras = SdxlRequestExtras::from_payload(
            &json!({ "scheduler": "dpmpp_2m_karras", "strength": 0.65 }),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(extras.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);
        assert!((extras.strength - 0.65).abs() < 1e-6);
        assert!(
            SdxlRequestExtras::from_payload(&json!({ "strength": 1.5 }), &BTreeMap::new()).is_err()
        );
    }

    #[test]
    fn sdxl_load_clip_tokenizer_from_vocab_and_merges_and_json_fallback() {
        let vocab = serde_json::to_vec(&json!({
            "!": 0,
            "a</w>": 1,
            "c": 2,
            "a": 3,
            "t</w>": 4,
            "ca": 5,
            "cat</w>": 6,
            "<|startoftext|>": 49406,
            "<|endoftext|>": 49407
        }))
        .unwrap();
        let merges = b"#version: 0.2\nc a\nca t</w>\n".to_vec();
        let special_1 = serde_json::to_vec(&json!({
            "bos_token": "<|startoftext|>",
            "eos_token": "<|endoftext|>",
            "pad_token": "<|endoftext|>"
        }))
        .unwrap();
        let special_2 = serde_json::to_vec(&json!({
            "bos_token": "<|startoftext|>",
            "eos_token": "<|endoftext|>",
            "pad_token": { "content": "!" }
        }))
        .unwrap();

        let mut assets_1: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
        assets_1.insert("vocab.json", vocab.clone());
        assets_1.insert("merges.txt", merges.clone());
        assets_1.insert("special_tokens_map.json", special_1);

        let names_1: Vec<&str> = assets_1.keys().copied().collect();
        let tok1 = load_clip_tokenizer_from_assets(&names_1, "tokenizer", |k| {
            assets_1.get(k).cloned()
        })
        .expect("CLIP BPE tokenizer_1 must load from vocab.json + merges.txt without tokenizer.json");

        let mut assets_2: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
        assets_2.insert("tokenizer_2/vocab.json", vocab);
        assets_2.insert("tokenizer_2/merges.txt", merges);
        assets_2.insert("tokenizer_2/special_tokens_map.json", special_2);

        let names_2: Vec<&str> = assets_2.keys().copied().collect();
        let tok2 = load_clip_tokenizer_from_assets(&names_2, "tokenizer_2", |k| {
            assets_2.get(k).cloned()
        })
        .expect("CLIP BPE tokenizer_2 must load from nested vocab.json + merges.txt");

        let pair = sdxl::clip::SdxlClipTokenizerPair::from_tokenizers(tok1, tok2)
            .with_max_len(8)
            .unwrap();
        let enc = pair.encode("a cat");
        assert_eq!(enc.input_ids_1.len(), 8);
        assert_eq!(enc.input_ids_2.len(), 8);
        assert_eq!(enc.input_ids_1[0], 49406);
        assert_eq!(enc.input_ids_1[1], 1); // "a</w>"
        assert_eq!(enc.input_ids_1[2], 6); // "cat</w>"
        assert_eq!(enc.input_ids_1[3], 49407); // EOS
        assert_eq!(enc.input_ids_1[4], 49407); // CLIP-1 pad = EOS
        assert_eq!(enc.input_ids_2[3], 49407); // EOS
        assert_eq!(enc.input_ids_2[4], 0); // CLIP-2 pad = "!" (0)
        assert_eq!(enc.eos_pos_2, 3);
    }

    #[test]
    fn sdxl_center_crop_and_resize_preserves_aspect_and_rejects_bad_length() {
        // Landscape 8x4 with red left/right margins (x < 2 or x >= 6) and green center 4x4.
        let mut landscape = vec![0u8; 8 * 4 * 3];
        for y in 0..4 {
            for x in 0..8 {
                let off = (y * 8 + x) * 3;
                if (2..6).contains(&x) {
                    landscape[off..off + 3].copy_from_slice(&[0, 200, 0]);
                } else {
                    landscape[off..off + 3].copy_from_slice(&[250, 0, 0]);
                }
            }
        }
        // Center-cropping 8x4 to square 4x4 discards the red margins completely!
        let sq = center_crop_and_resize_rgb8(&landscape, 8, 4, 4, 4).unwrap();
        assert_eq!(sq.len(), 4 * 4 * 3);
        for px in sq.as_chunks::<3>().0 {
            assert_eq!(px, &[0, 200, 0]);
        }

        // Portrait 4x8 with blue top/bottom margins and green center 4x4.
        let mut portrait = vec![0u8; 4 * 8 * 3];
        for y in 0..8 {
            for x in 0..4 {
                let off = (y * 4 + x) * 3;
                if (2..6).contains(&y) {
                    portrait[off..off + 3].copy_from_slice(&[0, 220, 0]);
                } else {
                    portrait[off..off + 3].copy_from_slice(&[0, 0, 250]);
                }
            }
        }
        let sq_p = center_crop_and_resize_rgb8(&portrait, 4, 8, 6, 6).unwrap();
        assert_eq!(sq_p.len(), 6 * 6 * 3);
        for px in sq_p.as_chunks::<3>().0 {
            assert_eq!(px, &[0, 220, 0]);
        }

        // Invalid length fails loudly.
        assert!(center_crop_and_resize_rgb8(&[0u8; 10], 4, 4, 4, 4).is_err());
    }
}
