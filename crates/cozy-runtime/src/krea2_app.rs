//! Real prompt-conditioned `krea-2` (Raw & Turbo) handler (`xs-238` Tier 2).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Krea2` execution to:
//! - Live `cozy-llama` IPC Qwen3-VL-4B 12-layer tapped hidden-state extraction
//!   (`KREA2_TEXT_LAYER_OUT_INDICES = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34]`,
//!   `hf_hidden_state_index = false`, `drop_idx = 34`, `max_length = 546`, Qwen-Image chat template)
//!   via [`crate::llm_client`] or precomputed `.safetensors` override (refusing silent fallback!).
//! - [`krea_2::Krea2Pipeline`] (12.8B single-stream GQA gated DiT with `Krea2TextFusion`,
//!   `Krea2ShiftSchedule`, Krea CFG, and 5 built-in control modes).
//! - Shared 194-tensor RGB 8× `AutoencoderKLQwenImage` ([`krea_2::Krea2Vae`]) + PNG / lossless WebP
//!   output encoding.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use krea_2::{
    KREA2_RAW_DEFAULT_GUIDANCE, KREA2_RAW_DEFAULT_STEPS, KREA2_TURBO_DEFAULT_GUIDANCE,
    KREA2_TURBO_DEFAULT_STEPS, Krea2BuiltinAdapter, Krea2ControlMode, Krea2ForwardConditioning,
    Krea2GenerateParams, Krea2Pipeline, pack_krea2_latents,
};
use serde_json::Value;
use strassen::adapter::{AttentionPolicy, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::models::ModelFamily;
use strassen::scheduler::f32_to_bf16_bits;
use strassen::v1::nn;
use strassen::v1::tensor::{DType, Layout, Tensor};
use strassen::{Error, Result};

use crate::llm_client::{
    CozyLlamaClient, ExtractedHiddenStates, LlmClientConfig, resolve_krea2_hidden_states_cached,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, encode_rgb_with_format, encode_rgba_with_format,
};
use crate::minimax_h3_app::resize_rgb8;
use crate::sdxl_app::deterministic_gaussian_f32;
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

#[cfg(feature = "cuda")]
use krea_2::{Krea2Config, Krea2Transformer2DModel, Krea2Vae, krea2_vae_config};
#[cfg(feature = "cuda")]
use qwen_image_2::QwenImage21VaeConfig;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::v1::weights::WeightLoader;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

/// Krea 2 request extensions parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct Krea2RequestExtras {
    pub control_mode: Krea2ControlMode,
    pub control_image: Option<ImageInputSource>,
    pub mask_image: Option<ImageInputSource>,
    pub reference_images: Vec<ImageInputSource>,
    pub output_format: ImageFormat,
    pub hidden_states_path: Option<PathBuf>,
    pub negative_hidden_states_path: Option<PathBuf>,
}

impl Default for Krea2RequestExtras {
    fn default() -> Self {
        Self {
            control_mode: Krea2ControlMode::Base,
            control_image: None,
            mask_image: None,
            reference_images: Vec::new(),
            output_format: ImageFormat::Png,
            hidden_states_path: None,
            negative_hidden_states_path: None,
        }
    }
}

impl Krea2RequestExtras {
    /// Parse Krea 2 extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let ep_lower = entrypoint.to_ascii_lowercase();
        let mut control_mode = if ep_lower.contains("depth") {
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth)
        } else if ep_lower.contains("pose") {
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Pose)
        } else if ep_lower.contains("lineart") {
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Lineart)
        } else if ep_lower.contains("inpaint") {
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint)
        } else if ep_lower.contains("edit") {
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit)
        } else {
            Krea2ControlMode::Base
        };

        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                control_mode,
                ..Self::default()
            });
        };

        if let Some(mode_str) = obj
            .get("control_mode")
            .or_else(|| obj.get("mode"))
            .and_then(Value::as_str)
        {
            control_mode = match mode_str.trim().to_ascii_lowercase().as_str() {
                "" | "base" | "generate" | "text_to_image" => Krea2ControlMode::Base,
                "edit" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit),
                "depth" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth),
                "pose" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Pose),
                "lineart" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Lineart),
                "inpaint" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint),
                other => {
                    return Err(format!(
                        "unsupported Krea 2 `control_mode` {other:?} (expected base, edit, depth, pose, lineart, or inpaint)"
                    ));
                }
            };
        }

        let control_image = obj
            .get("control_image")
            .or_else(|| obj.get("image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "control_image"))
            .transpose()?;

        let mask_image = obj
            .get("mask_image")
            .or_else(|| obj.get("inpaint_mask"))
            .or_else(|| obj.get("mask"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "mask_image"))
            .transpose()?;

        let mut reference_images = Vec::new();
        if let Some(arr_val) = obj
            .get("reference_images")
            .or_else(|| obj.get("references"))
            .or_else(|| obj.get("pictures"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`reference_images` must be a JSON array".to_owned())?;
            if arr.len() > 8 {
                return Err(format!(
                    "Krea 2 supports at most 8 reference images (got {})",
                    arr.len()
                ));
            }
            for (i, item) in arr.iter().enumerate() {
                reference_images.push(ImageInputSource::from_json(
                    item,
                    inputs_map,
                    &format!("reference_images[{i}]"),
                )?);
            }
        }
        if reference_images.is_empty() {
            let extracted = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
            if extracted.image_references.len() > 8 {
                return Err(format!(
                    "Krea 2 supports at most 8 reference images (got {})",
                    extracted.image_references.len()
                ));
            }
            for (_, src) in extracted.image_references {
                reference_images.push(src);
            }
        }

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Png,
        };

        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let negative_hidden_states_path = obj
            .get("negative_hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        Ok(Self {
            control_mode,
            control_image,
            mask_image,
            reference_images,
            output_format,
            hidden_states_path,
            negative_hidden_states_path,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Some(ref mut src) = self.control_image {
            src.resolve_inputs(inputs_map);
        }
        if let Some(ref mut mask) = self.mask_image {
            mask.resolve_inputs(inputs_map);
        }
        for r in &mut self.reference_images {
            r.resolve_inputs(inputs_map);
        }
    }

    pub fn default_steps(variant: &str, turbo: bool) -> usize {
        if turbo || variant.contains("turbo") {
            KREA2_TURBO_DEFAULT_STEPS
        } else {
            KREA2_RAW_DEFAULT_STEPS
        }
    }

    pub fn default_guidance(variant: &str, turbo: bool) -> f32 {
        if turbo || variant.contains("turbo") {
            KREA2_TURBO_DEFAULT_GUIDANCE
        } else {
            KREA2_RAW_DEFAULT_GUIDANCE
        }
    }
}

/// Fetch and validate real Krea 2 Qwen3-VL-4B 12-layer tapped hidden states via `cozy-llama` IPC
/// or precomputed `.safetensors` override (refusing silent fallback!).
pub fn prepare_krea2_conditioning_cached(
    prompt: &str,
    expected_concat_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&mut Option<CozyLlamaClient>>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let hs = resolve_krea2_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        prompt,
        expected_concat_dim,
    )?;
    if hs.hidden_dim != expected_concat_dim {
        return Err(Error::Config(format!(
            "Krea 2 Qwen3-VL concatenated hidden_dim ({}) != expected ({expected_concat_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

/// Validate Krea 2 control/reference/mask inputs loudly (refusing silent drops or unconditioned
/// execution when a built-in control mode requires an input image).
pub fn validate_krea2_control_inputs(extras: &Krea2RequestExtras) -> Result<()> {
    if extras.mask_image.is_some()
        && extras.control_mode != Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint)
    {
        return Err(Error::Config(
            "Krea 2 `mask_image` is only supported with `control_mode = inpaint`".into(),
        ));
    }
    match extras.control_mode {
        Krea2ControlMode::Base => {
            if extras.control_image.is_some() {
                return Err(Error::Config(
                    "Krea 2 `control_mode = base` does not accept `control_image` (specify `control_mode` = `depth`, `pose`, `lineart`, `inpaint`, or `edit`)"
                        .into(),
                ));
            }
        }
        Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) => {
            if extras.control_image.is_none() && extras.reference_images.is_empty() {
                return Err(Error::Config(
                    "Krea 2 `control_mode = edit` requires at least one reference image (`reference_images` or `control_image`/`image`)"
                        .into(),
                ));
            }
        }
        Krea2ControlMode::Builtin(
            adapter @ (Krea2BuiltinAdapter::Depth
            | Krea2BuiltinAdapter::Pose
            | Krea2BuiltinAdapter::Lineart
            | Krea2BuiltinAdapter::Inpaint),
        ) => {
            if extras.control_image.is_none() {
                return Err(Error::Config(format!(
                    "Krea 2 `control_mode = {}` requires a `control_image` (or `image`)",
                    adapter.as_str()
                )));
            }
        }
    }
    Ok(())
}

/// Upload RGB8 `[H, W, 3]` pixels normalized to `[-1.0, 1.0]` as `[1, 3, H, W]` BF16 NCHW,
/// optionally zeroing masked regions (`pixels * (1.0 - mask)` for inpainting).
fn upload_rgb8_nchw_bf16(
    ctx: &StepCtx,
    rgb: &[u8],
    width: usize,
    height: usize,
    inpaint_mask_01: Option<&[f32]>,
) -> Result<Tensor> {
    let hw = width * height;
    let mut nchw = vec![0.0f32; 3 * hw];
    for idx in 0..hw {
        let keep = inpaint_mask_01.map_or(1.0f32, |m| (1.0 - m[idx]).clamp(0.0, 1.0));
        let base = idx * 3;
        nchw[idx] = ((f32::from(rgb[base]) / 127.5) - 1.0) * keep;
        nchw[hw + idx] = ((f32::from(rgb[base + 1]) / 127.5) - 1.0) * keep;
        nchw[2 * hw + idx] = ((f32::from(rgb[base + 2]) / 127.5) - 1.0) * keep;
    }
    let t = ctx.from_host_f32_as_bf16(&nchw, [1, 3, height, width])?;
    Ok(t.with_layout(Layout::Nchw))
}

/// Copy a scratch-allocated tensor into a persistent buffer that survives `ctx.begin_step()`
/// across multi-image loops.
fn persist_krea2_tensor(ctx: &StepCtx, src: &Tensor) -> Result<Tensor> {
    let c = nn::contiguous(ctx, src)?;
    let mut dst = ctx.alloc_persistent(c.dim_vec(), c.dtype())?;
    nn::copy_into(ctx, &c, &mut dst)?;
    Ok(dst.with_layout(src.layout()))
}

fn snap_to_positive_stride(dim: u32, stride: u32) -> u32 {
    if dim > 0 && dim.is_multiple_of(stride) {
        dim
    } else {
        ((dim + stride / 2) / stride).max(1) * stride
    }
}

struct EncodedKrea2Conditioning {
    channel_control: Option<Tensor>,
    ref_latents: Option<Tensor>,
    ref_grid_shapes: Vec<(usize, usize)>,
}

/// Decode and VAE-encode Krea 2 `control_image` (plus optional inpaint `mask_image`) into
/// `channel_control`, and `reference_images` (plus `control_image` in `Edit` mode) into
/// sequence-concatenated `ref_latents` + `ref_grid_shapes`.
fn encode_krea2_conditioning(
    ctx: &StepCtx,
    pipeline: &Krea2Pipeline,
    extras: &Krea2RequestExtras,
    width: u32,
    height: u32,
    stride: u32,
) -> Result<EncodedKrea2Conditioning> {
    validate_krea2_control_inputs(extras)?;

    let cfg = &pipeline.transformer.config;
    let patch_size = cfg.patch_size.max(1);
    let vae_scale = (stride as usize) / patch_size;

    // 1. Channel-concat control latent for Depth / Pose / Lineart / Inpaint.
    let channel_control = match extras.control_mode {
        Krea2ControlMode::Builtin(
            Krea2BuiltinAdapter::Depth
            | Krea2BuiltinAdapter::Pose
            | Krea2BuiltinAdapter::Lineart
            | Krea2BuiltinAdapter::Inpaint,
        ) => {
            let ctrl_src = extras
                .control_image
                .as_ref()
                .expect("validated control_image");
            let (cw, ch, crgb) = ctrl_src.decode_rgb()?;
            let ctrl_rgb = if cw == width && ch == height {
                crgb
            } else {
                resize_rgb8(&crgb, cw, ch, width, height)
            };

            let mask_01: Option<Vec<f32>> = match extras.mask_image {
                Some(ref mask_src) => {
                    let (mw, mh, mrgb) = mask_src.decode_rgb()?;
                    let mask_rgb = if mw == width && mh == height {
                        mrgb
                    } else {
                        resize_rgb8(&mrgb, mw, mh, width, height)
                    };
                    let hw = (width as usize) * (height as usize);
                    let mut mask = Vec::with_capacity(hw);
                    for i in 0..hw {
                        let b = i * 3;
                        let lum = (0.299 * f32::from(mask_rgb[b])
                            + 0.587 * f32::from(mask_rgb[b + 1])
                            + 0.114 * f32::from(mask_rgb[b + 2]))
                            / 255.0;
                        mask.push(lum.clamp(0.0, 1.0));
                    }
                    Some(mask)
                }
                None => None,
            };

            let pixels = upload_rgb8_nchw_bf16(
                ctx,
                &ctrl_rgb,
                width as usize,
                height as usize,
                mask_01.as_deref(),
            )?;
            let ctrl_latents = pipeline.encode_image_to_latents(ctx, &pixels)?;

            // If an inpaint `img_in.modules_to_save` override carries an extra packed mask
            // channel (`2 * in_channels + patch_size^2`), concatenate the downsampled packed mask.
            let p2 = patch_size * patch_size;
            let wants_mask_channels = pipeline
                .transformer
                .img_in_override
                .as_ref()
                .is_some_and(|ov| ov.control_in_channels == 2 * cfg.in_channels + p2);
            let combined_ctrl = if let (Some(mask), true) = (mask_01.as_deref(), wants_mask_channels)
            {
                let lat_h = (height as usize) / vae_scale;
                let lat_w = (width as usize) / vae_scale;
                let mask_lat = strassen_media::mask::downsample_mask_area_f32(
                    mask,
                    width as usize,
                    height as usize,
                    lat_w,
                    lat_h,
                )
                .map_err(|e| Error::Config(e.to_string()))?;
                let mask_nchw = ctx
                    .from_host_f32_as_bf16(&mask_lat, [1, 1, lat_h, lat_w])?
                    .with_layout(Layout::Nchw);
                let packed_mask = pack_krea2_latents(ctx, &mask_nchw, patch_size)?;
                nn::cat(ctx, &[&ctrl_latents, &packed_mask], -1)?
            } else {
                ctrl_latents
            };
            Some(persist_krea2_tensor(ctx, &combined_ctrl)?)
        }
        Krea2ControlMode::Base | Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) => None,
    };

    // 2. Sequence-concatenated reference latents (`Edit` uses `control_image` + `reference_images`;
    //    all other modes encode any provided `reference_images`).
    let ref_sources: Vec<&ImageInputSource> =
        if extras.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) {
            extras
                .control_image
                .iter()
                .chain(extras.reference_images.iter())
                .collect()
        } else {
            extras.reference_images.iter().collect()
        };

    let (ref_latents, ref_grid_shapes) = if ref_sources.is_empty() {
        (None, Vec::new())
    } else {
        let mut encoded_refs: Vec<Tensor> = Vec::with_capacity(ref_sources.len());
        let mut grids: Vec<(usize, usize)> = Vec::with_capacity(ref_sources.len());
        for src in ref_sources {
            let (rw, rh, rrgb) = src.decode_rgb()?;
            let tw = snap_to_positive_stride(rw, stride);
            let th = snap_to_positive_stride(rh, stride);
            let sized = if tw == rw && th == rh {
                rrgb
            } else {
                resize_rgb8(&rrgb, rw, rh, tw, th)
            };
            let pixels = upload_rgb8_nchw_bf16(ctx, &sized, tw as usize, th as usize, None)?;
            let lat = pipeline.encode_image_to_latents(ctx, &pixels)?;
            grids.push(((th / stride) as usize, (tw / stride) as usize));
            encoded_refs.push(lat);
        }
        let cat = if encoded_refs.len() == 1 {
            encoded_refs.pop().expect("len == 1")
        } else {
            let slices: Vec<&Tensor> = encoded_refs.iter().collect();
            nn::cat(ctx, &slices, 1)?
        };
        (Some(persist_krea2_tensor(ctx, &cat)?), grids)
    };

    Ok(EncodedKrea2Conditioning {
        channel_control,
        ref_latents,
        ref_grid_shapes,
    })
}

/// Execute Krea 2 end-to-end against an already-constructed [`Krea2Pipeline`]
/// (with wired [`krea_2::Krea2Vae`]). Works identically on both CPU and CUDA engines.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_krea2_with_pipeline<W: Write + Send>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut Krea2Pipeline,
    params: &GenerationParams,
    extras: &Krea2RequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&mut Option<CozyLlamaClient>>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    execute_krea2_with_ctx(
        request_id,
        engine,
        pipeline,
        None,
        params,
        extras,
        llm_cfg,
        llm_cache,
        cancel_flag,
        writer,
    )
}

/// Core Krea 2 execution helper supporting an optional caller-owned persistent denoising
/// [`StepCtx`] (cached on `WarmKrea2Runner`) so captured `StepGraph`s replay across warm
/// requests with matching geometry without VAE encode/decode ever resizing denoising scratch.
#[allow(clippy::too_many_arguments)]
fn execute_krea2_with_ctx<W: Write + Send>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut Krea2Pipeline,
    warm_denoise_ctx: Option<&mut StepCtx>,
    params: &GenerationParams,
    extras: &Krea2RequestExtras,
    llm_cfg: &LlmClientConfig,
    mut llm_cache: Option<&mut Option<CozyLlamaClient>>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    // Fail loudly before any LLM or GPU work if required control/reference images are missing.
    validate_krea2_control_inputs(extras)?;

    let cfg = pipeline.transformer.config.clone();
    let expected_concat_dim = cfg.text_num_layers * cfg.text_dim;

    // 1. Extract real Qwen3-VL-4B 12-layer conditioning (+ negative branch when Krea CFG active).
    let pos_hs = prepare_krea2_conditioning_cached(
        &params.prompt,
        expected_concat_dim,
        llm_cfg,
        llm_cache.as_deref_mut(),
        extras.hidden_states_path.as_deref(),
    )?;
    let use_cfg = params.guidance_scale > 0.0;
    let neg_hs = if use_cfg {
        Some(prepare_krea2_conditioning_cached(
            &params.negative_prompt,
            expected_concat_dim,
            llm_cfg,
            llm_cache,
            extras.negative_hidden_states_path.as_deref(),
        )?)
    } else {
        None
    };

    // Keep VAE encode/decode & input upload on a separate `vae_ctx` so VAE scratch growth
    // never reallocates the warm denoising `StepCtx` scratch slab (preserving captured graphs!).
    let vae_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?
        .with_quant_policy(QuantPolicy::auto())
        .with_attn_policy(AttentionPolicy::auto())
        .with_cancel(Arc::clone(&cancel_flag));

    let mut local_denoise_ctx = if warm_denoise_ctx.is_none() {
        Some(
            StepCtx::with_engine(Arc::clone(&engine), 256 * 1024 * 1024)?
                .with_quant_policy(QuantPolicy::auto())
                .with_attn_policy(AttentionPolicy::auto())
                .with_cancel(Arc::clone(&cancel_flag)),
        )
    } else {
        None
    };
    let denoise_ctx: &mut StepCtx = match warm_denoise_ctx {
        Some(c) => c,
        None => local_denoise_ctx.as_mut().expect("created above"),
    };

    // Upload `[1, S_txt, text_num_layers, text_dim]` BF16 tensors (exact row-major match with
    // concatenated `[S_txt, text_num_layers * text_dim]`).
    let pos_t = {
        let mut t = vae_ctx.alloc_persistent(
            [1, pos_hs.seq_len, cfg.text_num_layers, cfg.text_dim],
            DType::Bf16,
        )?;
        vae_ctx.upload_bf16_into(&mut t, &pos_hs.hidden_states_bf16)?;
        t
    };
    let neg_t = match neg_hs {
        Some(ref hs) => {
            let mut t = vae_ctx.alloc_persistent(
                [1, hs.seq_len, cfg.text_num_layers, cfg.text_dim],
                DType::Bf16,
            )?;
            vae_ctx.upload_bf16_into(&mut t, &hs.hidden_states_bf16)?;
            Some(t)
        }
        None => None,
    };

    let krea_params = if params.turbo {
        Krea2GenerateParams::turbo(params.width, params.height)
    } else {
        Krea2GenerateParams::raw(params.width, params.height)
    }
    .with_steps(params.steps.max(1))
    .with_guidance(params.guidance_scale);

    let stride = pipeline.pixel_stride();
    krea_params.validate(stride)?;
    let (grid_h, grid_w) = krea_params.patch_grid(stride);
    let img_tokens = grid_h * grid_w;

    let num_images = params.num_images.max(1);
    let steps_per_img = krea_params.steps.max(1) as u64;
    let total_steps_all = steps_per_img * u64::from(num_images);
    let mut images = Vec::with_capacity(num_images as usize);
    let mut peak_vram_bytes = 0u64;

    let encoded_cond =
        encode_krea2_conditioning(&vae_ctx, pipeline, extras, params.width, params.height, stride)?;

    let cond = Krea2ForwardConditioning {
        mode: extras.control_mode,
        channel_control: encoded_cond.channel_control.as_ref(),
        ref_latents: encoded_cond.ref_latents.as_ref(),
        ref_grid_shapes: encoded_cond.ref_grid_shapes,
        ..Krea2ForwardConditioning::default()
    };

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let noise_f32 =
            deterministic_gaussian_f32(img_seed ^ 0x4b52_4541_3200_0001, img_tokens * cfg.in_channels);
        let noise_bf16: Vec<u8> = noise_f32
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let mut init_latents =
            vae_ctx.alloc_persistent([1, img_tokens, cfg.in_channels], DType::Bf16)?;
        vae_ctx.upload_bf16_into(&mut init_latents, &noise_bf16)?;

        let mut last_step_at = Instant::now();
        let mut io_err: Option<std::io::Error> = None;
        let strip_cfg = qwen_image_2::vae::RowStripConfig::default();
        let denoise_res = pipeline.denoise(
            denoise_ctx,
            &init_latents,
            &pos_t,
            neg_t.as_ref(),
            &krea_params,
            &cond,
            |step_idx, _total, _sigma| {
                if io_err.is_some() || cancel_flag.load(Ordering::Acquire) {
                    return;
                }
                let step_ms = last_step_at.elapsed().as_secs_f64() * 1000.0;
                last_step_at = Instant::now();
                let pos = u64::from(img_idx) * steps_per_img + (step_idx as u64) + 1;
                if let Err(err) = send_progress_frame(
                    writer,
                    request_id,
                    "denoising",
                    pos,
                    total_steps_all,
                    step_ms,
                    pos,
                ) {
                    io_err = Some(err);
                    cancel_flag.store(true, Ordering::Release);
                }
            },
        );
        if let Some(e) = io_err {
            return Err(Error::Io(e));
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        let denoise_out = denoise_res?;
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }

        let decode_t0 = Instant::now();
        if pipeline.vae.is_none() {
            return Err(Error::Config(
                "Krea2Pipeline returned no decoded image (missing AutoencoderKLQwenImage VAE)"
                    .into(),
            ));
        }
        vae_ctx.begin_step();
        let decoded = pipeline.decode_latents_image(
            &vae_ctx,
            &denoise_out.latents,
            krea_params.width,
            krea_params.height,
            Some(&strip_cfg),
        )?;
        let encoded = match decoded.format {
            qwen_image_2::PixelFormat::Rgb8 => encode_rgb_with_format(
                &decoded.data,
                decoded.width,
                decoded.height,
                extras.output_format,
            )?,
            qwen_image_2::PixelFormat::Rgba8 => encode_rgba_with_format(
                &decoded.data,
                decoded.width,
                decoded.height,
                extras.output_format,
            )?,
        };
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(
            writer,
            request_id,
            "decoding",
            u64::from(img_idx) + 1,
            u64::from(num_images),
            decode_ms,
            total_steps_all + u64::from(img_idx) + 1,
        )?;
        images.push(GeneratedImage {
            png_bytes: encoded,
            width: decoded.width,
            height: decoded.height,
            seed: img_seed,
        });
    }

    Ok((images, false, peak_vram_bytes))
}

/// Build the exact [`WarmRunnerKey`] for Krea 2 (`Krea2Pipeline` + `Krea2Vae`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_krea2_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Krea2,
        device,
        vram_budget_bytes,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
}

/// Resident GPU runner for `ModelFamily::Krea2` cached across warm invokes.
///
/// Field declaration order is safety-critical: `pipeline` (which owns the cached `StepGraph`
/// and persistent staging buffers) MUST drop before `denoise_ctx` (scratch arena) and `engine`.
#[cfg(feature = "cuda")]
pub(crate) struct WarmKrea2Runner {
    pipeline: Krea2Pipeline,
    denoise_ctx: StepCtx,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl WarmKrea2Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.engine.release_ephemeral_buffers();
    }
}

/// Live CUDA GPU execution for `ModelFamily::Krea2`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_krea2_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    primary_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &Krea2RequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&mut Option<CozyLlamaClient>>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    let vae_source = vae_checkpoint
        .or_else(|| {
            primary_checkpoint
                .header()
                .component("vae")
                .is_some()
                .then(|| Arc::clone(&primary_checkpoint))
        })
        .ok_or_else(|| {
            Error::Config(
                "Krea 2 checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                    .into(),
            )
        })?;

    let quant_policy = QuantPolicy::auto();
    let warm_key = build_krea2_warm_key(
        device,
        vram_budget_bytes,
        &primary_checkpoint.id().sha256,
        &vae_source.id().sha256,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::Krea2(runner)) => *runner,
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_vmm_streaming(true)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;

            let dit_comp = primary_checkpoint
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = Krea2Config::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&primary_checkpoint),
                "transformer",
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = Krea2Transformer2DModel::load(&dit_cfg, &dit_loader)?;

            let vae_comp = vae_source
                .component("vae")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
                .unwrap_or_else(|_| krea2_vae_config());
            let vae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                vae_source,
                "vae",
                QuantPolicy::force_bf16(),
            )?;
            let vae = Krea2Vae::load(vae_cfg, &vae_loader)
                .map_err(|e| Error::Weights(format!("Krea 2 VAE load failed: {e}")))?;

            let pipeline = Krea2Pipeline::new(transformer, Some(vae));
            let denoise_ctx = StepCtx::with_engine(Arc::clone(&engine), 256 * 1024 * 1024)?
                .with_quant_policy(QuantPolicy::auto())
                .with_attn_policy(AttentionPolicy::auto());
            WarmKrea2Runner {
                pipeline,
                denoise_ctx,
                engine,
            }
        }
    };

    // Rebind the per-request cancellation token while preserving the exact same `ScratchArena`
    // (`arena_id` + scratch VA) so cached `StepGraph`s replay on Step 0 of warm requests!
    warm.denoise_ctx = warm.denoise_ctx.with_cancel(Arc::clone(&cancel_flag));

    let res = execute_krea2_with_ctx(
        request_id,
        Arc::clone(&warm.engine),
        &mut warm.pipeline,
        Some(&mut warm.denoise_ctx),
        params,
        extras,
        llm_cfg,
        llm_cache,
        cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::Krea2(Box::new(warm)));
    }
    res
}

#[cfg(test)]
mod tests {
    use krea_2::{
        KREA2_TEXT_LAYER_OUT_INDICES, Krea2Config, Krea2Pipeline, Krea2Transformer2DModel,
        Krea2Vae,
    };
    use platform::ipc::LocalListener;
    use qwen_image_2::{QWEN2_VAE_RMS_NORM_EPS, QwenImage21VaeConfig, QwenImageVaeVariant};
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use strassen::v1::weights::WeightLoader;

    use super::*;

    #[test]
    fn krea2_request_validation_cozy_llama_and_real_cpu_pipeline() {
        let extras = Krea2RequestExtras::from_payload(
            &json!({"control_mode": "depth", "output_format": "webp"}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(
            extras.control_mode,
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth)
        );
        assert_eq!(extras.output_format, ImageFormat::Webp);

        assert!(
            Krea2RequestExtras::from_payload(
                &json!({"control_mode": "unknown"}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );

        // End-to-end tiny CPU Krea2Pipeline + Krea2Vae + mock cozy-llama!
        let dit_cfg = Krea2Config::tiny_test();
        let concat_dim = dit_cfg.text_num_layers * dit_cfg.text_dim;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("krea2-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            concat_dim,
            4,
            vec![1; 4],
            KREA2_TEXT_LAYER_OUT_INDICES.to_vec(),
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };

        let engine = Engine::cpu(SmArch::Sm120);
        let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 51);
        let transformer = Krea2Transformer2DModel::load(&dit_cfg, &dit_loader).unwrap();

        let z_dim = dit_cfg.in_channels / (dit_cfg.patch_size * dit_cfg.patch_size);
        let vae_cfg = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 3,
            out_channels: 3,
            z_dim,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, false],
            is_residual: false,
            conv_weights_2d: false,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.0; z_dim],
            latents_std: vec![1.0; z_dim],
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 53);
        let vae = Krea2Vae::load(vae_cfg, &vae_loader).unwrap();
        let mut pipeline = Krea2Pipeline::new(transformer, Some(vae)).with_graphs_enabled(false);
        let stride = pipeline.pixel_stride();
        let side = stride * 2;

        let params = GenerationParams {
            prompt: "sunlit alpine ridge".into(),
            negative_prompt: String::new(),
            width: side,
            height: side,
            steps: 2,
            guidance_scale: 0.0,
            seed: 13,
            num_images: 1,
            turbo: true,
            aspect_ratio: None,
        };
        let mut sink = Vec::new();
        let (images, cancelled, _peak) = execute_krea2_with_pipeline(
            "req-krea2-1",
            engine,
            &mut pipeline,
            &params,
            &Krea2RequestExtras::default(),
            &llm_cfg,
            None,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        srv.join().unwrap();

        assert!(!cancelled);
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].width, images[0].height), (side, side));
        assert_eq!(&images[0].png_bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Refuses silent fallback when no cozy-llama socket or precomputed file is set.
        assert!(
            prepare_krea2_conditioning_cached(
                "missing llm",
                concat_dim,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn krea2_control_image_and_reference_images_wire_into_conditioning_and_fail_loudly_when_missing()
    {
        use krea_2::Krea2ImgInOverride;

        // 1. Missing required control_image / reference_images must fail loudly (never silently drop).
        for adapter in [
            Krea2BuiltinAdapter::Depth,
            Krea2BuiltinAdapter::Pose,
            Krea2BuiltinAdapter::Lineart,
            Krea2BuiltinAdapter::Inpaint,
            Krea2BuiltinAdapter::Edit,
        ] {
            let missing = Krea2RequestExtras {
                control_mode: Krea2ControlMode::Builtin(adapter),
                ..Krea2RequestExtras::default()
            };
            assert!(
                validate_krea2_control_inputs(&missing).is_err(),
                "mode {:?} without control/reference image must fail loudly",
                adapter
            );
        }

        // control_image on Base mode and mask_image on non-Inpaint mode must fail loudly.
        let dummy_src = ImageInputSource::Path(PathBuf::from("dummy.png"));
        assert!(
            validate_krea2_control_inputs(&Krea2RequestExtras {
                control_mode: Krea2ControlMode::Base,
                control_image: Some(dummy_src.clone()),
                ..Krea2RequestExtras::default()
            })
            .is_err()
        );
        assert!(
            validate_krea2_control_inputs(&Krea2RequestExtras {
                control_mode: Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth),
                control_image: Some(dummy_src.clone()),
                mask_image: Some(dummy_src),
                ..Krea2RequestExtras::default()
            })
            .is_err()
        );

        // 2. End-to-end CPU pipeline proving control_image (channel_control) & reference_images
        //    (ref_latents + ref_grid_shapes) reach Krea2ForwardConditioning and change output!
        let dit_cfg = Krea2Config::tiny_test();
        let concat_dim = dit_cfg.text_num_layers * dit_cfg.text_dim;
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 61);
        let transformer = Krea2Transformer2DModel::load(&dit_cfg, &dit_loader).unwrap();

        let z_dim = dit_cfg.in_channels / (dit_cfg.patch_size * dit_cfg.patch_size);
        let vae_cfg = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 3,
            out_channels: 3,
            z_dim,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, false],
            is_residual: false,
            conv_weights_2d: false,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.0; z_dim],
            latents_std: vec![1.0; z_dim],
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 63);
        let vae = Krea2Vae::load(vae_cfg, &vae_loader).unwrap();
        let mut pipeline = Krea2Pipeline::new(transformer, Some(vae)).with_graphs_enabled(false);
        let stride = pipeline.pixel_stride();
        let side = stride * 2;

        let dir = tempfile::tempdir().unwrap();
        let ctrl_rgb: Vec<u8> = (0..(side * side * 3) as usize)
            .map(|i| ((i * 37) % 251) as u8)
            .collect();
        let ctrl_webp = dir.path().join("ctrl.webp");
        std::fs::write(
            &ctrl_webp,
            strassen_media::image::encode_webp_rgb(&ctrl_rgb, side, side).unwrap(),
        )
        .unwrap();

        let mask_rgb: Vec<u8> = (0..(side * side * 3) as usize)
            .map(|i| if i < (side * side * 3) as usize / 2 { 255 } else { 0 })
            .collect();
        let mask_webp = dir.path().join("mask.webp");
        std::fs::write(
            &mask_webp,
            strassen_media::image::encode_webp_rgb(&mask_rgb, side, side).unwrap(),
        )
        .unwrap();

        let params = GenerationParams {
            prompt: "sunlit alpine ridge".into(),
            negative_prompt: String::new(),
            width: side,
            height: side,
            steps: 2,
            guidance_scale: 0.0,
            seed: 29,
            num_images: 1,
            turbo: true,
            aspect_ratio: None,
        };

        // Helper to run one execute_krea2_with_pipeline call against a fresh mock cozy-llama.
        let run_case = |pipeline: &mut Krea2Pipeline,
                        tag: &str,
                        extras: &Krea2RequestExtras|
         -> Result<Vec<u8>> {
            let sock = dir.path().join(format!("krea2-{tag}.ipc"));
            let listener = LocalListener::bind(&sock).unwrap();
            let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
                listener,
                concat_dim,
                4,
                vec![1; 4],
                KREA2_TEXT_LAYER_OUT_INDICES.to_vec(),
            );
            let llm_cfg = LlmClientConfig {
                endpoint: Some(sock),
                spool_root: Some(dir.path().to_path_buf()),
                ..LlmClientConfig::default()
            };
            let mut sink = Vec::new();
            let res = execute_krea2_with_pipeline(
                tag,
                Arc::clone(&engine),
                pipeline,
                &params,
                extras,
                &llm_cfg,
                None,
                Arc::new(AtomicBool::new(false)),
                &mut sink,
            );
            srv.join().unwrap();
            res.map(|(imgs, _, _)| imgs[0].png_bytes.clone())
        };

        // A. Missing required control_image in Depth mode fails loudly BEFORE calling cozy-llama.
        let missing_depth = Krea2RequestExtras {
            control_mode: Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth),
            ..Krea2RequestExtras::default()
        };
        let mut sink = Vec::new();
        assert!(
            execute_krea2_with_pipeline(
                "missing-depth",
                Arc::clone(&engine),
                &mut pipeline,
                &params,
                &missing_depth,
                &LlmClientConfig::default(),
                None,
                Arc::new(AtomicBool::new(false)),
                &mut sink,
            )
            .is_err()
        );

        // B. Base run.
        let base_png = run_case(&mut pipeline, "base", &Krea2RequestExtras::default()).unwrap();

        // C. Edit mode with reference_images -> reaches Krea2ForwardConditioning::ref_latents
        //    and produces a distinct image from Base!
        let edit_extras = Krea2RequestExtras {
            control_mode: Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit),
            reference_images: vec![ImageInputSource::Path(ctrl_webp.clone())],
            ..Krea2RequestExtras::default()
        };
        let edit_png = run_case(&mut pipeline, "edit", &edit_extras).unwrap();
        assert_ne!(
            edit_png, base_png,
            "Edit mode with reference_images must condition the DiT via ref_latents"
        );

        // D. Depth mode with control_image WITHOUT img_in_override fails loudly (proving
        //    channel_control actually reached Krea2Transformer2DModel!).
        let depth_extras = Krea2RequestExtras {
            control_mode: Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth),
            control_image: Some(ImageInputSource::Path(ctrl_webp.clone())),
            ..Krea2RequestExtras::default()
        };
        assert!(
            run_case(&mut pipeline, "depth-no-ov", &depth_extras).is_err(),
            "Depth channel_control without img_in.modules_to_save override must fail loudly"
        );

        // E. Attach img_in.modules_to_save override -> Depth mode succeeds and differs from Base!
        let ov_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 67);
        let depth_ov = Krea2ImgInOverride::load(
            Krea2BuiltinAdapter::Depth,
            dit_cfg.in_channels * 2,
            dit_cfg.dim,
            &ov_loader,
        )
        .unwrap();
        pipeline.transformer.set_img_in_override(Some(depth_ov)).unwrap();
        let depth_png = run_case(&mut pipeline, "depth-ov", &depth_extras).unwrap();
        assert_ne!(
            depth_png, base_png,
            "Depth mode with control_image must condition the DiT via channel_control"
        );

        // F. Inpaint mode with control_image + mask_image succeeds cleanly!
        let inpaint_ov = Krea2ImgInOverride::load(
            Krea2BuiltinAdapter::Inpaint,
            dit_cfg.in_channels * 2,
            dit_cfg.dim,
            &ov_loader,
        )
        .unwrap();
        pipeline
            .transformer
            .set_img_in_override(Some(inpaint_ov))
            .unwrap();
        let inpaint_extras = Krea2RequestExtras {
            control_mode: Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint),
            control_image: Some(ImageInputSource::Path(ctrl_webp)),
            mask_image: Some(ImageInputSource::Path(mask_webp)),
            ..Krea2RequestExtras::default()
        };
        let inpaint_png = run_case(&mut pipeline, "inpaint-ov", &inpaint_extras).unwrap();
        assert_eq!(&inpaint_png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    }
}
