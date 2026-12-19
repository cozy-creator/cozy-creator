//! Native Rust Strassen runtime handler for **`Hunyuan-Image-3`** (`ModelFamily::HunyuanImage3`,
//! `#4314`):
//! - 83B 64-expert MoE Transformer (`32` layers, `ExpertBank` 2,048 individual `varena::Region`s)
//! - Stage-scoped `SigLIP2-SO400M-NaFlex` vision tower + `LightProjector` (refs only)
//! - Stage-scoped `AutoencoderKLConv3D` 32ch DCAE VAE (split encoder / decoder)
//! - Pure-Rust `strassen::tokenizer::Tokenizer` loaded directly from the checkpoint's
//!   `tokenizer.json` asset (zero `cozy-llama` or Python dependency!).

use std::any::Any;
use std::collections::BTreeMap;
use std::io::Write;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use hunyuan_image_3::{
    HUNYUAN_DEFAULT_GUIDANCE, HUNYUAN_DISTIL_STEPS, HUNYUAN_HIRES_DISTIL_STEPS,
    HUNYUAN_HIRES_INSTRUCT_STEPS, HUNYUAN_HIRES_THRESHOLD_MP, HUNYUAN_INSTRUCT_STEPS,
    HUNYUAN_MAX_MEGAPIXELS, HUNYUAN_MAX_NEW_TOKENS, HUNYUAN_MAX_PICTURES, HUNYUAN_MIN_MEGAPIXELS,
    HunyuanGenerateOptions, HunyuanImage3Pipeline, HunyuanPictureInput, ResolutionGroup,
    compute_hires_canvas_size,
};
#[cfg(feature = "cuda")]
use hunyuan_image_3::COMPONENT_NAME;
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{
    AttentionBackend, InferenceProfile, LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet,
    LoraTensorRole, QuantPolicy, parse_lora_key,
};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use crate::dispatch::ModelFamily;
use strassen::{DenoiseGeometry, Error, Result};

use crate::edit_frame::resolve_inherited_canvas_aspect;
use crate::llm_client::LlmHiddenStateQuery;
use crate::media_io::{
    ImageFormat, ImageInputSource, StagedInputError, StagedInputs, encode_rgb_with_format,
    parse_reference_role_field, record_edit_reference_index,
};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::server::{
    GeneratedImage, GenerationParams, OutputSchema, parse_generation_params, send_progress_frame,
};
use crate::warm_cache::{WarmAdapterKey, WarmRunnerKey};

#[cfg(feature = "cuda")]
use hunyuan_image_3::HunyuanImage3Config;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::internal::tokenizer::Tokenizer;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
#[cfg(feature = "cuda")]
use strassen_components::fixture::convert_bytes_to_f32;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

/// Request extensions specific to `Hunyuan-Image-3` parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct HunyuanImage3RequestExtras {
    /// Ordered reference pictures (`0..=3`), each carrying its mention name (`<Name>` -> `图1..图3`).
    pub pictures: Vec<(String, ImageInputSource)>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) reference is present.
    pub has_edit_target: bool,
    /// Explicit target `(width, height)` when `aspect_ratio` or `width`/`height` was requested;
    /// `None` lets the model pick its own size (`image_size="auto"`), unless `has_edit_target`
    /// locks the canvas to the edit image's aspect ratio.
    pub target_size: Option<(usize, usize)>,
    /// Optional target output area in binary megapixels (`0.25..=16.0`, default `4.0`, Owner
    /// decision 2026-12-18). Explicit `<= 1.25` runs the native 1 MP single-pass path unchanged.
    pub megapixels: Option<f64>,
    /// Whether explicit `width` or `height` was supplied in the payload (preserving explicit pixel
    /// requests when `megapixels` is omitted).
    pub explicit_size: bool,
    /// Maximum tokens generated during the think stage (default `2048`).
    pub max_new_tokens: usize,
    /// Output image encoding format (`png` default).
    pub output_format: ImageFormat,
    /// Inference profile (`exact | quality [default] | fast | aggressive`).
    pub profile: InferenceProfile,
    /// Optional explicit attention backend override.
    pub attention_backend: Option<AttentionBackend>,
}

impl Default for HunyuanImage3RequestExtras {
    fn default() -> Self {
        Self {
            pictures: Vec::new(),
            has_edit_target: false,
            target_size: None,
            megapixels: None,
            explicit_size: false,
            max_new_tokens: HUNYUAN_MAX_NEW_TOKENS,
            output_format: ImageFormat::Webp,
            profile: InferenceProfile::Quality,
            attention_backend: None,
        }
    }
}

impl HunyuanImage3RequestExtras {
    /// Parse `Hunyuan-Image-3` extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let Some(obj) = payload.as_object() else {
            return Ok(Self::default());
        };

        let mut pictures = Vec::new();
        let mut has_edit_target = false;
        let mut edit_ref_index: Option<usize> = None;
        if let Some(arr_val) = obj
            .get("pictures")
            .or_else(|| obj.get("references"))
            .or_else(|| obj.get("reference_images"))
            .or_else(|| obj.get("images"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`pictures` must be a JSON array".to_owned())?;
            if arr.len() > HUNYUAN_MAX_PICTURES {
                return Err(format!(
                    "Hunyuan-Image-3 supports at most {HUNYUAN_MAX_PICTURES} pictures (got {})",
                    arr.len()
                ));
            }
            for (i, item) in arr.iter().enumerate() {
                let role = parse_reference_role_field(item)?;
                let idx = pictures.len();
                record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                if let Some(map) = item.as_object()
                    && let Some(img_val) = map.get("image")
                {
                    let name = map
                        .get("name")
                        .or_else(|| map.get("key"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let src = ImageInputSource::from_json(
                        img_val,
                        staged,
                        &format!("pictures[{i}].image"),
                    )?;
                    pictures.push((name, src));
                } else {
                    let name = item
                        .as_object()
                        .and_then(|m| {
                            m.get("name")
                                .or_else(|| m.get("key"))
                                .and_then(Value::as_str)
                        })
                        .unwrap_or("")
                        .to_owned();
                    let src =
                        ImageInputSource::from_json(item, staged, &format!("pictures[{i}]"))?;
                    pictures.push((name, src));
                }
            }
            if let Some(idx) = edit_ref_index {
                if idx > 0 {
                    let edit_pic = pictures.remove(idx);
                    pictures.insert(0, edit_pic);
                }
                has_edit_target = true;
            }
        }
        if pictures.is_empty() {
            let mut extracted = crate::media_io::extract_prompt_and_references(obj, staged)?;
            if extracted.image_references.len() > HUNYUAN_MAX_PICTURES {
                return Err(format!(
                    "Hunyuan-Image-3 supports at most {HUNYUAN_MAX_PICTURES} pictures (got {})",
                    extracted.image_references.len()
                ));
            }
            has_edit_target = extracted.promote_edit_to_front();
            for (name, src) in extracted.image_references {
                pictures.push((name, src));
            }
        }

        // Resolve target size if `aspect_ratio` or explicit `width`+`height` was supplied.
        let rg = ResolutionGroup::hunyuan_1024();
        let target_size = if let Some(ar_str) = obj
            .get("aspect_ratio")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            let (rw, rh) = parse_aspect_ratio_wh(ar_str)?;
            Some(rg.get_target_size(rw, rh))
        } else if let (Some(w), Some(h)) = (
            obj.get("width").and_then(Value::as_u64),
            obj.get("height").and_then(Value::as_u64),
        ) {
            Some(rg.get_target_size(w as usize, h as usize))
        } else {
            None
        };

        let explicit_size = obj.get("width").is_some_and(|v| !v.is_null())
            || obj.get("height").is_some_and(|v| !v.is_null());

        let megapixels = match obj.get("megapixels").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let raw = v
                    .as_f64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                    .ok_or_else(|| "`megapixels` must be a positive number".to_owned())?;
                if !raw.is_finite() || raw <= 0.0 {
                    return Err("`megapixels` must be finite and positive".into());
                }
                Some(raw.clamp(HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_MAX_MEGAPIXELS))
            }
        };

        let max_new_tokens = obj
            .get("max_new_tokens")
            .or_else(|| obj.get("max_tokens"))
            .and_then(Value::as_u64)
            .map(|n| (n as usize).clamp(1, 8192))
            .unwrap_or(HUNYUAN_MAX_NEW_TOKENS);

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;

        Ok(Self {
            pictures,
            has_edit_target,
            target_size,
            megapixels,
            explicit_size,
            max_new_tokens,
            output_format,
            profile,
            attention_backend,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        for (_, src) in &mut self.pictures {
            src.resolve_inputs(staged)?;
        }
        Ok(())
    }

    pub const fn default_steps(turbo: bool) -> usize {
        if turbo {
            HUNYUAN_DISTIL_STEPS
        } else {
            HUNYUAN_INSTRUCT_STEPS
        }
    }

    pub const fn default_guidance() -> f32 {
        HUNYUAN_DEFAULT_GUIDANCE
    }
}

fn parse_aspect_ratio_wh(raw: &str) -> std::result::Result<(usize, usize), String> {
    let trimmed = raw.trim();
    let (w_s, h_s) = trimmed
        .split_once(':')
        .or_else(|| trimmed.split_once('x'))
        .ok_or_else(|| format!("invalid `aspect_ratio` {raw:?} (expected `W:H`)"))?;
    let w: f64 = w_s
        .trim()
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` width in {raw:?}"))?;
    let h: f64 = h_s
        .trim()
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` height in {raw:?}"))?;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Err(format!("`aspect_ratio` {raw:?} must be positive"));
    }
    let scale = 1000.0;
    Ok(((w * scale).round().max(1.0) as usize, (h * scale).round().max(1.0) as usize))
}

/// Resolve the expected output `(width, height)` for `Hunyuan-Image-3` given optional
/// `aspect_ratio` and `megapixels` (`0.25..=16.0`, default `4.0` MP, Owner decision 2026-12-18),
/// matching the pipeline's Pass-1 / Pass-2 sizing.
pub(crate) fn resolve_hunyuan_image_3_size(
    aspect_ratio: Option<&str>,
    megapixels: Option<f64>,
) -> std::result::Result<(u32, u32), String> {
    let rg = ResolutionGroup::hunyuan_1024();
    let (base_w, base_h) = match aspect_ratio {
        Some(ar) => {
            let (rw, rh) = parse_aspect_ratio_wh(ar)?;
            rg.get_target_size(rw, rh)
        }
        None => (1024, 1024),
    };
    let mp = megapixels.unwrap_or(strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS);
    if !mp.is_finite() || mp <= 0.0 {
        return Err("`megapixels` must be finite and positive".into());
    }
    let clamped = mp.clamp(HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_MAX_MEGAPIXELS);
    if clamped > HUNYUAN_HIRES_THRESHOLD_MP {
        let (hw, hh) = compute_hires_canvas_size(base_w, base_h, clamped, 16);
        return Ok((hw as u32, hh as u32));
    }
    Ok((base_w as u32, base_h as u32))
}

/// Resolve the effective Hunyuan-Image-3 target size (`xs-261`, Owner decision 2026-12-17):
/// - Explicit `aspect_ratio` or `width`/`height` stands verbatim.
/// - `<edit:name>` (`has_edit_target == true`) without explicit dimensions locks `target_size` to
///   the edit image's nearest `ResolutionGroup` size.
/// - Plain reference-only and text-to-image leave `target_size = None` (native/neutral).
pub fn resolve_hunyuan_effective_target_size(
    extras: &HunyuanImage3RequestExtras,
    first_pic_dims: Option<(u32, u32)>,
) -> Option<(usize, usize)> {
    if let Some(explicit) = extras.target_size {
        return Some(explicit);
    }
    let (rw, rh) = resolve_inherited_canvas_aspect(
        false,
        extras.has_edit_target,
        None,
        first_pic_dims,
    )?;
    Some(ResolutionGroup::hunyuan_1024().get_target_size(rw as usize, rh as usize))
}

/// Execute `Hunyuan-Image-3` end-to-end against an already-constructed [`HunyuanImage3Pipeline`].
/// Works identically on both CPU and CUDA engines, returning
/// `(images, rewritten_prompt, cancelled, peak_vram_bytes)`.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn execute_hunyuan_image_3_with_pipeline<W: Write + Send + ?Sized>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut HunyuanImage3Pipeline,
    dit_lane: strassen::QuantLane,
    params: &GenerationParams,
    extras: &HunyuanImage3RequestExtras,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let mut pictures = Vec::with_capacity(extras.pictures.len());
    for (name, src) in &extras.pictures {
        let (w, h, rgb) = src.decode_rgb()?;
        pictures.push(HunyuanPictureInput {
            name: name.clone(),
            width: w as usize,
            height: h as usize,
            rgb,
        });
    }

    let first_pic_dims = pictures
        .first()
        .map(|p| (p.width as u32, p.height as u32));
    let effective_target_size = resolve_hunyuan_effective_target_size(extras, first_pic_dims);

    let num_images = params.num_images.max(1);
    let steps = params.steps.max(1);
    let mut images = Vec::with_capacity(num_images as usize);
    let mut rewritten_prompt: Option<String> = None;
    let mut peak_vram_bytes = 0u64;

    let attn_policy = crate::resolve_image_attention_policy_for_lane(
        extras.profile,
        extras.attention_backend,
        engine.arch(),
        dit_lane,
    )?;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), None, true, peak_vram_bytes));
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024 * 1024)?
            .with_attn_policy(attn_policy.clone())
            .with_cancel(Arc::clone(&cancel_flag));
        if let Some(loras) = pipeline.loras() {
            ctx = ctx.with_loras(Arc::clone(loras));
        }

        // Owner decision (2026-12-18): default Hunyuan-Image-3 to 4.0 MP unless `megapixels` or
        // explicit pixel `width`/`height` was specified.
        let effective_megapixels = extras.megapixels.or_else(|| {
            (!extras.explicit_size).then_some(strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS)
        });
        let opts = HunyuanGenerateOptions {
            prompt: params.prompt.clone(),
            pictures: pictures.clone(),
            target_size: effective_target_size,
            target_megapixels: effective_megapixels,
            steps,
            guidance: params.guidance_scale,
            seed: img_seed,
            // No render-time think/recaption (Paul, 2026-12-17): the prompt renders as written.
            prompt_upsampling: false,
            max_new_tokens: extras.max_new_tokens,
        };

        let progress_sink = std::cell::RefCell::new((
            &mut *writer,
            Option::<std::io::Error>::None,
            Instant::now(),
        ));
        let max_toks = opts.max_new_tokens as u64;
        let extra_hires_steps = if effective_megapixels
            .is_some_and(|mp| mp > HUNYUAN_HIRES_THRESHOLD_MP)
        {
            if pipeline.config.use_meanflow {
                HUNYUAN_HIRES_DISTIL_STEPS
            } else {
                HUNYUAN_HIRES_INSTRUCT_STEPS
            }
        } else {
            0
        };
        let total_img_steps = (steps + extra_hires_steps) as u64;
        let step_base = u64::from(img_idx) * total_img_steps;

        let gen_res = pipeline.generate_image(
            &ctx,
            &opts,
            |tok_idx| {
                let mut sink = progress_sink.borrow_mut();
                if sink.1.is_none() && tok_idx.is_multiple_of(16) {
                    let think_ms = sink.2.elapsed().as_secs_f64() * 1000.0;
                    sink.2 = Instant::now();
                    if let Err(e) = send_progress_frame(
                        sink.0,
                        request_id,
                        "thinking",
                        (tok_idx + 1) as u64,
                        max_toks,
                        think_ms,
                        (tok_idx + 1) as u64,
                    ) {
                        sink.1 = Some(e);
                    }
                }
            },
            |step_idx, total, step_ms| {
                let mut sink = progress_sink.borrow_mut();
                if sink.1.is_none() {
                    if let Err(e) = send_progress_frame(
                        sink.0,
                        request_id,
                        "generating image",
                        (step_idx + 1) as u64,
                        total as u64,
                        step_ms,
                        step_base + (step_idx + 1) as u64,
                    ) {
                        sink.1 = Some(e);
                    }
                }
            },
        );
        if let Some(e) = progress_sink.into_inner().1 {
            return Err(Error::Io(e));
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), None, true, peak_vram_bytes));
        }
        let out = gen_res?;
        if out.cot.is_some() && !out.caption.is_empty() {
            rewritten_prompt = Some(out.caption.clone());
        }
        peak_vram_bytes = peak_vram_bytes.max(ctx.telemetry().scratch_high_water_bytes as u64);
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }

        let decode_t0 = Instant::now();
        let encoded = encode_rgb_with_format(
            &out.rgb,
            out.width as u32,
            out.height as u32,
            extras.output_format,
        )?;
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(
            writer,
            request_id,
            "decoding",
            u64::from(img_idx) + 1,
            u64::from(num_images),
            decode_ms,
            step_base + total_img_steps + 1,
        )?;

        images.push(GeneratedImage {
            png_bytes: encoded,
            width: out.width as u32,
            height: out.height as u32,
            seed: img_seed,
        });
    }

    Ok((images, rewritten_prompt, false, peak_vram_bytes))
}

#[allow(dead_code)]
fn reduced_ratio_string(width: usize, height: usize) -> Option<String> {
    if width == 0 || height == 0 {
        return None;
    }
    let (mut a, mut b) = (width, height);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    Some(format!("{}:{}", width / a, height / a))
}

/// Execute ONLY Hunyuan-Image-3 Stage 1 (`think` -> `recaption`, no denoising/paint) for the
/// explicit UI Enhance option (`hunyuan-image-3/think`, Owner decision 2026-12-18).
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn execute_hunyuan_image_3_think_with_pipeline<W: Write + Send + ?Sized>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut HunyuanImage3Pipeline,
    dit_lane: strassen::QuantLane,
    params: &GenerationParams,
    extras: &HunyuanImage3RequestExtras,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(String, bool, u64)> {
    let mut pictures = Vec::with_capacity(extras.pictures.len());
    for (name, src) in &extras.pictures {
        let (w, h, rgb) = src.decode_rgb()?;
        pictures.push(HunyuanPictureInput {
            name: name.clone(),
            width: w as usize,
            height: h as usize,
            rgb,
        });
    }

    if cancel_flag.load(Ordering::Acquire) {
        return Ok((String::new(), true, 0));
    }

    let attn_policy = crate::resolve_image_attention_policy_for_lane(
        extras.profile,
        extras.attention_backend,
        engine.arch(),
        dit_lane,
    )?;

    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024 * 1024)?
        .with_attn_policy(attn_policy)
        .with_cancel(Arc::clone(&cancel_flag));
    if let Some(loras) = pipeline.loras() {
        ctx = ctx.with_loras(Arc::clone(loras));
    }

    let refs = pipeline.encode_references(&ctx, &pictures, params.seed)?;
    ctx.begin_step();

    let pick_size = extras.target_size.is_none() && !extras.has_edit_target;
    let max_toks = extras.max_new_tokens as u64;
    let progress_sink = std::cell::RefCell::new((
        &mut *writer,
        Option::<std::io::Error>::None,
        Instant::now(),
    ));

    let think_res = pipeline.think(
        &ctx,
        &params.prompt,
        &refs,
        params.seed,
        pick_size,
        extras.max_new_tokens,
        |tok_idx| {
            let mut sink = progress_sink.borrow_mut();
            if sink.1.is_none() && tok_idx.is_multiple_of(16) {
                let think_ms = sink.2.elapsed().as_secs_f64() * 1000.0;
                sink.2 = Instant::now();
                if let Err(e) = send_progress_frame(
                    sink.0,
                    request_id,
                    "thinking",
                    (tok_idx + 1) as u64,
                    max_toks,
                    think_ms,
                    (tok_idx + 1) as u64,
                ) {
                    sink.1 = Some(e);
                }
            }
        },
    );
    if let Some(e) = progress_sink.into_inner().1 {
        return Err(Error::Io(e));
    }
    let mut peak_vram_bytes = ctx.telemetry().scratch_high_water_bytes as u64;
    if let Some((used, _)) = engine.mem_info() {
        peak_vram_bytes = peak_vram_bytes.max(used);
    }
    if cancel_flag.load(Ordering::Acquire) {
        return Ok((String::new(), true, peak_vram_bytes));
    }
    let (cot, picked_size, _stats) = think_res?;
    let caption = hunyuan_image_3::extract_recaption(Some(&cot), &params.prompt);
    let text = match picked_size.and_then(|(w, h)| reduced_ratio_string(w, h)) {
        Some(ratio) => json!({ "recaption": caption, "aspect_ratio": ratio }).to_string(),
        None => caption,
    };
    Ok((text, false, peak_vram_bytes))
}

/// Active PEFT LoRA checkpoint slot targeting `Hunyuan-Image-3` (`qkv_proj`, `o_proj`).
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub(crate) struct HunyuanImage3LoraSlot {
    pub(crate) slot_name: String,
    pub(crate) checkpoint: Arc<Checkpoint>,
    pub(crate) sha256: String,
}

/// Canonical [`WarmAdapterKey`] list for Hunyuan-Image-3 caller PEFT LoRAs.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn hunyuan_image_3_adapter_keys(
    lora_digests: &[(String, String)],
) -> Vec<WarmAdapterKey> {
    lora_digests
        .iter()
        .map(|(name, sha)| WarmAdapterKey::new(name.clone(), sha.clone(), "lora", 1.0))
        .collect()
}

/// Build a [`LoraAdapter`] from parsed `(key, shape, f32_values)` PEFT LoRA tensors targeting
/// `Hunyuan-Image-3` attention projections (`layers.*.self_attn.{qkv_proj,o_proj}`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_hunyuan_lora_adapter<'a>(
    name: &str,
    config_alpha: Option<f32>,
    strength: f32,
    tensors: impl IntoIterator<Item = (&'a str, Vec<usize>, Vec<f32>)>,
) -> Result<LoraAdapter> {
    struct Partial {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
        format: LoraFormat,
    }
    let mut partials: BTreeMap<String, Partial> = BTreeMap::new();
    for (key, shape, vals) in tensors {
        let Some(parsed) = parse_lora_key(key) else {
            continue;
        };
        let entry = partials.entry(parsed.target_module).or_insert(Partial {
            down: None,
            up: None,
            alpha: None,
            format: parsed.format,
        });
        match parsed.role {
            LoraTensorRole::Down => entry.down = Some((shape, vals)),
            LoraTensorRole::Up => entry.up = Some((shape, vals)),
            LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
            _ => {}
        }
    }
    if partials.is_empty() {
        return Err(Error::Weights(format!(
            "Hunyuan-Image-3 LoRA {name:?} has no recognized PEFT LoRA factors"
        )));
    }
    let mut layers = Vec::with_capacity(partials.len());
    for (target, p) in partials {
        let (down_shape, down) = p.down.ok_or_else(|| {
            Error::Weights(format!(
                "Hunyuan-Image-3 LoRA {name:?} target {target:?} is missing lora_A"
            ))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            Error::Weights(format!(
                "Hunyuan-Image-3 LoRA {name:?} target {target:?} is missing lora_B"
            ))
        })?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(Error::Weights(format!(
                "Hunyuan-Image-3 LoRA {name:?} target {target:?} invalid shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_features) = (down_shape[0], down_shape[1]);
        let out_features = up_shape[0];
        let alpha = p.alpha.or(config_alpha).unwrap_or(rank as f32);
        layers.push(LoraLayerDelta::new(
            target,
            in_features,
            out_features,
            rank,
            alpha,
            down,
            up,
            None,
            p.format,
        )?);
    }
    Ok(LoraAdapter::from_layers(
        name,
        LoraFormat::StandardLora,
        strength,
        layers,
    ))
}

/// Extract active caller PEFT LoRA checkpoints targeting Hunyuan-Image-3 (`qkv_proj` / `o_proj`).
#[cfg(feature = "cuda")]
pub(crate) fn extract_hunyuan_image_3_lora_slots<'a>(
    active_checkpoint: &Arc<Checkpoint>,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> Vec<HunyuanImage3LoraSlot> {
    let primary_sha = &active_checkpoint.id().sha256;
    let mut out = Vec::new();
    for (slot_name, ck) in slots {
        if Arc::ptr_eq(ck, active_checkpoint)
            || &ck.id().sha256 == primary_sha
            || crate::server::is_optional_companion_slot(slot_name)
        {
            continue;
        }
        let has_lora = ck
            .header()
            .components()
            .iter()
            .any(|c| c.tensors.iter().any(|t| parse_lora_key(&t.key).is_some()));
        if !has_lora {
            continue;
        }
        out.push(HunyuanImage3LoraSlot {
            slot_name: slot_name.to_owned(),
            checkpoint: Arc::clone(ck),
            sha256: ck.id().sha256.clone(),
        });
    }
    out.sort_by(|a, b| {
        a.slot_name
            .cmp(&b.slot_name)
            .then_with(|| a.sha256.cmp(&b.sha256))
    });
    out
}

/// Load bound TensorFS PEFT Hunyuan-Image-3 LoRA slots into a runtime [`LoraSet`].
#[cfg(feature = "cuda")]
pub(crate) fn load_hunyuan_image_3_lora_set(
    loras: &[HunyuanImage3LoraSlot],
) -> Result<Option<Arc<LoraSet>>> {
    if loras.is_empty() {
        return Ok(None);
    }
    let mut set = LoraSet::empty();
    for slot in loras {
        let comp = slot
            .checkpoint
            .header()
            .component(COMPONENT_NAME)
            .or_else(|| slot.checkpoint.header().component("transformer"))
            .or_else(|| {
                slot.checkpoint
                    .header()
                    .components()
                    .iter()
                    .find(|c| c.tensors.iter().any(|t| parse_lora_key(&t.key).is_some()))
            })
            .ok_or_else(|| {
                Error::Weights(format!(
                    "Hunyuan-Image-3 LoRA slot {:?} ({}) has no component with LoRA tensors",
                    slot.slot_name, slot.sha256
                ))
            })?;
        let comp_name = comp.name.clone();
        let cfg_json: Value =
            serde_json::from_slice(&tensorfs::format::config_json(&comp.config))
                .unwrap_or_else(|_| Value::Object(Default::default()));
        let config_alpha = cfg_json
            .get("lora_alpha")
            .and_then(Value::as_f64)
            .map(|v| v as f32);

        let mut decoded = Vec::new();
        for t in &comp.tensors {
            if parse_lora_key(&t.key).is_none() {
                continue;
            }
            let raw = slot
                .checkpoint
                .read(&comp_name, &t.key)
                .map_err(|e| Error::Weights(format!("read {}: {e}", t.key)))?;
            let vals = convert_bytes_to_f32(t.dtype.name(), &raw)
                .map_err(|e| Error::Weights(format!("decode {}: {e}", t.key)))?;
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            decoded.push((t.key.clone(), shape, vals));
        }
        let adapter_name = format!("{}:{}", slot.slot_name, slot.sha256);
        let adapter = build_hunyuan_lora_adapter(
            &adapter_name,
            config_alpha,
            1.0,
            decoded
                .iter()
                .map(|(k, s, v)| (k.as_str(), s.clone(), v.clone())),
        )?;
        set.push(adapter);
    }
    Ok(Some(Arc::new(set)))
}

/// Build the base-only [`WarmRunnerKey`] for `Hunyuan-Image-3` (`ModelFamily::HunyuanImage3`).
///
/// Caller PEFT LoRAs are tracked separately in `WarmHunyuanImage3Runner::active_adapters` so
/// swapping or toggling LoRAs hot-swaps only `Arc<LoraSet>` with 0 base weight reload.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_hunyuan_image_3_warm_key(
    device: i32,
    _vram_budget_bytes: u64,
    primary_sha256: &str,
    _lora_digests: &[(String, String)],
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::HunyuanImage3,
        device,
        primary_sha256,
        primary_sha256,
        quant_policy,
    )
}

/// Resident GPU runner for `ModelFamily::HunyuanImage3` cached across warm invokes.
///
/// Field declaration order is safety-critical: `pipeline` (which owns `ExpertBank` and all
/// `PinnedModule` `varena` regions) drops BEFORE `engine`.
#[cfg(feature = "cuda")]
pub struct WarmHunyuanImage3Runner {
    pipeline: HunyuanImage3Pipeline,
    dit_lane: strassen::QuantLane,
    active_adapters: Vec<WarmAdapterKey>,
    engine: Arc<Engine>,
}

#[cfg(not(feature = "cuda"))]
pub struct WarmHunyuanImage3Runner {
    _unused: (),
}

impl Runner for WarmHunyuanImage3Runner {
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
            self.engines().iter().any(|e| e.use_vmm_streaming())
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn set_loras(&mut self, set: Option<Arc<LoraSet>>) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.pipeline.set_loras(set);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = set;
        }
        Ok(())
    }

    fn release_scratch(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self.engine.release_ephemeral_buffers();
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

/// Read the checkpoint's embedded `tokenizer.json` asset bytes (checking `model` first, then
/// any component in the checkpoint, e.g. `tokenizer`).
#[cfg(feature = "cuda")]
fn load_checkpoint_tokenizer(checkpoint: &Checkpoint) -> Result<Tokenizer> {
    if let Ok(comp) = checkpoint.component(COMPONENT_NAME) {
        for asset_name in comp.assets.keys() {
            if asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json") {
                let bytes = checkpoint
                    .asset(&comp.name, asset_name)
                    .map_err(|e| Error::Weights(format!("read {asset_name} asset: {e}")))?;
                return Tokenizer::from_json_bytes(&bytes);
            }
        }
    }
    for comp in checkpoint.components() {
        for asset_name in comp.assets.keys() {
            if asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json") {
                let bytes = checkpoint
                    .asset(&comp.name, asset_name)
                    .map_err(|e| Error::Weights(format!("read {asset_name} asset: {e}")))?;
                return Tokenizer::from_json_bytes(&bytes);
            }
        }
    }
    Err(Error::Weights(
        "Hunyuan-Image-3 checkpoint is missing required `tokenizer.json` asset".into(),
    ))
}

/// Strict serde wire schema for `hunyuan-image-3` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct HunyuanImage3WireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    negative_prompt: Option<Value>,
    #[serde(default)]
    pictures: Option<Value>,
    #[serde(default)]
    references: Option<Value>,
    #[serde(default)]
    reference_images: Option<Value>,
    #[serde(default)]
    images: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    megapixels: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    steps: Option<Value>,
    #[serde(default)]
    num_inference_steps: Option<Value>,
    #[serde(default)]
    guidance: Option<Value>,
    #[serde(default)]
    guidance_scale: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    turbo: Option<Value>,
    #[serde(default)]
    num_images: Option<Value>,
    #[serde(default)]
    batch_size: Option<Value>,
    #[serde(default)]
    max_new_tokens: Option<Value>,
    #[serde(default)]
    max_tokens: Option<Value>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    temperature: Option<Value>,
    #[serde(default)]
    top_p: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
}

/// Strongly-typed `hunyuan-image-3` request parsed and validated by [`HunyuanImage3App`].
#[derive(Debug, Clone)]
pub struct HunyuanImage3AppRequest {
    pub params: GenerationParams,
    pub extras: HunyuanImage3RequestExtras,
    /// `true` strictly for the explicit UI Enhance entrypoint (`hunyuan-image-3/think`).
    pub think_only: bool,
}

fn check_hunyuan_retired_fields(payload: &Value) -> std::result::Result<(), String> {
    if payload
        .as_object()
        .is_some_and(|o| o.contains_key("keep_unchanged"))
    {
        return Err(
            "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference."
                .to_owned(),
        );
    }
    Ok(())
}

impl<'de> Deserialize<'de> for HunyuanImage3AppRequest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let sanitized = strip_unconsumed_host_fields(
            &normalized,
            &["profile", "attention_backend", "attention_kernel"],
        );
        check_hunyuan_retired_fields(&sanitized).map_err(serde::de::Error::custom)?;
        let _wire: HunyuanImage3WireRequest = serde_json::from_value(sanitized.clone())
            .map_err(serde::de::Error::custom)?;
        let extras = HunyuanImage3RequestExtras::from_payload(&sanitized, &StagedInputs::empty())
            .map_err(serde::de::Error::custom)?;
        let params = parse_generation_params(
            &sanitized,
            "generate",
            ModelFamily::HunyuanImage3,
            "hunyuan-image-3-instruct",
        )
        .map_err(serde::de::Error::custom)?;
        Ok(Self {
            params,
            extras,
            think_only: false,
        })
    }
}

/// `ModelApp` implementation for `hunyuan-image-3` (`cr-362`).
pub struct HunyuanImage3App;

const HUNYUAN_IMAGE_3_COMMON_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "negative_prompt",
    "pictures",
    "references",
    "reference_images",
    "aspect_ratio",
    "megapixels",
    "width",
    "height",
    "steps",
    "num_inference_steps",
    "guidance",
    "guidance_scale",
    "seed",
    "turbo",
    "num_images",
    "batch_size",
    "max_new_tokens",
    "output_format",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const HUNYUAN_IMAGE_3_THINK_FIELDS: &[&str] = &[
    "prompt",
    "images",
    "pictures",
    "references",
    "reference_images",
    "aspect_ratio",
    "max_tokens",
    "max_new_tokens",
    "thinking",
    "temperature",
    "top_p",
    "seed",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const HUNYUAN_IMAGE_3_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: HUNYUAN_IMAGE_3_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "generate_turbo",
        aliases: &[],
        fields: HUNYUAN_IMAGE_3_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "image",
        aliases: &[],
        fields: HUNYUAN_IMAGE_3_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "think",
        aliases: &[],
        fields: HUNYUAN_IMAGE_3_THINK_FIELDS,
    },
];

impl ModelApp for HunyuanImage3App {
    const FAMILY: &'static str = "hunyuan-image-3";
    type Request = HunyuanImage3AppRequest;
    type Runner = WarmHunyuanImage3Runner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: HUNYUAN_IMAGE_3_ENTRYPOINTS,
            supports_host_ram_demotion: true,
            parallel_degrees: &[1],
            latent_space: None,
        }
    }

    fn parse_request(
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        meta: &PrepareMeta<'_>,
    ) -> std::result::Result<(Self::Request, Vec<Value>, Option<LlmHiddenStateQuery>), String> {
        let normalized = if payload.is_null() {
            json!({})
        } else {
            payload.clone()
        };
        check_hunyuan_retired_fields(&normalized)?;
        let _wire: HunyuanImage3WireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid hunyuan-image-3 request: {e}"))?;
        let extras = HunyuanImage3RequestExtras::from_payload(&normalized, staged)?;
        let params = parse_generation_params(
            &normalized,
            entrypoint,
            ModelFamily::HunyuanImage3,
            meta.variant_name,
        )?;
        if matches!(meta.output_schema, Some(OutputSchema::Single(_))) && params.num_images > 1 {
            return Err(format!(
                "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                entrypoint, params.num_images
            ));
        }
        let adjustments = params.adjustments.clone();
        Ok((
            HunyuanImage3AppRequest {
                params,
                extras,
                think_only: entrypoint == "think",
            },
            adjustments,
            None,
        ))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.extras.resolve_inputs(staged)
    }

    fn denoise_geometry(req: &Self::Request) -> Option<DenoiseGeometry> {
        Some(
            DenoiseGeometry::image(req.params.width, req.params.height)
                .with_text_tokens(strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET)
                .with_reference_tokens(crate::server::estimate_reference_tokens(
                    req.params.width,
                    req.params.height,
                    req.extras.pictures.len() as u32,
                )),
        )
    }

    fn summary_features(req: &Self::Request, meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(req.params.width));
        features.insert("height".into(), Value::from(req.params.height));
        features.insert("steps".into(), Value::from(req.params.steps));
        features.insert(
            "guidance_scale".into(),
            Value::from(req.params.guidance_scale),
        );
        features.insert("seed".into(), Value::from(req.params.seed));
        features.insert("num_images".into(), Value::from(req.params.num_images));
        features.insert("turbo".into(), Value::from(req.params.turbo));
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref ar) = req.params.aspect_ratio {
            features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features.insert(
            "output_format".into(),
            Value::from(req.extras.output_format.as_str()),
        );
        features.insert(
            "reference_count".into(),
            Value::from(req.extras.pictures.len()),
        );
        if let Some(mp) = req.extras.megapixels {
            features.insert("megapixels".into(), Value::from(mp));
        }
        features
    }

    fn key(bind: &AppBinding<'_>, req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let (active_dit, _) = bind.select_dit_and_vae(req.params.turbo);
        build_hunyuan_image_3_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            &active_dit.id().sha256,
            &[],
            QuantPolicy::auto(),
        )
    }

    fn load(bind: &AppBinding<'_>, key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let active_dit = bind
                .find_checkpoint_by_sha(&key.primary_sha256)
                .unwrap_or_else(|| Arc::clone(&bind.primary_checkpoint));
            let comp = active_dit
                .component(COMPONENT_NAME)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let cfg = HunyuanImage3Config::from_component(comp)?;
            let tokenizer = load_checkpoint_tokenizer(&active_dit)?;
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&active_dit),
                COMPONENT_NAME,
                QuantPolicy::auto(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 1024 * 1024 * 1024);

            let pipeline = HunyuanImage3Pipeline::load(&loader, &cfg)?
                .with_tokenizer(tokenizer)?
                .with_engine(Arc::clone(&engine));
            let dit_lane = loader.dominant_lane();
            Ok(WarmHunyuanImage3Runner {
                pipeline,
                dit_lane,
                active_adapters: Vec::new(),
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, key, ctx);
            Err(Error::Unsupported(
                "Hunyuan-Image-3 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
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
            let (active_dit, _) = bind.select_dit_and_vae(req.params.turbo);
            let lora_slots = extract_hunyuan_image_3_lora_slots(
                &active_dit,
                bind.active_slots()
                    .filter(|(k, _)| !matches!(k.rsplit('.').next().unwrap_or(k), "full" | "model")),
            );
            let lora_digests: Vec<(String, String)> = lora_slots
                .iter()
                .map(|s| (s.slot_name.clone(), s.sha256.clone()))
                .collect();
            let requested_adapters = hunyuan_image_3_adapter_keys(&lora_digests);
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let lora_set = load_hunyuan_image_3_lora_set(&lora_slots)?;
                runner.pipeline.set_loras(lora_set);
                runner.active_adapters = requested_adapters;
                tracing::info!(
                    lora_slots = lora_slots.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "Hunyuan-Image-3 hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }

            let request_id = ctx.request_id().to_owned();
            let cancel_flag = ctx.cancel_token();
            if req.think_only {
                let (text, cancelled, peak_vram_bytes) =
                    execute_hunyuan_image_3_think_with_pipeline(
                        &request_id,
                        Arc::clone(&runner.engine),
                        &mut runner.pipeline,
                        runner.dit_lane,
                        &req.params,
                        &req.extras,
                        cancel_flag,
                        ctx.writer_mut(),
                    )?;
                if cancelled {
                    return Ok(AppOutputs::Cancelled { peak_vram_bytes });
                }
                return Ok(AppOutputs::Text {
                    text,
                    extra_doc_fields: BTreeMap::new(),
                    peak_vram_bytes,
                });
            }
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                execute_hunyuan_image_3_with_pipeline(
                    &request_id,
                    Arc::clone(&runner.engine),
                    &mut runner.pipeline,
                    runner.dit_lane,
                    &req.params,
                    &req.extras,
                    cancel_flag,
                    ctx.writer_mut(),
                )?;
            if cancelled {
                return Ok(AppOutputs::Cancelled { peak_vram_bytes });
            }
            let final_prompt = rewritten_prompt.unwrap_or(req.params.prompt);
            let (out_w, out_h) = images
                .first()
                .map_or((req.params.width, req.params.height), |img| {
                    (img.width, img.height)
                });
            let references = crate::media_io::bound_references(req.extras.pictures.iter().map(|(_, src)| src), req.extras.has_edit_target)?;
            Ok(AppOutputs::GeneratedImages {
                images,
                format: req.extras.output_format,
                prompt: final_prompt,
                width: out_w,
                height: out_h,
                steps: req.params.steps,
                guidance_scale: req.params.guidance_scale,
                seed: req.params.seed,
                references,
                peak_vram_bytes,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (runner, req, ctx);
            Err(Error::Unsupported(
                "Hunyuan-Image-3 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn hunyuan_request_extras_parses_pictures_aspect_ratio_and_defaults() {
        let extras = HunyuanImage3RequestExtras::from_payload(
            &json!({
                "prompt": "A paper boat",
                "aspect_ratio": "16:9",
                "max_new_tokens": 512,
                "output_format": "webp"
            }),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(extras.target_size, Some((1280, 720)));
        assert_eq!(extras.max_new_tokens, 512);
        assert_eq!(extras.output_format, ImageFormat::Webp);

        // Omitting aspect_ratio leaves target_size = None (model picks its own size).
        let auto = HunyuanImage3RequestExtras::from_payload(
            &json!({ "prompt": "Auto size" }),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(auto.target_size, None);
        assert_eq!(HunyuanImage3RequestExtras::default_steps(true), 8);
        assert_eq!(HunyuanImage3RequestExtras::default_steps(false), 50);
        assert_eq!(HunyuanImage3RequestExtras::default_guidance(), 2.5);
    }

    #[test]
    fn hunyuan_peft_lora_builder_and_warm_key_decouples_adapters() {
        use hunyuan_image_3::HunyuanImage3Config;

        let cfg = HunyuanImage3Config::tiny(true);
        let d = cfg.hidden_size;
        let qkv_out = cfg.qkv_out_dim();
        let rank = 2usize;

        // Build a PEFT LoRA targeting layer 0 `qkv_proj` and `o_proj` using HF `base_model.model.model.*`
        // keys (canonicalized by `parse_lora_key` to `layers.0.self_attn.{qkv_proj,o_proj}`).
        let lora_a_qkv = vec![0.25f32; rank * d];
        let lora_b_qkv = vec![0.5f32; qkv_out * rank];
        let lora_a_o = vec![0.3f32; rank * (cfg.num_attention_heads * cfg.attention_head_dim)];
        let lora_b_o = vec![0.4f32; d * rank];
        let adapter = build_hunyuan_lora_adapter(
            "style_lora:sha256:abc",
            Some(4.0),
            1.0,
            [
                (
                    "base_model.model.model.layers.0.self_attn.qkv_proj.lora_A.weight",
                    vec![rank, d],
                    lora_a_qkv,
                ),
                (
                    "base_model.model.model.layers.0.self_attn.qkv_proj.lora_B.weight",
                    vec![qkv_out, rank],
                    lora_b_qkv,
                ),
                (
                    "model.layers.0.self_attn.o_proj.lora_A.weight",
                    vec![rank, cfg.num_attention_heads * cfg.attention_head_dim],
                    lora_a_o,
                ),
                (
                    "model.layers.0.self_attn.o_proj.lora_B.weight",
                    vec![d, rank],
                    lora_b_o,
                ),
            ],
        )
        .unwrap();
        assert_eq!(adapter.len(), 2);

        // WarmRunnerKey stays identical when LoRA slots change (0 base weight reload on swap),
        // while `hunyuan_image_3_adapter_keys` detects the change.
        let k0 = build_hunyuan_image_3_warm_key(0, 48 << 30, "base_sha", &[], QuantPolicy::auto());
        let l1 = vec![("lora_a".to_owned(), "sha_1".to_owned())];
        let k1 = build_hunyuan_image_3_warm_key(0, 48 << 30, "base_sha", &l1, QuantPolicy::auto());
        assert_eq!(k0, k1);
        assert_ne!(
            hunyuan_image_3_adapter_keys(&[]),
            hunyuan_image_3_adapter_keys(&l1)
        );
    }

    #[test]
    fn hunyuan_request_extras_megapixels_parsing_clamping_and_size_resolution() {
        // Default / omitted / null leaves megapixels = None (1 MP native path untouched).
        let omitted =
            HunyuanImage3RequestExtras::from_payload(&json!({"prompt": "hi"}), &StagedInputs::empty())
                .unwrap();
        assert_eq!(omitted.megapixels, None);
        let null_mp = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": null}),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(null_mp.megapixels, None);

        // Numeric and numeric-string inputs parse cleanly and clamp into 0.25..=4.0.
        let mp_1 = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": 1}),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(mp_1.megapixels, Some(1.0));
        let mp_2 = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": "2"}),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(mp_2.megapixels, Some(2.0));
        let mp_4 = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": 4}),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(mp_4.megapixels, Some(4.0));
        let mp_low = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": 0.05}),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(mp_low.megapixels, Some(HUNYUAN_MIN_MEGAPIXELS));
        let mp_high = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": 32.0}),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(mp_high.megapixels, Some(HUNYUAN_MAX_MEGAPIXELS));

        // Zero, negative, and non-numeric values are rejected cleanly.
        assert!(
            HunyuanImage3RequestExtras::from_payload(
                &json!({"prompt": "hi", "megapixels": 0}),
                &StagedInputs::empty()
            )
            .is_err()
        );
        assert!(
            HunyuanImage3RequestExtras::from_payload(
                &json!({"prompt": "hi", "megapixels": -2.0}),
                &StagedInputs::empty()
            )
            .is_err()
        );
        assert!(
            HunyuanImage3RequestExtras::from_payload(
                &json!({"prompt": "hi", "megapixels": "huge"}),
                &StagedInputs::empty()
            )
            .is_err()
        );

        // Owner decision (2026-12-18): default (None) resolves to 4 MP (`2048×2048`), while
        // explicit 1 MP / 2 MP / 4 MP overrides continue matching exact native and hires grids.
        assert_eq!(resolve_hunyuan_image_3_size(None, None).unwrap(), (2048, 2048));
        assert_eq!(resolve_hunyuan_image_3_size(Some("16:9"), None).unwrap(), (2736, 1536));
        assert_eq!(resolve_hunyuan_image_3_size(None, Some(1.0)).unwrap(), (1024, 1024));
        assert_eq!(resolve_hunyuan_image_3_size(None, Some(2.0)).unwrap(), (1456, 1456));
        assert_eq!(resolve_hunyuan_image_3_size(None, Some(4.0)).unwrap(), (2048, 2048));
        assert_eq!(
            resolve_hunyuan_image_3_size(Some("16:9"), Some(1.0)).unwrap(),
            (1280, 720)
        );
        assert_eq!(
            resolve_hunyuan_image_3_size(Some("16:9"), Some(2.0)).unwrap(),
            (1936, 1088)
        );
        assert_eq!(
            resolve_hunyuan_image_3_size(Some("16:9"), Some(4.0)).unwrap(),
            (2736, 1536)
        );
        assert_eq!(
            resolve_hunyuan_image_3_size(Some("9:16"), Some(4.0)).unwrap(),
            (1536, 2736)
        );
    }

    #[test]
    fn hunyuan_request_extras_promotes_edit_reference_to_picture_1() {
        let mut inputs = StagedInputs::empty();
        inputs.insert("in_alice", PathBuf::from("/tmp/alice.png"));
        inputs.insert("in_cafe", PathBuf::from("/tmp/cafe.png"));
        let payload = json!({
            "instructions": {
                "text": "Place the woman from image 2 inside image 1",
                "references": [
                    { "key": "alice", "type": "image", "file": "in_alice", "role": "reference" },
                    { "key": "cafe", "type": "image", "file": "in_cafe", "role": "edit" }
                ]
            }
        });
        let extras = HunyuanImage3RequestExtras::from_payload(&payload, &inputs).unwrap();
        assert!(extras.has_edit_target);
        assert_eq!(extras.pictures.len(), 2);
        assert_eq!(extras.pictures[0].0, "cafe");
        assert_eq!(extras.pictures[1].0, "alice");
        // Edit target without explicit aspect_ratio locks target_size to the edit image's ratio.
        assert_eq!(
            resolve_hunyuan_effective_target_size(&extras, Some((1920, 1080))),
            Some((1280, 720))
        );

        // Plain reference-only keeps has_edit_target = false and target_size = None (neutral/native).
        let plain_payload = json!({
            "instructions": {
                "text": "Place the woman from image 1 inside image 2",
                "references": [
                    { "key": "alice", "type": "image", "file": "in_alice", "role": "reference" },
                    { "key": "cafe", "type": "image", "file": "in_cafe", "role": "reference" }
                ]
            }
        });
        let plain = HunyuanImage3RequestExtras::from_payload(&plain_payload, &inputs).unwrap();
        assert!(!plain.has_edit_target);
        assert_eq!(
            resolve_hunyuan_effective_target_size(&plain, Some((1920, 1080))),
            None
        );

        // Explicit top-level `pictures` array with `role: "edit"` also promotes to index 0.
        let explicit_payload = json!({
            "pictures": [
                { "name": "alice", "image": "in_alice", "role": "reference" },
                { "name": "cafe", "image": "in_cafe", "role": "edit" }
            ]
        });
        let explicit =
            HunyuanImage3RequestExtras::from_payload(&explicit_payload, &inputs).unwrap();
        assert!(explicit.has_edit_target);
        assert_eq!(explicit.pictures.len(), 2);
        assert_eq!(explicit.pictures[0].0, "cafe");
        assert_eq!(explicit.pictures[1].0, "alice");
    }

    #[test]
    fn think_entrypoint_parses_vlm_images_and_max_tokens() {
        let mut inputs = StagedInputs::empty();
        inputs.insert("in_ref", PathBuf::from("/tmp/ref.png"));
        let meta = PrepareMeta {
            application: "hunyuan_image_3:app",
            variant_name: "hunyuan-image-3-instruct-distil",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let payload = json!({
            "prompt": "Make Image 1 realistic.",
            "images": ["in_ref"],
            "max_tokens": 1024,
            "thinking": true,
            "temperature": 0.7,
            "top_p": 0.95
        });
        let (req, _, _) = HunyuanImage3App::parse_request("think", &payload, &inputs, &meta)
            .expect("think entrypoint must parse VLM-style enhance payload");
        assert!(req.think_only);
        assert_eq!(req.params.prompt, "Make Image 1 realistic.");
        assert_eq!(req.extras.pictures.len(), 1);
        assert_eq!(req.extras.max_new_tokens, 1024);
        assert_eq!(reduced_ratio_string(1280, 720).as_deref(), Some("16:9"));
    }
}
