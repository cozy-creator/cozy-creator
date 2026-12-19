//! Real prompt-conditioned `anima` (Anima Base 1.0) handler (`crates/cozy-runtime`).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Anima` execution (`generate` and `image` canvas box) to:
//! - Live `cozy-llama` IPC Qwen3-0.6B `FinalNorm` raw-prompt hidden-state extraction
//!   (`add_special_tokens = false`, `parse_special = false`, `max_length = 512`, no chat template,
//!   empty prompt -> `[1, 1024]` zeros) via [`crate::llm_client::resolve_anima_hidden_states_cached`]
//!   or precomputed `.safetensors` override (refusing silent fallback!).
//! - Pure-Rust `TokenizerKind::Unigram` T5 tokenization (`t5_tokenizer/tokenizer.json`,
//!   `EncodeOptions::t5_512()`).
//! - [`anima::AnimaPipeline`] (`CosmosTransformer3DModel` 567 tensors + `AnimaTextConditioner`
//!   118 tensors + `QwenImageRgb` 194-tensor VAE + fixed `shift=3.0` Euler scheduler +
//!   CFG interval `[0.15, 0.70)` + optional FBCache + img2img `strength=0.9` + rectified-flow
//!   feathered inpainting + caller LoRAs on `transformer` & `text_conditioner`).
//! - Lossless WebP (`ImageFormat::Webp` default) or PNG output encoding.

use std::any::Any;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anima::{
    ANIMA_CARD_NEGATIVE, ANIMA_CONDITIONER_COMPONENT, ANIMA_DEFAULT_CFG_INTERVAL_START,
    ANIMA_DEFAULT_CFG_INTERVAL_STOP, ANIMA_DEFAULT_GUIDANCE, ANIMA_DEFAULT_MEGAPIXELS,
    ANIMA_DEFAULT_STEPS, ANIMA_DEFAULT_STRENGTH, ANIMA_INPAINT_FADE_PX, ANIMA_INPAINT_FREED_SIGMA,
    ANIMA_INPAINT_GROW_PX, ANIMA_MAX_MEGAPIXELS, ANIMA_MAX_SIDE, ANIMA_MIN_MEGAPIXELS,
    ANIMA_SIZE_GRID, AnimaGenerateParams, AnimaInpaintInput, AnimaPipeline, AnimaStartImage,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{
    AttentionBackend, InferenceProfile, LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet,
    LoraTensorRole, QuantPolicy, parse_lora_key,
};
use strassen::engine::Engine;
use crate::dispatch::ModelFamily;
use strassen::internal::tokenizer::{EncodeOptions, Tokenizer, TokenizerKind};
use strassen::{DenoiseGeometry, Error, Result};
use strassen_components::fixture::convert_bytes_to_f32;
use strassen_media::aspect::{AspectGridSpec, BINARY_MEGAPIXEL, parse_aspect_pair};
use strassen_media::resize::{RoundingMode, cover_crop_region, resize_cover_crop_rgb8};
use tensorfs::store::Checkpoint;

use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, SharedLlmClientCache,
    resolve_anima_hidden_states_cached,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, StagedInputError, StagedInputs, encode_rgba_with_format,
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
use anima::{
    ANIMA_TRANSFORMER_COMPONENT, AnimaConfig, AnimaTextConditioner, AnimaTextConditionerConfig,
    AnimaVae, CosmosTransformer3DModel, anima_vae_config,
};
#[cfg(feature = "cuda")]
use qwen_image_2::QwenImage21VaeConfig;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

/// Request-level caller LoRA descriptor parsed from `payload.loras` (slot-bound only).
#[derive(Debug, Clone, PartialEq)]
pub struct AnimaLoraSpec {
    pub slot: String,
    pub strength: f32,
}

/// Resolved TensorFS LoRA slot for `ModelFamily::Anima`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone)]
pub(crate) enum AnimaLoraSource {
    Checkpoint {
        slot_name: String,
        sha256: String,
        checkpoint: Arc<Checkpoint>,
        strength: f32,
    },
}

/// Anima request extensions parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct AnimaRequestExtras {
    /// Structured prompt / `image` canvas-box `instructions` override when present.
    pub prompt_override: Option<String>,
    /// `true` when the caller explicitly supplied `negative_prompt` (even `""`); `false` when
    /// omitted/null (defaults to [`ANIMA_CARD_NEGATIVE`]).
    pub negative_prompt_explicit: bool,
    /// Optional img2img start image.
    pub image: Option<ImageInputSource>,
    /// Img2img redraw strength in `(0.0, 1.0]` (default `0.9`).
    pub strength: f64,
    /// Optional explicit inpaint mask image (white/bright or transparent alpha = redraw).
    pub mask_image: Option<ImageInputSource>,
    /// Optional `control[kind == "inpaint"]` RGBA picture (transparent alpha = redraw; also
    /// serves as start picture when `image` is absent, matching `packages/anima`).
    pub inpaint_control: Option<ImageInputSource>,
    /// CFG interval start fraction in `[0.0, 1.0]` (default `0.15`).
    pub cfg_interval_start: f64,
    /// CFG interval stop fraction in `[0.0, 1.0]` (default `0.70`).
    pub cfg_interval_stop: f64,
    /// First-Block Cache threshold in `[0.0, 1.0]` (default `0.0` = OFF).
    pub first_block_cache: f32,
    /// Optional megapixels target (`"1"` / `"2.25"` / `"4"` or float in `1.0..=4.0`) for `image` box.
    pub megapixels: Option<f64>,
    /// Whether `width` or `height` was explicitly passed in the request payload.
    pub explicit_size: bool,
    /// Output encoding format (default `Webp` matching `packages/anima`).
    pub output_format: ImageFormat,
    /// Optional caller LoRA overrides targeting `transformer` and/or `text_conditioner`.
    pub loras: Vec<AnimaLoraSpec>,
    /// Inference profile (`exact | quality [default] | fast | aggressive`).
    pub profile: InferenceProfile,
    /// Optional explicit attention backend override.
    pub attention_backend: Option<AttentionBackend>,
}

impl Default for AnimaRequestExtras {
    fn default() -> Self {
        Self {
            prompt_override: None,
            negative_prompt_explicit: false,
            image: None,
            strength: ANIMA_DEFAULT_STRENGTH,
            mask_image: None,
            inpaint_control: None,
            cfg_interval_start: ANIMA_DEFAULT_CFG_INTERVAL_START,
            cfg_interval_stop: ANIMA_DEFAULT_CFG_INTERVAL_STOP,
            first_block_cache: 0.0,
            megapixels: None,
            explicit_size: false,
            output_format: ImageFormat::Webp,
            loras: Vec::new(),
            profile: InferenceProfile::Quality,
            attention_backend: None,
        }
    }
}

fn extract_prompt_text(val: &Value, field: &str) -> std::result::Result<String, String> {
    match val {
        Value::String(s) => Ok(s.clone()),
        Value::Object(map) => match map.get("text") {
            Some(Value::String(s)) => Ok(s.clone()),
            None | Some(Value::Null) => Ok(String::new()),
            _ => Err(format!("`{field}.text` must be a string")),
        },
        _ => Err(format!("`{field}` must be a string or structured prompt object")),
    }
}

impl AnimaRequestExtras {
    /// Parse Anima extensions from a `PrepareRequest` / `Invoke` payload (`generate` or `image` box).
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let _ = entrypoint;
        let Some(obj) = payload.as_object() else {
            return Ok(Self::default());
        };

        let prompt_override = if let Some(v) = obj.get("instructions").filter(|v| !v.is_null()) {
            Some(extract_prompt_text(v, "instructions")?)
        } else if let Some(v) = obj.get("prompt").filter(|v| v.is_object()) {
            Some(extract_prompt_text(v, "prompt")?)
        } else {
            None
        };

        let negative_prompt_explicit = obj
            .get("negative_prompt")
            .is_some_and(|v| !v.is_null());

        let image = obj
            .get("image")
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged, "image"))
            .transpose()?;

        let strength = match obj.get("strength") {
            None | Some(Value::Null) => ANIMA_DEFAULT_STRENGTH,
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

        let mask_image = obj
            .get("mask_image")
            .or_else(|| obj.get("inpaint_mask"))
            .or_else(|| obj.get("mask"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged, "mask_image"))
            .transpose()?;

        let mut inpaint_control = None;
        if let Some(ctrl_val) = obj.get("control").filter(|v| !v.is_null()) {
            let arr = ctrl_val
                .as_array()
                .ok_or_else(|| "`control` must be a JSON array".to_owned())?;
            for (idx, item) in arr.iter().enumerate() {
                let Some(cobj) = item.as_object() else {
                    return Err(format!("`control[{idx}]` must be an object"));
                };
                let kind = cobj
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                let strength = match cobj.get("strength") {
                    None | Some(Value::Null) => 1.0_f32,
                    Some(v) => {
                        let s = v.as_f64().ok_or_else(|| {
                            format!("`control[{idx}].strength` must be a finite number")
                        })? as f32;
                        if !s.is_finite() || s < 0.0 {
                            return Err(format!(
                                "`control[{idx}].strength` ({s}) must be finite and >= 0.0"
                            ));
                        }
                        s
                    }
                };
                if kind == "inpaint" {
                    if strength > 0.0
                        && inpaint_control.is_none()
                        && let Some(img_val) = cobj.get("image").filter(|v| !v.is_null())
                    {
                        inpaint_control = Some(ImageInputSource::from_json(
                            img_val,
                            staged,
                            &format!("control[{idx}].image"),
                        )?);
                    }
                } else if strength > 0.0 {
                    return Err(format!(
                        "Anima does not support `{kind}` control inputs yet (at `control[{idx}]`). Currently only `inpaint` is supported."
                    ));
                }
            }
        }

        let cfg_interval_start = match obj.get("cfg_interval_start") {
            None | Some(Value::Null) => ANIMA_DEFAULT_CFG_INTERVAL_START,
            Some(v) => {
                let x = v
                    .as_f64()
                    .ok_or_else(|| "`cfg_interval_start` must be a number in [0.0, 1.0]".to_owned())?;
                if !x.is_finite() || !(0.0..=1.0).contains(&x) {
                    return Err(format!(
                        "`cfg_interval_start` ({x}) must be finite and in [0.0, 1.0]"
                    ));
                }
                x
            }
        };
        let cfg_interval_stop = match obj.get("cfg_interval_stop") {
            None | Some(Value::Null) => ANIMA_DEFAULT_CFG_INTERVAL_STOP,
            Some(v) => {
                let x = v
                    .as_f64()
                    .ok_or_else(|| "`cfg_interval_stop` must be a number in [0.0, 1.0]".to_owned())?;
                if !x.is_finite() || !(0.0..=1.0).contains(&x) {
                    return Err(format!(
                        "`cfg_interval_stop` ({x}) must be finite and in [0.0, 1.0]"
                    ));
                }
                x
            }
        };

        let first_block_cache = match obj.get("first_block_cache") {
            None | Some(Value::Null) => 0.0f32,
            Some(v) => {
                let x = v
                    .as_f64()
                    .ok_or_else(|| "`first_block_cache` must be a number in [0.0, 1.0]".to_owned())?;
                if !x.is_finite() || !(0.0..=1.0).contains(&x) {
                    return Err(format!(
                        "`first_block_cache` ({x}) must be finite and in [0.0, 1.0]"
                    ));
                }
                x as f32
            }
        };

        let megapixels = match obj.get("megapixels") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let parsed: f64 = s
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid `megapixels` value {s:?}"))?;
                if !parsed.is_finite()
                    || !(ANIMA_MIN_MEGAPIXELS..=ANIMA_MAX_MEGAPIXELS).contains(&parsed)
                {
                    return Err(format!(
                        "`megapixels` ({parsed}) must be in {ANIMA_MIN_MEGAPIXELS}..={ANIMA_MAX_MEGAPIXELS}"
                    ));
                }
                Some(parsed)
            }
            Some(v) => {
                let parsed = v
                    .as_f64()
                    .ok_or_else(|| "`megapixels` must be a number or numeric string".to_owned())?;
                if !parsed.is_finite()
                    || !(ANIMA_MIN_MEGAPIXELS..=ANIMA_MAX_MEGAPIXELS).contains(&parsed)
                {
                    return Err(format!(
                        "`megapixels` ({parsed}) must be in {ANIMA_MIN_MEGAPIXELS}..={ANIMA_MAX_MEGAPIXELS}"
                    ));
                }
                Some(parsed)
            }
        };

        let explicit_size = obj.get("width").is_some_and(|v| !v.is_null())
            || obj.get("height").is_some_and(|v| !v.is_null());

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

        let mut loras = Vec::new();
        if let Some(loras_val) = obj.get("loras").filter(|v| !v.is_null()) {
            let arr = loras_val
                .as_array()
                .ok_or_else(|| "`loras` must be a JSON array".to_owned())?;
            for (idx, item) in arr.iter().enumerate() {
                let Some(lobj) = item.as_object() else {
                    return Err(format!("`loras[{idx}]` must be an object"));
                };
                if lobj.get("path").is_some_and(|v| !v.is_null()) {
                    return Err(format!(
                        "`loras[{idx}].path` is not allowed; bind LoRAs through model slots instead"
                    ));
                }
                let slot = lobj
                    .get("slot")
                    .or_else(|| lobj.get("name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .ok_or_else(|| format!("`loras[{idx}]` must specify a bound `slot`"))?;
                let strength = match lobj.get("strength").or_else(|| lobj.get("scale")) {
                    None | Some(Value::Null) => 1.0f32,
                    Some(v) => {
                        let s = v
                            .as_f64()
                            .ok_or_else(|| format!("`loras[{idx}].strength` must be a number"))?;
                        if !s.is_finite() {
                            return Err(format!("`loras[{idx}].strength` must be finite"));
                        }
                        s as f32
                    }
                };
                loras.push(AnimaLoraSpec { slot, strength });
            }
        }

        // cr-356 / Owner Rule #2: Anima has no IP-Adapter or image encoder wired in `anima`;
        // refuse retired `reference_strength` (> 0) and mentioned reference pictures loudly
        // instead of silently ignoring them.
        if let Some(rs_val) = obj.get("reference_strength").filter(|v| !v.is_null()) {
            let rs = rs_val
                .as_f64()
                .ok_or_else(|| "Anima `reference_strength` is not supported".to_owned())?;
            if rs != 0.0 {
                return Err(
                    "Anima does not support `reference_strength` or image-reference steering (no IP-Adapter is wired for Anima)"
                        .to_owned(),
                );
            }
        }
        let extracted = crate::media_io::extract_prompt_and_references(obj, staged)?;
        if !extracted.image_references.is_empty() {
            return Err(
                "Anima does not support mentioned reference pictures (use `image` for img2img or `control` with `kind: \"inpaint\"`)"
                    .to_owned(),
            );
        }
        if let Some(arr_val) = obj
            .get("references")
            .or_else(|| obj.get("pictures"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`references` must be a JSON array".to_owned())?;
            if !arr.is_empty() {
                return Err(
                    "Anima does not support `references` / `pictures` conditioning (use `image` for img2img or `control` with `kind: \"inpaint\"`)"
                        .to_owned(),
                );
            }
        }
        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;
        Ok(Self {
            prompt_override,
            negative_prompt_explicit,
            image,
            strength,
            mask_image,
            inpaint_control,
            cfg_interval_start,
            cfg_interval_stop,
            first_block_cache,
            megapixels,
            explicit_size,
            output_format,
            loras,
            profile,
            attention_backend,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        if let Some(ref mut src) = self.image {
            src.resolve_inputs(staged)?;
        }
        if let Some(ref mut src) = self.mask_image {
            src.resolve_inputs(staged)?;
        }
        if let Some(ref mut src) = self.inpaint_control {
            src.resolve_inputs(staged)?;
        }
        Ok(())
    }

    pub const fn default_steps() -> usize {
        ANIMA_DEFAULT_STEPS
    }

    pub const fn default_guidance() -> f32 {
        ANIMA_DEFAULT_GUIDANCE
    }
}

/// Resolve Anima's native canvas size on a 32px grid within `1.0..=4.0 MP` (default `4.0` MP,
/// Owner decision 2026-12-18) and `<= 3840` per side (`max_size = [128, 240, 240]`).
pub fn resolve_anima_size(
    aspect_ratio: Option<&str>,
    megapixels: Option<f64>,
) -> std::result::Result<(u32, u32), String> {
    let mp = megapixels
        .unwrap_or(ANIMA_DEFAULT_MEGAPIXELS)
        .clamp(ANIMA_MIN_MEGAPIXELS, ANIMA_MAX_MEGAPIXELS);
    let (rw, rh) = match aspect_ratio {
        Some(ar) => parse_aspect_pair(ar).map_err(|e| e.to_string())?,
        None => (1.0, 1.0),
    };
    let ratio = rw / rh;
    if !(1.0 / 16.0..=16.0).contains(&ratio) {
        return Err(format!(
            "Anima aspect_ratio {rw}:{rh} out of supported 1:16..16:1 range"
        ));
    }
    let spec = AspectGridSpec {
        grid: ANIMA_SIZE_GRID,
        min_side: ANIMA_SIZE_GRID,
        max_side: ANIMA_MAX_SIDE,
        min_megapixels: ANIMA_MIN_MEGAPIXELS,
        max_megapixels: ANIMA_MAX_MEGAPIXELS,
        min_aspect: 1.0 / 16.0,
        max_aspect: 16.0,
    };
    spec.validate().map_err(|e| e.to_string())?;
    let target_area = mp * BINARY_MEGAPIXEL;
    let g = f64::from(ANIMA_SIZE_GRID);
    let mut scale = (target_area / (rw * rh)).sqrt();
    let max_side_f = f64::from(ANIMA_MAX_SIDE);
    if rw * scale > max_side_f {
        scale = max_side_f / rw;
    }
    if rh * scale > max_side_f {
        scale = max_side_f / rh;
    }
    let w = ((((rw * scale) / g).round_ties_even() as u32) * ANIMA_SIZE_GRID)
        .clamp(ANIMA_SIZE_GRID, ANIMA_MAX_SIDE);
    let h = ((((rh * scale) / g).round_ties_even() as u32) * ANIMA_SIZE_GRID)
        .clamp(ANIMA_SIZE_GRID, ANIMA_MAX_SIDE);
    Ok((w, h))
}

/// Fetch and validate Anima Qwen3-0.6B `FinalNorm` hidden states via `cozy-llama` IPC or
/// precomputed `.safetensors` override (refusing silent fallback!).
pub fn prepare_anima_conditioning_cached(
    prompt: &str,
    expected_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let hs = resolve_anima_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        prompt,
        expected_dim,
    )?;
    if hs.hidden_dim != expected_dim {
        return Err(Error::Config(format!(
            "Anima Qwen3 hidden_dim ({}) != expected ({expected_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

/// Load Anima's T5 Unigram tokenizer (`t5_tokenizer/tokenizer.json`) from cached `tokenizer_2`
/// or embedded TensorFS checkpoint assets.
pub fn load_anima_t5_tokenizer(
    primary_checkpoint: &Checkpoint,
    cached_tokenizer_2: Option<&Arc<Tokenizer>>,
) -> Result<Arc<Tokenizer>> {
    if let Some(tok) = cached_tokenizer_2
        && tok.kind() == TokenizerKind::Unigram
    {
        return Ok(Arc::clone(tok));
    }
    // Inspect embedded `t5_tokenizer` component or any asset ending in `t5_tokenizer/tokenizer.json`.
    if let Some(comp) = primary_checkpoint.header().component("t5_tokenizer") {
        for asset_name in comp.assets.keys() {
            if (asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json"))
                && let Ok(bytes) = primary_checkpoint.asset(&comp.name, asset_name)
                && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
                && tok.kind() == TokenizerKind::Unigram
            {
                return Ok(Arc::new(tok));
            }
        }
    }
    for comp in primary_checkpoint.components() {
        for asset_name in comp.assets.keys() {
            if asset_name.ends_with("t5_tokenizer/tokenizer.json")
                && let Ok(bytes) = primary_checkpoint.asset(&comp.name, asset_name)
                && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
                && tok.kind() == TokenizerKind::Unigram
            {
                return Ok(Arc::new(tok));
            }
        }
    }
    Err(Error::Config(
        "Anima checkpoint is missing required `t5_tokenizer/tokenizer.json` (Unigram) asset".into(),
    ))
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn checkpoint_has_anima_lora(ck: &Checkpoint) -> bool {
    ck.components().iter().any(|c| {
        c.tensors
            .iter()
            .any(|t| parse_lora_key(&t.key).is_some())
    })
}

/// Extract active TensorFS and local-file caller LoRA sources targeting Anima's `transformer`
/// and/or `text_conditioner`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn extract_anima_lora_sources<'a>(
    primary: &Arc<Checkpoint>,
    slots: impl Iterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
    requested: &[AnimaLoraSpec],
) -> Result<Vec<AnimaLoraSource>> {
    let primary_sha = &primary.id().sha256;
    let slot_map: BTreeMap<String, Arc<Checkpoint>> = slots
        .map(|(k, v)| (k.to_owned(), Arc::clone(v)))
        .collect();

    let mut out = Vec::new();
    let mut explicitly_handled_slots = BTreeMap::new();

    for spec in requested {
        let slot_name = &spec.slot;
        let ck = slot_map.get(slot_name).ok_or_else(|| {
            Error::Config(format!("requested Anima LoRA slot {slot_name:?} is not bound"))
        })?;
        explicitly_handled_slots.insert(slot_name.clone(), ());
        if spec.strength != 0.0 {
            out.push(AnimaLoraSource::Checkpoint {
                slot_name: slot_name.clone(),
                sha256: ck.id().sha256.clone(),
                checkpoint: Arc::clone(ck),
                strength: spec.strength,
            });
        }
    }

    // Automatically attach any bound TensorFS LoRA slots not explicitly overridden by `payload.loras`,
    // skipping optional companion slots (`ip_adapter`, `control_pose`, `depth`, `inpainting`,
    // `lineart`, `image_encoder`, etc.) whose blobs Calcifer does not download for plain T2I.
    for (slot_name, ck) in &slot_map {
        if &ck.id().sha256 == primary_sha
            || explicitly_handled_slots.contains_key(slot_name)
            || crate::server::is_optional_companion_slot(slot_name)
        {
            continue;
        }
        if checkpoint_has_anima_lora(ck) {
            out.push(AnimaLoraSource::Checkpoint {
                slot_name: slot_name.clone(),
                sha256: ck.id().sha256.clone(),
                checkpoint: Arc::clone(ck),
                strength: 1.0,
            });
        }
    }

    Ok(out)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn load_anima_lora_adapter_from_checkpoint(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
) -> Result<LoraAdapter> {
    struct Partial {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
    }
    let mut partials: BTreeMap<String, Partial> = BTreeMap::new();
    let mut config_alpha: Option<f32> = None;

    for comp in ck.components() {
        let cfg_json: Value =
            serde_json::from_slice(&tensorfs::format::config_json(&comp.config))
                .unwrap_or(Value::Null);
        if config_alpha.is_none() {
            config_alpha = cfg_json
                .get("lora_alpha")
                .and_then(Value::as_f64)
                .map(|v| v as f32);
        }
        for t in &comp.tensors {
            let Some(parsed) = parse_lora_key(&t.key) else {
                continue;
            };
            let raw = ck.read(&comp.name, &t.key).map_err(|e| {
                strassen::internal::weights::describe_checkpoint_read_error(
                    ck,
                    &comp.name,
                    Some(&format!("LoRA {name}")),
                    Some(&t.key),
                    None,
                    e,
                )
            })?;
            let vals = convert_bytes_to_f32(t.dtype.name(), &raw)
                .map_err(|e| Error::Weights(format!("decode LoRA {}: {e}", t.key)))?;
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let entry = partials.entry(parsed.target_module).or_insert(Partial {
                down: None,
                up: None,
                alpha: None,
            });
            match parsed.role {
                LoraTensorRole::Down => entry.down = Some((shape, vals)),
                LoraTensorRole::Up => entry.up = Some((shape, vals)),
                LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
                _ => {}
            }
        }
    }

    if partials.is_empty() {
        return Err(Error::Weights(format!(
            "Anima LoRA {name:?} contains no recognized LoRA tensors"
        )));
    }

    let mut layers = Vec::with_capacity(partials.len());
    for (target, p) in partials {
        let (down_shape, down) = p.down.ok_or_else(|| {
            Error::Weights(format!("Anima LoRA {name:?} {target} missing lora_A"))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            Error::Weights(format!("Anima LoRA {name:?} {target} missing lora_B"))
        })?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(Error::Weights(format!(
                "Anima LoRA {name:?} {target} invalid shapes down={down_shape:?} up={up_shape:?}"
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
            LoraFormat::DiffusersLora,
        )?);
    }

    Ok(LoraAdapter::from_layers(
        name,
        LoraFormat::DiffusersLora,
        strength,
        layers,
    ))
}

/// Load all active Anima caller LoRAs (TensorFS slots and/or local `.safetensors`) into a [`LoraSet`].
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn load_anima_lora_set(sources: &[AnimaLoraSource]) -> Result<Arc<LoraSet>> {
    if sources.is_empty() {
        return Ok(LoraSet::empty_arc());
    }
    let mut set = LoraSet::empty();
    for src in sources {
        match src {
            AnimaLoraSource::Checkpoint {
                slot_name,
                sha256,
                checkpoint,
                strength,
            } => {
                let name = format!("{slot_name}:{sha256}");
                let adapter =
                    load_anima_lora_adapter_from_checkpoint(&name, checkpoint, *strength)?;
                set.push(adapter);
            }
        }
    }
    Ok(Arc::new(set))
}

fn decode_mask_plane(
    src: &ImageInputSource,
    target_w: u32,
    target_h: u32,
    from_transparent_alpha: bool,
) -> Result<Vec<f32>> {
    let (mw, mh, rgba) = src.decode_rgba()?;
    let crop = cover_crop_region(mw as usize, mh as usize, target_w as usize, target_h as usize)
        .map_err(|e| Error::Config(format!("failed to cover-crop Anima mask: {e}")))?;
    let mut out = vec![0.0f32; (target_w as usize) * (target_h as usize)];
    for y in 0..target_h as usize {
        let sy = crop.y
            + (((y as u64) * (crop.height as u64) / (target_h as u64))
                .min((crop.height - 1) as u64) as usize);
        for x in 0..target_w as usize {
            let sx = crop.x
                + (((x as u64) * (crop.width as u64) / (target_w as u64))
                    .min((crop.width - 1) as u64) as usize);
            let idx = (sy * (mw as usize) + sx) * 4;
            let val = if from_transparent_alpha {
                if rgba[idx + 3] < 128 { 1.0 } else { 0.0 }
            } else {
                let luma = (f32::from(rgba[idx])
                    + f32::from(rgba[idx + 1])
                    + f32::from(rgba[idx + 2]))
                    / (3.0 * 255.0);
                if luma >= 0.5 { 1.0 } else { 0.0 }
            };
            out[y * (target_w as usize) + x] = val;
        }
    }
    Ok(out)
}

fn decode_and_resize_rgb(
    src: &ImageInputSource,
    target_w: u32,
    target_h: u32,
) -> Result<Vec<u8>> {
    let (sw, sh, rgb) = src.decode_rgb()?;
    if sw == target_w && sh == target_h {
        return Ok(rgb);
    }
    resize_cover_crop_rgb8(
        &rgb,
        sw as usize,
        sh as usize,
        target_w as usize,
        target_h as usize,
        RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| Error::Config(format!("failed to resize Anima start image: {e}")))
}

/// Execute Anima generation against any loaded [`AnimaPipeline`] (CPU tests or live CUDA GPU).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn execute_anima_with_pipeline<W: Write + Send + ?Sized>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut AnimaPipeline,
    t5_tokenizer: &Tokenizer,
    params: &GenerationParams,
    extras: &AnimaRequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    let t0 = Instant::now();
    let prompt = extras
        .prompt_override
        .as_deref()
        .unwrap_or(params.prompt.as_str());
    let negative = if extras.negative_prompt_explicit || !params.negative_prompt.is_empty() {
        params.negative_prompt.as_str()
    } else {
        ANIMA_CARD_NEGATIVE
    };

    let src_dim = pipeline.conditioner.config.source_dim;
    let pos_hs = prepare_anima_conditioning_cached(
        prompt,
        src_dim,
        llm_cfg,
        llm_cache,
        None,
    )?;
    let pos_t5 = t5_tokenizer.encode_with_options(prompt, EncodeOptions::t5_512());

    let mut interval = (extras.cfg_interval_start, extras.cfg_interval_stop);
    if interval.0 > interval.1 {
        interval = (interval.1, interval.0);
    }
    let guided = (params.guidance_scale - 1.0).abs() > 1e-6 && interval.0 < interval.1;

    let neg_data = if guided {
        let neg_hs = prepare_anima_conditioning_cached(
            negative,
            src_dim,
            llm_cfg,
            llm_cache,
            None,
        )?;
        let neg_t5 = t5_tokenizer.encode_with_options(negative, EncodeOptions::t5_512());
        Some((neg_hs, neg_t5))
    } else {
        None
    };

    // Prepare optional img2img start image or feathered inpaint input.
    let (start_image, inpaint) = if let Some(ref ctrl) = extras.inpaint_control {
        let mask_01 = decode_mask_plane(ctrl, params.width, params.height, true)?;
        let (start_rgb, eff_strength) = match &extras.image {
            Some(img) => (
                decode_and_resize_rgb(img, params.width, params.height)?,
                extras.strength,
            ),
            None => (
                decode_and_resize_rgb(ctrl, params.width, params.height)?,
                1.0,
            ),
        };
        (
            None,
            Some(AnimaInpaintInput {
                start: AnimaStartImage {
                    rgb: start_rgb,
                    width: params.width,
                    height: params.height,
                    strength: eff_strength,
                },
                mask_01,
                grow_px: ANIMA_INPAINT_GROW_PX,
                fade_px: ANIMA_INPAINT_FADE_PX,
                freed_sigma: ANIMA_INPAINT_FREED_SIGMA,
            }),
        )
    } else if let Some(ref mask_src) = extras.mask_image {
        let img_src = extras.image.as_ref().ok_or_else(|| {
            Error::Config("Anima `mask_image` requires a start `image`".into())
        })?;
        let mask_01 = decode_mask_plane(mask_src, params.width, params.height, false)?;
        let start_rgb = decode_and_resize_rgb(img_src, params.width, params.height)?;
        (
            None,
            Some(AnimaInpaintInput {
                start: AnimaStartImage {
                    rgb: start_rgb,
                    width: params.width,
                    height: params.height,
                    strength: extras.strength,
                },
                mask_01,
                grow_px: ANIMA_INPAINT_GROW_PX,
                fade_px: ANIMA_INPAINT_FADE_PX,
                freed_sigma: ANIMA_INPAINT_FREED_SIGMA,
            }),
        )
    } else if let Some(ref img_src) = extras.image {
        let start_rgb = decode_and_resize_rgb(img_src, params.width, params.height)?;
        (
            Some(AnimaStartImage {
                rgb: start_rgb,
                width: params.width,
                height: params.height,
                strength: extras.strength,
            }),
            None,
        )
    } else {
        (None, None)
    };

    let num_images = params.num_images.max(1);
    let mut images = Vec::with_capacity(num_images as usize);

    for img_idx in 0..num_images {
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let gen_params = AnimaGenerateParams {
            width: params.width,
            height: params.height,
            steps: params.steps,
            guidance_scale: params.guidance_scale,
            cfg_interval: interval,
            first_block_cache: extras.first_block_cache,
            seed: img_seed,
            start_image: start_image.clone(),
            inpaint: inpaint.clone(),
            ..AnimaGenerateParams::default()
        };

        let neg_ref = neg_data
            .as_ref()
            .map(|(hs, t5)| (hs.hidden_states_bf16.as_slice(), hs.seq_len, t5.input_ids.as_slice()));

        let out = pipeline.generate(
            Arc::clone(&engine),
            &gen_params,
            &pos_hs.hidden_states_bf16,
            pos_hs.seq_len,
            &pos_t5.input_ids,
            neg_ref,
            Some(Arc::clone(&cancel_flag)),
            |step, total| {
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let _ = send_progress_frame(
                    writer,
                    request_id,
                    "denoise",
                    step as u64,
                    total as u64,
                    elapsed_ms,
                    1,
                );
            },
        )?;

        if out.cancelled {
            return Ok((images, true, 0));
        }

        let rgba = out.image.ok_or_else(|| {
            Error::Config("AnimaPipeline produced no decoded image (VAE missing)".into())
        })?;
        let out_w = rgba.width as u32;
        let out_h = rgba.height as u32;
        let encoded = encode_rgba_with_format(&rgba.data, out_w, out_h, extras.output_format)?;
        images.push(GeneratedImage {
            png_bytes: encoded,
            width: out_w,
            height: out_h,
            seed: img_seed,
        });
    }

    Ok((images, false, 0))
}

/// Build the exact [`WarmRunnerKey`] for `ModelFamily::Anima` (`AnimaPipeline` + `QwenImageRgb`
/// VAE + `AnimaTextConditioner` + active caller LoRAs).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
/// Build the deterministic runtime adapter fingerprint list for hot-swapping `Arc<LoraSet>` on a
/// warm [`WarmAnimaRunner`] without invalidating base DiT weights.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn anima_adapter_keys(lora_sources: &[AnimaLoraSource]) -> Vec<WarmAdapterKey> {
    lora_sources
        .iter()
        .map(|s| match s {
            AnimaLoraSource::Checkpoint {
                slot_name,
                sha256,
                strength,
                ..
            } => WarmAdapterKey::new(slot_name.clone(), sha256.clone(), "anima_lora", *strength),
        })
        .collect()
}

/// Build the base-only [`WarmRunnerKey`] for Anima (`AnimaPipeline` + `AnimaTextConditioner` +
/// `AnimaVae`).
///
/// Owner decision (2026-12-10, #4296): `lora_sources` are intentionally decoupled from
/// `WarmRunnerKey` so LoRA swaps/toggles/strength tweaks reuse the resident base runner and swap
/// ONLY `Arc<LoraSet>`.
pub(crate) fn build_anima_warm_key(
    device: i32,
    _vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    conditioner_sha256: &str,
    _lora_sources: &[AnimaLoraSource],
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Anima,
        device,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
    .with_companion(ANIMA_CONDITIONER_COMPONENT, conditioner_sha256)
}

/// Resident GPU runner for `ModelFamily::Anima` cached across warm invokes.
#[cfg(feature = "cuda")]
pub struct WarmAnimaRunner {
    engine: Arc<Engine>,
    pipeline: AnimaPipeline,
    dit_lane: strassen::QuantLane,
    active_adapters: Vec<WarmAdapterKey>,
    t5_tokenizer: Arc<Tokenizer>,
}

#[cfg(not(feature = "cuda"))]
pub struct WarmAnimaRunner {
    _unused: (),
}

impl Runner for WarmAnimaRunner {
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
            self.pipeline
                .set_loras(set.unwrap_or_else(LoraSet::empty_arc));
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

/// Strict serde wire schema for `anima` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct AnimaWireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    negative_prompt: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    megapixels: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    steps: Option<Value>,
    #[serde(default)]
    num_inference_steps: Option<Value>,
    #[serde(default)]
    guidance: Option<Value>,
    #[serde(default)]
    guidance_scale: Option<Value>,
    #[serde(default)]
    turbo: Option<Value>,
    #[serde(default)]
    num_images: Option<Value>,
    #[serde(default)]
    batch_size: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    strength: Option<Value>,
    #[serde(default)]
    control: Option<Value>,
    #[serde(default)]
    mask: Option<Value>,
    #[serde(default)]
    mask_image: Option<Value>,
    #[serde(default)]
    inpaint_mask: Option<Value>,
    #[serde(default)]
    cfg_interval_start: Option<Value>,
    #[serde(default)]
    cfg_interval_stop: Option<Value>,
    #[serde(default)]
    first_block_cache: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
    #[serde(default)]
    loras: Option<Value>,
    #[serde(default)]
    reference_strength: Option<Value>,
    #[serde(default)]
    references: Option<Value>,
    #[serde(default)]
    pictures: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
    #[serde(default)]
    lora_mode: Option<Value>,
    #[serde(default)]
    edit_frame: Option<Value>,
    #[serde(default)]
    face_identity: Option<Value>,
}

/// Strongly-typed `anima` request parsed and validated by [`AnimaApp`].
#[derive(Debug, Clone)]
pub struct AnimaAppRequest {
    pub params: GenerationParams,
    pub extras: AnimaRequestExtras,
}

impl<'de> Deserialize<'de> for AnimaAppRequest {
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
        let _wire: AnimaWireRequest = serde_json::from_value(sanitized.clone())
            .map_err(serde::de::Error::custom)?;
        let extras =
            AnimaRequestExtras::from_payload(&sanitized, "generate", &StagedInputs::empty())
                .map_err(serde::de::Error::custom)?;
        let params = parse_generation_params(
            &sanitized,
            "generate",
            ModelFamily::Anima,
            "anima-base-28l-2048d",
        )
        .map_err(serde::de::Error::custom)?;
        Ok(Self { params, extras })
    }
}

/// `ModelApp` implementation for `anima` (`cr-362`).
pub struct AnimaApp;

const ANIMA_COMMON_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "negative_prompt",
    "aspect_ratio",
    "megapixels",
    "width",
    "height",
    "seed",
    "steps",
    "num_inference_steps",
    "guidance",
    "guidance_scale",
    "turbo",
    "num_images",
    "batch_size",
    "image",
    "strength",
    "control",
    "mask",
    "mask_image",
    "inpaint_mask",
    "cfg_interval_start",
    "cfg_interval_stop",
    "first_block_cache",
    "output_format",
    "loras",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const ANIMA_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: ANIMA_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "image",
        aliases: &[],
        fields: ANIMA_COMMON_FIELDS,
    },
];

impl ModelApp for AnimaApp {
    const FAMILY: &'static str = "anima";
    type Request = AnimaAppRequest;
    type Runner = WarmAnimaRunner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: ANIMA_ENTRYPOINTS,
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
        let _wire: AnimaWireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid anima request: {e}"))?;
        let extras = AnimaRequestExtras::from_payload(&normalized, entrypoint, staged)?;
        let params = parse_generation_params(
            &normalized,
            entrypoint,
            ModelFamily::Anima,
            meta.variant_name,
        )?;
        if matches!(meta.output_schema, Some(OutputSchema::Single(_))) && params.num_images > 1 {
            return Err(format!(
                "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                entrypoint, params.num_images
            ));
        }
        let adjustments = params.adjustments.clone();
        Ok((AnimaAppRequest { params, extras }, adjustments, None))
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
                .with_text_tokens(strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET),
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
            "cfg_interval_start".into(),
            Value::from(req.extras.cfg_interval_start),
        );
        features.insert(
            "cfg_interval_stop".into(),
            Value::from(req.extras.cfg_interval_stop),
        );
        if req.extras.first_block_cache > 0.0 {
            features.insert(
                "first_block_cache".into(),
                Value::from(req.extras.first_block_cache),
            );
        }
        if req.extras.image.is_some() {
            features.insert("img2img".into(), Value::from(true));
            features.insert("strength".into(), Value::from(req.extras.strength));
        }
        if req.extras.mask_image.is_some() || req.extras.inpaint_control.is_some() {
            features.insert("inpaint".into(), Value::from(true));
        }
        if !req.extras.loras.is_empty() {
            features.insert("lora_count".into(), Value::from(req.extras.loras.len()));
        }
        features
    }

    fn key(bind: &AppBinding<'_>, _req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let vae_sha = bind
            .vae_checkpoint
            .as_ref()
            .map(|ck| ck.id().sha256.as_str())
            .or_else(|| {
                bind.primary_checkpoint
                    .header()
                    .component("vae")
                    .is_some()
                    .then_some(bind.primary_checkpoint.id().sha256.as_str())
            })
            .unwrap_or("");
        let cond_sha = bind
            .active_slots()
            .find(|(_, ck)| ck.header().component(ANIMA_CONDITIONER_COMPONENT).is_some())
            .map(|(_, ck)| ck.id().sha256.as_str())
            .or_else(|| {
                bind.primary_checkpoint
                    .header()
                    .component(ANIMA_CONDITIONER_COMPONENT)
                    .is_some()
                    .then_some(bind.primary_checkpoint.id().sha256.as_str())
            })
            .unwrap_or("");
        build_anima_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            &bind.primary_checkpoint.id().sha256,
            vae_sha,
            cond_sha,
            &[],
            QuantPolicy::auto(),
        )
    }

    fn load(bind: &AppBinding<'_>, _key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let vae_source = bind
                .vae_checkpoint
                .clone()
                .or_else(|| {
                    bind.primary_checkpoint
                        .header()
                        .component("vae")
                        .is_some()
                        .then(|| Arc::clone(&bind.primary_checkpoint))
                })
                .ok_or_else(|| {
                    Error::Config(
                        "Anima checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                            .into(),
                    )
                })?;
            let cond_source = bind
                .active_slots()
                .find(|(_, ck)| ck.header().component(ANIMA_CONDITIONER_COMPONENT).is_some())
                .map(|(_, ck)| Arc::clone(ck))
                .or_else(|| {
                    bind.primary_checkpoint
                        .header()
                        .component(ANIMA_CONDITIONER_COMPONENT)
                        .is_some()
                        .then(|| Arc::clone(&bind.primary_checkpoint))
                })
                .ok_or_else(|| {
                    Error::Config(
                        "Anima checkpoint is missing required `text_conditioner` component and no companion binding was provided"
                            .into(),
                    )
                })?;

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;

            let dit_comp = bind
                .primary_checkpoint
                .component(ANIMA_TRANSFORMER_COMPONENT)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = AnimaConfig::from_component(dit_comp)?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&bind.primary_checkpoint),
                ANIMA_TRANSFORMER_COMPONENT,
                QuantPolicy::auto(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = CosmosTransformer3DModel::load(&dit_cfg, &dit_loader)?;
            let dit_lane = dit_loader.dominant_lane();

            let cond_comp = cond_source
                .component(ANIMA_CONDITIONER_COMPONENT)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let cond_cfg = AnimaTextConditionerConfig::from_component(cond_comp)?;
            let cond_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&cond_source),
                ANIMA_CONDITIONER_COMPONENT,
                QuantPolicy::force_bf16(),
            )?;
            let mut conditioner = AnimaTextConditioner::load(cond_cfg, &cond_loader)?;
            if cond_source
                .tensor(ANIMA_CONDITIONER_COMPONENT, "embed.weight")
                .is_ok_and(|t| t.dtype == tensorfs::format::Dtype::BF16)
                && let Ok(embed_raw) = cond_source.read(ANIMA_CONDITIONER_COMPONENT, "embed.weight")
            {
                conditioner = conditioner.with_host_embed_bf16(embed_raw)?;
            }

            let vae_comp = vae_source
                .component("vae")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
                .unwrap_or_else(|_| anima_vae_config());
            let vae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                vae_source,
                "vae",
                QuantPolicy::force_bf16(),
            )?;
            let vae = AnimaVae::load(vae_cfg, &vae_loader)
                .map_err(|e| Error::Weights(format!("Anima VAE load failed: {e}")))?;

            let t5_tokenizer =
                load_anima_t5_tokenizer(&bind.primary_checkpoint, bind.tokenizer_2.as_ref())?;
            let init_attn_policy = crate::resolve_image_attention_policy_for_lane(
                InferenceProfile::Quality,
                None,
                engine.arch(),
                dit_lane,
            )?;
            let pipeline = AnimaPipeline::new(transformer, conditioner, Some(vae))
                .with_attn_policy(init_attn_policy)
                .with_loras(LoraSet::empty_arc());
            Ok(WarmAnimaRunner {
                engine,
                pipeline,
                dit_lane,
                active_adapters: Vec::new(),
                t5_tokenizer,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, ctx);
            Err(Error::Unsupported(
                "Anima requires a CUDA build (`cozy-runtime --features cuda`)".into(),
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
            let lora_sources = extract_anima_lora_sources(
                &bind.primary_checkpoint,
                bind.active_slots(),
                &req.extras.loras,
            )?;
            let requested_adapters = anima_adapter_keys(&lora_sources);
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let loras = load_anima_lora_set(&lora_sources)?;
                runner.pipeline.set_loras(loras);
                runner.active_adapters = requested_adapters.clone();
                tracing::info!(
                    adapters = requested_adapters.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "Anima hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }
            let llm_cfg = ctx
                .llm_cfg()
                .ok_or_else(|| Error::Config("Anima RunCtx missing llm_cfg".into()))?
                .clone();
            let llm_cache = ctx.llm_cache();
            // Register the active engine while leased so `ensure_vram_for_llm_load` and
            // `LlmClientCheckout::drop` account for its live VRAM across `cozy-llama` calls.
            let _incoming_engine_guard = llm_cache
                .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&runner.engine)));

            let attn_policy = crate::resolve_image_attention_policy_for_lane(
                req.extras.profile,
                req.extras.attention_backend,
                runner.engine.arch(),
                runner.dit_lane,
            )?;
            runner.pipeline.set_attn_policy(attn_policy);

            let request_id = ctx.request_id().to_owned();
            let cancel = ctx.cancel_token();
            let (images, cancelled, mut peak_vram_bytes) = execute_anima_with_pipeline(
                &request_id,
                Arc::clone(&runner.engine),
                &mut runner.pipeline,
                &runner.t5_tokenizer,
                &req.params,
                &req.extras,
                &llm_cfg,
                llm_cache,
                cancel,
                ctx.writer_mut(),
            )?;
            if let Some((used, _)) = runner.engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }
            if cancelled {
                return Ok(AppOutputs::Cancelled { peak_vram_bytes });
            }
            let out_w = images.first().map_or(req.params.width, |i| i.width);
            let out_h = images.first().map_or(req.params.height, |i| i.height);
            Ok(AppOutputs::GeneratedImages {
                images,
                format: req.extras.output_format,
                prompt: req.params.prompt,
                width: out_w,
                height: out_h,
                steps: req.params.steps,
                guidance_scale: req.params.guidance_scale,
                seed: req.params.seed,
                references: Vec::new(),
                peak_vram_bytes,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (runner, req, ctx);
            Err(Error::Unsupported(
                "Anima requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn anima_request_parsing_canvas_box_sizing_and_warm_key() {
        // 1. Parse both `generate` and `image` canvas box payloads.
        let box_extras = AnimaRequestExtras::from_payload(
            &json!({
                "instructions": {"text": "a cat"},
                "megapixels": "2.25",
                "cfg_interval_start": 0.15,
                "cfg_interval_stop": 0.70,
                "first_block_cache": 0.05,
                "strength": 0.85
            }),
            "image",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(box_extras.prompt_override.as_deref(), Some("a cat"));
        assert!(!box_extras.negative_prompt_explicit);
        assert_eq!(box_extras.output_format, ImageFormat::Webp);
        assert_eq!(box_extras.megapixels, Some(2.25));
        assert!((box_extras.strength - 0.85).abs() < 1e-6);

        let (w_225, h_225) = resolve_anima_size(Some("1:1"), Some(2.25)).unwrap();
        assert_eq!((w_225, h_225), (1536, 1536));
        let (w_1, h_1) = resolve_anima_size(Some("1:1"), Some(1.0)).unwrap();
        assert_eq!((w_1, h_1), (1024, 1024));
        let (w_16_9, h_16_9) = resolve_anima_size(Some("16:9"), Some(2.25)).unwrap();
        assert!(w_16_9.is_multiple_of(32) && h_16_9.is_multiple_of(32));
        assert!(w_16_9 <= 2048 && h_16_9 <= 2048);
        // Owner decision (2026-12-18): Anima defaults to 4.0 MP (`2048×2048` at 1:1, `2720×1536` at 16:9).
        assert_eq!(resolve_anima_size(None, None).unwrap(), (2048, 2048));
        assert_eq!(resolve_anima_size(Some("16:9"), None).unwrap(), (2720, 1536));

        // Invalid strength / cfg interval rejected loudly.
        assert!(
            AnimaRequestExtras::from_payload(&json!({"strength": 0.0}), "generate", &StagedInputs::empty())
                .is_err()
        );
        assert!(
            AnimaRequestExtras::from_payload(
                &json!({"cfg_interval_start": 1.5}),
                "generate",
                &StagedInputs::empty()
            )
            .is_err()
        );
        // Unsupported Phase-2 control kinds with strength > 0 must fail loudly (never silently ignore).
        for kind in ["depth", "pose", "lineart", "sketch"] {
            let err = AnimaRequestExtras::from_payload(
                &json!({"control": [{"kind": kind, "strength": 0.8}]}),
                "generate",
                &StagedInputs::empty(),
            )
            .unwrap_err();
            assert!(
                err.contains(kind) && err.contains("inpaint") && !err.contains("Phase"),
                "expected clean explicit refusal for {kind}, got: {err}"
            );
            // Explicitly disabled (strength == 0.0) is allowed.
            assert!(
                AnimaRequestExtras::from_payload(
                    &json!({"control": [{"kind": kind, "strength": 0.0}]}),
                    "generate",
                    &StagedInputs::empty()
                )
                .is_ok()
            );
        }

        // 2. Empty prompt returns [1, D] all-zero BF16 without needing cozy-llama.
        let empty_hs =
            prepare_anima_conditioning_cached("", 32, &LlmClientConfig::default(), None, None)
                .unwrap();
        assert_eq!(empty_hs.seq_len, 1);
        assert_eq!(empty_hs.hidden_dim, 32);
        assert!(empty_hs.hidden_states_bf16.iter().all(|&b| b == 0));

        // Non-empty prompt without cozy-llama or precomputed file refuses loudly.
        assert!(
            prepare_anima_conditioning_cached("a cat", 32, &LlmClientConfig::default(), None, None)
                .is_err()
        );

        // 3. WarmRunnerKey distinguishes Anima conditioner changes deterministically.
        let k1 = build_anima_warm_key(
            0,
            16 << 30,
            "sha-dit",
            "sha-vae",
            "sha-cond",
            &[],
            QuantPolicy::auto(),
        );
        let k2 = build_anima_warm_key(
            0,
            16 << 30,
            "sha-dit",
            "sha-vae",
            "sha-cond-2",
            &[],
            QuantPolicy::auto(),
        );
        assert_ne!(k1, k2);
        assert!(load_anima_lora_set(&[]).unwrap().is_empty());
    }

    #[test]
    fn extract_anima_lora_sources_skips_undownloaded_ip_adapter_and_control_slots() {
        use std::collections::BTreeMap;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, ObjectRef, Tensor};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let primary_chunk = store.put_bytes(&[0u8; 64]).unwrap();
        let primary_hdr = Header::new(
            vec![primary_chunk],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0", "CosmosTransformer3DModel"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "blocks.0.attn.q_proj.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 4],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 32 }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let primary_ck = Arc::new(
            store
                .checkpoint(&store.put_bytes(&primary_hdr.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );

        // Mimic `lucifertc/ip-adapter`: has LoRA factor tensors in its header, but its chunk blob
        // is NOT downloaded into the local TensorFS store (plain T2I skips downloading ip_adapter).
        let absent_blob = ObjectRef {
            sha256: "53fe306e47574709a1004a24cd670545abd13dfafc7da902a3096906c3680bcc".into(),
            length: 8192,
        };
        let ip_hdr = Header::new(
            vec![absent_blob],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("anima", "1", "IpAdapter"),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "lora.base_model.model.blocks.0.cross_attn.k_proj.lora_A.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![2, 4],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 16 }),
                    },
                    Tensor {
                        key: "lora.base_model.model.blocks.0.cross_attn.k_proj.lora_B.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 2],
                        body: Body::Data(Location { chunk: 0, offset: 4096, length: 16 }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ip_ck = Arc::new(
            store
                .checkpoint(&store.put_bytes(&ip_hdr.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );

        // Plain T2I: `ip_adapter` and `control_pose` slots must NOT be auto-attached as ambient LoRAs.
        let slots = [
            ("model", &primary_ck),
            ("ip_adapter", &ip_ck),
            ("generate.models.control_pose", &ip_ck),
            ("depth", &ip_ck),
            ("inpainting", &ip_ck),
            ("lineart", &ip_ck),
        ];
        let sources = extract_anima_lora_sources(&primary_ck, slots.into_iter(), &[])
            .expect("plain T2I must skip undownloaded optional companion slots");
        assert!(
            sources.is_empty(),
            "no optional companion slot should auto-attach as ambient LoRA (got {})",
            sources.len()
        );

        // Explicit `payload.loras` referencing `ip_adapter` still attaches it cleanly.
        let explicit = vec![AnimaLoraSpec {
            slot: "ip_adapter".into(),
            strength: 0.75,
        }];
        let explicit_sources = extract_anima_lora_sources(
            &primary_ck,
            [("model", &primary_ck), ("ip_adapter", &ip_ck)].into_iter(),
            &explicit,
        )
        .expect("explicit LoRA slot request must attach");
        assert_eq!(explicit_sources.len(), 1);

        // A genuinely bound caller LoRA slot (not an optional companion) still auto-attaches.
        let caller_lora_sources = extract_anima_lora_sources(
            &primary_ck,
            [("model", &primary_ck), ("style_lora", &ip_ck)].into_iter(),
            &[],
        )
        .expect("non-companion LoRA slot attaches");
        assert_eq!(caller_lora_sources.len(), 1);
    }

    #[test]
    fn anima_refuses_unwired_reference_strength_and_mentioned_pictures_loudly() {
        let mut staged = StagedInputs::empty();
        staged.insert("prompt.references.0.file", PathBuf::from("/spool/ref.png"));
        staged.insert("control.0.image", PathBuf::from("/spool/inpaint.png"));

        // Non-zero reference_strength fails loudly (Owner Rule #2 / cr-356).
        let err = AnimaRequestExtras::from_payload(
            &json!({"prompt": "sakura", "reference_strength": 0.5}),
            "generate",
            &staged,
        )
        .unwrap_err();
        assert!(err.contains("reference_strength"), "unexpected err: {err}");

        // Mentioned picture in structured prompt fails loudly.
        let ref_err = AnimaRequestExtras::from_payload(
            &json!({
                "prompt": {
                    "text": "portrait of <hero>",
                    "references": [{"key": "hero", "type": "image", "file": "prompt.references.0.file"}]
                }
            }),
            "generate",
            &staged,
        )
        .unwrap_err();
        assert!(ref_err.contains("reference"), "unexpected err: {ref_err}");

        // Valid plain text prompt + inpaint control continue to work cleanly.
        let ok = AnimaRequestExtras::from_payload(
            &json!({
                "prompt": "sakura petals",
                "control": [{"kind": "inpaint", "image": "control.0.image", "strength": 1.0}]
            }),
            "generate",
            &staged,
        )
        .unwrap();
        assert!(ok.inpaint_control.is_some());
    }
}
