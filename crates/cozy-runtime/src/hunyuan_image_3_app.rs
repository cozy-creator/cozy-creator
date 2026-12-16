//! Native Rust Strassen runtime handler for **`Hunyuan-Image-3`** (`ModelFamily::HunyuanImage3`,
//! `#4314`):
//! - 83B 64-expert MoE Transformer (`32` layers, `ExpertBank` 2,048 individual `varena::Region`s)
//! - Stage-scoped `SigLIP2-SO400M-NaFlex` vision tower + `LightProjector` (refs only)
//! - Stage-scoped `AutoencoderKLConv3D` 32ch DCAE VAE (split encoder / decoder)
//! - Pure-Rust `strassen::tokenizer::Tokenizer` loaded directly from the checkpoint's
//!   `tokenizer.json` asset (zero `cozy-llama` or Python dependency!).

use std::collections::BTreeMap;
use std::io::Write;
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
use serde_json::Value;
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole, QuantPolicy, parse_lora_key,
};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use crate::dispatch::ModelFamily;
use strassen::{Error, Result};

use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityMode, apply_image_face_identity_post_pass,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, encode_rgb_with_format, parse_reference_role_field,
    record_edit_reference_index,
};
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame};
use crate::warm_cache::{WarmAdapterKey, WarmRunnerKey};
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

#[cfg(feature = "cuda")]
use std::path::Path;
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
    /// Explicit target `(width, height)` when `aspect_ratio` or `width`/`height` was requested;
    /// `None` lets the model pick its own size (`image_size="auto"`).
    pub target_size: Option<(usize, usize)>,
    /// Optional target output area in binary megapixels (`0.25..=4.0`).
    /// When `None` or `<= 1.25`, runs the native 1 MP single-pass path unchanged.
    pub megapixels: Option<f64>,
    /// Whether to run the built-in think-then-recaption stage (default `false`).
    pub prompt_upsampling: bool,
    /// Maximum tokens generated during the think stage (default `2048`).
    pub max_new_tokens: usize,
    /// Output image encoding format (`png` default).
    pub output_format: ImageFormat,
    /// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
    pub face_identity: FaceIdentityMode,
}

impl Default for HunyuanImage3RequestExtras {
    fn default() -> Self {
        Self {
            pictures: Vec::new(),
            target_size: None,
            megapixels: None,
            prompt_upsampling: false,
            max_new_tokens: HUNYUAN_MAX_NEW_TOKENS,
            output_format: ImageFormat::Webp,
            face_identity: FaceIdentityMode::Off,
        }
    }
}

impl HunyuanImage3RequestExtras {
    /// Parse `Hunyuan-Image-3` extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let Some(obj) = payload.as_object() else {
            return Ok(Self::default());
        };

        let mut pictures = Vec::new();
        let mut edit_ref_index: Option<usize> = None;
        if let Some(arr_val) = obj
            .get("pictures")
            .or_else(|| obj.get("references"))
            .or_else(|| obj.get("reference_images"))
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
                        inputs_map,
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
                        ImageInputSource::from_json(item, inputs_map, &format!("pictures[{i}]"))?;
                    pictures.push((name, src));
                }
            }
            if let Some(idx) = edit_ref_index
                && idx > 0
            {
                let edit_pic = pictures.remove(idx);
                pictures.insert(0, edit_pic);
            }
        }
        if pictures.is_empty() {
            let mut extracted = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
            if extracted.image_references.len() > HUNYUAN_MAX_PICTURES {
                return Err(format!(
                    "Hunyuan-Image-3 supports at most {HUNYUAN_MAX_PICTURES} pictures (got {})",
                    extracted.image_references.len()
                ));
            }
            extracted.promote_edit_to_front();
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

        let prompt_upsampling = obj
            .get("prompt_upsampling")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let max_new_tokens = obj
            .get("max_new_tokens")
            .and_then(Value::as_u64)
            .map(|n| (n as usize).clamp(1, 8192))
            .unwrap_or(HUNYUAN_MAX_NEW_TOKENS);

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };
        let face_identity = FaceIdentityMode::parse_field(obj)?;

        Ok(Self {
            pictures,
            target_size,
            megapixels,
            prompt_upsampling,
            max_new_tokens,
            output_format,
            face_identity,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        for (_, src) in &mut self.pictures {
            src.resolve_inputs(inputs_map);
        }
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
/// `aspect_ratio` and `megapixels` (`0.25..=4.0`), matching the pipeline's Pass-1 / Pass-2 sizing.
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
    if let Some(mp) = megapixels {
        if !mp.is_finite() || mp <= 0.0 {
            return Err("`megapixels` must be finite and positive".into());
        }
        let clamped = mp.clamp(HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_MAX_MEGAPIXELS);
        if clamped > HUNYUAN_HIRES_THRESHOLD_MP {
            let (hw, hh) = compute_hires_canvas_size(base_w, base_h, clamped, 16);
            return Ok((hw as u32, hh as u32));
        }
    }
    Ok((base_w as u32, base_h as u32))
}

/// Execute `Hunyuan-Image-3` end-to-end against an already-constructed [`HunyuanImage3Pipeline`].
/// Works identically on both CPU and CUDA engines, returning
/// `(images, rewritten_prompt, cancelled, peak_vram_bytes)`.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn execute_hunyuan_image_3_with_pipeline<W: Write + Send>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut HunyuanImage3Pipeline,
    params: &GenerationParams,
    extras: &HunyuanImage3RequestExtras,
    face_identity_bindings: &FaceIdentityBindings,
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
    let face_ref_images: Vec<(u32, u32, Vec<u8>)> =
        if extras.face_identity.is_enabled() && !pictures.is_empty() {
            pictures
                .iter()
                .map(|p| (p.width as u32, p.height as u32, p.rgb.clone()))
                .collect()
        } else {
            Vec::new()
        };

    let num_images = params.num_images.max(1);
    let steps = params.steps.max(1);
    let mut images = Vec::with_capacity(num_images as usize);
    let mut rewritten_prompt: Option<String> = None;
    let mut peak_vram_bytes = 0u64;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), None, true, peak_vram_bytes));
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024 * 1024)?
            .with_cancel(Arc::clone(&cancel_flag));
        if let Some(loras) = pipeline.loras() {
            ctx = ctx.with_loras(Arc::clone(loras));
        }

        let opts = HunyuanGenerateOptions {
            prompt: params.prompt.clone(),
            pictures: pictures.clone(),
            target_size: extras.target_size,
            target_megapixels: extras.megapixels,
            steps,
            guidance: params.guidance_scale,
            seed: img_seed,
            prompt_upsampling: extras.prompt_upsampling,
            max_new_tokens: extras.max_new_tokens,
        };

        let progress_sink = std::cell::RefCell::new((
            &mut *writer,
            Option::<std::io::Error>::None,
            Instant::now(),
        ));
        let max_toks = opts.max_new_tokens as u64;
        let extra_hires_steps = if extras
            .megapixels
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
        let rgb = apply_image_face_identity_post_pass(
            extras.face_identity,
            out.rgb,
            out.width as u32,
            out.height as u32,
            &face_ref_images,
            face_identity_bindings,
            Some(Arc::clone(&engine)),
            "hunyuan-image-3",
        )?;
        let encoded = encode_rgb_with_format(
            &rgb,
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
    vram_budget_bytes: u64,
    primary_sha256: &str,
    _lora_digests: &[(String, String)],
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::HunyuanImage3,
        device,
        vram_budget_bytes,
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
pub(crate) struct WarmHunyuanImage3Runner {
    pipeline: HunyuanImage3Pipeline,
    active_adapters: Vec<WarmAdapterKey>,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl WarmHunyuanImage3Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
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

/// Live CUDA GPU execution for `ModelFamily::HunyuanImage3` (`ExpertBank` dynamic `varena`
/// streaming + stage-scoped `PinnedModule`s + runtime PEFT LoRA hot-swap).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hunyuan_image_3_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    primary_checkpoint: Arc<Checkpoint>,
    lora_slots: &[HunyuanImage3LoraSlot],
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &HunyuanImage3RequestExtras,
    face_identity_bindings: &FaceIdentityBindings,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let quant_policy = QuantPolicy::auto();
    let lora_digests: Vec<(String, String)> = lora_slots
        .iter()
        .map(|s| (s.slot_name.clone(), s.sha256.clone()))
        .collect();
    let requested_adapters = hunyuan_image_3_adapter_keys(&lora_digests);
    let warm_key = build_hunyuan_image_3_warm_key(
        device,
        vram_budget_bytes,
        &primary_checkpoint.id().sha256,
        &lora_digests,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
    }

    let mut warm = match cached {
        Some(WarmRunner::HunyuanImage3(mut runner)) => {
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let lora_set = load_hunyuan_image_3_lora_set(lora_slots)?;
                runner.pipeline.set_loras(lora_set);
                runner.active_adapters = requested_adapters.clone();
                tracing::info!(
                    lora_slots = lora_slots.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "Hunyuan-Image-3 hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }
            *runner
        }
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_vmm_streaming(true)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;
            let comp = primary_checkpoint
                .component(COMPONENT_NAME)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let cfg = HunyuanImage3Config::from_component(comp)?;
            let tokenizer = load_checkpoint_tokenizer(&primary_checkpoint)?;
            let loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&primary_checkpoint),
                COMPONENT_NAME,
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 1024 * 1024 * 1024);

            let mut pipeline = HunyuanImage3Pipeline::load(&loader, &cfg)?
                .with_tokenizer(tokenizer)?
                .with_engine(Arc::clone(&engine));
            if let Some(lora_set) = load_hunyuan_image_3_lora_set(lora_slots)? {
                pipeline = pipeline.with_loras(lora_set);
            }
            WarmHunyuanImage3Runner {
                pipeline,
                active_adapters: requested_adapters.clone(),
                engine,
            }
        }
    };

    let res = execute_hunyuan_image_3_with_pipeline(
        request_id,
        Arc::clone(&warm.engine),
        &mut warm.pipeline,
        params,
        extras,
        face_identity_bindings,
        cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::HunyuanImage3(Box::new(warm)));
    }
    res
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
                "prompt_upsampling": false,
                "max_new_tokens": 512,
                "output_format": "webp"
            }),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(extras.target_size, Some((1280, 720)));
        assert!(!extras.prompt_upsampling);
        assert_eq!(extras.max_new_tokens, 512);
        assert_eq!(extras.output_format, ImageFormat::Webp);

        // Omitting aspect_ratio leaves target_size = None (model picks its own size).
        let auto = HunyuanImage3RequestExtras::from_payload(
            &json!({ "prompt": "Auto size" }),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(auto.target_size, None);
        assert!(!auto.prompt_upsampling);
        let opt_in = HunyuanImage3RequestExtras::from_payload(
            &json!({ "prompt": "Opt-in think", "prompt_upsampling": true }),
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(opt_in.prompt_upsampling);
        assert_eq!(HunyuanImage3RequestExtras::default_steps(true), 8);
        assert_eq!(HunyuanImage3RequestExtras::default_steps(false), 50);
        assert_eq!(HunyuanImage3RequestExtras::default_guidance(), 2.5);
    }

    #[test]
    fn hunyuan_peft_lora_builder_applies_to_qkv_and_o_proj_and_warm_key_decouples_adapters() {
        use hunyuan_image_3::HunyuanImage3Config;
        use strassen::{QuantLane, SmArch};
        use strassen::weights::WeightLoader;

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

        let mut lora_set = LoraSet::empty();
        lora_set.push(adapter);
        let lora_set = Arc::new(lora_set);

        let engine = Engine::cpu(SmArch::Sm89);
        let wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 13);
        let pipeline = HunyuanImage3Pipeline::load(&wl, &cfg).unwrap();

        let x_vals: Vec<f32> = (0..4 * d).map(|i| ((i as f32) * 0.11).sin()).collect();
        let ctx_base = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let ctx_lora = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024)
            .unwrap()
            .with_loras(Arc::clone(&lora_set));

        let x_base = ctx_base.from_host_f32_as_bf16(&x_vals, [1, 4, d]).unwrap();
        let x_lora = ctx_lora.from_host_f32_as_bf16(&x_vals, [1, 4, d]).unwrap();
        let rope = hunyuan_image_3::build_2d_rope_table(&ctx_base, 4, cfg.attention_head_dim, cfg.rope_theta, &[]).unwrap();

        let y_base = pipeline
            .transformer
            .forward_hidden(&ctx_base, &x_base, &rope, None, 0, &[], None)
            .unwrap();
        let y_lora = pipeline
            .transformer
            .forward_hidden(&ctx_lora, &x_lora, &rope, None, 0, &[], None)
            .unwrap();

        let b_vals = ctx_base.to_host_f32(&y_base).unwrap();
        let l_vals = ctx_lora.to_host_f32(&y_lora).unwrap();
        let max_diff = b_vals
            .iter()
            .zip(l_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "PEFT LoRA targeting qkv_proj/o_proj must alter transformer output (max_diff={max_diff})"
        );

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
    fn hunyuan_image_3_progress_reports_per_step_delta_ms_not_cumulative() {
        use hunyuan_image_3::HunyuanImage3Config;
        use strassen::{QuantLane, SmArch};
        use strassen::internal::tokenizer::Tokenizer;
        use strassen::weights::WeightLoader;

        let cfg = HunyuanImage3Config::tiny(true);
        let engine = Engine::cpu(SmArch::Sm89);
        let wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
        let rg = cfg.resolution_group();
        let mut special: Vec<String> = [
            "<pad>",
            "<|startoftext|>",
            "<|endoftext|>",
            "<boi>",
            "<eoi>",
            "<img>",
            "<cfg>",
            "<timestep>",
            "<timestep_r>",
            "<guidance>",
            "<joint_img_sep>",
            "<answer>",
            "</answer>",
            "<think>",
            "</think>",
            "<recaption>",
            "</recaption>",
            "<img_size_64>",
            "<img_size_256>",
            "<img_size_1024>",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        for r in 0..rg.len() {
            special.push(format!("<img_ratio_{r}>"));
        }
        let mut vocab = serde_json::Map::new();
        for (i, tok) in special.iter().enumerate() {
            vocab.insert(tok.clone(), serde_json::json!(i));
        }
        let mut next_id = special.len();
        for tok in [" ", "\n", "a", "red", "fox"] {
            if !vocab.contains_key(tok) {
                vocab.insert(tok.to_owned(), serde_json::json!(next_id));
                next_id += 1;
            }
        }
        for c in 32u8..=126u8 {
            let s = (c as char).to_string();
            if !vocab.contains_key(&s) {
                vocab.insert(s, serde_json::json!(next_id));
                next_id += 1;
            }
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": special.iter().enumerate().map(|(i, tok)| serde_json::json!({
                "id": i, "content": tok, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true
            })).collect::<Vec<_>>(),
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<pad>" }
        });
        let tok = Tokenizer::from_json_value(&tok_json).unwrap();
        let mut pipeline = HunyuanImage3Pipeline::load(&wl, &cfg)
            .unwrap()
            .with_tokenizer(tok)
            .unwrap()
            .with_engine(Arc::clone(&engine));

        let params = GenerationParams {
            prompt: "a red fox".into(),
            negative_prompt: String::new(),
            width: 32,
            height: 32,
            steps: 3,
            guidance_scale: 2.5,
            seed: 42,
            num_images: 1,
            turbo: true,
            aspect_ratio: None,
        };
        let extras = HunyuanImage3RequestExtras {
            pictures: Vec::new(),
            target_size: Some((32, 32)),
            megapixels: None,
            prompt_upsampling: false,
            max_new_tokens: 4,
            output_format: ImageFormat::Png,
            face_identity: FaceIdentityMode::Off,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let mut wire = Vec::<u8>::new();
        let t0 = Instant::now();
        let (imgs, _, cancelled, _) = execute_hunyuan_image_3_with_pipeline(
            "req-hy3-step-ms",
            engine,
            &mut pipeline,
            &params,
            &extras,
            &FaceIdentityBindings::default(),
            cancel,
            &mut wire,
        )
        .expect("execute_hunyuan_image_3_with_pipeline");
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(!cancelled);
        assert_eq!(imgs.len(), 1);

        let mut cursor = std::io::Cursor::new(&wire);
        let mut frames = Vec::new();
        while let Some(raw) = executor_api::read_frame(&mut cursor).expect("read progress frame") {
            frames.push(
                serde_json::from_slice::<executor_api::Frame>(&raw).expect("decode progress frame"),
            );
        }
        let step_ms_vals: Vec<f64> = frames
            .iter()
            .filter(|f| f.stage == "generating image")
            .map(|f| f.step_ms.expect("generating image frame has step_ms"))
            .collect();
        assert_eq!(step_ms_vals.len(), 3, "expected 3 denoise step frames: {frames:?}");
        assert!(
            step_ms_vals.iter().all(|&ms| ms.is_finite() && ms >= 0.0),
            "step_ms values must be finite non-negative: {step_ms_vals:?}"
        );
        let sum_ms: f64 = step_ms_vals.iter().sum();
        assert!(
            sum_ms <= total_ms + 5.0,
            "emitted generating-image step_ms must be per-step deltas (not cumulative): sum={sum_ms:.2}ms > total={total_ms:.2}ms ({step_ms_vals:?})"
        );
    }

    #[test]
    fn hunyuan_request_extras_megapixels_parsing_clamping_and_size_resolution() {
        // Default / omitted / null leaves megapixels = None (1 MP native path untouched).
        let omitted =
            HunyuanImage3RequestExtras::from_payload(&json!({"prompt": "hi"}), &BTreeMap::new())
                .unwrap();
        assert_eq!(omitted.megapixels, None);
        let null_mp = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": null}),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(null_mp.megapixels, None);

        // Numeric and numeric-string inputs parse cleanly and clamp into 0.25..=4.0.
        let mp_1 = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": 1}),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(mp_1.megapixels, Some(1.0));
        let mp_2 = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": "2"}),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(mp_2.megapixels, Some(2.0));
        let mp_4 = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": 4}),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(mp_4.megapixels, Some(4.0));
        let mp_low = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": 0.05}),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(mp_low.megapixels, Some(HUNYUAN_MIN_MEGAPIXELS));
        let mp_high = HunyuanImage3RequestExtras::from_payload(
            &json!({"prompt": "hi", "megapixels": 16.0}),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(mp_high.megapixels, Some(HUNYUAN_MAX_MEGAPIXELS));

        // Zero, negative, and non-numeric values are rejected cleanly.
        assert!(
            HunyuanImage3RequestExtras::from_payload(
                &json!({"prompt": "hi", "megapixels": 0}),
                &BTreeMap::new()
            )
            .is_err()
        );
        assert!(
            HunyuanImage3RequestExtras::from_payload(
                &json!({"prompt": "hi", "megapixels": -2.0}),
                &BTreeMap::new()
            )
            .is_err()
        );
        assert!(
            HunyuanImage3RequestExtras::from_payload(
                &json!({"prompt": "hi", "megapixels": "huge"}),
                &BTreeMap::new()
            )
            .is_err()
        );

        // Size resolution matches 1 MP native group and 16-px aligned 2 MP / 4 MP canvases.
        assert_eq!(resolve_hunyuan_image_3_size(None, None).unwrap(), (1024, 1024));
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
        let mut inputs = BTreeMap::new();
        inputs.insert("in_alice".to_owned(), PathBuf::from("/tmp/alice.png"));
        inputs.insert("in_cafe".to_owned(), PathBuf::from("/tmp/cafe.png"));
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
        assert_eq!(extras.pictures.len(), 2);
        assert_eq!(extras.pictures[0].0, "cafe");
        assert_eq!(extras.pictures[1].0, "alice");

        // Explicit top-level `pictures` array with `role: "edit"` also promotes to index 0.
        let explicit_payload = json!({
            "pictures": [
                { "name": "alice", "image": { "path": "/tmp/alice.png" }, "role": "reference" },
                { "name": "cafe", "image": { "path": "/tmp/cafe.png" }, "role": "edit" }
            ]
        });
        let explicit =
            HunyuanImage3RequestExtras::from_payload(&explicit_payload, &BTreeMap::new()).unwrap();
        assert_eq!(explicit.pictures.len(), 2);
        assert_eq!(explicit.pictures[0].0, "cafe");
        assert_eq!(explicit.pictures[1].0, "alice");
    }
}
