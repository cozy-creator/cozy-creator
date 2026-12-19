//! Real HiDream-O1-Image (`ModelFamily::HiDreamO1`, Full & Dev) handler for `cozy-runtime`.
//!
//! Wires `cozy-runtime`'s `ModelFamily::HiDreamO1` execution (`generate`, `generate_turbo`) to:
//! - Pure-Rust [`strassen::tokenizer::Tokenizer`] loaded directly from the TensorFS checkpoint's
//!   embedded `tokenizer.json` asset (zero `cozy-llama`, zero Python!).
//! - [`hidream_o1::HiDreamO1Pipeline`] with lazy stage-scoped `Qwen3VlVision` (never loaded on
//!   T2I), stage-scoped `embed_tokens`, `StreamedBlocks<HiDreamLayer>` (36 layers, mixed
//!   `int8.convrot` + BF16), cached causal prefix KV, and per-branch `StepGraph` CUDA graphs.
//! - Unified [`ConstructionWarmCache`] (`WarmHiDreamO1Runner`), `Map(Level::Ram)` host-RAM
//!   residency, and `release_gpu_ephemera`.

use std::any::Any;
use std::collections::BTreeMap;
use std::io::Write;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use hidream_o1::{
    HIDREAM_O1_COMPONENT_NAME, HIDREAM_O1_DEFAULT_GUIDANCE, HIDREAM_O1_DEV_STEPS,
    HIDREAM_O1_FULL_STEPS, HIDREAM_O1_MAX_PICTURES, HiDreamO1GenerateParams, HiDreamO1Pipeline,
    NormalizedBox, PlacedReference, t2i_default_size,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{AttentionBackend, InferenceProfile, QuantPolicy};
use strassen::engine::Engine;
use crate::dispatch::ModelFamily;
use strassen::internal::tokenizer::Tokenizer;
use strassen::{DenoiseGeometry, Error, Result};
use strassen_media::image::RgbImage;
use tensorfs::store::Checkpoint;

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
use crate::warm_cache::WarmRunnerKey;

#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;

/// One picture input parsed from a HiDream-O1 request payload (`PlacedPicture`).
#[derive(Debug, Clone)]
pub struct HiDreamO1PictureInput {
    pub source: ImageInputSource,
    pub name: String,
    pub box_norm: Option<NormalizedBox>,
}

/// HiDream-O1 request extensions parsed alongside [`GenerationParams`] for `generate` and
/// `generate_turbo`.
#[derive(Debug, Clone)]
pub struct HiDreamO1RequestExtras {
    /// Ordered reference pictures (up to `HIDREAM_O1_MAX_PICTURES` = 10) with optional boxes.
    pub pictures: Vec<HiDreamO1PictureInput>,
    /// Full-model limited-interval CFG (first 80% of steps only). Default `true`.
    pub guidance_interval: bool,
    /// Optional explicit aspect ratio parsed from `aspect_ratio` (`W / H`).
    pub aspect_ratio: Option<f64>,
    /// Optional explicit megapixel target (`megapixels`).
    pub megapixels: Option<f64>,
    /// Whether caller explicitly provided `width` and `height` (bypasses `layout` sizing).
    pub explicit_dimensions: bool,
    /// Whether caller explicitly provided `negative_prompt` (distinguishes `None` vs `""`).
    pub negative_prompt_explicit: Option<String>,
    /// Whether caller explicitly provided `steps` / `num_inference_steps`.
    pub steps_explicit: Option<usize>,
    /// Whether caller explicitly provided `guidance` / `guidance_scale`.
    pub guidance_explicit: Option<f32>,
    pub output_format: ImageFormat,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
}

impl Default for HiDreamO1RequestExtras {
    fn default() -> Self {
        Self {
            pictures: Vec::new(),
            guidance_interval: true,
            aspect_ratio: None,
            megapixels: None,
            explicit_dimensions: false,
            negative_prompt_explicit: None,
            steps_explicit: None,
            guidance_explicit: None,
            output_format: ImageFormat::Webp,
            profile: InferenceProfile::Quality,
            attention_backend: None,
        }
    }
}

fn parse_box_norm(val: &Value, field: &str) -> std::result::Result<Option<NormalizedBox>, String> {
    if val.is_null() {
        return Ok(None);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| format!("`{field}` must be a 4-element [x0, y0, x1, y1] array"))?;
    if arr.len() != 4 {
        return Err(format!("`{field}` must have exactly 4 elements, got {}", arr.len()));
    }
    let mut b = [0.0_f64; 4];
    for (i, v) in arr.iter().enumerate() {
        let f = v
            .as_f64()
            .ok_or_else(|| format!("`{field}[{i}]` must be a finite number"))?;
        if !f.is_finite() {
            return Err(format!("`{field}[{i}]` must be finite"));
        }
        b[i] = f;
    }
    Ok(Some(b))
}

fn parse_aspect_ratio_f64(raw: &Value) -> std::result::Result<Option<f64>, String> {
    if raw.is_null() {
        return Ok(None);
    }
    if let Some(f) = raw.as_f64() {
        if !f.is_finite() || f <= 0.0 {
            return Err("`aspect_ratio` must be finite and positive".into());
        }
        return Ok(Some(f));
    }
    let s = raw
        .as_str()
        .ok_or_else(|| "`aspect_ratio` must be a string like \"16:9\" or positive number".to_owned())?
        .trim();
    if s.is_empty() {
        return Ok(None);
    }
    if let Some((w_str, h_str)) = s.split_once(':') {
        let w: f64 = w_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid `aspect_ratio` {s:?}"))?;
        let h: f64 = h_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid `aspect_ratio` {s:?}"))?;
        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
            return Err(format!("invalid `aspect_ratio` {s:?}"));
        }
        return Ok(Some(w / h));
    }
    let f: f64 = s
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` {s:?}"))?;
    if !f.is_finite() || f <= 0.0 {
        return Err(format!("invalid `aspect_ratio` {s:?}"));
    }
    Ok(Some(f))
}

/// Resolve default T2I `(width, height)` for `parse_generation_params` in `server.rs`.
pub fn resolve_hidream_o1_size(
    aspect_ratio: Option<&str>,
    megapixels: Option<f64>,
) -> std::result::Result<(u32, u32), String> {
    let ratio = match aspect_ratio {
        Some(ar) => parse_aspect_ratio_f64(&Value::String(ar.to_owned()))?,
        None => None,
    };
    Ok(t2i_default_size(ratio, megapixels))
}

impl HiDreamO1RequestExtras {
    /// Parse HiDream-O1 extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let Some(obj) = payload.as_object() else {
            return Ok(Self::default());
        };

        let mut pictures = Vec::new();
        let mut edit_ref_index: Option<usize> = None;

        // 1. Primary `pictures` list (`PlacedPicture`: `{image, name?, box?, role?}`).
        if let Some(arr_val) = obj.get("pictures").filter(|v| !v.is_null()) {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`pictures` must be a JSON array".to_owned())?;
            for (i, item) in arr.iter().enumerate() {
                let role = parse_reference_role_field(item)?;
                let idx = pictures.len();
                record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                if let Some(item_obj) = item.as_object() {
                    let name = item_obj
                        .get("name")
                        .or_else(|| item_obj.get("key"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let box_norm = match item_obj.get("box") {
                        Some(bv) => parse_box_norm(bv, &format!("pictures.{i}.box"))?,
                        None => None,
                    };
                    let placeholder_key = format!("pictures.{i}.image");
                    let source = if let Some(img_val) =
                        item_obj.get("image").filter(|v| !v.is_null())
                    {
                        ImageInputSource::from_json(img_val, staged, &placeholder_key)?
                    } else if let Some(mapped) = staged.get(&placeholder_key) {
                        ImageInputSource::Staged(mapped.to_path_buf())
                    } else {
                        ImageInputSource::from_json(item, staged, &placeholder_key)?
                    };
                    pictures.push(HiDreamO1PictureInput {
                        source,
                        name,
                        box_norm,
                    });
                } else {
                    let placeholder_key = format!("pictures.{i}");
                    let source = ImageInputSource::from_json(item, staged, &placeholder_key)?;
                    pictures.push(HiDreamO1PictureInput {
                        source,
                        name: String::new(),
                        box_norm: None,
                    });
                }
            }
        }

        // 2. Fallback: structured `prompt.references` or `instructions.references` (array OR map
        //    shaped, matching `media_io::extract_prompt_and_references`) or `images`/`references`/`image`.
        if pictures.is_empty()
            && let Some((field_prefix, p_obj)) = obj
                .get("prompt")
                .and_then(Value::as_object)
                .map(|m| ("prompt", m))
                .or_else(|| {
                    obj.get("instructions")
                        .and_then(Value::as_object)
                        .map(|m| ("instructions", m))
                })
            && let Some(refs_val) = p_obj.get("references").filter(|v| !v.is_null())
        {
            let resolve_ref_source = |_item: &Value,
                                      item_obj: &serde_json::Map<String, Value>,
                                      file_placeholder: &str,
                                      image_placeholder: &str|
             -> std::result::Result<ImageInputSource, String> {
                if let Some(file_val) = item_obj.get("file").filter(|v| !v.is_null()) {
                    ImageInputSource::from_json(file_val, staged, file_placeholder)
                } else if let Some(img_val) = item_obj.get("image").filter(|v| !v.is_null()) {
                    ImageInputSource::from_json(img_val, staged, image_placeholder)
                } else if let Some(mapped) = staged.get(file_placeholder) {
                    Ok(ImageInputSource::Staged(mapped.to_path_buf()))
                } else if let Some(mapped) = staged.get(image_placeholder) {
                    Ok(ImageInputSource::Staged(mapped.to_path_buf()))
                } else if !staged.is_empty() {
                    Err(StagedInputError::new(file_placeholder, file_placeholder).to_string())
                } else {
                    Ok(ImageInputSource::Ref {
                        field: file_placeholder.to_owned(),
                        value: file_placeholder.to_owned(),
                    })
                }
            };

            if let Some(arr) = refs_val.as_array() {
                for (i, item) in arr.iter().enumerate() {
                    let file_placeholder = format!("{field_prefix}.references.{i}.file");
                    let image_placeholder = format!("{field_prefix}.references.{i}.image");
                    if let Some(s) = item.as_str() {
                        if !s.trim().is_empty() {
                            let source = ImageInputSource::from_json(
                                item,
                                staged,
                                &file_placeholder,
                            )?;
                            pictures.push(HiDreamO1PictureInput {
                                source,
                                name: String::new(),
                                box_norm: None,
                            });
                        }
                        continue;
                    }
                    let Some(item_obj) = item.as_object() else {
                        continue;
                    };
                    if let Some(ty) = item_obj.get("type").and_then(Value::as_str)
                        && !ty.eq_ignore_ascii_case("image")
                    {
                        continue;
                    }
                    let role = parse_reference_role_field(item)?;
                    let name = item_obj
                        .get("key")
                        .or_else(|| item_obj.get("name"))
                        .or_else(|| item_obj.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let box_norm = match item_obj.get("box") {
                        Some(bv) => {
                            parse_box_norm(bv, &format!("{field_prefix}.references.{i}.box"))?
                        }
                        None => None,
                    };
                    let source = resolve_ref_source(
                        item,
                        item_obj,
                        &file_placeholder,
                        &image_placeholder,
                    )?;
                    let idx = pictures.len();
                    record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                    pictures.push(HiDreamO1PictureInput {
                        source,
                        name,
                        box_norm,
                    });
                }
            } else if let Some(refs_obj) = refs_val.as_object() {
                let mut keys: Vec<&String> = refs_obj.keys().collect();
                keys.sort();
                for key in keys {
                    let item = &refs_obj[key];
                    if item.is_null() {
                        continue;
                    }
                    let file_placeholder = format!("{field_prefix}.references.{key}.file");
                    let image_placeholder = format!("{field_prefix}.references.{key}.image");
                    if let Some(item_obj) = item.as_object() {
                        if let Some(ty) = item_obj.get("type").and_then(Value::as_str)
                            && !ty.eq_ignore_ascii_case("image")
                        {
                            continue;
                        }
                        let role = parse_reference_role_field(item)?;
                        let name = item_obj
                            .get("key")
                            .or_else(|| item_obj.get("name"))
                            .or_else(|| item_obj.get("id"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .unwrap_or(key.as_str())
                            .to_owned();
                        let box_norm = match item_obj.get("box") {
                            Some(bv) => {
                                parse_box_norm(bv, &format!("{field_prefix}.references.{key}.box"))?
                            }
                            None => None,
                        };
                        let source = resolve_ref_source(
                            item,
                            item_obj,
                            &file_placeholder,
                            &image_placeholder,
                        )?;
                        let idx = pictures.len();
                        record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                        pictures.push(HiDreamO1PictureInput {
                            source,
                            name,
                            box_norm,
                        });
                    } else {
                        let source =
                            ImageInputSource::from_json(item, staged, &file_placeholder)?;
                        pictures.push(HiDreamO1PictureInput {
                            source,
                            name: key.clone(),
                            box_norm: None,
                        });
                    }
                }
            }
        }
        if pictures.is_empty() {
            if let Some(arr_val) = obj
                .get("images")
                .or_else(|| obj.get("references"))
                .filter(|v| !v.is_null())
            {
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| "`images` must be a JSON array".to_owned())?;
                for (i, item) in arr.iter().enumerate() {
                    let role = parse_reference_role_field(item)?;
                    let idx = pictures.len();
                    record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                    let source = ImageInputSource::from_json(item, staged, &format!("images[{i}]"))?;
                    pictures.push(HiDreamO1PictureInput {
                        source,
                        name: String::new(),
                        box_norm: None,
                    });
                }
            } else if let Some(single) = obj.get("image").filter(|v| !v.is_null()) {
                let role = parse_reference_role_field(single)?;
                record_edit_reference_index(&mut edit_ref_index, 0, role)?;
                let source = ImageInputSource::from_json(single, staged, "image")?;
                pictures.push(HiDreamO1PictureInput {
                    source,
                    name: String::new(),
                    box_norm: None,
                });
            }
        }

        if let Some(idx) = edit_ref_index
            && idx > 0
        {
            let edit_pic = pictures.remove(idx);
            pictures.insert(0, edit_pic);
        }

        if pictures.len() > HIDREAM_O1_MAX_PICTURES {
            tracing::warn!(
                "HiDream-O1 accepts at most {HIDREAM_O1_MAX_PICTURES} pictures (got {}); truncating",
                pictures.len()
            );
            pictures.truncate(HIDREAM_O1_MAX_PICTURES);
        }

        let guidance_interval = obj
            .get("guidance_interval")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let aspect_ratio = match obj.get("aspect_ratio") {
            Some(v) => parse_aspect_ratio_f64(v)?,
            None => None,
        };
        let megapixels = match obj.get("megapixels") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let mp = v
                    .as_f64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                    .ok_or_else(|| "`megapixels` must be a positive number".to_owned())?;
                if !mp.is_finite() || mp <= 0.0 {
                    return Err("`megapixels` must be finite and positive".into());
                }
                Some(mp)
            }
        };
        let explicit_dimensions = obj.get("width").is_some_and(|v| !v.is_null())
            && obj.get("height").is_some_and(|v| !v.is_null());
        let negative_prompt_explicit = match obj.get("negative_prompt") {
            None | Some(Value::Null) => None,
            Some(v) => Some(crate::media_io::extract_prompt_value_text(
                v,
                "negative_prompt",
            )?),
        };
        let steps_explicit = obj
            .get("num_inference_steps")
            .or_else(|| obj.get("steps"))
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        let guidance_explicit = obj
            .get("guidance_scale")
            .or_else(|| obj.get("guidance"))
            .and_then(Value::as_f64)
            .map(|g| g as f32);
        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;

        Ok(Self {
            pictures,
            guidance_interval,
            aspect_ratio,
            megapixels,
            explicit_dimensions,
            negative_prompt_explicit,
            steps_explicit,
            guidance_explicit,
            output_format,
            profile,
            attention_backend,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        for pic in &mut self.pictures {
            // Two-phase `PrepareRequest` -> `Invoke` fallback: when `from_payload` recorded the
            // default `prompt.references.<key>.file` placeholder with an empty `StagedInputs`, also
            // accept `prompt.references.<key>.image` if the caller staged the input under `.image`.
            if let ImageInputSource::Ref { ref value, .. } = pic.source
                && staged.get(value).is_none()
                && let Some(prefix) = value.strip_suffix(".file")
                && (prefix.starts_with("prompt.references.")
                    || prefix.starts_with("instructions.references."))
            {
                let alt_key = format!("{prefix}.image");
                if let Some(mapped) = staged.get(&alt_key) {
                    pic.source = ImageInputSource::Staged(mapped.to_path_buf());
                    continue;
                }
            }
            pic.source.resolve_inputs(staged)?;
        }
        Ok(())
    }

    pub fn default_steps(turbo: bool) -> usize {
        if turbo {
            HIDREAM_O1_DEV_STEPS
        } else {
            HIDREAM_O1_FULL_STEPS
        }
    }

    pub fn default_guidance(turbo: bool) -> f32 {
        if turbo {
            0.0
        } else {
            HIDREAM_O1_DEFAULT_GUIDANCE
        }
    }
}

/// Load HiDream-O1's Qwen3-VL `tokenizer.json` from cached tokenizer or embedded TensorFS
/// checkpoint assets.
pub fn load_hidream_o1_tokenizer(
    checkpoint: &Checkpoint,
    cached_tokenizer: Option<&Arc<Tokenizer>>,
) -> Result<Arc<Tokenizer>> {
    if let Some(tok) = cached_tokenizer
        && tok.token_to_id(hidream_o1::HIDREAM_O1_BOI_TOKEN).is_some()
    {
        return Ok(Arc::clone(tok));
    }
    // Check primary `model` component assets first, then any component.
    if let Some(comp) = checkpoint.header().component(HIDREAM_O1_COMPONENT_NAME) {
        for asset_name in comp.assets.keys() {
            if (asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json"))
                && let Ok(bytes) = checkpoint.asset(&comp.name, asset_name)
                && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
            {
                return Ok(Arc::new(tok));
            }
        }
    }
    for comp in checkpoint.components() {
        for asset_name in comp.assets.keys() {
            if (asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json"))
                && let Ok(bytes) = checkpoint.asset(&comp.name, asset_name)
                && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
            {
                return Ok(Arc::new(tok));
            }
        }
    }
    Err(Error::Config(
        "HiDream-O1 checkpoint is missing embedded `tokenizer.json` asset".into(),
    ))
}

/// Build the [`WarmRunnerKey`] for HiDream-O1 (`hidream-o1` Full vs `hidream-o1-dev` Dev are
/// distinguished automatically by `primary_sha256`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_hidream_o1_warm_key(
    device: i32,
    _vram_budget_bytes: u64,
    primary_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::HiDreamO1,
        device,
        primary_sha256,
        "",
        quant_policy,
    )
}

/// Shared HiDream-O1 execution helper used by both live CUDA GPU runners and CPU unit tests.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn execute_hidream_o1_with_pipeline<W: Write + Send + ?Sized>(
    request_id: &str,
    pipeline: &mut HiDreamO1Pipeline,
    params: &GenerationParams,
    extras: &HiDreamO1RequestExtras,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    let t_start = Instant::now();

    let mut placed_refs = Vec::with_capacity(extras.pictures.len());
    for pic in &extras.pictures {
        let (w, h, rgb) = pic.source.decode_rgb()?;
        let image = RgbImage::new(w as usize, h as usize, rgb)
            .map_err(|e| Error::Media(format!("hidream-o1 picture: {e}")))?;
        placed_refs.push(PlacedReference {
            image,
            box_norm: pic.box_norm,
        });
    }

    let prompt = params.prompt.clone();
    let num_images = params.num_images.max(1);
    let mut images = Vec::with_capacity(num_images as usize);

    for img_idx in 0..num_images {
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let gen_params = HiDreamO1GenerateParams {
            prompt: prompt.clone(),
            negative_prompt: extras.negative_prompt_explicit.clone(),
            pictures: placed_refs.clone(),
            aspect_ratio: extras.aspect_ratio,
            megapixels: extras.megapixels,
            explicit_size: extras
                .explicit_dimensions
                .then_some((params.width, params.height)),
            turbo: params.turbo,
            steps: extras.steps_explicit,
            guidance: extras.guidance_explicit,
            guidance_interval: extras.guidance_interval,
            seed: img_seed,
        };

        let mut last_step = Instant::now();
        let out = pipeline.generate(
            &gen_params,
            |step, total| {
                let step_ms = last_step.elapsed().as_secs_f64() * 1000.0;
                last_step = Instant::now();
                let _ = send_progress_frame(
                    writer,
                    request_id,
                    "generating image",
                    step as u64,
                    total as u64,
                    step_ms,
                    1,
                );
            },
            || cancel_flag.load(Ordering::Relaxed),
        )?;
        if out.cancelled {
            return Ok((images, true, 0));
        }

        for w in &out.warnings {
            tracing::warn!(request_id, "hidream-o1 adjustment: {w}");
        }

        let encoded = match extras.output_format {
            ImageFormat::Png => out.png_bytes,
            other => encode_rgb_with_format(&out.image.data, out.width, out.height, other)?,
        };
        images.push(GeneratedImage {
            png_bytes: encoded,
            width: out.width,
            height: out.height,
            seed: img_seed,
        });
    }

    tracing::info!(
        request_id,
        turbo = params.turbo,
        refs = placed_refs.len(),
        elapsed_ms = t_start.elapsed().as_millis() as u64,
        "hidream-o1 generation complete"
    );

    Ok((images, false, 0))
}

/// Resident GPU runner for `ModelFamily::HiDreamO1` cached across warm invokes on
/// `LoadedConstruction`.
///
/// Field declaration order is safety-critical: `pipeline` drops BEFORE `engine`.
#[cfg(feature = "cuda")]
pub struct WarmHiDreamO1Runner {
    pipeline: HiDreamO1Pipeline,
    engine: Arc<Engine>,
}

#[cfg(not(feature = "cuda"))]
pub struct WarmHiDreamO1Runner {
    _unused: (),
}

impl Runner for WarmHiDreamO1Runner {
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

/// Strict serde wire schema for `hidream-o1` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct HiDreamO1WireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    negative_prompt: Option<Value>,
    #[serde(default)]
    pictures: Option<Value>,
    #[serde(default)]
    images: Option<Value>,
    #[serde(default)]
    references: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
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
    guidance_interval: Option<Value>,
    #[serde(default)]
    num_images: Option<Value>,
    #[serde(default)]
    batch_size: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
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

/// Strongly-typed `hidream-o1` request parsed and validated by [`HiDreamO1App`].
#[derive(Debug, Clone)]
pub struct HiDreamO1AppRequest {
    pub params: GenerationParams,
    pub extras: HiDreamO1RequestExtras,
}

impl<'de> Deserialize<'de> for HiDreamO1AppRequest {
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
        let _wire: HiDreamO1WireRequest = serde_json::from_value(sanitized.clone())
            .map_err(serde::de::Error::custom)?;
        let extras =
            HiDreamO1RequestExtras::from_payload(&sanitized, "generate", &StagedInputs::empty())
                .map_err(serde::de::Error::custom)?;
        let params = parse_generation_params(
            &sanitized,
            "generate",
            ModelFamily::HiDreamO1,
            "hidream-o1",
        )
        .map_err(serde::de::Error::custom)?;
        Ok(Self { params, extras })
    }
}

/// `ModelApp` implementation for `hidream-o1` (`cr-362`).
pub struct HiDreamO1App;

const HIDREAM_O1_COMMON_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "negative_prompt",
    "pictures",
    "images",
    "references",
    "image",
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
    "guidance_interval",
    "num_images",
    "batch_size",
    "output_format",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const HIDREAM_O1_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &["", "image", "edit", "ref"],
        fields: HIDREAM_O1_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "generate_turbo",
        aliases: &[],
        fields: HIDREAM_O1_COMMON_FIELDS,
    },
];

impl ModelApp for HiDreamO1App {
    const FAMILY: &'static str = "hidream-o1";
    type Request = HiDreamO1AppRequest;
    type Runner = WarmHiDreamO1Runner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: HIDREAM_O1_ENTRYPOINTS,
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
        let _wire: HiDreamO1WireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid hidream-o1 request: {e}"))?;
        let extras = HiDreamO1RequestExtras::from_payload(&normalized, entrypoint, staged)?;
        let params = parse_generation_params(
            &normalized,
            entrypoint,
            ModelFamily::HiDreamO1,
            meta.variant_name,
        )?;
        if matches!(meta.output_schema, Some(OutputSchema::Single(_))) && params.num_images > 1 {
            return Err(format!(
                "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                entrypoint, params.num_images
            ));
        }
        let adjustments = params.adjustments.clone();
        Ok((HiDreamO1AppRequest { params, extras }, adjustments, None))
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
        features.insert("pictures".into(), Value::from(req.extras.pictures.len()));
        features.insert(
            "guidance_interval".into(),
            Value::from(req.extras.guidance_interval),
        );
        features
    }

    fn key(bind: &AppBinding<'_>, _req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        build_hidream_o1_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            &bind.primary_checkpoint.id().sha256,
            QuantPolicy::auto(),
        )
    }

    fn load(bind: &AppBinding<'_>, _key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let tokenizer =
                load_hidream_o1_tokenizer(&bind.primary_checkpoint, bind.tokenizer.as_ref())?;
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let mut pipeline = HiDreamO1Pipeline::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&bind.primary_checkpoint),
                tokenizer,
                QuantPolicy::auto(),
                true,
            )?;
            let init_attn_policy = crate::resolve_image_attention_policy_for_lane(
                InferenceProfile::Quality,
                None,
                engine.arch(),
                pipeline.dit_lane(),
            )?;
            pipeline.set_attn_policy(init_attn_policy);
            Ok(WarmHiDreamO1Runner { pipeline, engine })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, ctx);
            Err(Error::Unsupported(
                "HiDream-O1 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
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
            let attn_policy = crate::resolve_image_attention_policy_for_lane(
                req.extras.profile,
                req.extras.attention_backend,
                runner.engine.arch(),
                runner.pipeline.dit_lane(),
            )?;
            runner.pipeline.set_attn_policy(attn_policy);

            let request_id = ctx.request_id().to_owned();
            let cancel = ctx.cancel_token();
            let (images, cancelled, _) = execute_hidream_o1_with_pipeline(
                &request_id,
                &mut runner.pipeline,
                &req.params,
                &req.extras,
                cancel,
                ctx.writer_mut(),
            )?;
            let peak_vram_bytes = runner.engine.mem_info().map_or(0, |(used, _)| used);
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
                "HiDream-O1 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn payload_parsing_and_prompt_rendering() {
        let payload = json!({
            "prompt": "a <Cat> on a mat",
            "aspect_ratio": "16:9",
            "megapixels": 3.6,
            "guidance_interval": false,
            "steps": 2,
            "guidance": 4.5,
            "width": 16,
            "height": 16,
            "pictures": [
                {"name": "Cat", "image": {"file": "pictures.0.image"}, "box": [0.1, 0.2, 0.6, 0.8]}
            ]
        });
        assert!(
            HiDreamO1RequestExtras::from_payload(
                &json!({"pictures": [{"name": "Cat", "image": {"path": "/etc/passwd"}}]}),
                "generate",
                &StagedInputs::empty(),
            )
            .is_err()
        );
        let extras =
            HiDreamO1RequestExtras::from_payload(&payload, "generate", &StagedInputs::empty()).unwrap();
        assert_eq!(extras.pictures.len(), 1);
        assert_eq!(extras.pictures[0].name, "Cat");
        assert_eq!(extras.pictures[0].box_norm, Some([0.1, 0.2, 0.6, 0.8]));
        assert!(!extras.guidance_interval);
        assert_eq!(extras.steps_explicit, Some(2));
        assert_eq!(extras.guidance_explicit, Some(4.5));
        assert!(extras.explicit_dimensions);
    }

    #[test]
    fn prompt_references_supports_map_shaped_and_array_shaped_inputs() {
        // 1. Map-shaped `prompt.references` (sorted deterministically by key, supporting both
        //    `file` and `image`, `key`/`name`/`id`, `box`, `StagedInputs` resolution, and skipping non-image).
        let mut inputs = StagedInputs::empty();
        inputs.insert(
            "prompt.references.subject.file",
            PathBuf::from("/spool/subject.png"),
        );
        inputs.insert(
            "prompt.references.bg.image",
            PathBuf::from("/spool/bg.png"),
        );
        inputs.insert("lantern_ref", PathBuf::from("/tmp/lantern.png"));
        let map_payload = json!({
            "prompt": {
                "text": "place <subject> in <bg> with <prop>",
                "references": {
                    "subject": {"type": "image", "box": [0.1, 0.1, 0.5, 0.5]},
                    "bg": {"type": "IMAGE", "id": "Backdrop"},
                    "prop": {"name": "Lantern", "image": "lantern_ref"},
                    "audio_clip": {"type": "audio", "file": "/tmp/sound.wav"}
                }
            }
        });
        let extras =
            HiDreamO1RequestExtras::from_payload(&map_payload, "edit", &inputs).unwrap();
        // Deterministic key order: "bg", "prop", "subject" ("audio_clip" skipped).
        assert_eq!(extras.pictures.len(), 3);
        assert_eq!(extras.pictures[0].name, "Backdrop");
        assert_eq!(
            extras.pictures[0].source,
            ImageInputSource::Staged(PathBuf::from("/spool/bg.png"))
        );
        assert_eq!(extras.pictures[1].name, "Lantern");
        assert_eq!(
            extras.pictures[1].source,
            ImageInputSource::Staged(PathBuf::from("/tmp/lantern.png"))
        );
        assert_eq!(extras.pictures[2].name, "subject");
        assert_eq!(
            extras.pictures[2].source,
            ImageInputSource::Staged(PathBuf::from("/spool/subject.png"))
        );
        assert_eq!(extras.pictures[2].box_norm, Some([0.1, 0.1, 0.5, 0.5]));

        // 2. Array-shaped `prompt.references` also accepts `id` and `image` alongside `key`/`file`.
        let mut arr_inputs = StagedInputs::empty();
        arr_inputs.insert(
            "prompt.references.0.file",
            PathBuf::from("/spool/ref0.png"),
        );
        arr_inputs.insert("cape_ref", PathBuf::from("/tmp/cape.png"));
        let arr_payload = json!({
            "prompt": {
                "text": "edit <Hero> and <Cape>",
                "references": [
                    {"id": "Hero", "type": "image"},
                    {"key": "Cape", "image": "cape_ref"}
                ]
            }
        });
        let arr_extras =
            HiDreamO1RequestExtras::from_payload(&arr_payload, "ref", &arr_inputs).unwrap();
        assert_eq!(arr_extras.pictures.len(), 2);
        assert_eq!(arr_extras.pictures[0].name, "Hero");
        assert_eq!(
            arr_extras.pictures[0].source,
            ImageInputSource::Staged(PathBuf::from("/spool/ref0.png"))
        );
        assert_eq!(arr_extras.pictures[1].name, "Cape");
        assert_eq!(
            arr_extras.pictures[1].source,
            ImageInputSource::Staged(PathBuf::from("/tmp/cape.png"))
        );

        // 3. Two-phase PrepareRequest (empty StagedInputs) -> Invoke (`resolve_inputs`) resolves
        //    both `prompt.references.<key>.file` AND `prompt.references.<key>.image` placeholders!
        let mut two_phase =
            HiDreamO1RequestExtras::from_payload(&map_payload, "edit", &StagedInputs::empty()).unwrap();
        assert_eq!(two_phase.pictures.len(), 3);
        two_phase.resolve_inputs(&inputs).unwrap();
        assert_eq!(
            two_phase.pictures[0].source,
            ImageInputSource::Staged(PathBuf::from("/spool/bg.png"))
        );
        assert_eq!(
            two_phase.pictures[2].source,
            ImageInputSource::Staged(PathBuf::from("/spool/subject.png"))
        );

        // 4. Canvas `instructions.references` + `role: "edit"` promotes the edit target to index 0
        //    and renders `<edit:Name>` cleanly.
        let mut instr_inputs = StagedInputs::empty();
        instr_inputs.insert(
            "instructions.references.0.file",
            PathBuf::from("/spool/hat.png"),
        );
        instr_inputs.insert(
            "instructions.references.1.file",
            PathBuf::from("/spool/scene.png"),
        );
        let instr_payload = json!({
            "instructions": {
                "text": "put <Hat> into <edit:Scene>",
                "references": [
                    {"key": "Hat", "type": "image", "role": "reference"},
                    {"key": "Scene", "type": "image", "role": "edit"}
                ]
            }
        });
        let instr_extras =
            HiDreamO1RequestExtras::from_payload(&instr_payload, "image", &instr_inputs).unwrap();
        assert_eq!(instr_extras.pictures.len(), 2);
        assert_eq!(instr_extras.pictures[0].name, "Scene");
        assert_eq!(
            instr_extras.pictures[0].source,
            ImageInputSource::Staged(PathBuf::from("/spool/scene.png"))
        );
        assert_eq!(instr_extras.pictures[1].name, "Hat");
    }
}
