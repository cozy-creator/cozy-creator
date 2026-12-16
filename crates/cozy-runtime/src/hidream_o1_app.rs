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

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use hidream_o1::{
    HIDREAM_O1_COMPONENT_NAME, HIDREAM_O1_DEFAULT_GUIDANCE, HIDREAM_O1_DEV_STEPS,
    HIDREAM_O1_FULL_STEPS, HIDREAM_O1_MAX_PICTURES, HiDreamO1GenerateParams, HiDreamO1Pipeline,
    NormalizedBox, PlacedReference, t2i_default_size,
};
use serde_json::Value;
use strassen::adapter::QuantPolicy;
use crate::dispatch::ModelFamily;
use strassen::internal::tokenizer::Tokenizer;
use strassen::{Error, Result};
use strassen_media::image::RgbImage;
use tensorfs::store::Checkpoint;

use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityMode, apply_image_face_identity_post_pass_rgb_images,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, encode_rgb_with_format, parse_reference_role_field,
    record_edit_reference_index,
};
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};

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
    /// Optional explicit path override for `tokenizer.json`.
    pub tokenizer_path: Option<PathBuf>,
    /// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
    pub face_identity: FaceIdentityMode,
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
            tokenizer_path: None,
            face_identity: FaceIdentityMode::Off,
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
        inputs_map: &BTreeMap<String, PathBuf>,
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
                        ImageInputSource::from_json(img_val, inputs_map, &placeholder_key)?
                    } else if let Some(mapped) = inputs_map.get(&placeholder_key) {
                        ImageInputSource::Path(mapped.clone())
                    } else {
                        ImageInputSource::from_json(item, inputs_map, &placeholder_key)?
                    };
                    pictures.push(HiDreamO1PictureInput {
                        source,
                        name,
                        box_norm,
                    });
                } else {
                    let placeholder_key = format!("pictures.{i}");
                    let source = ImageInputSource::from_json(item, inputs_map, &placeholder_key)?;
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
            let has_image_locator = |m: &serde_json::Map<String, Value>| -> bool {
                [
                    "path",
                    "asset_ref",
                    "sha256",
                    "digest",
                    "rgb_base64",
                    "rgba_base64",
                    "base64",
                    "image_base64",
                    "data_uri",
                    "url",
                ]
                .iter()
                .any(|k| m.get(*k).is_some_and(|v| !v.is_null()))
            };

            let resolve_ref_source = |item: &Value,
                                      item_obj: &serde_json::Map<String, Value>,
                                      file_placeholder: &str,
                                      image_placeholder: &str|
             -> std::result::Result<ImageInputSource, String> {
                if let Some(file_val) = item_obj.get("file").filter(|v| !v.is_null()) {
                    ImageInputSource::from_json(file_val, inputs_map, file_placeholder)
                } else if let Some(img_val) = item_obj.get("image").filter(|v| !v.is_null()) {
                    ImageInputSource::from_json(img_val, inputs_map, image_placeholder)
                } else if let Some(mapped) = inputs_map.get(file_placeholder) {
                    Ok(ImageInputSource::Path(mapped.clone()))
                } else if let Some(mapped) = inputs_map.get(image_placeholder) {
                    Ok(ImageInputSource::Path(mapped.clone()))
                } else if has_image_locator(item_obj) {
                    ImageInputSource::from_json(item, inputs_map, file_placeholder)
                } else {
                    Ok(ImageInputSource::Path(PathBuf::from(file_placeholder)))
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
                                inputs_map,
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
                            ImageInputSource::from_json(item, inputs_map, &file_placeholder)?;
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
                    let source = ImageInputSource::from_json(item, inputs_map, &format!("images[{i}]"))?;
                    pictures.push(HiDreamO1PictureInput {
                        source,
                        name: String::new(),
                        box_norm: None,
                    });
                }
            } else if let Some(single) = obj.get("image").filter(|v| !v.is_null()) {
                let role = parse_reference_role_field(single)?;
                record_edit_reference_index(&mut edit_ref_index, 0, role)?;
                let source = ImageInputSource::from_json(single, inputs_map, "image")?;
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
        let tokenizer_path = obj
            .get("tokenizer_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let face_identity = FaceIdentityMode::parse_field(obj)?;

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
            tokenizer_path,
            face_identity,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        for pic in &mut self.pictures {
            pic.source.resolve_inputs(inputs_map);
            // Two-phase `PrepareRequest` -> `Invoke` fallback: when `from_payload` recorded the
            // default `prompt.references.<key>.file` placeholder with an empty `inputs_map`, also
            // resolve `prompt.references.<key>.image` if the caller staged the input under `.image`.
            if let ImageInputSource::Path(ref p) = pic.source
                && let Some(raw) = p.to_str()
                && let Some(prefix) = raw.strip_suffix(".file")
                && (prefix.starts_with("prompt.references.")
                    || prefix.starts_with("instructions.references."))
            {
                let alt_key = format!("{prefix}.image");
                if let Some(mapped) = inputs_map.get(&alt_key) {
                    pic.source = ImageInputSource::Path(mapped.clone());
                }
            }
        }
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

/// Replace `<Name>` and `<edit:Name>` mentions with `Name` matching `packages/hidream-o1`'s `payload.rendered(adj)`.
fn render_hidream_prompt(raw: &str, pictures: &[HiDreamO1PictureInput]) -> String {
    let mut out = raw.to_owned();
    for pic in pictures {
        if !pic.name.is_empty() {
            let edit_needle = format!("<edit:{}>", pic.name);
            out = out.replace(&edit_needle, &pic.name);
            let needle = format!("<{}>", pic.name);
            out = out.replace(&needle, &pic.name);
        }
    }
    out
}

/// Load HiDream-O1's Qwen3-VL `tokenizer.json` from explicit override, cached tokenizer, or
/// embedded TensorFS checkpoint assets.
pub fn load_hidream_o1_tokenizer(
    checkpoint: &Checkpoint,
    cached_tokenizer: Option<&Arc<Tokenizer>>,
    override_path: Option<&Path>,
) -> Result<Arc<Tokenizer>> {
    if let Some(path) = override_path {
        let tok = Tokenizer::from_file(path)?;
        return Ok(Arc::new(tok));
    }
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
        "HiDream-O1 checkpoint is missing embedded `tokenizer.json` asset and no `tokenizer_path` override was provided"
            .into(),
    ))
}

/// Build the [`WarmRunnerKey`] for HiDream-O1 (`hidream-o1` Full vs `hidream-o1-dev` Dev are
/// distinguished automatically by `primary_sha256`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_hidream_o1_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::HiDreamO1,
        device,
        vram_budget_bytes,
        primary_sha256,
        "",
        quant_policy,
    )
}

/// Shared HiDream-O1 execution helper used by both live CUDA GPU runners and CPU unit tests.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_hidream_o1_with_pipeline<W: Write + Send>(
    request_id: &str,
    pipeline: &mut HiDreamO1Pipeline,
    params: &GenerationParams,
    extras: &HiDreamO1RequestExtras,
    face_identity_bindings: &FaceIdentityBindings,
    face_identity_engine: Option<Arc<strassen::engine::Engine>>,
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
    let face_ref_images: Vec<RgbImage> =
        if extras.face_identity.is_enabled() && !placed_refs.is_empty() {
            placed_refs.iter().map(|r| r.image.clone()).collect()
        } else {
            Vec::new()
        };

    let prompt = render_hidream_prompt(&params.prompt, &extras.pictures);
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

        let encoded = if !face_ref_images.is_empty() {
            let rgb = apply_image_face_identity_post_pass_rgb_images(
                extras.face_identity,
                out.image.data,
                out.width,
                out.height,
                &face_ref_images,
                face_identity_bindings,
                face_identity_engine.clone(),
                "hidream-o1",
            )?;
            encode_rgb_with_format(&rgb, out.width, out.height, extras.output_format)?
        } else {
            match extras.output_format {
                ImageFormat::Png => out.png_bytes,
                other => encode_rgb_with_format(&out.image.data, out.width, out.height, other)?,
            }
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
pub(crate) struct WarmHiDreamO1Runner {
    pipeline: HiDreamO1Pipeline,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl WarmHiDreamO1Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }
}

/// Live CUDA GPU execution for `ModelFamily::HiDreamO1` backed by unified [`ConstructionWarmCache`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hidream_o1_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    checkpoint: Arc<Checkpoint>,
    cached_tokenizer: Option<&Arc<Tokenizer>>,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &HiDreamO1RequestExtras,
    face_identity_bindings: &FaceIdentityBindings,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    let quant_policy = QuantPolicy::auto();
    let warm_key = build_hidream_o1_warm_key(
        device,
        vram_budget_bytes,
        &checkpoint.id().sha256,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
    }

    let mut warm = match cached {
        Some(WarmRunner::HiDreamO1(runner)) => *runner,
        _ => {
            let tokenizer = load_hidream_o1_tokenizer(
                &checkpoint,
                cached_tokenizer,
                extras.tokenizer_path.as_deref(),
            )?;
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_vmm_streaming(true)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;
            let pipeline = HiDreamO1Pipeline::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&checkpoint),
                tokenizer,
                quant_policy,
                true,
            )?;
            WarmHiDreamO1Runner { pipeline, engine }
        }
    };

    let res = execute_hidream_o1_with_pipeline(
        request_id,
        &mut warm.pipeline,
        params,
        extras,
        face_identity_bindings,
        Some(Arc::clone(&warm.engine)),
        cancel_flag,
        writer,
    );
    let peak_vram_bytes = warm.engine.mem_info().map_or(0, |(used, _)| used);
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::HiDreamO1(Box::new(warm)));
    }
    res.map(|(images, cancelled, _)| (images, cancelled, peak_vram_bytes))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use hidream_o1::HiDreamO1Config;
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};

    use super::*;

    fn tiny_tokenizer() -> Arc<Tokenizer> {
        let mut vocab = serde_json::Map::new();
        for (i, t) in [
            " ", "\n", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o",
            "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "Ċ", "Ġ", "user", "assistant",
            "cat", "dog",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*t).to_owned(), json!(i));
        }
        let added: Vec<Value> = [
            (hidream_o1::HIDREAM_O1_IM_START_TOKEN, 100u32),
            (hidream_o1::HIDREAM_O1_IM_END_TOKEN, 101),
            (hidream_o1::HIDREAM_O1_VISION_START_TOKEN, 102),
            (hidream_o1::HIDREAM_O1_VISION_END_TOKEN, 103),
            (hidream_o1::HIDREAM_O1_IMAGE_PAD_TOKEN, 104),
            (hidream_o1::HIDREAM_O1_BOI_TOKEN, 105),
            (hidream_o1::HIDREAM_O1_TMS_TOKEN, 106),
        ]
        .iter()
        .map(|(c, id)| {
            json!({
                "id": id,
                "content": c,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
        let doc = json!({
            "version": "1.0",
            "added_tokens": added,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        });
        Arc::new(Tokenizer::from_json_value(&doc).unwrap())
    }

    #[test]
    fn payload_parsing_and_cpu_pipeline_execution() {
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
                {"name": "Cat", "image": {"path": "/tmp/cat.png"}, "box": [0.1, 0.2, 0.6, 0.8]}
            ]
        });
        let extras =
            HiDreamO1RequestExtras::from_payload(&payload, "generate", &BTreeMap::new()).unwrap();
        assert_eq!(extras.pictures.len(), 1);
        assert_eq!(extras.pictures[0].name, "Cat");
        assert_eq!(extras.pictures[0].box_norm, Some([0.1, 0.2, 0.6, 0.8]));
        assert!(!extras.guidance_interval);
        assert_eq!(extras.steps_explicit, Some(2));
        assert_eq!(extras.guidance_explicit, Some(4.5));
        assert!(extras.explicit_dimensions);
        assert_eq!(render_hidream_prompt("a <Cat> on a mat", &extras.pictures), "a Cat on a mat");

        // End-to-end synthetic CPU execution through `execute_hidream_o1_with_pipeline`.
        let engine = Engine::cpu(SmArch::Sm90);
        let cfg = HiDreamO1Config::tiny_for_tests();
        let mut pipe = HiDreamO1Pipeline::synthetic(
            engine,
            cfg,
            tiny_tokenizer(),
            QuantLane::Bf16,
            13,
            false,
        )
        .unwrap();
        let params = GenerationParams {
            prompt: "cat".into(),
            negative_prompt: String::new(),
            width: 16,
            height: 16,
            steps: 2,
            guidance_scale: 3.0,
            seed: 42,
            num_images: 1,
            turbo: false,
            aspect_ratio: None,
        };
        let t2i_extras = HiDreamO1RequestExtras {
            explicit_dimensions: true,
            steps_explicit: Some(2),
            guidance_explicit: Some(3.0),
            ..HiDreamO1RequestExtras::default()
        };
        let mut sink = Cursor::new(Vec::new());
        let (imgs, cancelled, _) = execute_hidream_o1_with_pipeline(
            "req-hidream-1",
            &mut pipe,
            &params,
            &t2i_extras,
            &FaceIdentityBindings::default(),
            None,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        assert!(!cancelled);
        assert_eq!(imgs.len(), 1);
        assert_eq!((imgs[0].width, imgs[0].height), (16, 16));
        assert_eq!(&imgs[0].png_bytes[..4], b"RIFF");
        assert_eq!(&imgs[0].png_bytes[8..12], b"WEBP");
    }

    #[test]
    fn prompt_references_supports_map_shaped_and_array_shaped_inputs() {
        // 1. Map-shaped `prompt.references` (sorted deterministically by key, supporting both
        //    `file` and `image`, `key`/`name`/`id`, `box`, `inputs_map` resolution, and skipping non-image).
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "prompt.references.subject.file".to_owned(),
            PathBuf::from("/spool/subject.png"),
        );
        inputs.insert(
            "prompt.references.bg.image".to_owned(),
            PathBuf::from("/spool/bg.png"),
        );
        let map_payload = json!({
            "prompt": {
                "text": "place <subject> in <bg> with <prop>",
                "references": {
                    "subject": {"type": "image", "box": [0.1, 0.1, 0.5, 0.5]},
                    "bg": {"type": "IMAGE", "id": "Backdrop"},
                    "prop": {"name": "Lantern", "image": {"path": "/tmp/lantern.png"}},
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
            ImageInputSource::Path(PathBuf::from("/spool/bg.png"))
        );
        assert_eq!(extras.pictures[1].name, "Lantern");
        assert_eq!(
            extras.pictures[1].source,
            ImageInputSource::Path(PathBuf::from("/tmp/lantern.png"))
        );
        assert_eq!(extras.pictures[2].name, "subject");
        assert_eq!(
            extras.pictures[2].source,
            ImageInputSource::Path(PathBuf::from("/spool/subject.png"))
        );
        assert_eq!(extras.pictures[2].box_norm, Some([0.1, 0.1, 0.5, 0.5]));

        // 2. Array-shaped `prompt.references` also accepts `id` and `image` alongside `key`/`file`.
        let mut arr_inputs = BTreeMap::new();
        arr_inputs.insert(
            "prompt.references.0.file".to_owned(),
            PathBuf::from("/spool/ref0.png"),
        );
        let arr_payload = json!({
            "prompt": {
                "text": "edit <Hero> and <Cape>",
                "references": [
                    {"id": "Hero", "type": "image"},
                    {"key": "Cape", "image": {"path": "/tmp/cape.png"}}
                ]
            }
        });
        let arr_extras =
            HiDreamO1RequestExtras::from_payload(&arr_payload, "ref", &arr_inputs).unwrap();
        assert_eq!(arr_extras.pictures.len(), 2);
        assert_eq!(arr_extras.pictures[0].name, "Hero");
        assert_eq!(
            arr_extras.pictures[0].source,
            ImageInputSource::Path(PathBuf::from("/spool/ref0.png"))
        );
        assert_eq!(arr_extras.pictures[1].name, "Cape");
        assert_eq!(
            arr_extras.pictures[1].source,
            ImageInputSource::Path(PathBuf::from("/tmp/cape.png"))
        );

        // 3. Two-phase PrepareRequest (empty inputs_map) -> Invoke (`resolve_inputs`) resolves
        //    both `prompt.references.<key>.file` AND `prompt.references.<key>.image` placeholders!
        let mut two_phase =
            HiDreamO1RequestExtras::from_payload(&map_payload, "edit", &BTreeMap::new()).unwrap();
        assert_eq!(two_phase.pictures.len(), 3);
        two_phase.resolve_inputs(&inputs);
        assert_eq!(
            two_phase.pictures[0].source,
            ImageInputSource::Path(PathBuf::from("/spool/bg.png"))
        );
        assert_eq!(
            two_phase.pictures[2].source,
            ImageInputSource::Path(PathBuf::from("/spool/subject.png"))
        );

        // 4. Canvas `instructions.references` + `role: "edit"` promotes the edit target to index 0
        //    and renders `<edit:Name>` cleanly.
        let mut instr_inputs = BTreeMap::new();
        instr_inputs.insert(
            "instructions.references.0.file".to_owned(),
            PathBuf::from("/spool/hat.png"),
        );
        instr_inputs.insert(
            "instructions.references.1.file".to_owned(),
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
            ImageInputSource::Path(PathBuf::from("/spool/scene.png"))
        );
        assert_eq!(instr_extras.pictures[1].name, "Hat");
        assert_eq!(
            render_hidream_prompt("put <Hat> into <edit:Scene>", &instr_extras.pictures),
            "put Hat into Scene"
        );
    }
}
