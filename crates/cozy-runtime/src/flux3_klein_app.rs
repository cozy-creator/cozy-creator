//! Real prompt-conditioned `flux-3-klein` handler (`xs-238` Tier 2).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Flux3Klein` execution to:
//! - Live `cozy-llama` IPC Qwen3-VL-4B HF layers `[4, 8, 12, 16, 20, 24, 28, 32]` hidden-state
//!   extraction (`pad_multiple = 80`, `max_length = 4096`) via [`crate::llm_client`] or
//!   precomputed `.safetensors` override (refusing silent fallback!).
//! - [`flux_3_klein::Flux3KleinPipeline`] (43 parallel blocks, FP32 Q/K RMSNorm + 4D interleaved
//!   RoPE, condition caching, `flow_map` target timestep embedder, `Flux3AlphaSchedule`, multi-ref
//!   edit & upscale).
//! - Shared `AutoencoderKLFlux2` ([`flux_3_klein::Flux2Vae`]) + PNG / lossless WebP output encoding.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use flux_3_klein::{
    FLUX3_BASE_DEFAULT_GUIDANCE, FLUX3_BASE_DEFAULT_STEPS, FLUX3_MAX_REFERENCES,
    FLUX3_PUP_SYSTEM_PROMPTS_ASSET, FLUX3_TURBO_DEFAULT_STEPS, FLUX3_UPSCALE_DEFAULT_DENOISE,
    Flux3KleinPipeline, Flux3PupSystemPrompts, build_flux3_pup_plan, canvas_box,
    detect_layout_table, flux3_pup_reference_size, is_finished_layout_caption,
    reconcile_layout_table, valid_box, with_layout_table,
};
use serde_json::{Map, Value};
use strassen::adapter::{AttentionBackend, InferenceProfile, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::model::{GenerateRequest, Pipeline, ReferenceMedia, ReferenceRole, TaskKind};
use crate::dispatch::ModelFamily;
use strassen::tensor::DType;
use strassen::{Error, Result};
use tensorfs::store::Checkpoint;

use crate::edit_frame::{EditFrame, prepare_edit_frame};
use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityMode, apply_image_face_identity_post_pass_rgba8,
};
use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, LlmRgbImage, SharedLlmClientCache,
    resolve_flux3_klein_upsampler_caption, resolve_hidden_states_cached,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, IpcStepCallbacks, encode_rgba_with_format,
    maybe_preserve_edit_rgba8, parse_reference_role_field, record_edit_reference_index,
};
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame, send_stage_frame};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{
    ConstructionWarmCache, SharedFlux2VaeCache, SharedFlux2VaeEntry, SharedVaeKey, WarmAdapterKey,
    WarmRunner,
};

#[cfg(feature = "cuda")]
use flux_3_klein::{Flux2Vae, Flux3KleinConfig, Flux3Transformer2DModel};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

/// Structured layout region placed on FLUX.3 Klein's 0-1000 layout canvas
/// (matching `packages/flux-3-klein/flux_3_klein/__init__.py::Region`).
#[derive(Debug, Clone, PartialEq)]
pub struct Flux3KleinRegion {
    /// Normalized `[x0, y0, x1, y1]` corners in `[0.0, 1.0]` with `x0 < x1` and `y0 < y1`.
    pub box_xyxy: [f64; 4],
    /// Description of what goes in the box.
    pub prompt: String,
    /// Optional literal text to render inside the box.
    pub text: Option<String>,
}

/// FLUX.3 Klein request extensions parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct Flux3KleinRequestExtras {
    pub references: Vec<ImageInputSource>,
    /// Ordered reference mention keys matching `references` (`<key>` / `<edit:key>` -> `image N`).
    pub reference_keys: Vec<String>,
    /// Per-reference placement boxes `[x0, y0, x1, y1]` in `[0, 1]`, aligned with `references`.
    pub reference_boxes: Vec<Option<[f64; 4]>>,
    /// Raw normalized placement map parsed from `boxes: { "<ref_key>": [x0, y0, x1, y1] }`.
    pub boxes: BTreeMap<String, [f64; 4]>,
    /// Structured elements and rendered text regions placed by normalized `[x0, y0, x1, y1]` box.
    pub regions: Vec<Flux3KleinRegion>,
    /// Speculative MTP prompt-drafting toggle declared on `generate`/`generate_turbo` (default `true`).
    pub prompt_drafting: bool,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) reference is present on a
    /// non-`upscale` run.
    pub has_edit_target: bool,
    pub init_image: Option<ImageInputSource>,
    pub denoise: f64,
    pub upscale: bool,
    pub output_format: ImageFormat,
    pub hidden_states_path: Option<PathBuf>,
    pub negative_hidden_states_path: Option<PathBuf>,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
    /// Optional target output area in binary megapixels (`1024²`), defaulting to `4.0` on `upscale`.
    pub megapixels: Option<f64>,
    /// Whether the request explicitly provided `width`, `height`, or `aspect_ratio`.
    pub explicit_dimensions: bool,
    /// Opt-in official FLUX.3 Klein Prompt Upsampler (`black-forest-labs/flux-3-klein-upsampler`).
    pub prompt_upsampling: bool,
    /// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
    pub face_identity: FaceIdentityMode,
}

impl Default for Flux3KleinRequestExtras {
    fn default() -> Self {
        Self {
            references: Vec::new(),
            reference_keys: Vec::new(),
            reference_boxes: Vec::new(),
            boxes: BTreeMap::new(),
            regions: Vec::new(),
            prompt_drafting: true,
            has_edit_target: false,
            init_image: None,
            denoise: 1.0,
            upscale: false,
            output_format: ImageFormat::Webp,
            hidden_states_path: None,
            negative_hidden_states_path: None,
            profile: InferenceProfile::Quality,
            attention_backend: None,
            megapixels: None,
            explicit_dimensions: true,
            prompt_upsampling: false,
            face_identity: FaceIdentityMode::Off,
        }
    }
}

/// Validate a normalized `[x0, y0, x1, y1]` box in `[0.0, 1.0]` with non-zero area, sorting
/// corners ascending matching `cozy_runtime.author._image::corners`.
fn parse_flux3_normalized_box(val: &Value, field: &str) -> std::result::Result<[f64; 4], String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("FLUX.3 Klein `{field}` must be a 4-element array [x0, y0, x1, y1]"))?;
    if arr.len() != 4 {
        return Err(format!(
            "FLUX.3 Klein `{field}` must have exactly 4 coordinates (got {})",
            arr.len()
        ));
    }
    let mut coords = [0.0_f64; 4];
    for (i, item) in arr.iter().enumerate() {
        if item.is_boolean() {
            return Err(format!("FLUX.3 Klein `{field}[{i}]` must be a number in [0.0, 1.0]"));
        }
        let v = item
            .as_f64()
            .ok_or_else(|| format!("FLUX.3 Klein `{field}[{i}]` must be a number in [0.0, 1.0]"))?;
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!(
                "FLUX.3 Klein `{field}[{i}]` ({v}) must be finite and in [0.0, 1.0]"
            ));
        }
        coords[i] = v;
    }
    let (x0, x1) = if coords[0] <= coords[2] {
        (coords[0], coords[2])
    } else {
        (coords[2], coords[0])
    };
    let (y0, y1) = if coords[1] <= coords[3] {
        (coords[1], coords[3])
    } else {
        (coords[3], coords[1])
    };
    if x0 == x1 || y0 == y1 {
        return Err(format!(
            "FLUX.3 Klein `{field}` must have non-zero width and height, got {coords:?}"
        ));
    }
    let grid = canvas_box([x0, y0, x1, y1]);
    let grid_val = Value::Array(grid.into_iter().map(Value::from).collect());
    if valid_box(&grid_val).is_none() {
        return Err(format!(
            "FLUX.3 Klein `{field}` collapses to a degenerate 0-1000 canvas box {grid:?}"
        ));
    }
    Ok([x0, y0, x1, y1])
}

/// Optional lazy `black-forest-labs/flux-3-klein-upsampler` (`models.expander`) binding plus its
/// 4 verbatim mode system prompts (`t2i`, `i2i`, `t2i_bbox`, `i2i_bbox`).
#[derive(Debug, Clone)]
pub struct Flux3KleinExpanderSlot {
    pub snapshot: PathBuf,
    pub store: Option<PathBuf>,
    pub component: String,
    pub estimated_weight_bytes: u64,
    pub system_prompts: Flux3PupSystemPrompts,
}

impl Flux3KleinExpanderSlot {
    /// Load FLUX.3 Klein Prompt Upsampler metadata from an opened expander [`Checkpoint`].
    /// Reads checkpoint-embedded `system_prompts.json` when present, falling back to the exact
    /// verbatim upstream prompts from `black-forest-labs/flux-3-image-klein-pup`.
    pub fn from_checkpoint(
        snapshot: PathBuf,
        store: Option<PathBuf>,
        component: String,
        checkpoint: &Checkpoint,
    ) -> Result<Self> {
        let mut system_prompts = Flux3PupSystemPrompts::canonical();
        if let Ok(bytes) = checkpoint.asset(&component, FLUX3_PUP_SYSTEM_PROMPTS_ASSET) {
            system_prompts = Flux3PupSystemPrompts::from_json_bytes(&bytes)?;
        } else {
            for (comp_name, asset_name, _) in checkpoint.header().assets() {
                if asset_name == FLUX3_PUP_SYSTEM_PROMPTS_ASSET
                    || asset_name.ends_with(FLUX3_PUP_SYSTEM_PROMPTS_ASSET)
                {
                    let bytes = checkpoint.asset(comp_name, asset_name).map_err(|e| {
                        Error::Weights(format!("read flux3 expander asset `{asset_name}`: {e}"))
                    })?;
                    system_prompts = Flux3PupSystemPrompts::from_json_bytes(&bytes)?;
                    break;
                }
            }
        }
        let estimated_weight_bytes =
            crate::llm_client::estimate_llm_component_stored_bytes(checkpoint, Some(&component));
        Ok(Self {
            snapshot,
            store,
            component,
            estimated_weight_bytes,
            system_prompts,
        })
    }
}

pub(crate) fn flux3_klein_expander_llm_config(
    base: &LlmClientConfig,
    slot: &Flux3KleinExpanderSlot,
) -> LlmClientConfig {
    let mut cfg = base.clone();
    cfg.model_snapshot = Some(slot.snapshot.clone());
    cfg.model_store = slot.store.clone();
    cfg.model_component = Some(slot.component.clone());
    // Clear inherited text-encoder fingerprint & footprint so switching between Qwen3.5-9B PUP
    // and Qwen3-VL-4B text encoder cleanly sizes pre-LLM VRAM relief.
    cfg.weights_fingerprint = None;
    cfg.estimated_weight_bytes =
        (slot.estimated_weight_bytes > 0).then_some(slot.estimated_weight_bytes);
    cfg.construction = "flux-3-klein-pup".to_owned();
    cfg
}

/// Mirror `packages/flux-3-klein/flux_3_klein/klein.py::reference_canvas` (lines 139-148):
/// fit a single reference image `(width, height)` without upscaling, rounding up onto the 16 px
/// patch grid while keeping sides in `64..=4096` and total area `<= 4 MiP`.
/// Returns `(fit_dims, canvas_dims)`.
pub fn flux3_klein_reference_canvas(width: u32, height: u32) -> ((u32, u32), (u32, u32)) {
    const MIN_SIDE: u32 = 64;
    const MAX_SIDE: u32 = 4096;
    const PATCH: u32 = flux_3_klein::FLUX3_PATCH_PX;
    const MATCH_MAX_PIXELS: u64 = 4 * 1024 * 1024;

    let w = width.max(1);
    let h = height.max(1);
    let ceil_patch = |v: u32| -> u32 { v.div_ceil(PATCH) * PATCH };
    let mut scale = 1.0_f64
        .min((MATCH_MAX_PIXELS as f64 / (f64::from(w) * f64::from(h))).sqrt())
        .min(f64::from(MAX_SIDE) / f64::from(w.max(h)));
    loop {
        let fit_w = ((f64::from(w) * scale).round() as u32).max(1);
        let fit_h = ((f64::from(h) * scale).round() as u32).max(1);
        let canvas_w = ceil_patch(fit_w).clamp(MIN_SIDE, MAX_SIDE);
        let canvas_h = ceil_patch(fit_h).clamp(MIN_SIDE, MAX_SIDE);
        if u64::from(canvas_w) * u64::from(canvas_h) <= MATCH_MAX_PIXELS {
            return ((fit_w, fit_h), (canvas_w, canvas_h));
        }
        scale *= 0.995;
    }
}

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on FLUX.3 Klein's 32-pixel canvas grid (`64..=4096` px sides, `<= 4 MiP`, matching
/// `packages/flux-3-klein/flux_3_klein/__init__.py::SIZES`).
pub fn resolve_flux3_klein_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    const MIN_SIDE: u32 = 64;
    const MAX_SIDE: u32 = 4096;
    const GRID: u32 = 32;
    const MIN_PIXELS: u64 = (MIN_SIDE as u64) * (MIN_SIDE as u64);
    const MAX_PIXELS: u64 = 4 * 1024 * 1024;

    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "FLUX.3 Klein aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "FLUX.3 Klein `megapixels` ({target_megapixels}) must be finite and positive"
        ));
    }
    let area = (target_megapixels * (1u64 << 20) as f64).clamp(MIN_PIXELS as f64, MAX_PIXELS as f64);
    let ratio = f64::from(aspect_w) / f64::from(aspect_h);
    let snap = |v: f64| -> u32 {
        let clamped = v.clamp(f64::from(MIN_SIDE), f64::from(MAX_SIDE));
        (((clamped / f64::from(GRID)).round() as u32) * GRID).clamp(MIN_SIDE, MAX_SIDE)
    };
    let mut w = snap((area * ratio).sqrt());
    let mut h = snap((area / ratio).sqrt());
    while u64::from(w) * u64::from(h) > MAX_PIXELS {
        if w >= h && w > MIN_SIDE {
            w -= GRID;
        } else if h > MIN_SIDE {
            h -= GRID;
        } else {
            break;
        }
    }
    Ok((w, h))
}

/// Resolve the effective FLUX.3 Klein canvas dimensions given decoded reference/init dimensions
/// and parsed request flags (`explicit_dimensions`, `megapixels`, `upscale`).
pub fn resolve_flux3_klein_canvas_dimensions(
    params_w: u32,
    params_h: u32,
    extras: &Flux3KleinRequestExtras,
    first_media_dims: Option<(u32, u32)>,
    total_media_count: usize,
) -> std::result::Result<(u32, u32), String> {
    if extras.explicit_dimensions || extras.has_placed_references() {
        return Ok((params_w, params_h));
    }
    let Some((ref_w, ref_h)) = first_media_dims else {
        return Ok((params_w, params_h));
    };
    if (total_media_count == 1 || extras.has_edit_target)
        && !extras.upscale
        && extras.megapixels.is_none()
    {
        if u64::from(ref_w).saturating_mul(u64::from(ref_h)) < 1_048_576 {
            let target_mp = (f64::from(ref_w) * f64::from(ref_h) / 1_048_576.0).clamp(1.0, 4.0);
            resolve_flux3_klein_size(ref_w, ref_h, target_mp)
        } else {
            Ok(flux3_klein_reference_canvas(ref_w, ref_h).1)
        }
    } else {
        let target_mp = extras.megapixels.unwrap_or(4.0);
        resolve_flux3_klein_size(ref_w, ref_h, target_mp)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flux3MentionStyle {
    /// Direct non-upsampled, non-layout Klein prompt (`image 1`, `image 2`, ...).
    DirectImage,
    /// Direct non-upsampled layout Klein prompt (`<ref_image_0>`, `<ref_image_1>`, ...).
    DirectLayout,
    /// Upstream `i2i` prompt upsampler (`the first image`, `the second image`, ...).
    PupI2i,
    /// Upstream `i2i_bbox` prompt upsampler (`ref_image_0`, `ref_image_1`, ... — no angle brackets).
    PupI2iBbox,
}

fn flux3_ordinal_image_label(idx: usize) -> String {
    match idx {
        0 => "the first image".to_owned(),
        1 => "the second image".to_owned(),
        2 => "the third image".to_owned(),
        3 => "the fourth image".to_owned(),
        4 => "the fifth image".to_owned(),
        5 => "the sixth image".to_owned(),
        6 => "the seventh image".to_owned(),
        7 => "the eighth image".to_owned(),
        8 => "the ninth image".to_owned(),
        9 => "the tenth image".to_owned(),
        n => format!("image {}", n + 1),
    }
}

fn rewrite_flux3_klein_mentions(
    prompt: &str,
    reference_keys: &[String],
    style: Flux3MentionStyle,
) -> String {
    if reference_keys.is_empty() || !prompt.contains('<') {
        return prompt.to_owned();
    }
    let mut replacements: BTreeMap<&str, String> = BTreeMap::new();
    for (idx, key) in reference_keys.iter().enumerate() {
        let trimmed = key.trim();
        if trimmed.is_empty() {
            continue;
        }
        let replacement = match style {
            Flux3MentionStyle::DirectImage => format!("image {}", idx + 1),
            Flux3MentionStyle::DirectLayout => format!("<ref_image_{idx}>"),
            Flux3MentionStyle::PupI2i => flux3_ordinal_image_label(idx),
            Flux3MentionStyle::PupI2iBbox => format!("ref_image_{idx}"),
        };
        replacements.entry(trimmed).or_insert(replacement);
    }
    if replacements.is_empty() {
        return prompt.to_owned();
    }
    let mut out = String::with_capacity(prompt.len());
    let mut rest = prompt;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('>') {
            let candidate = after_open[..close].trim();
            let lookup = candidate
                .get(..5)
                .filter(|head| head.eq_ignore_ascii_case("edit:"))
                .map_or(candidate, |_| candidate[5..].trim());
            if let Some(replacement) = replacements.get(lookup) {
                out.push_str(replacement);
                rest = &after_open[close + 1..];
                continue;
            }
        }
        out.push('<');
        rest = after_open;
    }
    out.push_str(rest);
    out
}

/// Rewrite `<key>` / `<edit:key>` mentions and compile any `boxes`/`regions` layout rows into
/// FLUX.3 Klein's 0-1000 JSON layout caption format (matching verbatim upstream
/// `packages/flux-3-klein/flux_3_klein/__init__.py` and `upsampler.py`).
pub fn resolve_flux3_klein_effective_prompt(
    prompt: &str,
    extras: &Flux3KleinRequestExtras,
) -> String {
    let layout_rows = extras.build_layout_rows();
    let has_layout = !layout_rows.is_empty();
    let style = if has_layout {
        Flux3MentionStyle::DirectLayout
    } else {
        Flux3MentionStyle::DirectImage
    };
    let rewritten = rewrite_flux3_klein_mentions(prompt, &extras.reference_keys, style);

    if !has_layout {
        return rewritten;
    }
    if detect_layout_table(&rewritten).is_some() {
        reconcile_layout_table(&rewritten, &layout_rows)
    } else {
        with_layout_table(&rewritten, &layout_rows)
    }
}

impl Flux3KleinRequestExtras {
    /// Parse FLUX.3 Klein extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let upscale = entrypoint.to_ascii_lowercase().contains("upscale")
            || payload
                .as_object()
                .and_then(|o| o.get("upscale"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                upscale,
                denoise: if upscale {
                    FLUX3_UPSCALE_DEFAULT_DENOISE
                } else {
                    1.0
                },
                megapixels: upscale.then_some(4.0),
                explicit_dimensions: false,
                ..Self::default()
            });
        };

        let mut references = Vec::new();
        let mut reference_keys = Vec::new();
        let mut reference_boxes: Vec<Option<[f64; 4]>> = Vec::new();
        let mut edit_ref_index: Option<usize> = None;
        if let Some(arr_val) = obj
            .get("references")
            .or_else(|| obj.get("reference_images"))
            .or_else(|| obj.get("pictures"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`references` must be a JSON array".to_owned())?;
            if arr.len() > FLUX3_MAX_REFERENCES {
                return Err(format!(
                    "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
                    arr.len()
                ));
            }
            for (i, item) in arr.iter().enumerate() {
                let role = parse_reference_role_field(item)?;
                let ref_key = item
                    .as_object()
                    .and_then(|m| {
                        m.get("key")
                            .or_else(|| m.get("name"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("")
                    .to_owned();
                let inline_box = item
                    .as_object()
                    .and_then(|m| m.get("box"))
                    .filter(|v| !v.is_null())
                    .map(|v| parse_flux3_normalized_box(v, &format!("references[{i}].box")))
                    .transpose()?;
                let idx = references.len();
                record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                references.push(ImageInputSource::from_json(
                    item,
                    inputs_map,
                    &format!("references[{i}]"),
                )?);
                reference_keys.push(ref_key);
                reference_boxes.push(inline_box);
            }
            if let Some(idx) = edit_ref_index
                && idx > 0
            {
                let img = references.remove(idx);
                let key = reference_keys.remove(idx);
                let b = reference_boxes.remove(idx);
                references.insert(0, img);
                reference_keys.insert(0, key);
                reference_boxes.insert(0, b);
                edit_ref_index = Some(0);
            }
        }
        if references.is_empty() {
            let mut extracted = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
            if extracted.image_references.len() > FLUX3_MAX_REFERENCES {
                return Err(format!(
                    "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
                    extracted.image_references.len()
                ));
            }
            if extracted.promote_edit_to_front() {
                edit_ref_index = Some(0);
            }
            for (key, src) in extracted.image_references {
                reference_keys.push(key);
                references.push(src);
                reference_boxes.push(None);
            }
        }
        let has_edit_target = !upscale && edit_ref_index.is_some();

        let mut boxes: BTreeMap<String, [f64; 4]> = BTreeMap::new();
        if let Some(boxes_val) = obj.get("boxes").filter(|v| !v.is_null()) {
            let map = boxes_val
                .as_object()
                .ok_or_else(|| "FLUX.3 Klein `boxes` must be a JSON object mapping reference keys to [x0, y0, x1, y1]".to_owned())?;
            for (k, v) in map {
                let norm_box = parse_flux3_normalized_box(v, &format!("boxes.{k}"))?;
                let matched_idx = reference_keys
                    .iter()
                    .position(|rk| !rk.is_empty() && rk == k)
                    .or_else(|| {
                        k.strip_prefix("ref_image_")
                            .and_then(|s| s.parse::<usize>().ok())
                            .filter(|&i| i < references.len())
                    })
                    .or_else(|| {
                        k.strip_prefix("image_")
                            .and_then(|s| s.parse::<usize>().ok())
                            .and_then(|n| n.checked_sub(1))
                            .filter(|&i| i < references.len())
                    });
                let idx = matched_idx.ok_or_else(|| {
                    format!("FLUX.3 Klein `boxes` key {k:?} does not match any reference image")
                })?;
                reference_boxes[idx] = Some(norm_box);
                boxes.insert(k.clone(), norm_box);
            }
        }

        let mut regions: Vec<Flux3KleinRegion> = Vec::new();
        if let Some(regions_val) = obj.get("regions").filter(|v| !v.is_null()) {
            let arr = regions_val
                .as_array()
                .ok_or_else(|| "FLUX.3 Klein `regions` must be a JSON array".to_owned())?;
            for (i, item) in arr.iter().enumerate() {
                let robj = item
                    .as_object()
                    .ok_or_else(|| format!("FLUX.3 Klein `regions[{i}]` must be a JSON object"))?;
                let box_val = robj
                    .get("box")
                    .ok_or_else(|| format!("FLUX.3 Klein `regions[{i}]` is missing required `box`"))?;
                let box_xyxy = parse_flux3_normalized_box(box_val, &format!("regions[{i}].box"))?;
                let prompt_str = robj
                    .get("prompt")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        format!("FLUX.3 Klein `regions[{i}].prompt` must be a non-empty string")
                    })?
                    .to_owned();
                let text = match robj.get("text") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            return Err(format!(
                                "FLUX.3 Klein `regions[{i}].text` must be a non-empty string or null"
                            ));
                        }
                        Some(trimmed.to_owned())
                    }
                    Some(_) => {
                        return Err(format!(
                            "FLUX.3 Klein `regions[{i}].text` must be a string or null"
                        ));
                    }
                };
                regions.push(Flux3KleinRegion {
                    box_xyxy,
                    prompt: prompt_str,
                    text,
                });
            }
        }

        let prompt_drafting = match obj.get("prompt_drafting").filter(|v| !v.is_null()) {
            None => true,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "FLUX.3 Klein `prompt_drafting` must be a boolean".to_owned())?,
        };

        let init_image = obj
            .get("init_image")
            .or_else(|| obj.get("image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "init_image"))
            .transpose()?;

        let denoise = match obj
            .get("denoise")
            .or_else(|| obj.get("strength"))
            .filter(|v| !v.is_null())
        {
            None => {
                if upscale {
                    FLUX3_UPSCALE_DEFAULT_DENOISE
                } else {
                    1.0
                }
            }
            Some(v) => {
                let d = v
                    .as_f64()
                    .ok_or_else(|| "`denoise` must be a number in (0.0, 1.0]".to_owned())?;
                if !d.is_finite() || d <= 0.0 || d > 1.0 {
                    return Err(format!("`denoise` ({d}) must be finite and in (0.0, 1.0]"));
                }
                d
            }
        };

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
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

        let megapixels = match obj.get("megapixels").filter(|v| !v.is_null()) {
            None => upscale.then_some(4.0),
            Some(v) => {
                let mp = v
                    .as_f64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                    .ok_or_else(|| "`megapixels` must be a positive number".to_owned())?;
                if !mp.is_finite() || mp <= 0.0 {
                    return Err(format!("`megapixels` ({mp}) must be finite and positive"));
                }
                Some(mp)
            }
        };
        let explicit_dimensions = obj.get("width").is_some_and(|v| !v.is_null())
            || obj.get("height").is_some_and(|v| !v.is_null())
            || obj
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());

        let prompt_upsampling = match obj.get("prompt_upsampling").filter(|v| !v.is_null()) {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "FLUX.3 Klein `prompt_upsampling` must be a boolean".to_owned())?,
        };
        if upscale && prompt_upsampling {
            return Err(
                "FLUX.3 Klein `upscale` does not support `prompt_upsampling: true`; omit it or pass `false`"
                    .to_owned(),
            );
        }

        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;

        let face_identity = FaceIdentityMode::parse_field(obj)?;

        Ok(Self {
            references,
            reference_keys,
            reference_boxes,
            boxes,
            regions,
            prompt_drafting,
            has_edit_target,
            init_image,
            denoise,
            upscale,
            output_format,
            hidden_states_path,
            negative_hidden_states_path,
            profile,
            attention_backend,
            megapixels,
            explicit_dimensions,
            prompt_upsampling,
            face_identity,
        })
    }

    /// Returns `true` when at least one reference image is placed on the canvas via `boxes` or
    /// inline `references[i].box`.
    pub fn has_placed_references(&self) -> bool {
        self.reference_boxes.iter().any(Option::is_some)
    }

    /// Build FLUX.3 Klein's 0-1000 layout table rows matching verbatim upstream
    /// `packages/flux-3-klein/flux_3_klein/__init__.py::layout_rows`:
    /// - Each placed reference picture becomes `{"id": "obj_N", "from": "ref_image_i", "src_bbox": null, "tgt_bbox": [y0, x0, y1, x1], "desc": ""}`.
    /// - Each region becomes `{"id": "obj_N", "bbox": [y0, x0, y1, x1], "desc": ...}` in T2I mode,
    ///   or `{"id": "obj_N", "from": "target", "src_bbox": null, "tgt_bbox": [y0, x0, y1, x1], "desc": ...}`
    ///   when reference pictures are present.
    pub fn build_layout_rows(&self) -> Vec<Map<String, Value>> {
        let mut rows = Vec::new();
        for (i, maybe_box) in self.reference_boxes.iter().enumerate() {
            if let Some(box_xyxy) = maybe_box {
                let grid = canvas_box(*box_xyxy);
                let mut row = Map::new();
                row.insert("id".into(), Value::String(format!("obj_{}", rows.len() + 1)));
                row.insert("from".into(), Value::String(format!("ref_image_{i}")));
                row.insert("src_bbox".into(), Value::Null);
                row.insert(
                    "tgt_bbox".into(),
                    Value::Array(grid.into_iter().map(Value::from).collect()),
                );
                row.insert("desc".into(), Value::String(String::new()));
                rows.push(row);
            }
        }
        let has_pictures = !self.references.is_empty();
        for region in &self.regions {
            let grid = canvas_box(region.box_xyxy);
            let desc = match region.text.as_deref() {
                Some(text) if !text.is_empty() => format!("{} \"{text}\"", region.prompt.trim()),
                _ => region.prompt.trim().to_owned(),
            };
            let mut row = Map::new();
            row.insert("id".into(), Value::String(format!("obj_{}", rows.len() + 1)));
            if has_pictures {
                row.insert("from".into(), Value::String("target".to_owned()));
                row.insert("src_bbox".into(), Value::Null);
                row.insert(
                    "tgt_bbox".into(),
                    Value::Array(grid.into_iter().map(Value::from).collect()),
                );
                row.insert("desc".into(), Value::String(desc));
            } else {
                row.insert(
                    "bbox".into(),
                    Value::Array(grid.into_iter().map(Value::from).collect()),
                );
                row.insert("desc".into(), Value::String(desc));
            }
            rows.push(row);
        }
        rows
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        for r in &mut self.references {
            r.resolve_inputs(inputs_map);
        }
        if let Some(ref mut src) = self.init_image {
            src.resolve_inputs(inputs_map);
        }
    }

    pub fn default_steps(variant: &str, turbo: bool) -> usize {
        if turbo || variant.contains("distilled") || variant.contains("turbo") {
            FLUX3_TURBO_DEFAULT_STEPS
        } else {
            FLUX3_BASE_DEFAULT_STEPS
        }
    }

    pub fn default_guidance(variant: &str, turbo: bool) -> f32 {
        if turbo || variant.contains("distilled") || variant.contains("turbo") {
            1.0
        } else {
            FLUX3_BASE_DEFAULT_GUIDANCE
        }
    }
}

/// Fetch and validate real FLUX.3 Klein Qwen3-VL-4B hidden states via `cozy-llama` IPC or
/// precomputed `.safetensors` override (refusing silent fallback!).
pub fn prepare_flux3_klein_conditioning_cached(
    prompt: &str,
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let hs = resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        &LlmHiddenStateQuery::flux3_klein_qwen3_vl(prompt, Some(expected_hidden_dim)),
        "FLUX.3 Klein Qwen3-VL-4B hidden states",
    )?;
    if hs.hidden_dim != expected_hidden_dim {
        return Err(Error::Config(format!(
            "FLUX.3 Klein Qwen3-VL hidden_dim ({}) != expected ({expected_hidden_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

/// Optionally expand `raw_prompt` through `black-forest-labs/flux-3-klein-upsampler`
/// (`models.expander`), using the exact verbatim upstream 4-mode (`t2i`, `i2i`, `t2i_bbox`,
/// `i2i_bbox`) templates, ordinal / `ref_image_N` mention rewriting, `TARGET CANVAS: W:H` header,
/// locked layout rows from `boxes`/`regions`, and decoding hyperparameters.
/// Propagates `Err(Error::Cancelled)` immediately while gracefully falling back to `Ok(None)` on
/// non-cancellation expander failures.
#[allow(clippy::too_many_arguments)]
fn maybe_expand_flux3_klein_prompt(
    raw_prompt: &str,
    seed: u64,
    extras: &Flux3KleinRequestExtras,
    ref_images_rgb: &[(u32, u32, Vec<u8>)],
    target_canvas: Option<(u32, u32)>,
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&Flux3KleinExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
) -> Result<Option<String>> {
    if !extras.prompt_upsampling
        || extras.upscale
        || raw_prompt.trim().is_empty()
        || extras.hidden_states_path.is_some()
    {
        return Ok(None);
    }
    let layout_rows = extras.build_layout_rows();
    if layout_rows.is_empty() && is_finished_layout_caption(raw_prompt) {
        return Ok(None);
    }
    let Some(slot) = expander_slot else {
        tracing::warn!(
            "flux-3-klein prompt_upsampling=true requested but no expander slot was bound; rendering prompt as written"
        );
        return Ok(None);
    };
    let explicit_boxes = (!layout_rows.is_empty()).then_some(layout_rows.as_slice());
    let has_layout_input = explicit_boxes.is_some() || detect_layout_table(raw_prompt).is_some();
    let upsampler_prompt = if ref_images_rgb.is_empty() {
        raw_prompt.to_owned()
    } else if has_layout_input {
        rewrite_flux3_klein_mentions(raw_prompt, &extras.reference_keys, Flux3MentionStyle::PupI2iBbox)
    } else {
        rewrite_flux3_klein_mentions(raw_prompt, &extras.reference_keys, Flux3MentionStyle::PupI2i)
    };
    let plan = build_flux3_pup_plan(
        &upsampler_prompt,
        ref_images_rgb.len(),
        explicit_boxes,
        ref_images_rgb.is_empty().then_some(target_canvas).flatten(),
        &slot.system_prompts,
    );
    let mut pup_images = Vec::with_capacity(ref_images_rgb.len());
    let n_refs = ref_images_rgb.len();
    for (w, h, rgb) in ref_images_rgb {
        let (pw, ph) = match flux3_pup_reference_size(*w, *h, n_refs) {
            Ok(dims) => dims,
            Err(err) => {
                tracing::warn!(
                    "flux-3-klein prompt upsampler image sizing failed ({err}); rendering prompt as written"
                );
                return Ok(None);
            }
        };
        let resized = if pw == *w && ph == *h {
            rgb.clone()
        } else {
            match prepare_edit_frame(rgb, *w, *h, &EditFrame::identity(), pw, ph) {
                Ok(prepared) => prepared.rgb,
                Err(err) => {
                    tracing::warn!(
                        "flux-3-klein prompt upsampler image resize failed ({err}); rendering prompt as written"
                    );
                    return Ok(None);
                }
            }
        };
        match LlmRgbImage::new(pw, ph, resized) {
            Ok(img) => pup_images.push(img),
            Err(err) => {
                tracing::warn!(
                    "flux-3-klein prompt upsampler image prep failed ({err}); rendering prompt as written"
                );
                return Ok(None);
            }
        }
    }
    let exp_cfg = flux3_klein_expander_llm_config(llm_cfg, slot);
    match resolve_flux3_klein_upsampler_caption(
        &exp_cfg,
        llm_cache,
        &plan,
        &pup_images,
        seed,
    ) {
        Ok(Some(expanded)) => Ok(Some(expanded)),
        Ok(None) => {
            tracing::warn!(
                mode = plan.mode.as_str(),
                "flux-3-klein prompt upsampler returned empty caption; rendering prompt as written"
            );
            Ok(None)
        }
        Err(Error::Cancelled) => Err(Error::Cancelled),
        Err(err) => {
            tracing::warn!(
                mode = plan.mode.as_str(),
                "flux-3-klein prompt upsampler failed ({err}); rendering prompt as written"
            );
            Ok(None)
        }
    }
}

/// Execute FLUX.3 Klein end-to-end against an already-constructed [`Flux3KleinPipeline`]
/// (with wired [`flux_3_klein::Flux2Vae`]). Works identically on both CPU and CUDA engines.
///
/// Returns `(images, rewritten_prompt, cancelled, peak_vram_bytes)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_flux3_klein_with_pipeline<W: Write + Send>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut Flux3KleinPipeline,
    params: &GenerationParams,
    extras: &Flux3KleinRequestExtras,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&Flux3KleinExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let cfg = pipeline.transformer().config.clone();
    let expected_dim = cfg.joint_attention_dim;

    // 1. Decode optional reference images & StartFrame upfront so the optional Qwen3.5-9B prompt
    //    upsampler (`i2i` / `i2i_bbox`) sees the exact reference images before text encoding.
    let mut ref_media: Vec<ReferenceMedia> = Vec::with_capacity(
        extras.references.len() + usize::from(extras.init_image.is_some()),
    );
    let mut first_media_dims: Option<(u32, u32)> = None;
    let mut raw_edit_source: Option<qwen_image_2::SourceImage> = None;
    let mut face_ref_images: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    let mut pup_ref_images: Vec<(u32, u32, Vec<u8>)> =
        Vec::with_capacity(extras.references.len() + usize::from(extras.init_image.is_some()));
    if let Some(ref init_src) = extras.init_image {
        let (w, h, rgb) = init_src.decode_rgb()?;
        if first_media_dims.is_none() {
            first_media_dims = Some((w, h));
        }
        if extras.prompt_upsampling && !extras.upscale && expander_slot.is_some() {
            pup_ref_images.push((w, h, rgb.clone()));
        }
        let mut media = ReferenceMedia::image(ReferenceRole::StartFrame, rgb, w, h);
        media.weight = extras.denoise as f32;
        ref_media.push(media);
    }
    for (idx, src) in extras.references.iter().enumerate() {
        let (w, h, rgb) = src.decode_rgb()?;
        if first_media_dims.is_none() {
            first_media_dims = Some((w, h));
        }
        if idx == 0 && extras.has_edit_target && !extras.upscale {
            raw_edit_source = Some(
                qwen_image_2::SourceImage::from_rgb8(w as usize, h as usize, rgb.clone())
                    .map_err(|e| Error::Config(e.to_string()))?,
            );
        }
        if extras.face_identity.is_enabled() {
            face_ref_images.push((w, h, rgb.clone()));
        }
        if extras.prompt_upsampling && !extras.upscale && expander_slot.is_some() {
            pup_ref_images.push((w, h, rgb.clone()));
        }
        ref_media.push(ReferenceMedia::image(ReferenceRole::Subject, rgb, w, h));
    }

    let (effective_w, effective_h) = resolve_flux3_klein_canvas_dimensions(
        params.width,
        params.height,
        extras,
        first_media_dims,
        ref_media.len(),
    )
    .map_err(Error::Config)?;

    // 1b. Optionally expand the prompt via official `flux-3-klein-upsampler` (`prompt_upsampling: true`).
    let base_prompt = resolve_flux3_klein_effective_prompt(&params.prompt, extras);
    let skip_finished_layout =
        extras.build_layout_rows().is_empty() && is_finished_layout_caption(&params.prompt);
    if extras.prompt_upsampling
        && !extras.upscale
        && !params.prompt.trim().is_empty()
        && !skip_finished_layout
        && extras.hidden_states_path.is_none()
        && expander_slot.is_some()
    {
        let _ = send_stage_frame(writer, request_id, "expanding prompt");
    }
    let rewritten_prompt = maybe_expand_flux3_klein_prompt(
        &params.prompt,
        params.seed,
        extras,
        &pup_ref_images,
        Some((effective_w, effective_h)),
        llm_cfg,
        expander_slot,
        llm_cache,
    )?;
    if cancel_flag.load(Ordering::Acquire) {
        return Ok((Vec::new(), rewritten_prompt, true, 0));
    }
    let effective_prompt = rewritten_prompt
        .as_deref()
        .unwrap_or(base_prompt.as_str());

    // 2. Extract positive (and optional negative for base CFG) Qwen3-VL-4B conditioning.
    let pos_hs = prepare_flux3_klein_conditioning_cached(
        effective_prompt,
        expected_dim,
        llm_cfg,
        llm_cache,
        extras.hidden_states_path.as_deref(),
    )?;
    let use_cfg = !cfg.flow_map && params.guidance_scale > 1.0;
    let neg_hs = if use_cfg {
        Some(prepare_flux3_klein_conditioning_cached(
            &params.negative_prompt,
            expected_dim,
            llm_cfg,
            llm_cache,
            extras.negative_hidden_states_path.as_deref(),
        )?)
    } else {
        None
    };

    let task = if extras.upscale {
        TaskKind::Upscale
    } else if !extras.references.is_empty() || extras.init_image.is_some() {
        TaskKind::ImageEdit
    } else {
        TaskKind::TextToImage
    };

    let io_ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024)?;
    let pos_t = {
        let mut t = io_ctx.alloc_persistent([pos_hs.seq_len, expected_dim], DType::Bf16)?;
        io_ctx.upload_bf16_into(&mut t, &pos_hs.hidden_states_bf16)?;
        t
    };
    let neg_t = match neg_hs {
        Some(ref hs) => {
            let mut t = io_ctx.alloc_persistent([hs.seq_len, expected_dim], DType::Bf16)?;
            io_ctx.upload_bf16_into(&mut t, &hs.hidden_states_bf16)?;
            Some(t)
        }
        None => None,
    };

    let num_images = params.num_images.max(1);
    let steps_per_img = params.steps.max(1) as u64;
    let total_steps_all = steps_per_img * u64::from(num_images);
    let mut images = Vec::with_capacity(num_images as usize);
    let mut peak_vram_bytes = 0u64;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let mut gen_req = GenerateRequest::text_to_image(
            effective_w,
            effective_h,
            params.steps.max(1),
        );
        gen_req.task = task;
        gen_req.prompt = Some(effective_prompt.to_owned());
        gen_req.neg_prompt = (!params.negative_prompt.is_empty())
            .then(|| params.negative_prompt.clone());
        gen_req.guidance = params.guidance_scale;
        gen_req.seed = img_seed;
        gen_req.turbo = params.turbo || cfg.flow_map;
        gen_req.references = ref_media.clone();
        gen_req.prompt_embeds = Some(pos_t.clone());
        gen_req.neg_prompt_embeds = neg_t.clone();
        gen_req.quant_policy = QuantPolicy::auto();
        gen_req.attn_policy = crate::resolve_image_attention_policy(
            extras.profile,
            extras.attention_backend,
            engine.arch(),
        )?;

        let mut cbs = IpcStepCallbacks::new(
            request_id,
            "denoising",
            u64::from(img_idx) * steps_per_img,
            Some(total_steps_all),
            Arc::clone(&cancel_flag),
            writer,
        );
        let gen_res = pipeline.generate(&gen_req, &mut cbs);
        if let Some(io_err) = cbs.take_io_error() {
            return Err(Error::Io(io_err));
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
        }
        let out = gen_res?;
        peak_vram_bytes = peak_vram_bytes.max(out.telemetry.scratch_high_water_bytes as u64);
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }

        let decode_t0 = Instant::now();
        let img = out.images.first().ok_or_else(|| {
            Error::Config(
                "Flux3KleinPipeline returned no decoded image (missing AutoencoderKLFlux2 VAE)"
                    .into(),
            )
        })?;
        let shape = img.shape();
        if shape.len() != 3 || shape[2] != 4 || img.dtype() != DType::U8 {
            return Err(Error::Config(format!(
                "FLUX.3 Klein decoded tensor expected [H, W, 4] U8, got shape={shape:?} dtype={}",
                img.dtype()
            )));
        }
        let rgba = io_ctx.to_host_bytes(img)?;
        let out_h = shape[0] as u32;
        let out_w = shape[1] as u32;
        let rgba = maybe_preserve_edit_rgba8(
            raw_edit_source.as_ref(),
            rgba,
            out_w,
            out_h,
            "flux-3-klein",
        )?;
        let rgba = apply_image_face_identity_post_pass_rgba8(
            extras.face_identity,
            rgba,
            out_w,
            out_h,
            &face_ref_images,
            face_identity_bindings,
            Some(Arc::clone(&engine)),
            "flux-3-klein",
        )?;
        let encoded = encode_rgba_with_format(&rgba, out_w, out_h, extras.output_format)?;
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
            width: out_w,
            height: out_h,
            seed: img_seed,
        });
    }

    Ok((images, rewritten_prompt, false, peak_vram_bytes))
}

/// Build the exact [`WarmRunnerKey`] for FLUX.3 Klein (`Flux3KleinPipeline` + `Flux2Vae`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_flux3_klein_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Flux3Klein,
        device,
        vram_budget_bytes,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
}

/// Resident GPU runner for `ModelFamily::Flux3Klein` cached across warm invokes.
///
/// Field declaration order is safety-critical: `pipeline` (which owns `cached_ctx`) drops BEFORE
/// `engine`.
#[cfg(feature = "cuda")]
pub(crate) struct WarmFlux3KleinRunner {
    pipeline: Flux3KleinPipeline,
    active_adapters: Vec<WarmAdapterKey>,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl WarmFlux3KleinRunner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.pipeline.clear_cached_ctx();
        self.pipeline.detach_shared_vae();
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(&self.engine)];
        if let Some(vae_engine) = self.pipeline.vae_engine() {
            out.push(Arc::clone(vae_engine));
        }
        out
    }
}

/// Live CUDA GPU execution for `ModelFamily::Flux3Klein`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_flux3_klein_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    primary_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
    warm_cache: &ConstructionWarmCache,
    shared_flux2_vae: &SharedFlux2VaeCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &Flux3KleinRequestExtras,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&Flux3KleinExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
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
                "FLUX.3 Klein checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                    .into(),
            )
        })?;

    let quant_policy = QuantPolicy::auto();
    let requested_adapters = crate::lora_slots::transformer_adapter_keys(lora_slots);
    let vae_key = SharedVaeKey::from_flux2_vae_checkpoint(device, &vae_source);
    let vae_warm_tag = vae_key.warm_key_tag();
    let warm_key = build_flux3_klein_warm_key(
        device,
        vram_budget_bytes,
        &primary_checkpoint.id().sha256,
        &vae_warm_tag,
        quant_policy.clone(),
    );

    let get_or_load_shared_vae = || -> Result<SharedFlux2VaeEntry> {
        let (shared_vae, vae_hit) = shared_flux2_vae.get_or_try_insert_with(
            vae_key.clone(),
            || -> Result<SharedFlux2VaeEntry> {
                let vae_engine = Engine::cuda(
                    EngineConfig::new()
                        .with_device(device)
                        .with_sidecar_path(sidecar_path),
                )?;
                let vae =
                    Flux2Vae::from_checkpoint(Arc::clone(&vae_engine), Arc::clone(&vae_source))?;
                Ok(SharedFlux2VaeEntry {
                    vae: Arc::new(vae),
                    engine: vae_engine,
                })
            },
        )?;
        if vae_hit {
            tracing::info!(
                vae_weights_fp = %vae_key.weights_fingerprint,
                vae_config_fp = %vae_key.config_fingerprint,
                "FLUX.3 Klein reused shared Flux2Vae by weight+config fingerprint (0s reload)"
            );
        }
        Ok(shared_vae)
    };

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::Flux3Klein(mut runner)) => {
            if !runner.pipeline.has_vae() {
                let shared_vae = get_or_load_shared_vae()?;
                runner
                    .pipeline
                    .set_shared_vae(shared_vae.vae, shared_vae.engine);
            }
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let lora_set =
                    crate::lora_slots::load_transformer_lora_set("FLUX.3 Klein", lora_slots)?;
                runner.pipeline.set_loras(lora_set);
                runner.active_adapters = requested_adapters.clone();
                tracing::info!(
                    lora_slots = lora_slots.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "FLUX.3 Klein hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }
            *runner
        }
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;

            let dit_comp = primary_checkpoint
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = Flux3KleinConfig::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&primary_checkpoint),
                "transformer",
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = Flux3Transformer2DModel::load(dit_cfg, &dit_loader)?;
            let lora_set =
                crate::lora_slots::load_transformer_lora_set("FLUX.3 Klein", lora_slots)?;

            let shared_vae = get_or_load_shared_vae()?;

            // Leave `start_denoise_override` unset so each request's `StartFrame` `ReferenceMedia.weight`
            // supplies its exact `extras.denoise` without leaking across cached invocations.
            let pipeline = Flux3KleinPipeline::new(Arc::clone(&engine), transformer, true)
                .with_shared_vae(shared_vae.vae, shared_vae.engine)
                .with_loras(lora_set);
            WarmFlux3KleinRunner {
                pipeline,
                active_adapters: requested_adapters,
                engine,
            }
        }
    };

    // Register the active engine while held out of `warm_cache` so `ensure_vram_for_llm_load` and
    // `LlmClientCheckout::drop` account for its live VRAM across `cozy-llama` calls.
    let _incoming_engine_guard =
        llm_cache.map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&warm.engine)));

    let res = execute_flux3_klein_with_pipeline(
        request_id,
        Arc::clone(&warm.engine),
        &mut warm.pipeline,
        params,
        extras,
        face_identity_bindings,
        llm_cfg,
        expander_slot,
        llm_cache,
        cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::Flux3Klein(Box::new(warm)));
    }
    res
}

#[cfg(test)]
mod tests {
    use flux_3_klein::{FLUX3_TEXT_LAYERS, Flux2Vae, Flux3KleinConfig, Flux3Transformer2DModel};
    use platform::ipc::LocalListener;
    use sdxl::vae::{VaeConfig, VaeDecoder, VaeEncoder};
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};
    use strassen::weights::WeightLoader;

    use super::*;

    #[test]
    fn flux3_klein_request_validation_cozy_llama_and_real_cpu_pipeline() {
        let extras = Flux3KleinRequestExtras::from_payload(
            &json!({"denoise": 0.75, "output_format": "webp"}),
            "upscale",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(extras.upscale);
        assert_eq!(extras.denoise, 0.75);
        assert_eq!(extras.output_format, ImageFormat::Webp);

        // Refuse > 10 references loudly.
        let eleven: Vec<Value> = (0..11).map(|i| json!(format!("img-{i}.png"))).collect();
        assert!(
            Flux3KleinRequestExtras::from_payload(
                &json!({"references": eleven}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );

        // End-to-end tiny CPU Flux3KleinPipeline + Flux2Vae + mock cozy-llama!
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("flux3-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            32,
            8,
            vec![1; 8],
            FLUX3_TEXT_LAYERS.to_vec(),
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };

        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = Flux3KleinConfig {
            dim: 32,
            num_heads: 2,
            head_dim: 16,
            mlp_ratio: 2.0,
            in_channels: 16,
            cond_in_channels: 16,
            out_channels: 16,
            joint_attention_dim: 32,
            timestep_channels: 16,
            num_mode_blocks: 1,
            num_single_blocks: 1,
            eps: 1e-6,
            rope_theta: 2000.0,
            axes_dims_rope: [4, 4, 4, 4],
            flow_map: true,
        };
        let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 41);
        let transformer = Flux3Transformer2DModel::load(dit_cfg, &dit_loader).unwrap();

        let vae_cfg = VaeConfig {
            latent_channels: 4,
            block_out_channels: vec![8, 8],
            layers_per_block: 1,
            norm_num_groups: 4,
            has_batch_norm: false,
            ..VaeConfig::flux2()
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 43);
        let enc = VaeEncoder::load(vae_cfg.clone(), &vae_loader).unwrap();
        let dec = VaeDecoder::load(vae_cfg.clone(), &vae_loader).unwrap();
        let vae = Flux2Vae::new(vae_cfg, Some(enc), Some(dec), None, None).unwrap();

        let mut pipeline = Flux3KleinPipeline::new(Arc::clone(&engine), transformer, false)
            .with_vae(vae);
        let params = GenerationParams {
            prompt: "brushed brass compass".into(),
            negative_prompt: String::new(),
            width: 8,
            height: 8,
            steps: 2,
            guidance_scale: 1.0,
            seed: 7,
            num_images: 1,
            turbo: true,
            aspect_ratio: None,
        };
        let mut sink = Vec::new();
        let (images, rewritten, cancelled, _peak) = execute_flux3_klein_with_pipeline(
            "req-flux3-1",
            engine,
            &mut pipeline,
            &params,
            &Flux3KleinRequestExtras::default(),
            &FaceIdentityBindings::default(),
            &llm_cfg,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        srv.join().unwrap();

        assert!(rewritten.is_none());

        assert!(!cancelled);
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].width, images[0].height), (8, 8));
        assert_eq!(&images[0].png_bytes[..4], b"RIFF");
        assert_eq!(&images[0].png_bytes[8..12], b"WEBP");

        // Refuses silent fallback when no cozy-llama socket or precomputed file is set.
        assert!(
            prepare_flux3_klein_conditioning_cached(
                "missing llm",
                32,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn flux3_klein_megapixels_and_single_reference_aspect_ratio_preservation() {
        // 1. Single reference with omitted aspect_ratio/width/height/megapixels preserves its
        //    aspect ratio with a 1.0 MP minimum floor (`512x512` -> `1024x1024`, `1280x720` ->
        //    `1376x768`), while >= 1 MP references keep native dimensions via `reference_canvas`.
        let extras = Flux3KleinRequestExtras::from_payload(
            &json!({"references": ["img0.png"]}),
            "generate_turbo",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(!extras.explicit_dimensions);
        assert_eq!(extras.megapixels, None);
        assert_eq!(
            resolve_flux3_klein_canvas_dimensions(1024, 1024, &extras, Some((512, 512)), 1)
                .unwrap(),
            (1024, 1024)
        );
        assert_eq!(
            resolve_flux3_klein_canvas_dimensions(1024, 1024, &extras, Some((1280, 720)), 1)
                .unwrap(),
            (1376, 768)
        );
        assert_eq!(
            resolve_flux3_klein_canvas_dimensions(1024, 1024, &extras, Some((1920, 1080)), 1)
                .unwrap(),
            (1920, 1088)
        );
        // Oversized single reference (> 4 MiP) is fitted down while preserving aspect ratio on 16px grid.
        let (w_big, h_big) =
            resolve_flux3_klein_canvas_dimensions(1024, 1024, &extras, Some((4000, 2000)), 1)
                .unwrap();
        assert!(w_big > h_big);
        assert_eq!(w_big % 16, 0);
        assert_eq!(h_big % 16, 0);
        assert!(u64::from(w_big) * u64::from(h_big) <= 4 * 1024 * 1024);

        // 2. `upscale` entrypoint defaults `megapixels = 4` and preserves input aspect ratio at 4 MP.
        let up = Flux3KleinRequestExtras::from_payload(
            &json!({"image": "lowres.png"}),
            "upscale",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(up.upscale);
        assert_eq!(up.megapixels, Some(4.0));
        let (up_w, up_h) =
            resolve_flux3_klein_canvas_dimensions(2048, 2048, &up, Some((800, 400)), 1).unwrap();
        assert!(up_w > up_h);
        assert_eq!(up_w % 32, 0);
        assert_eq!(up_h % 32, 0);
        assert!(u64::from(up_w) * u64::from(up_h) >= 3_500_000);

        // 3. Multi-reference edit with omitted `megapixels` defaults to 4 MP preserving ref0 aspect.
        let multi = Flux3KleinRequestExtras::from_payload(
            &json!({"references": ["img0.png", "img1.png"]}),
            "generate_turbo",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(!multi.explicit_dimensions);
        assert_eq!(multi.megapixels, None);
        assert_eq!(
            resolve_flux3_klein_canvas_dimensions(2048, 2048, &multi, Some((1280, 720)), 2)
                .unwrap(),
            (2720, 1536)
        );

        // 4. Explicit `width`/`height` or `aspect_ratio` overrides reference sizing.
        let explicit = Flux3KleinRequestExtras::from_payload(
            &json!({"references": ["img0.png"], "aspect_ratio": "1:1"}),
            "generate_turbo",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(explicit.explicit_dimensions);
        assert_eq!(
            resolve_flux3_klein_canvas_dimensions(2048, 2048, &explicit, Some((1280, 720)), 1)
                .unwrap(),
            (2048, 2048)
        );
    }

    #[test]
    fn flux3_klein_prompt_upsampling_parsing_and_four_mode_planner() {
        let def = Flux3KleinRequestExtras::from_payload(&json!({}), "generate", &BTreeMap::new())
            .unwrap();
        assert!(!def.prompt_upsampling);
        let null_val = Flux3KleinRequestExtras::from_payload(
            &json!({"prompt_upsampling": null}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(!null_val.prompt_upsampling);
        let off = Flux3KleinRequestExtras::from_payload(
            &json!({"prompt_upsampling": false}),
            "image",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(!off.prompt_upsampling);
        let on = Flux3KleinRequestExtras::from_payload(
            &json!({"prompt_upsampling": true}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(on.prompt_upsampling);
        // Non-boolean and upscale + prompt_upsampling: true must still be refused.
        assert!(
            Flux3KleinRequestExtras::from_payload(
                &json!({"prompt_upsampling": 1}),
                "generate",
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            Flux3KleinRequestExtras::from_payload(
                &json!({"prompt_upsampling": true}),
                "upscale",
                &BTreeMap::new(),
            )
            .is_err()
        );

        // Verify all 4 verbatim upstream modes (t2i, i2i, t2i_bbox, i2i_bbox), TARGET CANVAS,
        // ordinal / ref_image_N mention rewriting, and Qwen3.5 non-thinking suffix.
        let sys = Flux3PupSystemPrompts::canonical();
        let t2i = build_flux3_pup_plan(
            "A man walking with his dog",
            0,
            None,
            Some((1920, 1080)),
            &sys,
        );
        assert_eq!(t2i.mode, flux_3_klein::Flux3PupMode::T2i);
        assert!(t2i.chat_prompt.contains("TARGET CANVAS: 16:9\nA man walking with his dog"));
        assert!(t2i.chat_prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert_eq!(t2i.mode.presence_penalty(), 1.5);

        let keys = vec!["hero".to_owned(), "hat".to_owned()];
        let i2i_text = rewrite_flux3_klein_mentions(
            "Put <hat> on <edit:hero>",
            &keys,
            Flux3MentionStyle::PupI2i,
        );
        assert_eq!(i2i_text, "Put the second image on the first image");
        let i2i = build_flux3_pup_plan(&i2i_text, 2, None, None, &sys);
        assert_eq!(i2i.mode, flux_3_klein::Flux3PupMode::I2i);
        assert!(i2i.chat_prompt.contains("<__media__><__media__>Reference images follow in order"));
        assert_eq!(i2i.mode.presence_penalty(), 0.0);

        let i2i_bbox_text = rewrite_flux3_klein_mentions(
            "Put <hat> on <edit:hero>",
            &keys,
            Flux3MentionStyle::PupI2iBbox,
        );
        assert_eq!(i2i_bbox_text, "Put ref_image_1 on ref_image_0");
        let parsed_boxes = flux_3_klein::parse_flux3_pup_boxes(&json!([
            {"id": "balloon_1", "bbox": [0.1, 0.2, 0.5, 0.6], "desc": "red balloon"}
        ]))
        .unwrap();
        let t2i_bbox = build_flux3_pup_plan("party scene", 0, Some(&parsed_boxes), Some((1024, 1024)), &sys);
        assert_eq!(t2i_bbox.mode, flux_3_klein::Flux3PupMode::T2iBbox);
        assert!(t2i_bbox.chat_prompt.contains("TARGET CANVAS: 1:1\nORIGINAL PROMPT:\nparty scene"));
        assert!(t2i_bbox.chat_prompt.contains("LOCKED BOUNDING-BOX ANNOTATIONS"));

        let i2i_bbox = build_flux3_pup_plan(&i2i_bbox_text, 2, Some(&parsed_boxes), None, &sys);
        assert_eq!(i2i_bbox.mode, flux_3_klein::Flux3PupMode::I2iBbox);
        assert!(
            i2i_bbox
                .chat_prompt
                .contains("Reference images follow in attachment order: ref_image_0")
        );
    }

    #[test]
    fn flux3_klein_rewrites_mentions_and_edit_tokens_after_edit_promotion() {
        let payload = json!({
            "prompt": {
                "text": "Place <hat> on <edit:hero> in the park",
                "references": [
                    {"key": "hat", "type": "image", "file": {"path": "/tmp/hat.png"}, "role": "reference"},
                    {"key": "hero", "type": "image", "file": {"path": "/tmp/hero.png"}, "role": "edit"}
                ]
            }
        });
        let extras =
            Flux3KleinRequestExtras::from_payload(&payload, "generate", &BTreeMap::new()).unwrap();
        assert!(extras.has_edit_target);
        assert_eq!(
            extras.reference_keys,
            vec!["hero".to_owned(), "hat".to_owned()]
        );
        assert_eq!(
            resolve_flux3_klein_effective_prompt("Place <hat> on <edit:hero> in the park", &extras),
            "Place image 2 on image 1 in the park"
        );
    }

    #[test]
    fn flux3_klein_wires_boxes_regions_prompt_drafting_and_layout_reconciliation() {
        // 1. T2I `regions` with and without rendered `text` emit `bbox` rows on the 0..=1000 canvas.
        let t2i_payload = json!({
            "prompt": "A minimalist poster",
            "regions": [
                {"box": [0.1, 0.2, 0.9, 0.4], "prompt": "bold sans-serif headline", "text": "OPEN"},
                {"box": [0.25, 0.5, 0.75, 0.9], "prompt": "ceramic vase"}
            ],
            "prompt_drafting": false
        });
        let t2i = Flux3KleinRequestExtras::from_payload(&t2i_payload, "generate", &BTreeMap::new())
            .unwrap();
        assert!(!t2i.prompt_drafting);
        assert_eq!(t2i.regions.len(), 2);
        let eff_t2i = resolve_flux3_klein_effective_prompt("A minimalist poster", &t2i);
        let (cap, rows) = detect_layout_table(&eff_t2i).expect("must emit valid layout table");
        assert_eq!(cap, "A minimalist poster");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["id"], "obj_1");
        assert_eq!(rows[0]["bbox"], json!([200, 100, 400, 900]));
        assert_eq!(rows[0]["desc"], "bold sans-serif headline \"OPEN\"");
        assert_eq!(rows[1]["id"], "obj_2");
        assert_eq!(rows[1]["bbox"], json!([500, 250, 900, 750]));
        assert_eq!(rows[1]["desc"], "ceramic vase");

        // 2. Placed reference via `boxes` + new `regions` in edit mode emit `from`/`src_bbox`/`tgt_bbox`
        //    rows and keep default canvas instead of snapping to the placed element's dimensions.
        let edit_payload = json!({
            "prompt": {
                "text": "Place <mug> on the table with a title",
                "references": [
                    {"key": "mug", "type": "image", "file": {"path": "/tmp/mug.png"}}
                ]
            },
            "boxes": {
                "mug": [0.1, 0.3, 0.4, 0.8]
            },
            "regions": [
                {"box": [0.5, 0.1, 0.9, 0.3], "prompt": "neon sign", "text": "CAFE"}
            ]
        });
        let edit =
            Flux3KleinRequestExtras::from_payload(&edit_payload, "generate_turbo", &BTreeMap::new())
                .unwrap();
        assert!(edit.prompt_drafting);
        assert!(edit.has_placed_references());
        assert_eq!(
            resolve_flux3_klein_canvas_dimensions(1024, 1024, &edit, Some((1920, 1080)), 1)
                .unwrap(),
            (1024, 1024),
            "placed reference elements must not override the output canvas size"
        );
        let eff_edit =
            resolve_flux3_klein_effective_prompt("Place <mug> on the table with a title", &edit);
        let (edit_cap, edit_rows) =
            detect_layout_table(&eff_edit).expect("edit layout table must parse");
        assert_eq!(edit_cap, "Place <ref_image_0> on the table with a title");
        assert_eq!(edit_rows.len(), 2);
        assert_eq!(edit_rows[0]["id"], "obj_1");
        assert_eq!(edit_rows[0]["from"], "ref_image_0");
        assert!(edit_rows[0]["src_bbox"].is_null());
        assert_eq!(edit_rows[0]["tgt_bbox"], json!([300, 100, 800, 400]));
        assert_eq!(edit_rows[1]["id"], "obj_2");
        assert_eq!(edit_rows[1]["from"], "target");
        assert!(edit_rows[1]["src_bbox"].is_null());
        assert_eq!(edit_rows[1]["tgt_bbox"], json!([100, 500, 300, 900]));
        assert_eq!(edit_rows[1]["desc"], "neon sign \"CAFE\"");

        // 3. Reconciles locked `regions` over a prompt that already contains a layout table.
        let pre_table_prompt =
            r#"A poster with <item_a> [{"id":"item_a","bbox":[200,100,400,900],"desc":"updated desc"}]"#;
        let single_region = Flux3KleinRequestExtras::from_payload(
            &json!({"regions": [{"box": [0.1, 0.2, 0.9, 0.4], "prompt": "headline"}]}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        let reconciled = resolve_flux3_klein_effective_prompt(pre_table_prompt, &single_region);
        let (rec_cap, rec_rows) = detect_layout_table(&reconciled).expect("reconciled table");
        assert!(rec_cap.contains("<obj_1>"));
        assert_eq!(rec_rows.len(), 1);
        assert_eq!(rec_rows[0]["id"], "obj_1");
        assert_eq!(rec_rows[0]["desc"], "updated desc");

        // 4. Rejects unknown box key, degenerate zero-area box, and non-bool prompt_drafting.
        assert!(
            Flux3KleinRequestExtras::from_payload(
                &json!({"boxes": {"ghost": [0.1, 0.1, 0.5, 0.5]}}),
                "generate",
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            Flux3KleinRequestExtras::from_payload(
                &json!({"regions": [{"box": [0.5, 0.2, 0.5, 0.8], "prompt": "flat"}]}),
                "generate",
                &BTreeMap::new(),
            )
            .is_err()
        );
        // Sub-grid box collapsing to `[0, 0, 0, 0]` on the 0..=1000 canvas must be rejected.
        assert!(
            Flux3KleinRequestExtras::from_payload(
                &json!({"regions": [{"box": [0.0, 0.0, 0.0004, 0.0004], "prompt": "subgrid"}]}),
                "generate",
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            Flux3KleinRequestExtras::from_payload(
                &json!({"prompt_drafting": "yes"}),
                "generate",
                &BTreeMap::new(),
            )
            .is_err()
        );
    }
}
