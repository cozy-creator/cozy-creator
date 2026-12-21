//! Thin `ModelPlugin` and warm `ModelSession` adapter for **MOSS-Image** (`_/moss-image`:
//! `generate`, `image`, `text_to_image`, `edit`, `control` with 5 ControlNets,
//! `image_to_image`, `upscale`, `edit_lora`, and LoRA/DoRA hot-swap), delegating planning,
//! residency, CUDA graph capture, and execution directly to `strassen::author` +
//! `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use cozy_model_catalog::models::moss_image::{
    ControlInput, ControlInputFields, EditInput, EditInputFields, GenerateInput,
    GenerateInputFields, ImageInput, ImageInputFields, ImageToImageInput, ImageToImageInputFields,
    SPEC as MOSS_IMAGE_SPEC, TextToImageInput, TextToImageInputFields, UpscaleInput,
    UpscaleInputFields,
};
use cozy_plugin_spec::{
    ImageArtifact, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{
    AttentionBackend, InferenceProfile, LoraDelta, LoraSet, QuantPolicy, QuantPreference,
};
use strassen::author::{
    AuthorError, MemoryWeightResolver, compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::ctx::StepCtx;
use strassen::diffusion::{
    CfgArgs, TimestepSchedule, cfg_blend_slice_f32, f32_to_bf16_bits,
    truncate_schedule_for_denoise,
};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, ExecOutput, HardwareBudget, LiveBackendConfig,
    OomStepDownRunner, OpGraph, PlanError, PlanLadder, ResidencyMode, StepDownAttempt,
    StepDownOutcome, StepDownReceipt, ValId, WeightByteSource, WeightEncoding,
};
use strassen::kernels::QuantLane;
use strassen::{DType, DenoiseGeometry, Error};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::fixture::noise_start_latent_bf16;
use strassen_components::vae::{
    SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle, VaeTileConfig,
};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::resolve_inherited_canvas_aspect;
use strassen_media::fit::SizeRule;
use strassen_media::resize::{RoundingMode, downsample_rgb8_max_pixels, resize_cover_crop_rgb8};
use strassen_model::media::{parse_role_is_edit, probe_staged_image_dims};
use strassen_model::prepare::{
    bounded_steps, denoise_strength, image_guidance, parse_aspect_or_square, take_wire_field,
};
use strassen_model::vram::resolve_image_vae;
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin,
    PrepareMeta, PreparedInvocation, Result, RunCtx, TextEncodeRequest, TextEncodeRgbImage,
    VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots,
    decode_staged_image_rgb, emit_rgba8_image,
};
use tensorfs::format::{Body, Dtype as CozyDtype};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::model::{
    MossEndpoint, MossRefKv, MossStepSpec, MossVae, derive_manifest_from_author_forward,
    encode_moss_rope_tables_f32, moss_gaussian_latent_bf16, moss_joint_positions_with_offset,
    moss_reference_positions, moss_text_positions_with_offset, moss_timestep_sinusoidal_bytes,
    one_f32_bytes, prepare_moss_control_rgb, prepare_moss_reference_rgb, record_moss_ref_kv_graph,
    record_moss_step_graph, record_moss_text_projection_graph, synthetic_tensor_values,
};
use crate::{
    LayoutRegion, MOSS_CONTROL_DEFAULT_GUIDANCE, MOSS_CONTROL_DEFAULT_STEPS,
    MOSS_CONTROL_NEGATIVE, MOSS_CONTROL_VISION_MAX_PIXELS, MOSS_DEFAULT_GUIDANCE,
    MOSS_DEFAULT_STEPS, MOSS_EDIT_DEFAULT_GUIDANCE, MOSS_EDIT_DEFAULT_MEGAPIXELS,
    MOSS_EDIT_DEFAULT_STEPS, MOSS_MAX_REFERENCES, MOSS_MAX_STEPS, MOSS_MAX_TEXT_TOKENS,
    MOSS_PATCH_PX, MOSS_REFERENCE_EDGE, MossImageConfig, MossSnappedSampler, compile_layout_prompt,
    resolve_moss_edit_dimensions,
};

/// Canonical MOSS-Image upscale prompt (`packages/moss-image/moss_image/__init__.py:334`).
pub const MOSS_UPSCALE_PROMPT: &str = "a high quality, highly detailed, sharp picture";
/// Default denoise strength for MOSS-Image `upscale`.
pub const MOSS_DEFAULT_UPSCALE_DENOISE: f64 = 0.4;
/// Default strength for MOSS-Image `image_to_image`.
pub const MOSS_DEFAULT_I2I_STRENGTH: f64 = 0.75;

const MOSS_MIN_SIDE: u32 = 64;
const MOSS_MAX_SIDE: u32 = 4096;

// Keep the public type names tied to the catalog contracts.
pub type MossGenerateInputs = GenerateInput;
pub type MossEditInputs = EditInput;

// ============================================================================
// Control Kinds, Qwen3.5 Text Encode Builder & Normalized Request
// ============================================================================

/// Supported MOSS-Image control map kinds (`moss-image.json` `control[].kind` + `mask`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MossControlKind {
    Canny,
    Depth,
    Lineart,
    Pose,
    Sketch,
    Mask,
}

impl MossControlKind {
    pub fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "canny" => Ok(Self::Canny),
            "depth" => Ok(Self::Depth),
            "lineart" => Ok(Self::Lineart),
            "pose" => Ok(Self::Pose),
            "sketch" | "scribble" => Ok(Self::Sketch),
            "mask" | "plate_mask" => Ok(Self::Mask),
            other => Err(format!(
                "unsupported MOSS-Image control kind {other:?} (expected canny, depth, lineart, pose, sketch, or mask)"
            )),
        }
    }

    /// Canonical LoRA slot name leaf for this control kind.
    pub const fn slot_leaf(self) -> &'static str {
        match self {
            Self::Canny => "canny",
            Self::Depth => "depth",
            Self::Lineart => "lineart",
            Self::Pose => "pose",
            Self::Sketch => "sketch",
            Self::Mask => "mask",
        }
    }
}

/// Build the canonical Qwen3.5-9B `FinalNorm` [`TextEncodeRequest`] for MOSS-Image with optional
/// inline control pictures (`Picture {idx}: <__media__>` ahead of the prompt inside the user turn),
/// matching `LlmHiddenStateQuery::moss_image_qwen35_with_pictures` 100%.
pub fn moss_image_text_encode_request(
    prompt: &str,
    images: Vec<TextEncodeRgbImage>,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mut heads = String::new();
    for idx in 1..=images.len() {
        heads.push_str(&format!("Picture {idx}: <__media__>"));
    }
    let clean_prompt = if images.is_empty() {
        prompt.to_owned()
    } else {
        prompt.replace("<__media__>", "")
    };
    let formatted = format!(
        "<|im_start|>user\n{heads}{clean_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    let mut req = TextEncodeRequest::new(formatted, MOSS_MAX_TEXT_TOKENS)
        .with_concat_layers(true)
        .with_hf_hidden_state_index(false)
        .with_chat_template_tokens(false, true)
        .with_images(images);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

#[derive(Debug, Clone)]
struct PreparedReference {
    media: StagedMedia,
    is_edit: bool,
}

#[derive(Debug, Clone)]
struct PreparedControl {
    kind: MossControlKind,
    media: StagedMedia,
    strength: f32,
}

#[derive(Debug, Clone)]
struct NormalizedMossRequest {
    entrypoint: String,
    prompt_text: String,
    negative_prompt: String,
    width: u32,
    height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    explicit_dimensions: bool,
    steps: usize,
    guidance_scale: f32,
    seed: u64,
    num_images: u32,
    turbo: bool,
    upscale: bool,
    denoise: f64,
    has_edit_target: bool,
    references: Vec<PreparedReference>,
    controls: Vec<PreparedControl>,
    init_image: Option<StagedMedia>,
    regions: Vec<LayoutRegion>,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

impl NormalizedMossRequest {
    #[inline]
    fn is_control(&self) -> bool {
        !self.controls.is_empty()
    }

    #[inline]
    fn is_edit(&self) -> bool {
        !self.references.is_empty() && self.controls.is_empty()
    }

    fn resolved_endpoint(&self) -> MossEndpoint {
        if self.upscale {
            MossEndpoint::Upscale
        } else if self.is_control() {
            MossEndpoint::Control
        } else if !self.references.is_empty() {
            MossEndpoint::Edit
        } else if self.init_image.is_some() {
            MossEndpoint::ImageToImage
        } else {
            MossEndpoint::TextToImage
        }
    }

    fn effective_prompt(&self) -> String {
        if self.upscale && self.prompt_text.trim().is_empty() {
            MOSS_UPSCALE_PROMPT.to_owned()
        } else {
            self.prompt_text.clone()
        }
    }

    fn effective_negative_prompt(&self) -> &str {
        if self.is_control() && self.negative_prompt.trim().is_empty() {
            MOSS_CONTROL_NEGATIVE
        } else {
            &self.negative_prompt
        }
    }

    fn resolve_effective_dimensions(
        &self,
        first_ref_dims: Option<(u32, u32)>,
        first_ctrl_dims: Option<(u32, u32)>,
        init_dims: Option<(u32, u32)>,
    ) -> Result<(u32, u32)> {
        if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            self.explicit_dimensions,
            self.has_edit_target,
            None,
            first_ref_dims,
        ) {
            return Ok(resolve_moss_edit_dimensions(fw, fh, self.megapixels)?);
        }
        if let Some((cw, ch)) = resolve_inherited_canvas_aspect(
            self.explicit_dimensions,
            self.is_control(),
            None,
            first_ctrl_dims,
        ) {
            return Ok(resolve_moss_edit_dimensions(cw, ch, self.megapixels)?);
        }
        if let Some((iw, ih)) = resolve_inherited_canvas_aspect(
            self.explicit_dimensions,
            init_dims.is_some(),
            None,
            init_dims,
        ) {
            let target_mp = Some(self.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS));
            return Ok(resolve_moss_edit_dimensions(iw, ih, target_mp)?);
        }
        if !self.explicit_dimensions
            && let Some(mp) = self.megapixels
        {
            return Ok(resolve_moss_edit_dimensions(self.width, self.height, Some(mp))?);
        }
        Ok((self.width, self.height))
    }

    fn companion_lora_activations(&self) -> BTreeMap<String, f32> {
        let mut out = BTreeMap::new();
        if self.is_control() {
            for ctrl in &self.controls {
                if ctrl.kind != MossControlKind::Mask && ctrl.strength > 0.0 {
                    out.entry(ctrl.kind.slot_leaf().to_owned())
                        .or_insert(ctrl.strength);
                }
            }
        } else if self.is_edit() {
            out.insert("edit_lora".to_owned(), 1.0);
        }
        out
    }
}

fn parse_direct_references_and_controls(
    raw: Vec<Value>,
) -> Result<(Vec<PreparedReference>, Vec<PreparedControl>)> {
    if raw.len() > MOSS_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "MOSS-Image supports at most {MOSS_MAX_REFERENCES} reference images (got {})",
            raw.len()
        )));
    }
    let mut refs = Vec::new();
    let mut ctrls = Vec::new();
    let mut edit_idx: Option<usize> = None;

    for (i, item) in raw.into_iter().enumerate() {
        let field = format!("references[{i}]");
        match item {
            Value::Object(mut obj) => {
                let role_str = match obj.remove("role") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => Some(s),
                    Some(_) => {
                        return Err(ModelError::InvalidInput(format!(
                            "`{field}.role` must be a string"
                        )));
                    }
                };
                if let Some(ref rs) = role_str
                    && let Ok(ctrl_kind) = MossControlKind::parse(rs)
                {
                    let img_val = obj
                        .remove("file")
                        .or_else(|| obj.remove("image"))
                        .filter(|v| !v.is_null())
                        .unwrap_or(Value::Object(obj));
                    let media = StagedMedia::from_wire_value(&field, img_val)?;
                    ctrls.push(PreparedControl {
                        kind: ctrl_kind,
                        media,
                        strength: 1.0,
                    });
                    continue;
                }
                let is_edit =
                    parse_role_is_edit(role_str.as_deref()).map_err(ModelError::InvalidInput)?;
                let _ = obj.remove("key");
                let _ = obj.remove("name");
                let img_val = obj
                    .remove("file")
                    .or_else(|| obj.remove("image"))
                    .filter(|v| !v.is_null())
                    .unwrap_or(Value::Object(obj));
                let media = StagedMedia::from_wire_value(&field, img_val)?;
                if is_edit {
                    if edit_idx.is_some() {
                        return Err(ModelError::InvalidInput(
                            "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                        ));
                    }
                    edit_idx = Some(refs.len());
                }
                refs.push(PreparedReference { media, is_edit });
            }
            other => {
                let media = StagedMedia::from_wire_value(&field, other)?;
                refs.push(PreparedReference {
                    media,
                    is_edit: false,
                });
            }
        }
    }
    if let Some(idx) = edit_idx
        && idx > 0
    {
        let edited = refs.remove(idx);
        refs.insert(0, edited);
    }
    Ok((refs, ctrls))
}

fn parse_prompt_references(mut prompt: PromptInput) -> Result<(String, Vec<PreparedReference>)> {
    let has_edit = strassen_model::media::order_edit_reference(&mut prompt, true)?.is_some();
    if prompt.references.len() > MOSS_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "MOSS-Image supports at most {MOSS_MAX_REFERENCES} reference images (got {})",
            prompt.references.len()
        )));
    }
    let refs = prompt
        .references
        .into_iter()
        .enumerate()
        .map(|(idx, r)| PreparedReference {
            media: r.media,
            is_edit: idx == 0 && has_edit,
        })
        .collect();
    Ok((prompt.text, refs))
}

fn parse_control_array(raw: Vec<Value>) -> Result<Vec<PreparedControl>> {
    let mut out = Vec::new();
    for (i, item) in raw.into_iter().enumerate() {
        let mut cobj = match item {
            Value::Object(m) => m,
            _ => {
                return Err(ModelError::InvalidInput(format!(
                    "MOSS-Image `control[{i}]` must be a JSON object"
                )));
            }
        };
        let kind_str = cobj
            .remove("kind")
            .and_then(|v| match v {
                Value::String(s) => Some(s),
                _ => None,
            })
            .ok_or_else(|| {
                ModelError::InvalidInput(format!("MOSS-Image `control[{i}].kind` must be a string"))
            })?;
        let kind = MossControlKind::parse(&kind_str).map_err(ModelError::InvalidInput)?;
        let strength = match cobj.remove("strength").filter(|v| !v.is_null()) {
            None => 1.0_f32,
            Some(v) => {
                let s = v.as_f64().ok_or_else(|| {
                    ModelError::InvalidInput(format!(
                        "MOSS-Image `control[{i}].strength` must be a finite number in [0, 2]"
                    ))
                })? as f32;
                if !s.is_finite() || !(0.0..=2.0).contains(&s) {
                    return Err(ModelError::InvalidInput(format!(
                        "MOSS-Image `control[{i}].strength` ({s}) must be finite and in [0.0, 2.0]"
                    )));
                }
                s
            }
        };
        if strength == 0.0 {
            continue;
        }
        let img_val = cobj
            .remove("image")
            .or_else(|| cobj.remove("file"))
            .filter(|v| !v.is_null())
            .ok_or_else(|| {
                ModelError::InvalidInput(format!("MOSS-Image `control[{i}].image` is required"))
            })?;
        let media = StagedMedia::from_wire_value(&format!("control[{i}].image"), img_val)?;
        out.push(PreparedControl {
            kind,
            media,
            strength,
        });
    }
    Ok(out)
}

fn parse_regions(raw: Option<Vec<Value>>) -> Result<Vec<LayoutRegion>> {
    let Some(items) = raw else {
        return Ok(Vec::new());
    };
    if items.len() > 64 {
        return Err(ModelError::InvalidInput(format!(
            "MOSS-Image supports at most 64 layout `regions` (got {})",
            items.len()
        )));
    }
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.into_iter().enumerate() {
        let region: LayoutRegion = serde_json::from_value(item).map_err(|e| {
            ModelError::InvalidInput(format!("invalid MOSS-Image `regions[{i}]`: {e}"))
        })?;
        crate::pixel_box(region.box_norm, 1024, 1024).map_err(|e| {
            ModelError::InvalidInput(format!("invalid MOSS-Image `regions[{i}]`: {e}"))
        })?;
        out.push(region);
    }
    Ok(out)
}

#[derive(Default)]
struct RenderOptions {
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    num_images: u32,
    direct_references: Option<Vec<Value>>,
    init_image: Option<StagedMedia>,
    denoise_opt: Option<f64>,
    upscale: bool,
}

fn normalize_moss_request(
    entrypoint: &str,
    fields: GenerateInputFields,
    options: RenderOptions,
) -> Result<NormalizedMossRequest> {
    let GenerateInputFields {
        prompt: prompt_input,
        aspect_ratio,
        megapixels,
        seed: seed_opt,
        steps: steps_opt,
        guidance: guidance_opt,
        negative_prompt,
        regions: regions_raw,
        control: control_raw,
    } = fields;
    let RenderOptions {
        width_opt,
        height_opt,
        num_images,
        direct_references,
        init_image,
        denoise_opt,
        upscale,
    } = options;
    let ep_lower = entrypoint.to_ascii_lowercase();
    let is_i2i = ep_lower == "image_to_image" || ep_lower == "img2img";
    let (prompt_text, prompt_refs) = parse_prompt_references(prompt_input)?;

    let (mut references, mut controls) = match direct_references {
        Some(raw) if !raw.is_empty() => parse_direct_references_and_controls(raw)?,
        _ => (Vec::new(), Vec::new()),
    };
    if references.is_empty() {
        references = prompt_refs;
    }
    controls.extend(parse_control_array(control_raw)?);
    if references.len() + controls.len() > MOSS_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "MOSS-Image supports at most {MOSS_MAX_REFERENCES} combined reference and control images (got {})",
            references.len() + controls.len()
        )));
    }
    let is_control = !controls.is_empty();
    let has_edit_target = !upscale && !is_control && references.first().is_some_and(|r| r.is_edit);
    let regions = parse_regions(regions_raw)?;

    let default_denoise = if upscale {
        MOSS_DEFAULT_UPSCALE_DENOISE
    } else if is_i2i {
        MOSS_DEFAULT_I2I_STRENGTH
    } else {
        1.0
    };
    let denoise = denoise_strength(denoise_opt)?.unwrap_or(default_denoise);

    let is_edit = !references.is_empty() && !is_control;

    let default_steps = if is_control {
        MOSS_CONTROL_DEFAULT_STEPS
    } else if is_edit {
        MOSS_EDIT_DEFAULT_STEPS
    } else {
        MOSS_DEFAULT_STEPS
    };
    let steps = bounded_steps(steps_opt, default_steps, MOSS_MAX_STEPS as i64)?;

    let default_guidance = if is_control {
        MOSS_CONTROL_DEFAULT_GUIDANCE
    } else if is_edit {
        MOSS_EDIT_DEFAULT_GUIDANCE
    } else {
        MOSS_DEFAULT_GUIDANCE
    };
    let guidance_scale = image_guidance(guidance_opt, default_guidance)?;

    let target_mp = megapixels.unwrap_or(MOSS_EDIT_DEFAULT_MEGAPIXELS);
    if !target_mp.is_finite() || target_mp <= 0.0 || target_mp > 16.0 {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({target_mp}) must be finite and in (0.0, 16.0]"
        )));
    }
    let (rw, rh) = parse_aspect_or_square(aspect_ratio.as_ref());
    let (ar_w, ar_h) = resolve_moss_edit_dimensions(rw, rh, Some(target_mp))
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

    let mut adjustments = Vec::new();
    let explicit_dimensions =
        width_opt.is_some() || height_opt.is_some() || aspect_ratio.is_some();
    let (width, height) = if width_opt.is_some() || height_opt.is_some() {
        let req_w = u64::from(width_opt.unwrap_or(ar_w));
        let req_h = u64::from(height_opt.unwrap_or(ar_h));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput(
                "`width` and `height` must be positive integers".into(),
            ));
        }
        let size_rule = SizeRule::new(MOSS_PATCH_PX, MOSS_MIN_SIDE, MOSS_MAX_SIDE);
        let (snapped_w, snapped_h, warning) = size_rule.snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            adjustments.push(json!({
                "field": "size",
                "kind": "adjusted",
                "requested": format!("{req_w}x{req_h}"),
                "applied": format!("{snapped_w}x{snapped_h}"),
                "reason": msg,
                "source": "handler",
            }));
        }
        (snapped_w, snapped_h)
    } else {
        (ar_w, ar_h)
    };

    let seed = seed_opt.unwrap_or(42);
    let aspect_ratio_str = aspect_ratio.map(|a| a.as_str().to_owned());

    Ok(NormalizedMossRequest {
        entrypoint: entrypoint.to_owned(),
        prompt_text,
        negative_prompt: negative_prompt.unwrap_or_default(),
        width,
        height,
        aspect_ratio: aspect_ratio_str,
        megapixels: megapixels.or_else(|| upscale.then_some(DEFAULT_IMAGE_MEGAPIXELS)),
        explicit_dimensions,
        steps,
        guidance_scale,
        seed,
        num_images: num_images.max(1),
        turbo: false,
        upscale,
        denoise,
        has_edit_target,
        references,
        controls,
        init_image,
        regions,
        output_format: ImageFormat::Webp,
        adjustments,
    })
}

fn estimate_moss_reference_tokens(eff_w: u32, eff_h: u32, req: &NormalizedMossRequest) -> u32 {
    let canvas_tokens = (eff_w / MOSS_PATCH_PX)
        .max(1)
        .saturating_mul((eff_h / MOSS_PATCH_PX).max(1));
    let mut total = canvas_tokens.saturating_mul(req.controls.len() as u32);
    if !req.is_control() {
        for r in &req.references {
            let (rw, rh) = probe_staged_image_dims(&r.media).unwrap_or((eff_w, eff_h));
            let scale =
                (f64::from(MOSS_REFERENCE_EDGE) / f64::from(rw.max(rh).max(1))).min(1.0);
            let ow = ((f64::from(rw) * scale / 16.0).round() as u32 * 16).max(16);
            let oh = ((f64::from(rh) * scale / 16.0).round() as u32 * 16).max(16);
            total = total.saturating_add((ow / MOSS_PATCH_PX).saturating_mul(oh / MOSS_PATCH_PX));
        }
    }
    if req.upscale && req.controls.is_empty() && req.references.is_empty() && req.init_image.is_some()
    {
        total = total.saturating_add(canvas_tokens);
    }
    total
}

fn build_prepared_invocation(
    req: NormalizedMossRequest,
    meta: &PrepareMeta,
) -> PreparedInvocation {
    let mut features = BTreeMap::new();
    features.insert("width".into(), Value::from(req.width));
    features.insert("height".into(), Value::from(req.height));
    features.insert("steps".into(), Value::from(req.steps));
    features.insert("guidance_scale".into(), Value::from(req.guidance_scale));
    features.insert("seed".into(), Value::from(req.seed));
    features.insert("num_images".into(), Value::from(req.num_images));
    features.insert("turbo".into(), Value::from(req.turbo));
    features.insert("block_count".into(), Value::from(meta.block_count));
    if let Some(ref ar) = req.aspect_ratio {
        features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
    }
    if let Some(ref mode) = meta.residency_mode {
        features.insert("residency_mode".into(), mode.clone());
    }
    features.insert(
        "output_format".into(),
        Value::from(req.output_format.as_str()),
    );
    features.insert("reference_count".into(), Value::from(req.references.len()));
    features.insert("control_count".into(), Value::from(req.controls.len()));
    features.insert("region_count".into(), Value::from(req.regions.len()));
    if req.upscale {
        features.insert("upscale".into(), Value::from(true));
        features.insert("denoise".into(), Value::from(req.denoise));
    }
    if req.has_edit_target {
        features.insert("edit_preserve".into(), Value::from(true));
    }

    let geometry = DenoiseGeometry::image(req.width, req.height)
        .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
        .with_reference_tokens(estimate_moss_reference_tokens(req.width, req.height, &req))
        .with_batch(if req.guidance_scale > 1.0 { 2 } else { 1 });

    let text_pre_encode = if req.controls.is_empty() && req.regions.is_empty() {
        let base_prompt = req.effective_prompt();
        Some(moss_image_text_encode_request(
            &base_prompt,
            Vec::new(),
            Some(MossImageConfig::production().text_dim),
        ))
    } else {
        None
    };

    let lora_activations = req.companion_lora_activations();
    let entrypoint = req.entrypoint.clone();
    let adjustments = req.adjustments.clone();
    let turbo = req.turbo;

    PreparedInvocation {
        entrypoint,
        request: Box::new(req),
        features,
        geometry: Some(geometry),
        adjustments,
        text_pre_encode,
        turbo,
        variant_override: None,
        lora_activations,
        session_key_tags: BTreeMap::new(),
    }
}

// ============================================================================
// Backend-Agnostic WeightByteSource (Checkpoint + Memory + Full LoRA/DoRA)
// ============================================================================

fn convert_cozy_bytes(
    raw: &[u8],
    src: &CozyDtype,
    dst: DType,
    key: &str,
) -> std::result::Result<Vec<u8>, ExecError> {
    let src_dt = match src {
        CozyDtype::F32 => DType::F32,
        CozyDtype::F16 => DType::Fp16,
        CozyDtype::BF16 => DType::Bf16,
        other => {
            return Err(ExecError::Backend {
                context: key.to_owned(),
                detail: format!("unsupported checkpoint weight dtype {other:?}"),
            });
        }
    };
    if src_dt == dst {
        return Ok(raw.to_vec());
    }
    let vals = decode_f32_slice(raw, src_dt).map_err(|e| ExecError::Backend {
        context: format!("decode {key}"),
        detail: e.to_string(),
    })?;
    encode_f32_slice(&vals, dst).map_err(|e| ExecError::Backend {
        context: format!("encode {key}"),
        detail: e.to_string(),
    })
}

/// Apply standard LoRA and full DoRA (preserving `dora_magnitude` row magnitudes, `#5357`)
/// deltas in FP32 directly onto a dense `[out_features, in_features]` weight buffer.
pub(crate) fn apply_lora_deltas_bytes(
    base_bytes: &[u8],
    dtype: DType,
    deltas: &[LoraDelta<'_>],
) -> std::result::Result<Vec<u8>, ExecError> {
    let mut w = decode_f32_slice(base_bytes, dtype).map_err(|e| ExecError::Backend {
        context: "moss lora decode".into(),
        detail: e.to_string(),
    })?;
    for d in deltas {
        let (out_f, in_f, rank) = (d.out_features, d.in_features, d.rank);
        if w.len() != out_f.saturating_mul(in_f) {
            return Err(ExecError::Backend {
                context: format!("moss lora({})", d.target_module),
                detail: format!("weight len {} != [{out_f}, {in_f}]", w.len()),
            });
        }
        if let Some(mag) = d.dora_magnitude {
            if mag.len() != out_f {
                return Err(ExecError::Backend {
                    context: format!("moss dora({})", d.target_module),
                    detail: format!("dora_magnitude len {} != out_features {out_f}", mag.len()),
                });
            }
            for (o, &mag_o) in mag.iter().enumerate().take(out_f) {
                let row = o * in_f;
                let mut v_row = vec![0.0_f32; in_f];
                let mut sq = 0.0_f32;
                for i in 0..in_f {
                    let ba: f32 = (0..rank)
                        .map(|r| d.up[o * rank + r] * d.down[r * in_f + i])
                        .sum();
                    v_row[i] = w[row + i] + d.lora_scale * ba;
                    sq += v_row[i] * v_row[i];
                }
                let inv = if sq > 0.0 { mag_o / sq.sqrt() } else { 0.0 };
                for i in 0..in_f {
                    w[row + i] += d.strength * (v_row[i] * inv - w[row + i]);
                }
            }
        } else {
            for o in 0..out_f {
                let row = o * in_f;
                for r in 0..rank {
                    let u = d.up[o * rank + r] * d.effective_scale;
                    if u == 0.0 {
                        continue;
                    }
                    for i in 0..in_f {
                        w[row + i] += u * d.down[r * in_f + i];
                    }
                }
            }
        }
    }
    encode_f32_slice(&w, dtype).map_err(|e| ExecError::Backend {
        context: "moss lora encode".into(),
        detail: e.to_string(),
    })
}

enum MossBaseStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, (String, CozyDtype)>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
}

struct MossWeightSource {
    base: MossBaseStore,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
}

impl WeightByteSource for MossWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let base_bytes = match &self.base {
            MossBaseStore::Checkpoint {
                checkpoint,
                component,
                key_map,
            } => {
                let (phys, src_dt) = key_map.get(key).ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                let raw = checkpoint.read(component, phys).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{phys})"),
                    detail: e.to_string(),
                })?;
                convert_cozy_bytes(&raw, src_dt, self.target_dtype, phys)?
            }
            MossBaseStore::Memory(map) => {
                map.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?
            }
        };

        let Some(module_key) = key.strip_suffix(".weight") else {
            return Ok(base_bytes);
        };
        let loras = self.loras.read().unwrap_or_else(|e| e.into_inner());
        if loras.is_empty() {
            return Ok(base_bytes);
        }
        let deltas = loras.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(base_bytes);
        }
        apply_lora_deltas_bytes(&base_bytes, self.target_dtype, &deltas)
    }
}

fn build_checkpoint_source(
    checkpoint: Arc<Checkpoint>,
    component: &str,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
) -> Result<(MossImageConfig, MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let comp = checkpoint
        .component(component)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let cfg = MossImageConfig::from_component(comp)?;
    let encoding = dtype_to_encoding(target_dtype)?;
    let (mut resolver, mut key_map) = (MemoryWeightResolver::new(), BTreeMap::new());
    for t in &comp.tensors {
        if matches!(t.body, Body::Encoded { .. }) {
            return Err(ModelError::Weights(format!(
                "MOSS-Image checkpoint tensor `{}` uses encoded quantized storage which is not supported by the dense strassen::author path",
                t.key
            )));
        }
        if !matches!(t.dtype, CozyDtype::F32 | CozyDtype::F16 | CozyDtype::BF16) {
            return Err(ModelError::Weights(format!(
                "MOSS-Image checkpoint tensor `{}` has unsupported dtype {:?} for the dense strassen::author path",
                t.key, t.dtype
            )));
        }
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        resolver
            .insert_shaped("model", &t.key, shape, encoding)
            .map_err(map_author_err)?;
        key_map.insert(t.key.clone(), (t.key.clone(), t.dtype.clone()));
    }
    let src: Arc<dyn WeightByteSource> = Arc::new(MossWeightSource {
        base: MossBaseStore::Checkpoint {
            checkpoint,
            component: component.to_owned(),
            key_map,
        },
        target_dtype,
        loras,
    });
    Ok((cfg, resolver, src))
}

// ============================================================================
// Request Settings Guard (`#5355`: Loud Refusal of Unsupported Settings)
// ============================================================================

fn validate_quant_policy_supported(policy: &QuantPolicy, act_dtype: DType) -> Result<()> {
    let allowed_lane = match act_dtype {
        DType::Bf16 => QuantLane::Bf16,
        DType::Fp16 => QuantLane::Fp16,
        DType::F32 => QuantLane::Bf16,
        _ => QuantLane::Bf16,
    };
    let pref_ok = match (policy.preference, act_dtype) {
        (QuantPreference::Auto, _) => true,
        (QuantPreference::ForceBf16, DType::Bf16) => true,
        (QuantPreference::ForceFp16, DType::Fp16) => true,
        _ => false,
    };
    let overrides_ok = policy
        .layer_overrides
        .values()
        .all(|&lane| lane == allowed_lane);
    if !pref_ok || !overrides_ok {
        return Err(ModelError::InvalidInput(format!(
            "MOSS-Image strassen::author dense execution path cannot honor explicit quant policy {policy:?} on {act_dtype}"
        )));
    }
    Ok(())
}

fn validate_request_settings(ctx: &RunCtx<'_>, act_dtype: DType) -> Result<()> {
    if let Some(backend) = ctx.attention_backend()
        && backend != AttentionBackend::Auto
    {
        return Err(ModelError::InvalidInput(format!(
            "MOSS-Image strassen::author selects attention kernels from the Strassen kernel table and cannot honor explicit attention backend {backend:?}"
        )));
    }
    validate_quant_policy_supported(ctx.quant_policy(), act_dtype)?;
    match ctx.profile() {
        InferenceProfile::Exact | InferenceProfile::Quality => Ok(()),
        other => Err(ModelError::InvalidInput(format!(
            "MOSS-Image strassen::author lossless execution path does not support explicit inference profile {other:?}"
        ))),
    }
}

// ============================================================================
// Resident Warm Session (`MossImageSession: ModelSession`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum MossPlanKey {
    TextProjection {
        txt_tokens: usize,
        dtype: DType,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    RefKv {
        ref_tokens: usize,
        dtype: DType,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    Step {
        spec: MossStepSpec,
        dtype: DType,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextProjCacheKey {
    model_fingerprint: String,
    lora_epoch: u64,
    dtype: DType,
    txt_tokens: usize,
    f_offset: i64,
    raw_sha256: String,
}

/// Resident warm MOSS-Image execution session backed by `strassen::author` + `CudaExecBackend`.
///
/// Field drop order is safety-critical: `backend` and `shared_vae` drop strictly BEFORE `engine`.
pub struct MossImageSession {
    pub config: MossImageConfig,
    pub activation_dtype: DType,
    resolver: MemoryWeightResolver,
    pub backend: CudaExecBackend,
    shared_vae: Option<Arc<SharedFlux2VaeHandle>>,
    primary_sha256: String,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    lora_epoch: u64,
    plan_cache: HashMap<MossPlanKey, (OpGraph, PlanLadder)>,
    text_proj_cache: Option<(TextProjCacheKey, Vec<u8>)>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    engine: Arc<Engine>,
}

impl MossImageSession {
    #[allow(clippy::too_many_arguments)]
    fn from_source(
        engine: Arc<Engine>,
        config: MossImageConfig,
        resolver: MemoryWeightResolver,
        source: Arc<dyn WeightByteSource>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        primary_sha256: impl Into<String>,
        activation_dtype: DType,
        shared_vae: Option<Arc<SharedFlux2VaeHandle>>,
        use_graphs: bool,
    ) -> Self {
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_graphs && engine.is_cuda(),
                oom_limit_bytes: None,
            },
        );
        backend.bind_weight_source(source);
        Self {
            config,
            activation_dtype,
            resolver,
            backend,
            shared_vae,
            primary_sha256: primary_sha256.into(),
            loras,
            lora_epoch: 0,
            plan_cache: HashMap::new(),
            text_proj_cache: None,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            engine,
        }
    }

    /// Construct a deterministic synthetic MOSS-Image session (for offline & parity tests).
    pub fn synthetic(
        engine: Arc<Engine>,
        config: MossImageConfig,
        seed: u64,
        activation_dtype: DType,
        shared_vae: Option<Arc<SharedFlux2VaeHandle>>,
        use_graphs: bool,
    ) -> Result<Self> {
        let (tensors, _) = derive_manifest_from_author_forward(&config)?;
        let encoding = dtype_to_encoding(activation_dtype)?;
        let (mut resolver, mut mem) = (MemoryWeightResolver::new(), BTreeMap::new());
        for (idx, exp) in tensors.iter().enumerate() {
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            let vals = synthetic_tensor_values(&exp.key, idx, shape.iter().product(), seed);
            resolver
                .insert_shaped("model", &exp.key, shape, encoding)
                .map_err(map_author_err)?;
            mem.insert(
                exp.key.clone(),
                encode_f32_slice(&vals, activation_dtype).map_err(map_author_err)?,
            );
        }
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let source: Arc<dyn WeightByteSource> = Arc::new(MossWeightSource {
            base: MossBaseStore::Memory(mem),
            target_dtype: activation_dtype,
            loras: Arc::clone(&loras),
        });
        Ok(Self::from_source(
            engine,
            config,
            resolver,
            source,
            loras,
            format!("synthetic:{seed}:{activation_dtype}"),
            activation_dtype,
            shared_vae,
            use_graphs,
        ))
    }

    /// Loaded MOSS-Image transformer configuration.
    #[inline]
    pub fn config(&self) -> &MossImageConfig {
        &self.config
    }

    #[inline]
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache.len()
    }

    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }

    #[inline]
    pub fn last_residency_modes(&self) -> &[ResidencyMode] {
        &self.last_residency_modes
    }

    #[inline]
    pub fn last_step_downs(&self) -> usize {
        self.last_step_downs
    }

    fn run_plan_inputs(
        &mut self,
        key: MossPlanKey,
        hw_budget: &HardwareBudget,
        ordered_inputs: Vec<Vec<u8>>,
    ) -> Result<(ExecOutput, Vec<ValId>)> {
        if !self.plan_cache.contains_key(&key) {
            let graph = match &key {
                MossPlanKey::TextProjection { txt_tokens, dtype, .. } => {
                    record_moss_text_projection_graph(&self.config, *txt_tokens, *dtype, &self.resolver)
                }
                MossPlanKey::RefKv { ref_tokens, dtype, .. } => {
                    record_moss_ref_kv_graph(&self.config, *ref_tokens, *dtype, &self.resolver)
                }
                MossPlanKey::Step { spec, dtype, .. } => {
                    record_moss_step_graph(&self.config, spec, *dtype, &self.resolver)
                }
            }
            .map_err(map_author_err)?;
            let ladder =
                compile_plan_for(&graph, &self.backend, hw_budget).map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }
        let (graph, ladder) = &self.plan_cache[&key];
        let mut input_map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(ordered_inputs) {
            input_map.insert(val_id, bytes);
        }
        let output_ids = graph.outputs.clone();
        let (exec_out, receipt) =
            execute_plan_with_stepdown(&mut self.backend, graph, ladder, &input_map)
                .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        Ok((exec_out, output_ids))
    }

    /// Project step-invariant Qwen3.5-9B hidden states `[txt_tokens, text_dim]` -> `[txt_tokens, dim]`
    /// through `text_embedder`, caching warm repeated prompts.
    pub fn encode_text_cached(
        &mut self,
        hw_budget: &HardwareBudget,
        txt_tokens: usize,
        f_offset: i64,
        raw_act_bytes: Vec<u8>,
    ) -> Result<Vec<u8>> {
        let cache_key = TextProjCacheKey {
            model_fingerprint: self.primary_sha256.clone(),
            lora_epoch: self.lora_epoch,
            dtype: self.activation_dtype,
            txt_tokens,
            f_offset,
            raw_sha256: hex_digest(&raw_act_bytes),
        };
        if let Some((ref ck, ref cached)) = self.text_proj_cache
            && *ck == cache_key
        {
            return Ok(cached.clone());
        }
        let positions = moss_text_positions_with_offset(txt_tokens, f_offset);
        let (cos_txt, sin_txt) = encode_moss_rope_tables_f32(&self.config, &positions)?;
        let key = MossPlanKey::TextProjection {
            txt_tokens,
            dtype: self.activation_dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_plan_inputs(
            key,
            hw_budget,
            vec![raw_act_bytes, cos_txt, sin_txt, one_f32_bytes()],
        )?;
        let projected = out.outputs[&ids[0]].clone();
        self.text_proj_cache = Some((cache_key, projected.clone()));
        Ok(projected)
    }

    /// Precompute per-layer reference K/V cache once at `t = 0.0` for `ref_grids`.
    pub fn precompute_ref_kv(
        &mut self,
        hw_budget: &HardwareBudget,
        ref_grids: &[(usize, usize)],
        ref_latents_bytes: Vec<u8>,
    ) -> Result<MossRefKv> {
        let ref_tokens: usize = ref_grids.iter().map(|&(r, c)| r * c).sum();
        if ref_tokens == 0 {
            return Err(ModelError::InvalidInput(
                "MOSS precompute_ref_kv requires ref_tokens > 0".into(),
            ));
        }
        let ref_pos = moss_reference_positions(ref_grids);
        let (cos_ref, sin_ref) = encode_moss_rope_tables_f32(&self.config, &ref_pos)?;
        let t0_sin = moss_timestep_sinusoidal_bytes(0.0, self.config.freq_dim, self.activation_dtype)?;
        let key = MossPlanKey::RefKv {
            ref_tokens,
            dtype: self.activation_dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_plan_inputs(
            key,
            hw_budget,
            vec![ref_latents_bytes, t0_sin, cos_ref, sin_ref, one_f32_bytes()],
        )?;
        let mut layers = Vec::with_capacity(self.config.num_layers);
        for pair in ids.chunks_exact(2) {
            layers.push((out.outputs[&pair[0]].clone(), out.outputs[&pair[1]].clone()));
        }
        Ok(MossRefKv {
            ref_tokens,
            num_heads: self.config.num_heads,
            head_dim: self.config.head_dim,
            dtype: self.activation_dtype,
            layers,
        })
    }

    /// Execute one MOSS DiT velocity pass (conditional or unconditional with `UNCOND_SKIP`),
    /// returning FP32 predicted velocity `[img_tokens * latent_channels]`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_velocity_pass(
        &mut self,
        hw_budget: &HardwareBudget,
        spec: MossStepSpec,
        latent_bytes: Vec<u8>,
        text_hidden_bytes: Vec<u8>,
        t_sin_bytes: Vec<u8>,
        cos_joint_bytes: Vec<u8>,
        sin_joint_bytes: Vec<u8>,
        ref_kv: Option<&MossRefKv>,
    ) -> Result<Vec<f32>> {
        let mut ins = Vec::with_capacity(6 + self.config.num_layers * 2);
        ins.push(latent_bytes);
        ins.push(text_hidden_bytes);
        ins.push(t_sin_bytes);
        ins.push(cos_joint_bytes);
        ins.push(sin_joint_bytes);
        ins.push(one_f32_bytes());
        if spec.ref_tokens > 0 {
            let kv = ref_kv.ok_or_else(|| {
                ModelError::Execution("MOSS step with ref_tokens > 0 missing precomputed MossRefKv".into())
            })?;
            for (idx, (k_bytes, v_bytes)) in kv.layers.iter().enumerate() {
                if spec.is_uncond && self.config.is_uncond_skip_layer(idx) {
                    continue;
                }
                ins.push(k_bytes.clone());
                ins.push(v_bytes.clone());
            }
        }
        let key = MossPlanKey::Step {
            spec,
            dtype: self.activation_dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_plan_inputs(key, hw_budget, ins)?;
        decode_f32_slice(&out.outputs[&ids[0]], self.activation_dtype).map_err(map_author_err)
    }
}

impl ModelSession for MossImageSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(&self.engine)];
        if let Some(ref vae) = self.shared_vae {
            out.push(Arc::clone(&vae.engine));
        }
        out
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        let _ = self.engine.sync_compute();
        *self.loras.write().unwrap_or_else(|e| e.into_inner()) = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.text_proj_cache = None;
        self.backend.drain_and_release_ephemeral();
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.backend.drain_and_release_ephemeral();
        self.text_proj_cache = None;
        self.shared_vae = None;
    }

    fn demote(&mut self) {
        self.release_scratch();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn execute_plan_with_stepdown(
    backend: &mut CudaExecBackend,
    graph: &OpGraph,
    ladder: &PlanLadder,
    inputs: &BTreeMap<ValId, Vec<u8>>,
) -> std::result::Result<(ExecOutput, StepDownReceipt), ExecError> {
    if backend.config().enable_cuda_graphs
        && backend.engine().is_cuda()
        && let Some(primary) = ladder.plans.first()
        && primary.residency_mode == ResidencyMode::FullResident
    {
        match backend.execute_plan_with_graph_capture(graph, primary, inputs) {
            Ok(out) => {
                return Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                ));
            }
            Err(ExecError::OutOfMemory { .. }) if ladder.plans.len() > 1 => {
                backend.drain_and_release_ephemeral();
                let remaining = PlanLadder {
                    graph_fingerprint: ladder.graph_fingerprint,
                    min_floor_bytes: ladder.min_floor_bytes,
                    effective_cap_bytes: ladder.effective_cap_bytes,
                    plans: ladder.plans[1..].to_vec(),
                };
                let (out, mut receipt) = OomStepDownRunner::run(graph, &remaining, backend, inputs)?;
                receipt.winning_tier_index += 1;
                receipt.step_downs += 1;
                return Ok((out, receipt));
            }
            Err(err) => return Err(err),
        }
    }
    OomStepDownRunner::run(graph, ladder, backend, inputs)
}

// ============================================================================
// MOSS-Image ModelPlugin Implementation
// ============================================================================

/// Complete Strassen `ModelPlugin` for **MOSS-Image** (`_/moss-image`) backed by
/// `strassen::author` + `CudaExecBackend` + `OomStepDownRunner`.
#[derive(Debug, Clone)]
pub struct MossImagePlugin {
    sampler: MossSnappedSampler,
    use_graphs: bool,
}

impl Default for MossImagePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl MossImagePlugin {
    pub fn new() -> Self {
        Self {
            sampler: MossSnappedSampler::default(),
            use_graphs: true,
        }
    }

    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedMossRequest,
    ) -> Result<ModelOutput> {
        let endpoint = req.resolved_endpoint();
        let is_control = req.is_control();
        let is_edit = req.is_edit();

        // 1. Validate request settings loudly (`#5355`) and sync session LoRAs.
        let ctx_loras = Arc::clone(ctx.loras());
        let (model_cfg, act_dtype) = {
            let sess = ctx.ensure_session::<MossImageSession>(self)?;
            let dt = sess.activation_dtype;
            if !ctx_loras.is_empty()
                && !Arc::ptr_eq(&*sess.loras.read().unwrap_or_else(|e| e.into_inner()), &ctx_loras)
            {
                sess.set_loras(ctx_loras)?;
            }
            sess.last_residency_modes.clear();
            sess.last_step_downs = 0;
            (sess.config.clone(), dt)
        };
        validate_request_settings(ctx, act_dtype)?;

        // 2. Decode staged media (init_image, references, controls) and resolve effective dimensions.
        let mut bound_refs: Vec<BoundReferenceRecord> = Vec::new();
        let decoded_init = if let Some(ref media) = req.init_image {
            let (w, h, rgb, digest) = decode_staged_image_rgb(media)?;
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: "reference".to_owned(),
            });
            Some((w, h, rgb))
        } else {
            None
        };

        let mut decoded_refs: Vec<(u32, u32, Vec<u8>)> = if is_control {
            Vec::new()
        } else {
            Vec::with_capacity(req.references.len())
        };
        if !is_control {
            for (idx, r) in req.references.iter().enumerate() {
                let (w, h, rgb, digest) = decode_staged_image_rgb(&r.media)?;
                decoded_refs.push((w, h, rgb));
                bound_refs.push(BoundReferenceRecord {
                    digest,
                    role: if req.has_edit_target && idx == 0 {
                        "edit".to_owned()
                    } else {
                        "reference".to_owned()
                    },
                });
            }
        }

        let mut decoded_controls: Vec<(MossControlKind, f32, u32, u32, Vec<u8>)> =
            Vec::with_capacity(req.controls.len());
        for c in &req.controls {
            let (w, h, rgb, digest) = decode_staged_image_rgb(&c.media)?;
            decoded_controls.push((c.kind, c.strength, w, h, rgb));
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: c.kind.slot_leaf().to_owned(),
            });
        }

        let (eff_w, eff_h) = req.resolve_effective_dimensions(
            decoded_refs.first().map(|(w, h, _)| (*w, *h)),
            decoded_controls.first().map(|(_, _, w, h, _)| (*w, *h)),
            decoded_init.as_ref().map(|(w, h, _)| (*w, *h)),
        )?;

        let mut prepared_controls: Vec<(u32, u32, Vec<u8>)> =
            Vec::with_capacity(decoded_controls.len());
        let mut control_vlm_images: Vec<TextEncodeRgbImage> =
            Vec::with_capacity(decoded_controls.len());
        for (_kind, _strength, w, h, rgb) in decoded_controls {
            let sized = prepare_moss_control_rgb(&rgb, w, h, eff_w, eff_h)?;
            let (vrgb, vw, vh) = downsample_rgb8_max_pixels(
                &sized,
                eff_w as usize,
                eff_h as usize,
                MOSS_CONTROL_VISION_MAX_PIXELS,
            )?;
            control_vlm_images.push(TextEncodeRgbImage::new(vw as u32, vh as u32, vrgb, None));
            prepared_controls.push((eff_w, eff_h, sized));
        }

        // 3. Compile prompt (layout JSON on pure T2I; caption verbatim on edit/control).
        let base_prompt = req.effective_prompt();
        let compiled_prompt = if is_edit || is_control {
            base_prompt
        } else {
            compile_layout_prompt(&base_prompt, &req.regions, eff_w, eff_h)?
        };
        let effective_negative = req.effective_negative_prompt();
        let expected_dim = model_cfg.text_dim;

        // 4. Encode positive (and optional negative) Qwen3.5-9B conditioning in ONE `encode_batch`.
        let use_cfg = req.guidance_scale > 1.0;
        let same_pos_neg = use_cfg && compiled_prompt == effective_negative;
        let pos_req = moss_image_text_encode_request(
            &compiled_prompt,
            control_vlm_images.clone(),
            Some(expected_dim),
        );
        let (pos_out, neg_out) = if !use_cfg {
            (ctx.text_encoder().encode(&pos_req)?, None)
        } else if same_pos_neg {
            let pos = ctx.text_encoder().encode(&pos_req)?;
            let neg = pos.clone();
            (pos, Some(neg))
        } else {
            let neg_req = moss_image_text_encode_request(
                effective_negative,
                control_vlm_images,
                Some(expected_dim),
            );
            let mut batch = ctx.text_encoder().encode_batch(&[pos_req, neg_req])?;
            if batch.len() != 2 {
                return Err(ModelError::TextEncoder(format!(
                    "MOSS-Image encode_batch returned {} outputs (expected 2)",
                    batch.len()
                )));
            }
            let neg = batch.pop().unwrap();
            let pos = batch.pop().unwrap();
            (pos, Some(neg))
        };

        let cond_txt_tokens = if pos_out.shape.len() == 2 {
            pos_out.shape[0]
        } else {
            pos_out.token_count.max(1)
        };
        if cond_txt_tokens == 0 || cond_txt_tokens > MOSS_MAX_TEXT_TOKENS {
            return Err(ModelError::TextEncoder(format!(
                "MOSS-Image positive text tokens {cond_txt_tokens} out of range 1..={MOSS_MAX_TEXT_TOKENS}"
            )));
        }
        let pos_bf16 = pos_out.to_bf16_bytes();
        if pos_bf16.len() != cond_txt_tokens * expected_dim * 2 {
            return Err(ModelError::TextEncoder(format!(
                "MOSS-Image positive text byte len {} != [{cond_txt_tokens}, {expected_dim}] BF16",
                pos_bf16.len()
            )));
        }
        if ctx.tap_enabled() {
            let pos_f32 = pos_out.to_f32_vec();
            ctx.tap_f32(
                "text.hidden",
                None,
                vec![cond_txt_tokens, expected_dim],
                &pos_f32,
            );
        }
        let pos_act_bytes = convert_bf16_bytes_to_dtype(&pos_bf16, act_dtype)?;

        let neg_act_pair = if let Some(ref neg) = neg_out {
            let ut = if neg.shape.len() == 2 {
                neg.shape[0]
            } else {
                neg.token_count.max(1)
            };
            if ut == 0 || ut > MOSS_MAX_TEXT_TOKENS {
                return Err(ModelError::TextEncoder(format!(
                    "MOSS-Image negative text tokens {ut} out of range 1..={MOSS_MAX_TEXT_TOKENS}"
                )));
            }
            let nb = neg.to_bf16_bytes();
            if nb.len() != ut * expected_dim * 2 {
                return Err(ModelError::TextEncoder(format!(
                    "MOSS-Image negative text byte len {} != [{ut}, {expected_dim}] BF16",
                    nb.len()
                )));
            }
            Some((ut, convert_bf16_bytes_to_dtype(&nb, act_dtype)?))
        } else {
            None
        };

        // 5. Resolve shared/bound MossVae and encode any reference/control/start-frame images.
        let dit_engine = Arc::clone(ctx.engine());
        let needs_vae_for_inputs =
            !decoded_refs.is_empty() || !prepared_controls.is_empty() || decoded_init.is_some();
        let weights = ctx.weights().clone();
        let vae_handle = resolve_image_vae(
            &weights,
            &mut ctx.session_as_mut::<MossImageSession>()?.shared_vae,
            SHARED_FLUX2_VAE_RESOURCE_KEY,
            needs_vae_for_inputs,
            "MOSS-Image requires either a shared MossVae resource or a bound `vae`/`model` checkpoint",
            |ck| {
                let vae = MossVae::from_checkpoint(Arc::clone(&dit_engine), ck)
                    .map_err(|e| ModelError::Weights(format!("failed to load MossVae: {e}")))?;
                Ok(SharedFlux2VaeHandle {
                    engine: Arc::clone(&dit_engine),
                    vae: Arc::new(vae),
                })
            },
        )?;

        let patch_px = vae_handle
            .as_ref()
            .map_or(MOSS_PATCH_PX, |v| v.vae.patch_px());
        let rows_u32 = eff_h / patch_px;
        let cols_u32 = eff_w / patch_px;
        let rows = rows_u32 as usize;
        let cols = cols_u32 as usize;
        let img_tokens = rows * cols;
        let latent_channels = model_cfg.latent_channels;

        let mut ref_tokens_bf16: Vec<u8> = Vec::new();
        let mut ref_grids: Vec<(usize, usize)> = Vec::new();
        let mut start_latent_bf16: Option<Vec<u8>> = None;

        if needs_vae_for_inputs {
            let vae = vae_handle.as_ref().ok_or_else(|| {
                ModelError::Weights(
                    "MOSS-Image edit/control/upscale/i2i requires a bound `vae` / `SharedFlux2VaeHandle`".into(),
                )
            })?;
            let enc_ctx = StepCtx::with_engine(Arc::clone(&vae.engine), 64 * 1024 * 1024)?;

            for (cw, ch, crgb) in &prepared_controls {
                enc_ctx.begin_step();
                let (toks, rr, rc) = vae.vae.encode_rgb8_to_tokens(&enc_ctx, crgb, *cw, *ch)?;
                ref_tokens_bf16.extend_from_slice(&toks);
                ref_grids.push((rr as usize, rc as usize));
            }
            for (rw, rh, rrgb) in &decoded_refs {
                let (prep_rgb, pw, ph) = if patch_px == MOSS_PATCH_PX {
                    prepare_moss_reference_rgb(rrgb, *rw, *rh)?
                } else {
                    (rrgb.clone(), *rw, *rh)
                };
                enc_ctx.begin_step();
                let (toks, rr, rc) = vae.vae.encode_rgb8_to_tokens(&enc_ctx, &prep_rgb, pw, ph)?;
                ref_tokens_bf16.extend_from_slice(&toks);
                ref_grids.push((rr as usize, rc as usize));
            }
            if let Some((iw, ih, irgb)) = &decoded_init {
                let canvas_rgb = if *iw != eff_w || *ih != eff_h {
                    resize_cover_crop_rgb8(
                        irgb,
                        *iw as usize,
                        *ih as usize,
                        eff_w as usize,
                        eff_h as usize,
                        RoundingMode::HalfAwayFromZero,
                    )?
                } else {
                    irgb.clone()
                };
                enc_ctx.begin_step();
                let (toks, rr, rc) =
                    vae.vae
                        .encode_rgb8_to_tokens(&enc_ctx, &canvas_rgb, eff_w, eff_h)?;
                if endpoint == MossEndpoint::Upscale && ref_grids.is_empty() {
                    ref_tokens_bf16.extend_from_slice(&toks);
                    ref_grids.push((rr as usize, rc as usize));
                }
                if req.denoise < 1.0 {
                    start_latent_bf16 = Some(toks);
                }
            }
        }
        let total_ref_tokens: usize = ref_grids.iter().map(|&(r, c)| r * c).sum();

        // 6. Build MOSS snapped sigma schedule (`shift = 5.0` -> `1000`-step grid), optionally
        //    truncated for img2img / upscale `denoise < 1.0`.
        let mut sigmas = self.sampler.sigmas(req.steps.max(1));
        if start_latent_bf16.is_some() && req.denoise < 1.0 {
            sigmas = truncate_schedule_for_denoise(&sigmas, req.denoise)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        }
        let actual_steps = sigmas.len().saturating_sub(1).max(1);
        let time_scale = self.sampler.num_train_timesteps.max(1) as f64;
        let schedule = TimestepSchedule::from_sigmas(sigmas.clone())
            .map_err(|e| ModelError::InvalidInput(format!("invalid MOSS schedule: {e}")))?;
        let hw_budget = build_hardware_budget(ctx, actual_steps);
        let tile_cfg = VaeTileConfig::for_vram(hw_budget.effective_cap_bytes());

        // 7. Pre-encode text projections, RoPE tables, and optional `t = 0` reference KV cache.
        let use_ai_toolkit_rope = endpoint == MossEndpoint::Control && total_ref_tokens > 0;
        let cond_f_offset = if use_ai_toolkit_rope {
            -(cond_txt_tokens as i64)
        } else {
            0
        };
        let cond_pos = moss_joint_positions_with_offset(rows, cols, cond_txt_tokens, cond_f_offset);
        let (cos_cond, sin_cond) = encode_moss_rope_tables_f32(&model_cfg, &cond_pos)?;
        let cond_spec = MossStepSpec::new(img_tokens, cond_txt_tokens, total_ref_tokens, false);

        let (text_cond_bytes, neg_branch, ref_kv) = {
            let sess = ctx.session_as_mut::<MossImageSession>()?;
            let tc = sess.encode_text_cached(&hw_budget, cond_txt_tokens, cond_f_offset, pos_act_bytes)?;
            let nb = match neg_act_pair {
                Some((ut, n_act)) => {
                    let uncond_f_offset = if use_ai_toolkit_rope { -(ut as i64) } else { 0 };
                    let tu = sess.encode_text_cached(&hw_budget, ut, uncond_f_offset, n_act)?;
                    let (cu, su) = if ut == cond_txt_tokens && uncond_f_offset == cond_f_offset {
                        (cos_cond.clone(), sin_cond.clone())
                    } else {
                        let upos = moss_joint_positions_with_offset(rows, cols, ut, uncond_f_offset);
                        encode_moss_rope_tables_f32(&model_cfg, &upos)?
                    };
                    Some((
                        MossStepSpec::new(img_tokens, ut, total_ref_tokens, true),
                        tu,
                        cu,
                        su,
                    ))
                }
                None => None,
            };
            let rkv = if total_ref_tokens > 0 {
                let ref_act = convert_bf16_bytes_to_dtype(&ref_tokens_bf16, act_dtype)?;
                Some(sess.precompute_ref_kv(&hw_budget, &ref_grids, ref_act)?)
            } else {
                None
            };
            (tc, nb, rkv)
        };

        // 8. Multi-step Euler denoising loop on `strassen::author` + `CudaExecBackend` + `OomStepDownRunner`.
        let num_images = req.num_images.max(1);
        let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;
        let (yield_gate, cancel) = (ctx.yield_gate().cloned(), Arc::clone(ctx.cancellation()));

        for img_idx in 0..num_images {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let noise_bf16 = moss_gaussian_latent_bf16(img_seed, img_tokens * latent_channels);
            let init_bf16 = match start_latent_bf16.as_deref() {
                Some(start_bf16) if req.denoise < 1.0 => {
                    noise_start_latent_bf16(start_bf16, &noise_bf16, sigmas[0])
                        .map_err(|e| ModelError::Execution(e.to_string()))?
                }
                _ => noise_bf16,
            };
            let mut latent_f32 =
                decode_f32_slice(&init_bf16, DType::Bf16).map_err(map_author_err)?;

            ctx.set_stage("denoising");
            let mut v0_captured: Option<Vec<f32>> = None;
            {
                let _loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());
                for step_idx in 0..actual_steps {
                    if ctx.is_cancelled() {
                        return Err(ModelError::Cancelled);
                    }
                    let (sigma_now, sigma_next) = schedule.step_pair(step_idx).ok_or_else(|| {
                        ModelError::Execution(format!("MOSS schedule missing step {step_idx}"))
                    })?;
                    let timestep = (sigma_now * time_scale) as f32;
                    let dt = (sigma_next - sigma_now) as f32;
                    let lat_bytes =
                        encode_f32_slice(&latent_f32, act_dtype).map_err(map_author_err)?;
                    let t_sin =
                        moss_timestep_sinusoidal_bytes(timestep, model_cfg.freq_dim, act_dtype)?;

                    let vel_f32 = {
                        let sess = ctx.session_as_mut::<MossImageSession>()?;
                        let v_cond = sess.run_velocity_pass(
                            &hw_budget,
                            cond_spec,
                            lat_bytes.clone(),
                            text_cond_bytes.clone(),
                            t_sin.clone(),
                            cos_cond.clone(),
                            sin_cond.clone(),
                            ref_kv.as_ref(),
                        )?;
                        if let Some((u_spec, ref tu, ref cu, ref su)) = neg_branch {
                            let v_uncond = sess.run_velocity_pass(
                                &hw_budget,
                                u_spec,
                                lat_bytes,
                                tu.clone(),
                                t_sin,
                                cu.clone(),
                                su.clone(),
                                ref_kv.as_ref(),
                            )?;
                            let mut blended = vec![0.0_f32; v_cond.len()];
                            cfg_blend_slice_f32(
                                CfgArgs {
                                    cond: &v_cond,
                                    uncond: &v_uncond,
                                    scale: req.guidance_scale,
                                },
                                &mut blended,
                            )?;
                            blended
                        } else {
                            v_cond
                        }
                    };

                    if img_idx == 0 && step_idx == 0 && ctx.tap_enabled() {
                        v0_captured = Some(vel_f32.clone());
                    }
                    for (x, &v) in latent_f32.iter_mut().zip(vel_f32.iter()) {
                        *x += dt * v;
                    }
                    ctx.progress_with_sigma(step_idx + 1, actual_steps, sigma_now);

                    if step_idx + 1 < actual_steps
                        && let Some(ref gate) = yield_gate
                    {
                        let sess = ctx.session_as_mut::<MossImageSession>()?;
                        gate.maybe_yield_at_step_boundary_with(
                            step_idx,
                            Some(cancel.as_ref()),
                            sess,
                            |s| {
                                s.backend.drain_and_release_ephemeral();
                                Ok(0)
                            },
                            |_| Ok(()),
                        )?;
                    }
                }
            }

            if let Some((used, _)) = dit_engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }
            if let Some(v0) = v0_captured {
                ctx.tap_f32("v.step0", Some(0), vec![img_tokens, latent_channels], &v0);
            }
            if img_idx == 0 && ctx.tap_enabled() {
                ctx.tap_f32(
                    "latent.final",
                    Some(actual_steps.saturating_sub(1)),
                    vec![img_tokens, latent_channels],
                    &latent_f32,
                );
            }
            denoised_latents.push((img_seed, latent_f32));
        }

        // 9. Decode every denoised latent through `MossVae`, encode WebP/PNG, and emit!
        let mut artifacts: Vec<ImageArtifact> = Vec::with_capacity(denoised_latents.len());
        let mut final_out_dims = (eff_w, eff_h);
        for (idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
            let (rgba8, out_w, out_h) = if let Some(ref vae) = vae_handle {
                let dec_ctx = StepCtx::with_engine(Arc::clone(&vae.engine), 64 * 1024 * 1024)?;
                dec_ctx.begin_step();
                let mut lat_bf16 = Vec::with_capacity(latent_f32.len() * 2);
                for &v in &latent_f32 {
                    lat_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                let decoded = vae
                    .vae
                    .decode_tokens_to_rgba8(&dec_ctx, &lat_bf16, rows_u32, cols_u32, tile_cfg)
                    .map_err(|e| {
                        ModelError::Execution(format!("MOSS-Image VAE decode failed: {e}"))
                    })?;
                tracing::info!(
                    width = decoded.width,
                    height = decoded.height,
                    seed = img_seed,
                    stats = ?decoded.stats,
                    "MOSS-Image VAE decoded image"
                );
                (decoded.rgba8, decoded.width, decoded.height)
            } else {
                let rgb_f32 = synthetic_latent_preview_rgb(&latent_f32, eff_w, eff_h);
                let mut rgba = Vec::with_capacity((eff_w as usize) * (eff_h as usize) * 4);
                let hw = (eff_w as usize) * (eff_h as usize);
                for p in 0..hw {
                    for c in 0..3 {
                        let v = (rgb_f32[c * hw + p] * 0.5 + 0.5).clamp(0.0, 1.0);
                        rgba.push((v * 255.0).round() as u8);
                    }
                    rgba.push(255u8);
                }
                (rgba, eff_w, eff_h)
            };
            final_out_dims = (out_w, out_h);

            ctx.set_stage("decoding");
            ctx.progress(idx + 1, num_images as usize);
            let artifact = emit_rgba8_image(
                ctx,
                &rgba8,
                out_w,
                out_h,
                req.output_format,
                Some(img_seed),
                Some(compiled_prompt.clone()),
                false,
            )?;
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = compiled_prompt;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.echo_input("steps", req.steps);
        meta_mut.echo_input("guidance", req.guidance_scale);
        meta_mut.seed = req.seed;
        meta_mut.format = req.output_format;
        meta_mut.references = bound_refs;
        meta_mut.peak_vram_bytes = peak_vram_bytes;
        meta_mut.adjustments = req.adjustments;

        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi {
                artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect(),
            })
        }
    }
}

fn synthetic_latent_preview_rgb(latent_f32: &[f32], width: u32, height: u32) -> Vec<f32> {
    let hw = (width as usize) * (height as usize);
    let mut rgb = vec![0.0_f32; 3 * hw];
    if latent_f32.is_empty() {
        return rgb;
    }
    for p in 0..hw {
        for c in 0..3 {
            let v = latent_f32[(p * 3 + c) % latent_f32.len()];
            rgb[c * hw + p] = v.clamp(-1.0, 1.0);
        }
    }
    rgb
}

impl ModelPlugin for MossImagePlugin {
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &MOSS_IMAGE_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let shared_vae = weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY);
        let quant_policy = weights.quant_policy();
        validate_quant_policy_supported(&quant_policy, DType::Bf16)?;

        if let Some(ckpt) = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
        {
            let comp_name = weights
                .component_name("transformer")
                .or_else(|| weights.component_name("model"))
                .unwrap_or("transformer");
            let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
            let (cfg, resolver, source) =
                build_checkpoint_source(Arc::clone(ckpt), comp_name, DType::Bf16, Arc::clone(&loras))?;
            Ok(Box::new(MossImageSession::from_source(
                engine,
                cfg,
                resolver,
                source,
                loras,
                ckpt.id().sha256.clone(),
                DType::Bf16,
                shared_vae,
                self.use_graphs,
            )))
        } else if let Some(loader) = weights.loader("transformer") {
            let cfg = weights
                .resource::<MossImageConfig>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(MossImageConfig::production);
            let session = MossImageSession::synthetic(
                engine,
                cfg,
                loader.synthetic_seed().unwrap_or(42),
                DType::Bf16,
                shared_vae,
                self.use_graphs,
            )?;
            Ok(Box::new(session))
        } else {
            Err(ModelError::Weights(
                "MOSS-Image load_session requires a bound `transformer` or `model` slot".into(),
            ))
        }
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = match entrypoint {
            "" => "generate",
            "img2img" => "image_to_image",
            other => other,
        };
        let mut normalized_payload = self.normalize_request(ep, payload)?;
        let (fields, options) = match ep {
            "generate" => {
                let width = take_wire_field(&mut normalized_payload, "generate", "width", &[])?;
                let height = take_wire_field(&mut normalized_payload, "generate", "height", &[])?;
                let provided = normalized_payload
                    .get("num_images")
                    .or_else(|| normalized_payload.get("batch_size"))
                    .is_some();
                let num_images = take_wire_field::<u32>(
                    &mut normalized_payload,
                    "generate",
                    "num_images",
                    &["batch_size"],
                )?;
                if provided && num_images.is_none() {
                    return Err(cozy_plugin_spec::SchemaError::InvalidType {
                        field: "num_images".into(),
                        message: "expected a count".into(),
                    }
                    .into());
                }
                let num_images = num_images.unwrap_or(1);
                if !(1..=16).contains(&num_images) {
                    return Err(cozy_plugin_spec::SchemaError::OutOfRangeI64 {
                        field: "num_images".into(),
                        value: num_images.into(),
                        min: 1,
                        max: 16,
                    }
                    .into());
                }
                (
                    GenerateInput::from_wire_value(normalized_payload)?.into_fields(),
                    RenderOptions {
                        width_opt: width,
                        height_opt: height,
                        num_images,
                        ..Default::default()
                    },
                )
            }
            "image" => {
                let ImageInputFields {
                    prompt,
                    aspect_ratio,
                    megapixels,
                    negative_prompt,
                    seed,
                    control,
                    regions,
                } = ImageInput::from_wire_value(normalized_payload)?.into_fields();
                (
                    GenerateInputFields {
                        prompt,
                        aspect_ratio,
                        megapixels: Some(megapixels as f64),
                        seed,
                        steps: None,
                        guidance: None,
                        negative_prompt,
                        regions,
                        control,
                    },
                    RenderOptions::default(),
                )
            }
            "edit" => {
                let references = take_wire_field(
                    &mut normalized_payload,
                    "edit",
                    "references",
                    &["reference_images", "pictures"],
                )?;
                let EditInputFields {
                    prompt,
                    aspect_ratio,
                    megapixels,
                    seed,
                    steps,
                    guidance,
                    negative_prompt,
                    regions,
                    control,
                } = EditInput::from_wire_value(normalized_payload)?.into_fields();
                (
                    GenerateInputFields {
                        prompt,
                        aspect_ratio,
                        megapixels,
                        seed,
                        steps,
                        guidance,
                        negative_prompt,
                        regions,
                        control,
                    },
                    RenderOptions {
                        direct_references: references,
                        ..Default::default()
                    },
                )
            }
            "control" => {
                let ControlInputFields {
                    prompt,
                    aspect_ratio,
                    megapixels,
                    seed,
                    steps,
                    guidance,
                    negative_prompt,
                    regions,
                    control,
                } = ControlInput::from_wire_value(normalized_payload)?.into_fields();
                (
                    GenerateInputFields {
                        prompt,
                        aspect_ratio,
                        megapixels,
                        seed,
                        steps,
                        guidance,
                        negative_prompt,
                        regions,
                        control,
                    },
                    RenderOptions::default(),
                )
            }
            "text_to_image" => {
                let TextToImageInputFields {
                    prompt,
                    aspect_ratio,
                    megapixels,
                    seed,
                    steps,
                    guidance,
                    negative_prompt,
                    regions,
                    control,
                } = TextToImageInput::from_wire_value(normalized_payload)?.into_fields();
                (
                    GenerateInputFields {
                        prompt,
                        aspect_ratio,
                        megapixels,
                        seed,
                        steps,
                        guidance,
                        negative_prompt,
                        regions,
                        control,
                    },
                    RenderOptions::default(),
                )
            }
            "image_to_image" => {
                let ImageToImageInputFields {
                    image,
                    prompt,
                    strength,
                    megapixels,
                    steps,
                    guidance,
                    negative_prompt,
                    seed,
                } = ImageToImageInput::from_wire_value(normalized_payload)?.into_fields();
                (
                    GenerateInputFields {
                        prompt: PromptInput {
                            text: prompt,
                            references: Vec::new(),
                        },
                        aspect_ratio: None,
                        megapixels,
                        seed,
                        steps,
                        guidance,
                        negative_prompt,
                        regions: None,
                        control: Vec::new(),
                    },
                    RenderOptions {
                        init_image: Some(image),
                        denoise_opt: Some(strength),
                        ..Default::default()
                    },
                )
            }
            "upscale" => {
                let UpscaleInputFields {
                    image,
                    megapixels,
                    denoise,
                    seed,
                } = UpscaleInput::from_wire_value(normalized_payload)?.into_fields();
                (
                    GenerateInputFields {
                        prompt: PromptInput::default(),
                        aspect_ratio: None,
                        megapixels: Some(megapixels as f64),
                        seed,
                        steps: None,
                        guidance: None,
                        negative_prompt: None,
                        regions: None,
                        control: Vec::new(),
                    },
                    RenderOptions {
                        init_image: Some(image),
                        denoise_opt: Some(denoise),
                        upscale: true,
                        ..Default::default()
                    },
                )
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (expected `generate`, `image`, `edit`, `control`, `text_to_image`, `image_to_image`, or `upscale`)",
                    self.spec().id
                )));
            }
        };
        let normalized = normalize_moss_request(ep, fields, options)?;

        if meta.single_image_output && normalized.num_images > 1 {
            return Err(ModelError::InvalidInput(format!(
                "entrypoint {ep:?} declares a single-image output schema and cannot return num_images={}",
                normalized.num_images
            )));
        }

        Ok(build_prepared_invocation(normalized, meta))
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedMossRequest>()?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        for (i, c) in req.controls.iter_mut().enumerate() {
            c.media
                .resolve(&format!("control[{i}].image"), MediaKind::Image, staged)?;
        }
        if let Some(ref mut init) = req.init_image {
            init.resolve("image", MediaKind::Image, staged)?;
        }
        let first_ref_dims = (!req.is_control())
            .then(|| req.references.first().and_then(|r| probe_staged_image_dims(&r.media)))
            .flatten();
        let first_ctrl_dims = req
            .controls
            .first()
            .and_then(|c| probe_staged_image_dims(&c.media));
        let init_dims = req.init_image.as_ref().and_then(probe_staged_image_dims);
        let activations = req.companion_lora_activations();
        if let Ok((w, h)) =
            req.resolve_effective_dimensions(first_ref_dims, first_ctrl_dims, init_dims)
        {
            prepared.geometry = Some(
                DenoiseGeometry::image(w, h)
                    .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
                    .with_reference_tokens(estimate_moss_reference_tokens(w, h, req))
                    .with_batch(if req.guidance_scale > 1.0 { 2 } else { 1 }),
            );
        }
        prepared.lora_activations = activations;
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = prepared.into_request::<NormalizedMossRequest>()?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let mut req =
            normalize_moss_request("generate", inputs.into_fields(), RenderOptions::default())?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media.resolve(
                &format!("references[{i}]"),
                MediaKind::Image,
                ctx.staged_inputs(),
            )?;
        }
        for (i, c) in req.controls.iter_mut().enumerate() {
            c.media.resolve(
                &format!("control[{i}].image"),
                MediaKind::Image,
                ctx.staged_inputs(),
            )?;
        }
        if let Some(ref mut init) = req.init_image {
            init.resolve("image", MediaKind::Image, ctx.staged_inputs())?;
        }
        self.execute_normalized(ctx, req)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn build_hardware_budget(ctx: &RunCtx<'_>, steps: usize) -> HardwareBudget {
    let vram_cap_bytes = ctx
        .invoke_meta()
        .vram_cap_bytes
        .or_else(|| ctx.weights().resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).map(|v| *v));
    let usable_vram_bytes = ctx
        .weights()
        .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
        .map(|v| *v)
        .or_else(|| ctx.engine().mem_info().map(|(_, total)| total))
        .unwrap_or(16 * 1024 * 1024 * 1024);
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: steps.max(1),
        block_compute_ms_hint: 5.0,
    }
}

fn dtype_to_encoding(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        other => Err(ModelError::Weights(format!(
            "unsupported MOSS-Image weight dtype {other}"
        ))),
    }
}

fn convert_bf16_bytes_to_dtype(bf16_bytes: &[u8], target: DType) -> Result<Vec<u8>> {
    if target == DType::Bf16 {
        return Ok(bf16_bytes.to_vec());
    }
    let vals = decode_f32_slice(bf16_bytes, DType::Bf16).map_err(map_author_err)?;
    encode_f32_slice(&vals, target).map_err(map_author_err)
}

fn map_author_err(err: AuthorError) -> ModelError {
    match err {
        AuthorError::Cancelled => ModelError::Cancelled,
        AuthorError::Strassen(e) => ModelError::from(e),
        AuthorError::MissingWeight { .. }
        | AuthorError::UnknownSlot { .. }
        | AuthorError::WeightShapeMismatch { .. } => ModelError::Weights(err.to_string()),
        other => ModelError::Execution(other.to_string()),
    }
}

fn map_plan_err(err: PlanError) -> ModelError {
    match err {
        PlanError::InfeasibleFloor { .. } => {
            ModelError::Strassen(Error::OutOfMemory(err.to_string()))
        }
        other => ModelError::Execution(other.to_string()),
    }
}

fn map_exec_err(err: ExecError) -> ModelError {
    match err {
        ExecError::OutOfMemory {
            location,
            requested_bytes,
            available_bytes,
        } => ModelError::Strassen(Error::OutOfMemory(format!(
            "{location}: requested {requested_bytes} B > available {available_bytes} B"
        ))),
        ExecError::MissingWeight { .. } => ModelError::Weights(err.to_string()),
        other => ModelError::Execution(other.to_string()),
    }
}

#[cfg(test)]
mod plugin_regression_tests {
    use cozy_plugin_spec::ResolvedStagedMedia;

    use super::*;

    #[test]
    fn catalog_normalization_preserves_runtime_fields_and_rejects_ambiguous_input() {
        let plugin = MossImagePlugin::new();
        let meta = PrepareMeta::default();
        let prepared = plugin
            .prepare(
                "",
                json!({
                    "prompt": "skyline", "width": 1024, "height": 1024, "seed": 42, "batch_size": 1
                }),
                &meta,
            )
            .unwrap();
        let req = prepared.into_request::<NormalizedMossRequest>().unwrap();
        assert_eq!(
            (req.width, req.height, req.seed, req.num_images),
            (1024, 1024, 42, 1)
        );
        assert!(plugin.prepare("generate", json!({"width": "bad"}), &meta).is_err());
        for bad in [
            json!({"batch_size":2,"num_images":1}),
            json!({"num_images":0}),
            json!({"batch_size":17}),
            json!({"num_images":null}),
        ] {
            assert!(plugin.prepare("generate", bad, &meta).is_err());
        }
    }

    #[test]
    fn moss_control_mode_skips_subject_refs_plans_probed_tokens_and_draws_torch_cpu_noise() {
        let plugin = MossImagePlugin::new();
        assert_eq!(
            moss_gaussian_latent_bf16(42, 32),
            strassen_components::fixture::f32_to_bf16_bytes(
                &strassen::noise::Noise::torch_cpu(42).randn_f32(32)
            ),
        );

        let meta = PrepareMeta::default();
        let mut staged = StagedInputs::new();
        for (id, w, h) in [("ref0", 1920, 1080), ("ctrl0", 1024, 1024)] {
            let mut m = ResolvedStagedMedia::from_path(
                id,
                MediaKind::Image,
                std::path::PathBuf::from(format!("/tmp/{id}.png")),
            );
            (m.width, m.height) = (Some(w), Some(h));
            staged.insert(m);
        }

        let prompt = json!({
            "text": "restyle <hero>",
            "references": [{"key": "hero", "type": "image", "file": "ref0", "role": "edit"}]
        });
        let mut ctrl_prep = plugin
            .prepare(
                "generate",
                json!({"prompt": prompt, "width": 1024, "height": 1024, "control": [{"kind": "depth", "image": {"file": "ctrl0"}}]}),
                &meta,
            )
            .unwrap();
        assert!(ctrl_prep.features.get("edit_preserve").is_none());
        ModelPlugin::resolve_staged_prepared(&plugin, &mut ctrl_prep, &staged).unwrap();
        assert_eq!(
            ctrl_prep.geometry.as_ref().unwrap().reference_tokens,
            (1024 / 16) * (1024 / 16)
        );

        let mut edit_prep = plugin
            .prepare(
                "generate",
                json!({"prompt": prompt, "width": 1024, "height": 1024}),
                &meta,
            )
            .unwrap();
        assert_eq!(edit_prep.features["edit_preserve"], json!(true));
        ModelPlugin::resolve_staged_prepared(&plugin, &mut edit_prep, &staged).unwrap();
        assert_eq!(
            edit_prep.geometry.as_ref().unwrap().reference_tokens,
            (512 / 16) * (288 / 16)
        );
    }
}
