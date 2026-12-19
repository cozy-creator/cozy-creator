//! Complete Strassen v1 [`ModelPlugin`] implementation for **MOSS-Image** (`_/moss-image`:
//! `generate`, `image`, `text_to_image`, `edit`, `control` with 5 ControlNets,
//! `image_to_image`, `upscale`, `edit_lora`, and LoRA hot-swap — `cr-406` Wave 1B).
//!
//! Architecture invariants:
//! - Strictly `#![forbid(unsafe_code)]`, ZERO `cozy-runtime` dependency.
//! - Every declared entrypoint parses a typed `#[derive(ModelInputs)]` contract flattening
//!   `cozy_model_catalog::models::moss_image::*`.
//! - Uses Strassen's `DenoiseLoop`, fixed-VA `SlotPool` (`MossStepLayout`),
//!   `GraphCache`/`GraphKey`, `StepYieldGate` (`suspend_vmm_plans` / `resume_vmm_plans`),
//!   `MossSnappedSchedule`, Gaussian `strassen::noise::Noise`, `MossVae` (`SharedFlux2VaeHandle`),
//!   and `encode_image_rgba`.
//! - Emits canonical `cr-420` oracle parity taps (`text.hidden`, `v.step0`, `latent.final`,
//!   `image`) whenever `ctx.tap_enabled()` is active.

#![forbid(unsafe_code)]

use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::moss_image::{
    ControlInput, EditInput, GenerateInput, ImageInput, ImageToImageInput,
    SPEC as MOSS_IMAGE_SPEC, TextToImageInput, UpscaleInput,
};
use cozy_plugin_spec::{
    AspectRatio, ImageArtifact, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec,
    OutputArtifact, PromptInput, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, LoraSet, ModelWorkload};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::diffusion::TimestepSchedule;
use strassen::engine::Engine;
use strassen::graph::StepGraph;
use strassen::graph_cache::{ExecutionRegime, GraphCache, GraphKey, RefSegmentMeta};
use strassen::nn::RopeTable;
use strassen::noise::Noise;
use strassen::scheduler::{MossSnappedSchedule, f32_to_bf16_bits};
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::DenoiseGeometry;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::fixture::{f32_to_bf16_bytes, noise_start_latent_bf16};
use strassen_components::media::encode_image_rgba;
use strassen_components::rope::persist_rope;
use strassen_components::schedule::truncate_schedule_for_denoise;
use strassen_components::vae::{
    SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle, VaeTileConfig,
};
use strassen_media::aspect::{DEFAULT_IMAGE_MEGAPIXELS, parse_aspect_pair};
use strassen_media::edit_frame::resolve_inherited_canvas_aspect;
use strassen_media::fit::SizeRule;
use strassen_media::image::{ImageOutputFormat, decode_image_file_rgb};
use strassen_media::resize::{RoundingMode, downsample_rgb8_max_pixels, resize_cover_crop_rgb8};
use strassen_model::{
    BoundReferenceRecord, DenoiseConfig, DenoiseLoop, DenoiseStep, DenoiseStepOutput, ModelError,
    ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx, SlotPool,
    TextEncodeRequest, TextEncodeRgbImage, WeightSlots,
};

use crate::model::{
    MOSSImageTransformer, MossEndpoint, MossRefKvCache, MossStepLayout, MossVae, SLOT_LATENT_X,
    SLOT_REF_LATENTS, SLOT_TEXT_HIDDEN_COND, SLOT_TEXT_HIDDEN_UNCOND, build_moss_rope_table,
    moss_joint_positions_with_offset, moss_reference_positions, prepare_moss_control_rgb,
    prepare_moss_reference_rgb,
};
use crate::{
    LayoutRegion, MOSS_CONTROL_DEFAULT_GUIDANCE, MOSS_CONTROL_DEFAULT_STEPS,
    MOSS_CONTROL_NEGATIVE, MOSS_CONTROL_VISION_MAX_PIXELS, MOSS_DEFAULT_GUIDANCE,
    MOSS_DEFAULT_STEPS, MOSS_EDIT_DEFAULT_GUIDANCE, MOSS_EDIT_DEFAULT_MEGAPIXELS,
    MOSS_EDIT_DEFAULT_STEPS, MOSS_MAX_REFERENCES, MOSS_MAX_STEPS, MOSS_MAX_TEXT_TOKENS,
    MOSS_PATCH_PX, MOSS_REFERENCE_EDGE, MossImageConfig, compile_layout_prompt,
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
const MOSS_CORESIDENT_VAE_MIN_VRAM: u64 = 20 * 1024 * 1024 * 1024;
const MOSS_VAE_MIN_FREE_VRAM: u64 = 2 * 1024 * 1024 * 1024;

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Typed Wire Input Contracts (flattening cozy-model-catalog::models::moss_image)
// ============================================================================

/// Wire input contract for `moss-image/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "MOSS-Image from the text (`text_to_image`); with a control map, `control` under its kind's LoRA slot (at the map's strength); else with pictures mentioned, `edit` under the `edit_lora` slot (Moss-Image-Edit).",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct MossGenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image), alias = "image")]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

/// Wire input contract for `moss-image/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "MOSS-Image on a canvas: `generate` from the box, steered by its first control map when it has one, else an edit of its pictures when it mentions any.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct MossImageCanvasInputs {
    #[cozy(flatten)]
    pub catalog: ImageInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image), alias = "image")]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

/// Wire input contract for `moss-image/edit` (flattens catalog [`EditInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "edit",
    summary = "`generate` with pictures, Moss-Image-Edit stacked on `model` by its caller.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct MossEditInputs {
    #[cozy(flatten)]
    pub catalog: EditInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image), alias = "image")]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

/// Wire input contract for `moss-image/control` (flattens catalog [`ControlInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "control",
    summary = "`generate` under its first control map, the kind's adapter stacked on `model` by its caller.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct MossControlInputs {
    #[cozy(flatten)]
    pub catalog: ControlInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image), alias = "image")]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

/// Wire input contract for `moss-image/text_to_image` (flattens catalog [`TextToImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "text_to_image",
    summary = "MOSS-Image SFT, 50 Euler steps at CFG 3, with `regions` laid out as upstream's layout JSON.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct MossTextToImageInputs {
    #[cozy(flatten)]
    pub catalog: TextToImageInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image), alias = "image")]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

/// Wire input contract for `moss-image/image_to_image` (flattens catalog [`ImageToImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image_to_image",
    summary = "The picture remade from the prompt (`remake`): 50 Euler steps at CFG 3, those above `strength` skipped.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct MossImageToImageInputs {
    #[cozy(flatten)]
    pub catalog: ImageToImageInput,
    pub aspect_ratio: Option<AspectRatio>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

/// Wire input contract for `moss-image/upscale` (flattens catalog [`UpscaleInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "upscale",
    summary = "The picture larger: `remake` at the size asked, from `UPSCALE_PROMPT` (50-step schedule, CFG 3).",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct MossUpscaleInputs {
    #[cozy(flatten)]
    pub catalog: UpscaleInput,
    #[cozy(staged_media(image), alias = "instructions")]
    pub prompt: Option<PromptInput>,
    pub negative_prompt: Option<String>,
    pub aspect_ratio: Option<AspectRatio>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(default = true)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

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

/// Noise PRNG selection for MOSS-Image initial latents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MossNoiseSource {
    /// Legacy SplitMix64 + Box-Muller (`Noise::splitmix64`, reproducing Cozy 0.28 / `54bf79feb5`
    /// `DeterministicNormalRng` saved seeds bit-for-bit).
    #[default]
    SplitMix64,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, parity mode).
    TorchCpu,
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

fn parse_role_is_edit(role: Option<&str>) -> std::result::Result<bool, String> {
    match role {
        None => Ok(false),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "reference" | "ref" => Ok(false),
            "edit" => Ok(true),
            other => Err(format!(
                "unsupported reference `role` {other:?} (expected `reference` or `edit`)"
            )),
        },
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

fn parse_prompt_references(prompt: PromptInput) -> Result<(String, Vec<PreparedReference>)> {
    let text = prompt.text;
    let mut out = Vec::with_capacity(prompt.references.len());
    let mut edit_idx: Option<usize> = None;
    for pref in prompt.references {
        let is_edit = parse_role_is_edit(pref.role.as_deref()).map_err(ModelError::InvalidInput)?;
        if is_edit {
            if edit_idx.is_some() {
                return Err(ModelError::InvalidInput(
                    "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                ));
            }
            edit_idx = Some(out.len());
        }
        out.push(PreparedReference {
            media: pref.media,
            is_edit,
        });
    }
    if out.len() > MOSS_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "MOSS-Image supports at most {MOSS_MAX_REFERENCES} reference images (got {})",
            out.len()
        )));
    }
    if let Some(idx) = edit_idx
        && idx > 0
    {
        let edited = out.remove(idx);
        out.insert(0, edited);
    }
    Ok((text, out))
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

fn parse_aspect_pair_u32(aspect_ratio: Option<&AspectRatio>) -> (u32, u32) {
    let Some(ar) = aspect_ratio else {
        return (1, 1);
    };
    let Ok((aw, ah)) = parse_aspect_pair(ar.as_str()) else {
        return (1, 1);
    };
    let scale = 1000.0;
    let w = (aw * scale).round().max(1.0) as u32;
    let h = (ah * scale).round().max(1.0) as u32;
    (w, h)
}

#[allow(clippy::too_many_arguments)]
fn normalize_moss_request(
    entrypoint: &str,
    prompt_input: PromptInput,
    negative_prompt: Option<String>,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    seed_opt: Option<u64>,
    steps_opt: Option<i64>,
    guidance_opt: Option<f64>,
    num_images: u32,
    turbo: bool,
    direct_references: Option<Vec<Value>>,
    control_raw: Vec<Value>,
    init_image: Option<StagedMedia>,
    denoise_opt: Option<f64>,
    upscale: bool,
    regions_raw: Option<Vec<Value>>,
    output_format_opt: Option<String>,
) -> Result<NormalizedMossRequest> {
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
    let denoise = match denoise_opt {
        Some(d) => {
            if !d.is_finite() || d <= 0.0 || d > 1.0 {
                return Err(ModelError::InvalidInput(format!(
                    "`denoise` ({d}) must be finite and in (0.0, 1.0]"
                )));
            }
            d
        }
        None => default_denoise,
    };

    let output_format = match output_format_opt.as_deref() {
        Some(raw) => ImageFormat::parse(raw)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "MOSS-Image supports lossless `webp` or `png` output_format".into(),
        ));
    }

    let is_edit = !references.is_empty() && !is_control;

    let default_steps = if is_control {
        MOSS_CONTROL_DEFAULT_STEPS
    } else if is_edit {
        MOSS_EDIT_DEFAULT_STEPS
    } else {
        MOSS_DEFAULT_STEPS
    };
    let steps = match steps_opt {
        Some(s) => {
            if s < 1 || s > MOSS_MAX_STEPS as i64 {
                return Err(ModelError::InvalidInput(format!(
                    "`steps` ({s}) must be in 1..={MOSS_MAX_STEPS}"
                )));
            }
            s as usize
        }
        None => default_steps,
    };

    let default_guidance = if is_control {
        MOSS_CONTROL_DEFAULT_GUIDANCE
    } else if is_edit {
        MOSS_EDIT_DEFAULT_GUIDANCE
    } else {
        MOSS_DEFAULT_GUIDANCE
    };
    let guidance_scale = match guidance_opt {
        Some(g) => {
            if !g.is_finite() || !(0.0..=50.0).contains(&g) {
                return Err(ModelError::InvalidInput(format!(
                    "`guidance` ({g}) must be finite and in 0.0..=50.0"
                )));
            }
            g as f32
        }
        None => default_guidance,
    };

    let target_mp = megapixels.unwrap_or(MOSS_EDIT_DEFAULT_MEGAPIXELS);
    if !target_mp.is_finite() || target_mp <= 0.0 || target_mp > 16.0 {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({target_mp}) must be finite and in (0.0, 16.0]"
        )));
    }
    let (rw, rh) = parse_aspect_pair_u32(aspect_ratio.as_ref());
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
        turbo,
        upscale,
        denoise,
        has_edit_target,
        references,
        controls,
        init_image,
        regions,
        output_format,
        adjustments,
    })
}

fn probe_staged_image_dims(media: &StagedMedia) -> Option<(u32, u32)> {
    let res = media.resolved()?;
    res.width
        .zip(res.height)
        .filter(|&(w, h)| w > 0 && h > 0)
        .or_else(|| {
            res.path()
                .and_then(strassen_media::image::probe_file)
                .filter(|h| h.width > 0 && h.height > 0)
                .map(|h| (h.width, h.height))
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

    // Pre-encode text only when no control VLM images need decoding first and no layout regions
    // depend on dynamic canvas dimensions.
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

fn consume_generate_inputs(inputs: MossGenerateInputs) -> Result<NormalizedMossRequest> {
    let MossGenerateInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        references,
        init_image,
        denoise,
        upscale,
        output_format,
    } = inputs.into_fields();
    let cozy_model_catalog::models::moss_image::GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        guidance,
        negative_prompt,
        regions,
        control,
    } = catalog.into_fields();
    normalize_moss_request(
        "generate",
        prompt,
        negative_prompt,
        aspect_ratio,
        megapixels,
        width,
        height,
        seed,
        steps,
        guidance,
        num_images,
        turbo,
        references,
        control,
        init_image,
        denoise,
        upscale,
        regions,
        output_format,
    )
}

fn consume_image_inputs(inputs: MossImageCanvasInputs) -> Result<NormalizedMossRequest> {
    let MossImageCanvasInputsFields {
        catalog,
        width,
        height,
        num_images,
        steps,
        guidance,
        turbo,
        references,
        init_image,
        denoise,
        upscale,
        output_format,
    } = inputs.into_fields();
    let cozy_model_catalog::models::moss_image::ImageInputFields {
        instructions,
        aspect_ratio,
        megapixels,
        negative_prompt,
        seed,
        control,
        regions,
    } = catalog.into_fields();
    normalize_moss_request(
        "image",
        instructions,
        negative_prompt,
        aspect_ratio,
        Some(megapixels as f64),
        width,
        height,
        seed,
        steps,
        guidance,
        num_images,
        turbo,
        references,
        control,
        init_image,
        denoise,
        upscale,
        regions,
        output_format,
    )
}

fn consume_edit_inputs(inputs: MossEditInputs) -> Result<NormalizedMossRequest> {
    let MossEditInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        references,
        init_image,
        denoise,
        upscale,
        output_format,
    } = inputs.into_fields();
    let cozy_model_catalog::models::moss_image::EditInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        guidance,
        negative_prompt,
        regions,
        control,
    } = catalog.into_fields();
    normalize_moss_request(
        "edit",
        prompt,
        negative_prompt,
        aspect_ratio,
        megapixels,
        width,
        height,
        seed,
        steps,
        guidance,
        num_images,
        turbo,
        references,
        control,
        init_image,
        denoise,
        upscale,
        regions,
        output_format,
    )
}

fn consume_control_inputs(inputs: MossControlInputs) -> Result<NormalizedMossRequest> {
    let MossControlInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        references,
        init_image,
        denoise,
        upscale,
        output_format,
    } = inputs.into_fields();
    let cozy_model_catalog::models::moss_image::ControlInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        guidance,
        negative_prompt,
        regions,
        control,
    } = catalog.into_fields();
    normalize_moss_request(
        "control",
        prompt,
        negative_prompt,
        aspect_ratio,
        megapixels,
        width,
        height,
        seed,
        steps,
        guidance,
        num_images,
        turbo,
        references,
        control,
        init_image,
        denoise,
        upscale,
        regions,
        output_format,
    )
}

fn consume_text_to_image_inputs(inputs: MossTextToImageInputs) -> Result<NormalizedMossRequest> {
    let MossTextToImageInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        references,
        init_image,
        denoise,
        upscale,
        output_format,
    } = inputs.into_fields();
    let cozy_model_catalog::models::moss_image::TextToImageInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        guidance,
        negative_prompt,
        regions,
        control,
    } = catalog.into_fields();
    normalize_moss_request(
        "text_to_image",
        prompt,
        negative_prompt,
        aspect_ratio,
        megapixels,
        width,
        height,
        seed,
        steps,
        guidance,
        num_images,
        turbo,
        references,
        control,
        init_image,
        denoise,
        upscale,
        regions,
        output_format,
    )
}

fn consume_i2i_inputs(inputs: MossImageToImageInputs) -> Result<NormalizedMossRequest> {
    let MossImageToImageInputsFields {
        catalog,
        aspect_ratio,
        width,
        height,
        num_images,
        turbo,
        upscale,
        output_format,
    } = inputs.into_fields();
    let cozy_model_catalog::models::moss_image::ImageToImageInputFields {
        image,
        prompt,
        strength,
        megapixels,
        steps,
        guidance,
        negative_prompt,
        seed,
    } = catalog.into_fields();
    normalize_moss_request(
        "image_to_image",
        PromptInput {
            text: prompt,
            references: Vec::new(),
        },
        negative_prompt,
        aspect_ratio,
        megapixels,
        width,
        height,
        seed,
        steps,
        guidance,
        num_images,
        turbo,
        None,
        Vec::new(),
        Some(image),
        Some(strength),
        upscale,
        None,
        output_format,
    )
}

fn consume_upscale_inputs(inputs: MossUpscaleInputs) -> Result<NormalizedMossRequest> {
    let MossUpscaleInputsFields {
        catalog,
        prompt,
        negative_prompt,
        aspect_ratio,
        width,
        height,
        num_images,
        steps,
        guidance,
        turbo,
        upscale,
        output_format,
    } = inputs.into_fields();
    let cozy_model_catalog::models::moss_image::UpscaleInputFields {
        image,
        megapixels,
        denoise,
        seed,
    } = catalog.into_fields();
    normalize_moss_request(
        "upscale",
        prompt.unwrap_or_default(),
        negative_prompt,
        aspect_ratio,
        Some(megapixels as f64),
        width,
        height,
        seed,
        steps,
        guidance,
        num_images,
        turbo,
        None,
        Vec::new(),
        Some(image),
        Some(denoise),
        upscale,
        None,
        output_format,
    )
}

// ============================================================================
// Resident Warm Session (`MossImageSession: ModelSession`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct MossRopeCacheKey {
    rows: usize,
    cols: usize,
    txt_tokens: usize,
    f_offset: i64,
}

/// Resident warm MOSS-Image execution session cached by `PluginHost`.
///
/// Field drop order is safety-critical: captured CUDA graphs, fixed-VA slots, cached RoPE tables,
/// reference KV cache, and VMM-backed transformer weights MUST drop strictly before `engine`.
pub struct MossImageSession {
    graph: StepGraph,
    graph_cache: GraphCache<()>,
    slots: SlotPool,
    cond_rope_cache: Option<(MossRopeCacheKey, RopeTable)>,
    uncond_rope_cache: Option<(MossRopeCacheKey, RopeTable)>,
    ref_kv: Option<MossRefKvCache>,
    ref_rope: Option<RopeTable>,
    ref_grids: Vec<(usize, usize)>,
    transformer: MOSSImageTransformer,
    shared_vae: Option<Arc<SharedFlux2VaeHandle>>,
    loras: Arc<LoraSet>,
    lora_epoch: u64,
    instance_id: u64,
    use_graphs: bool,
    engine: Arc<Engine>,
}

impl MossImageSession {
    /// Construct a new resident session directly from an already-loaded [`MOSSImageTransformer`].
    pub fn from_transformer(
        engine: Arc<Engine>,
        transformer: MOSSImageTransformer,
        shared_vae: Option<Arc<SharedFlux2VaeHandle>>,
    ) -> Self {
        let use_graphs = engine.is_cuda();
        Self {
            graph: StepGraph::new(use_graphs),
            graph_cache: GraphCache::new(8),
            slots: SlotPool::new(),
            cond_rope_cache: None,
            uncond_rope_cache: None,
            ref_kv: None,
            ref_rope: None,
            ref_grids: Vec::new(),
            transformer,
            shared_vae,
            loras: LoraSet::empty_arc(),
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            use_graphs,
            engine,
        }
    }

    /// Loaded MOSS-Image transformer configuration.
    pub fn config(&self) -> &MossImageConfig {
        &self.transformer.config
    }

    fn clear_graphs(&mut self) {
        let _ = self.engine.sync_compute();
        self.graph.clear_and_destroy(&self.engine);
        self.graph_cache.clear();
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
        self.loras = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.graph.clear_and_destroy(&self.engine);
        self.graph_cache.clear();
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.graph.clear_and_destroy(&self.engine);
        self.graph_cache.clear();
        self.slots.clear();
        self.cond_rope_cache = None;
        self.uncond_rope_cache = None;
        self.ref_kv = None;
        self.ref_rope = None;
        self.ref_grids.clear();
        self.engine.release_ephemeral_buffers();
        if let Some(vae) = self.shared_vae.take() {
            vae.engine.release_ephemeral_buffers();
            drop(vae);
        }
    }

    fn demote(&mut self) {
        self.release_scratch();
        let _ = self.engine.reclaim_own_vmm_weights();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// MOSS-Image ModelPlugin Implementation
// ============================================================================

/// Complete Strassen v1 [`ModelPlugin`] for **MOSS-Image** (`_/moss-image`).
#[derive(Debug, Clone)]
pub struct MossImagePlugin {
    noise_source: MossNoiseSource,
    schedule: MossSnappedSchedule,
}

impl Default for MossImagePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl MossImagePlugin {
    /// Construct the canonical MOSS-Image plugin (`MossNoiseSource::SplitMix64` default for
    /// Cozy 0.28 / `54bf79feb5` saved-seed continuity).
    pub fn new() -> Self {
        Self {
            noise_source: MossNoiseSource::SplitMix64,
            schedule: MossSnappedSchedule::default(),
        }
    }

    /// Select an explicit initial-latent PRNG source (`TorchCpu` or `SplitMix64`).
    pub const fn with_noise_source(mut self, source: MossNoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    fn sample_latent_noise_bf16(&self, seed: u64, elems: usize) -> Vec<u8> {
        let mut noise = match self.noise_source {
            MossNoiseSource::TorchCpu => Noise::torch_cpu(seed),
            MossNoiseSource::SplitMix64 => Noise::splitmix64(seed),
        };
        let vals = noise.randn_f32(elems);
        f32_to_bf16_bytes(&vals)
    }

    fn resolve_vae_handle(
        session_vae: &mut Option<Arc<SharedFlux2VaeHandle>>,
        weights: &WeightSlots,
        dit_engine: &Arc<Engine>,
    ) -> Result<Arc<SharedFlux2VaeHandle>> {
        if let Some(shared) =
            weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            *session_vae = Some(Arc::clone(&shared));
            return Ok(shared);
        }
        if let Some(existing) = session_vae.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let vae_ck = weights
            .checkpoint("vae")
            .or_else(|| weights.checkpoint("model"))
            .or_else(|| weights.checkpoint("transformer"))
            .ok_or_else(|| {
                ModelError::Weights(
                    "MOSS-Image requires either a shared MossVae resource or a bound `vae`/`model` checkpoint".into(),
                )
            })?;
        let vae_engine = Arc::clone(dit_engine);
        let vae = MossVae::from_checkpoint(Arc::clone(&vae_engine), Arc::clone(vae_ck))
            .map_err(|e| ModelError::Weights(format!("failed to load MossVae: {e}")))?;
        let handle = Arc::new(SharedFlux2VaeHandle {
            engine: vae_engine,
            vae: Arc::new(vae),
        });
        *session_vae = Some(Arc::clone(&handle));
        Ok(handle)
    }

    fn trim_dit_for_vae_if_tight(dit_engine: &Arc<Engine>) {
        dit_engine.release_ephemeral_buffers();
        let tight_budget = dit_engine.vram_budget_bytes() > 0
            && dit_engine.vram_budget_bytes() < MOSS_CORESIDENT_VAE_MIN_VRAM;
        let low_free = dit_engine
            .mem_info()
            .is_some_and(|(used, total)| total.saturating_sub(used) < MOSS_VAE_MIN_FREE_VRAM);
        if tight_budget || low_free {
            let _ = dit_engine.release_cudnn_scratch();
            let _ = dit_engine.reclaim_own_vmm_weights();
        }
    }

    fn require_session_mut<'a>(ctx: &'a mut RunCtx<'_>) -> Result<&'a mut MossImageSession> {
        ctx.session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<MossImageSession>())
            .ok_or_else(|| {
                ModelError::Execution(
                    "MOSS-Image requires a resident MossImageSession attached to RunCtx".into(),
                )
            })
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedMossRequest,
    ) -> Result<ModelOutput> {
        let endpoint = req.resolved_endpoint();
        let is_control = req.is_control();
        let is_edit = req.is_edit();

        // 1. Decode staged media (init_image, references, controls) and resolve effective dimensions.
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

        // Control adapters read control maps only — never decode/encode mentioned subject
        // references when a control map is active (matching `54bf79feb5:moss_image_app.rs:884-892`).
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

        // Prepare full-canvas control RGB maps (for t=0 reference KV cache) + 384² VLM thumbnails
        // (for Qwen3.5 vision conditioning in both positive and negative branches).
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

        // 2. Compile prompt (layout JSON on pure T2I; caption verbatim on edit/control).
        let base_prompt = req.effective_prompt();
        let compiled_prompt = if is_edit || is_control {
            base_prompt
        } else {
            compile_layout_prompt(&base_prompt, &req.regions, eff_w, eff_h)?
        };
        let effective_negative = req.effective_negative_prompt();

        let (model_cfg, dit_dominant_lane, session_loras, session_lora_epoch, session_instance_id, use_graphs) = {
            let sess = Self::require_session_mut(ctx)?;
            (
                sess.transformer.config.clone(),
                sess.transformer.manifest.dominant_lane(),
                Arc::clone(&sess.loras),
                sess.lora_epoch,
                sess.instance_id,
                sess.use_graphs,
            )
        };
        let expected_dim = model_cfg.text_dim;

        // 3. Encode positive (and optional negative) Qwen3.5-9B conditioning in ONE `encode_batch`
        //    checkout so CFG avoids post-TE VRAM reclaim between pos & neg prompts.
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

        let (uncond_txt_tokens, neg_bf16) = if let Some(ref neg) = neg_out {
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
            (Some(ut), Some(nb))
        } else {
            (None, None)
        };

        // 4. Configure `StepCtx` with live attention policy, quant policy, LoRAs, and cancellation.
        let dit_engine = Arc::clone(ctx.engine());
        let quant_policy = ctx.quant_policy().clone();
        let dit_lane = quant_policy.resolve_lane("", dit_dominant_lane, dit_engine.arch());
        let mut attn_policy = AttentionPolicy::from_table_for_lane(
            ModelWorkload::ImageDit,
            ctx.profile(),
            dit_engine.arch(),
            dit_lane,
        );
        if let Some(backend) = ctx.attention_backend() {
            attn_policy = attn_policy.with_validated_backend(backend, dit_engine.arch())?;
        }
        let attn_policy_hash = hash_attention_policy(&attn_policy);
        let effective_loras = if ctx.loras().is_empty() {
            session_loras
        } else {
            Arc::clone(ctx.loras())
        };
        let cancel_tok = Arc::clone(ctx.cancellation());
        {
            let step_ctx = ctx.step_ctx_mut();
            step_ctx.replace_quant_policy(quant_policy);
            step_ctx.replace_attn_policy(attn_policy);
            step_ctx.set_loras(Arc::clone(&effective_loras));
            step_ctx.set_cancel(cancel_tok);
            step_ctx.begin_step();
        }

        // 5. Resolve shared/bound MossVae and encode any reference/control/start-frame images.
        let needs_vae_for_inputs =
            !decoded_refs.is_empty() || !prepared_controls.is_empty() || decoded_init.is_some();
        let vae_handle = if needs_vae_for_inputs
            || ctx
                .weights()
                .resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
                .is_some()
            || ctx.weights().has_slot("vae")
            || ctx.weights().has_slot("model")
        {
            let weights_clone = ctx.weights().clone();
            let sess = Self::require_session_mut(ctx)?;
            Some(Self::resolve_vae_handle(
                &mut sess.shared_vae,
                &weights_clone,
                &dit_engine,
            )?)
        } else {
            None
        };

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
            Self::trim_dit_for_vae_if_tight(&dit_engine);
            let enc_ctx = StepCtx::with_engine(Arc::clone(&vae.engine), 64 * 1024 * 1024)?;

            // Control maps first (at full output canvas, no 512 px cap).
            for (cw, ch, crgb) in &prepared_controls {
                enc_ctx.begin_step();
                let (toks, rr, rc) = vae.vae.encode_rgb8_to_tokens(&enc_ctx, crgb, *cw, *ch)?;
                ref_tokens_bf16.extend_from_slice(&toks);
                ref_grids.push((rr as usize, rc as usize));
            }
            // Edit references (512 px max longest edge, 16px grid).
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
            // StartFrame (image_to_image / upscale); on upscale with no other refs, also condition
            // reference KV cache on the resized canvas.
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
            vae.engine.release_ephemeral_buffers();
        }
        let total_ref_tokens: usize = ref_grids.iter().map(|&(r, c)| r * c).sum();

        // 6. Build persistent RoPE tables, prepare fixed-VA `SlotPool` (`MossStepLayout`),
        //    project text embeddings through 2-block `TextProjection`, and precompute t=0 `MossRefKvCache`.
        let use_ai_toolkit_rope = endpoint == MossEndpoint::Control && total_ref_tokens > 0;
        let cond_f_offset = if use_ai_toolkit_rope {
            -(cond_txt_tokens as i64)
        } else {
            0
        };

        let (layout, warm_slots, graph_cache) = {
            let (step_ctx, sess_opt) = ctx.step_ctx_and_session_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<MossImageSession>())
                .ok_or_else(|| {
                    ModelError::Execution("MOSS-Image requires MossImageSession attached".into())
                })?;
            step_ctx.begin_step();

            let mut rope_reallocated = false;
            let cond_rope_key = MossRopeCacheKey {
                rows,
                cols,
                txt_tokens: cond_txt_tokens,
                f_offset: cond_f_offset,
            };
            let rope_cond = if let Some((cached_key, cached_rope)) = sess.cond_rope_cache.as_ref()
                && cached_key == &cond_rope_key
            {
                cached_rope.clone()
            } else {
                let cond_pos =
                    moss_joint_positions_with_offset(rows, cols, cond_txt_tokens, cond_f_offset);
                let built = persist_rope(
                    step_ctx,
                    &build_moss_rope_table(step_ctx, &model_cfg, &cond_pos)?,
                )?;
                sess.cond_rope_cache = Some((cond_rope_key, built.clone()));
                rope_reallocated = true;
                built
            };
            let rope_uncond = match uncond_txt_tokens {
                Some(ut) if ut == cond_txt_tokens => Some(rope_cond.clone()),
                Some(ut) => {
                    let uncond_f_offset = if use_ai_toolkit_rope {
                        -(ut as i64)
                    } else {
                        0
                    };
                    let uncond_rope_key = MossRopeCacheKey {
                        rows,
                        cols,
                        txt_tokens: ut,
                        f_offset: uncond_f_offset,
                    };
                    if let Some((cached_key, cached_rope)) = sess.uncond_rope_cache.as_ref()
                        && cached_key == &uncond_rope_key
                    {
                        Some(cached_rope.clone())
                    } else {
                        let uncond_pos =
                            moss_joint_positions_with_offset(rows, cols, ut, uncond_f_offset);
                        let built = persist_rope(
                            step_ctx,
                            &build_moss_rope_table(step_ctx, &model_cfg, &uncond_pos)?,
                        )?;
                        sess.uncond_rope_cache = Some((uncond_rope_key, built.clone()));
                        rope_reallocated = true;
                        Some(built)
                    }
                }
                None => None,
            };

            let (layout, mut any_reallocated) = MossStepLayout::prepare(
                &mut sess.slots,
                step_ctx,
                &model_cfg,
                img_tokens,
                cond_txt_tokens,
                rope_cond,
                uncond_txt_tokens,
                rope_uncond,
                total_ref_tokens,
            )?;
            any_reallocated |= rope_reallocated;

            if total_ref_tokens > 0 {
                let need_new_kv = sess
                    .ref_kv
                    .as_ref()
                    .is_none_or(|kv| kv.ref_tokens != total_ref_tokens);
                if need_new_kv {
                    sess.ref_kv = Some(MossRefKvCache::allocate(
                        step_ctx,
                        &model_cfg,
                        total_ref_tokens,
                    )?);
                    any_reallocated = true;
                }
                if sess.ref_grids != ref_grids || sess.ref_rope.is_none() {
                    let ref_pos = moss_reference_positions(&ref_grids);
                    sess.ref_rope = Some(persist_rope(
                        step_ctx,
                        &build_moss_rope_table(step_ctx, &model_cfg, &ref_pos)?,
                    )?);
                    sess.ref_grids = ref_grids.clone();
                    any_reallocated = true;
                }
            } else if sess.ref_kv.is_some() {
                sess.ref_kv = None;
                sess.ref_rope = None;
                sess.ref_grids.clear();
                any_reallocated = true;
            }

            if any_reallocated {
                sess.clear_graphs();
            }

            if total_ref_tokens > 0 {
                let mut ref_lat = sess
                    .slots
                    .get(SLOT_REF_LATENTS)
                    .cloned()
                    .ok_or_else(|| {
                        ModelError::Execution("MOSS SlotPool missing ref_latents".into())
                    })?;
                step_ctx.upload_bf16_into(&mut ref_lat, &ref_tokens_bf16)?;
                let ref_rope = sess.ref_rope.as_ref().expect("allocated ref_rope");
                let ref_kv = sess.ref_kv.as_mut().expect("allocated ref_kv");
                sess.transformer
                    .precompute_ref_kv_into(step_ctx, &ref_lat, ref_rope, ref_kv, None)?;
            }

            step_ctx.begin_step();
            let pos_t = step_ctx.from_host_bf16(&pos_bf16, [cond_txt_tokens, expected_dim])?;
            let mut text_cond_dst = sess
                .slots
                .get(SLOT_TEXT_HIDDEN_COND)
                .cloned()
                .ok_or_else(|| {
                    ModelError::Execution("MOSS SlotPool missing text_hidden_cond".into())
                })?;
            sess.transformer.encode_text_into_with_offset(
                step_ctx,
                &pos_t,
                &mut text_cond_dst,
                cond_f_offset,
            )?;

            if let (Some(ut), Some(nb)) = (uncond_txt_tokens, neg_bf16.as_ref()) {
                let uncond_f_offset = if use_ai_toolkit_rope {
                    -(ut as i64)
                } else {
                    0
                };
                let neg_t = step_ctx.from_host_bf16(nb, [ut, expected_dim])?;
                let mut text_uncond_dst = sess
                    .slots
                    .get(SLOT_TEXT_HIDDEN_UNCOND)
                    .cloned()
                    .ok_or_else(|| {
                        ModelError::Execution("MOSS SlotPool missing text_hidden_uncond".into())
                    })?;
                sess.transformer.encode_text_into_with_offset(
                    step_ctx,
                    &neg_t,
                    &mut text_uncond_dst,
                    uncond_f_offset,
                )?;
            }

            let slots_taken = std::mem::take(&mut sess.slots);
            let cache_taken = std::mem::replace(&mut sess.graph_cache, GraphCache::new(8));
            (layout, slots_taken, cache_taken)
        };

        dit_engine.set_planned_denoise_steps(Some(req.steps.max(1)));

        // 7. Build MOSS snapped sigma schedule (`shift = 5.0` -> `1000`-step grid), optionally
        //    truncated for img2img / upscale `denoise < 1.0`.
        let mut sigmas = self.schedule.sigmas(req.steps.max(1));
        if start_latent_bf16.is_some() && req.denoise < 1.0 {
            sigmas = truncate_schedule_for_denoise(&sigmas, req.denoise)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        }
        let actual_steps = sigmas.len().saturating_sub(1).max(1);
        let time_scale = self.schedule.num_train_timesteps.max(1) as f64;
        let schedule = TimestepSchedule::from_sigmas(sigmas.clone())
            .map_err(|e| ModelError::InvalidInput(format!("invalid MOSS schedule: {e}")))?;

        let mut denoiser = DenoiseLoop::new(DenoiseConfig::default())
            .with_slots(warm_slots)
            .with_graph_cache(&graph_cache);

        let num_images = req.num_images.max(1);
        let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;

        let batch_result: Result<()> = (|| {
            for img_idx in 0..num_images {
                if ctx.is_cancelled() {
                    return Err(ModelError::Cancelled);
                }
                let img_seed = req.seed.wrapping_add(u64::from(img_idx));
                let noise_bf16 =
                    self.sample_latent_noise_bf16(img_seed, img_tokens * latent_channels);
                let init_bf16 = match start_latent_bf16.as_deref() {
                    Some(start_bf16) if req.denoise < 1.0 => {
                        noise_start_latent_bf16(start_bf16, &noise_bf16, sigmas[0])
                            .map_err(|e| ModelError::Execution(e.to_string()))?
                    }
                    _ => noise_bf16,
                };
                if let Some(mut lat_slot) = denoiser.slots().get(SLOT_LATENT_X).cloned() {
                    ctx.step_ctx().upload_bf16_into(&mut lat_slot, &init_bf16)?;
                }

                ctx.set_stage("denoising");
                let _plan_guard = dit_engine.denoise_plan_guard();
                let loras_for_resume = Arc::clone(&effective_loras);
                let last_step_completed = Cell::new(0usize);
                let mut v0_captured: Option<Vec<f32>> = None;

                let key_fn = move |step: &DenoiseStep| {
                    let tag = match (endpoint, use_cfg) {
                        (MossEndpoint::Control, true) => "control_cfg",
                        (MossEndpoint::Control, false) => "control",
                        (MossEndpoint::Edit, true) => "edit_cfg",
                        (MossEndpoint::Edit, false) => "edit",
                        (MossEndpoint::Upscale, true) => "upscale_cfg",
                        (MossEndpoint::Upscale, false) => "upscale",
                        (MossEndpoint::ImageToImage, true) => "i2i_cfg",
                        (MossEndpoint::ImageToImage, false) => "i2i",
                        (MossEndpoint::TextToImage, true) => "t2i_cfg",
                        (MossEndpoint::TextToImage, false) => "t2i",
                    };
                    let mut segs = vec![
                        RefSegmentMeta {
                            role_tag: 1,
                            token_len: img_tokens,
                            start_offset: 0,
                        },
                        RefSegmentMeta {
                            role_tag: 2,
                            token_len: cond_txt_tokens,
                            start_offset: img_tokens,
                        },
                    ];
                    if let Some(ut) = uncond_txt_tokens {
                        segs.push(RefSegmentMeta {
                            role_tag: 3,
                            token_len: ut,
                            start_offset: img_tokens + cond_txt_tokens,
                        });
                    }
                    if total_ref_tokens > 0 {
                        segs.push(RefSegmentMeta {
                            role_tag: 4,
                            token_len: total_ref_tokens,
                            start_offset: 0,
                        });
                    }
                    let regime = ExecutionRegime::new(tag).with_segments(segs);
                    GraphKey::builder(0, 0)
                        .model_instance_id(session_instance_id)
                        .regime(&regime)
                        .lora_epoch(session_lora_epoch)
                        .scratch_gen(step.slot_pool_epoch)
                        .attention_policy_hash(attn_policy_hash)
                        .build()
                };

                denoiser.run(
                    ctx,
                    &schedule,
                    None,
                    Some(key_fn),
                    |c| {
                        let eng = Arc::clone(c.engine());
                        eng.sync_compute()?;
                        if let Some(sess) = c
                            .session_mut()
                            .and_then(|s| s.as_any_mut().downcast_mut::<MossImageSession>())
                        {
                            sess.transformer.suspend_vmm_plans();
                        }
                        Ok(eng.reclaim_own_vmm_weights() as u64)
                    },
                    |c| {
                        let allow_plan_activate = !use_graphs || last_step_completed.get() >= 1;
                        if let Some(sess) = c
                            .session_mut()
                            .and_then(|s| s.as_any_mut().downcast_mut::<MossImageSession>())
                        {
                            sess.transformer
                                .resume_vmm_plans(&loras_for_resume, allow_plan_activate)?;
                        }
                        Ok(())
                    },
                    |c, slots, step| {
                        let timestep = (step.sigma_now * time_scale) as f32;
                        let dt = (step.sigma_next - step.sigma_now) as f32;
                        let capture_v0 = c.tap_enabled() && img_idx == 0 && step.step_index == 0;
                        let v0 = {
                            let (step_ctx, sess_opt) = c.step_ctx_and_session_mut();
                            let sess = sess_opt
                                .and_then(|s| s.as_any_mut().downcast_mut::<MossImageSession>())
                                .ok_or_else(|| {
                                    ModelError::Execution(
                                        "MossImageSession missing during denoise step".into(),
                                    )
                                })?;
                            let graphs = sess.use_graphs.then_some(&mut sess.graph);
                            if use_cfg {
                                sess.transformer.denoise_step_cfg(
                                    step_ctx,
                                    slots,
                                    &layout,
                                    graphs,
                                    timestep,
                                    req.guidance_scale,
                                    dt,
                                    sess.ref_kv.as_ref(),
                                    step.step_index,
                                    actual_steps,
                                    capture_v0,
                                )?
                            } else {
                                sess.transformer.denoise_step(
                                    step_ctx,
                                    slots,
                                    &layout,
                                    graphs,
                                    timestep,
                                    dt,
                                    sess.ref_kv.as_ref(),
                                    step.step_index,
                                    actual_steps,
                                    capture_v0,
                                )?
                            }
                        };
                        if let Some(v) = v0 {
                            v0_captured = Some(v);
                        }
                        last_step_completed.set(step.step_index);
                        Ok(DenoiseStepOutput::default())
                    },
                )?;
                drop(_plan_guard);
                dit_engine.sync_compute()?;

                peak_vram_bytes = peak_vram_bytes
                    .max(ctx.step_ctx().telemetry().scratch_high_water_bytes as u64);
                if let Some((used, _)) = dit_engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }

                if let Some(v0) = v0_captured {
                    ctx.tap_f32("v.step0", Some(0), vec![img_tokens, latent_channels], &v0);
                }

                let lat_slot = denoiser.slots().get(SLOT_LATENT_X).ok_or_else(|| {
                    ModelError::Execution("MOSS-Image SlotPool missing latent_x after denoise".into())
                })?;
                let latent_f32 = ctx.step_ctx().to_host_f32(lat_slot)?;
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
            Ok(())
        })();

        // Always return fixed-VA `SlotPool` and `GraphCache` to `MossImageSession`!
        let reclaimed_slots = denoiser.into_slots();
        if let Some(sess) = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<MossImageSession>())
        {
            sess.slots = reclaimed_slots;
            sess.graph_cache = graph_cache;
        }
        batch_result?;

        // 8. Decode every denoised latent through `MossVae`, encode PNG/WebP, and emit!
        Self::trim_dit_for_vae_if_tight(&dit_engine);
        let tile_cfg = VaeTileConfig::full();
        let media_fmt = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };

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
                vae.engine.release_ephemeral_buffers();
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

            if idx == 0 && ctx.tap_enabled() {
                let img_f32: Vec<f32> = rgba8.iter().map(|&b| f32::from(b) / 255.0).collect();
                ctx.tap_f32(
                    "image",
                    None,
                    vec![out_h as usize, out_w as usize, 4],
                    &img_f32,
                );
                let mut rgb8 = Vec::with_capacity((out_w as usize) * (out_h as usize) * 3);
                for px in rgba8.as_chunks::<4>().0 {
                    rgb8.extend_from_slice(&px[..3]);
                }
                ctx.tap_recorder_mut().set_decoded_rgb(rgb8);
            }

            let encoded_bytes = encode_image_rgba(&rgba8, out_w, out_h, media_fmt).map_err(|e| {
                ModelError::Execution(format!("MOSS-Image image encode failed: {e}"))
            })?;
            ctx.set_stage("decoding");
            ctx.progress(idx + 1, num_images as usize);
            let artifact = ctx.emit_image(
                encoded_bytes,
                req.output_format,
                out_w,
                out_h,
                Some(img_seed),
                Some(compiled_prompt.clone()),
            )?;
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = compiled_prompt;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.steps = req.steps;
        meta_mut.guidance_scale = req.guidance_scale;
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

fn decode_staged_image_rgb(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>, String)> {
    let resolved = media.resolved().ok_or_else(|| {
        ModelError::InvalidInput(format!("staged image `{}` was not resolved", media.id()))
    })?;
    let path = resolved.path().ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "staged image `{}` has no backing file path",
            media.id()
        ))
    })?;
    let file_bytes = std::fs::read(path).map_err(|e| {
        ModelError::Execution(format!("read staged image {}: {e}", path.display()))
    })?;
    let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&file_bytes));
    let (w, h, rgb) = decode_image_file_rgb(path).map_err(|e| {
        ModelError::Execution(format!("decode staged image {}: {e}", path.display()))
    })?;
    Ok((w, h, rgb, digest))
}

fn hash_attention_policy(policy: &AttentionPolicy) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let repr = format!("{policy:?}");
    let mut h = FNV_OFFSET;
    for &b in repr.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

impl ModelPlugin for MossImagePlugin {
    type Inputs = MossGenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &MOSS_IMAGE_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "generate" => Some(MossGenerateInputs::FIELDS),
            "image" => Some(MossImageCanvasInputs::FIELDS),
            "edit" => Some(MossEditInputs::FIELDS),
            "control" => Some(MossControlInputs::FIELDS),
            "text_to_image" => Some(MossTextToImageInputs::FIELDS),
            "image_to_image" => Some(MossImageToImageInputs::FIELDS),
            "upscale" => Some(MossUpscaleInputs::FIELDS),
            _ => None,
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let transformer = if let Some(ckpt) = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
        {
            #[cfg(feature = "cuda")]
            {
                let comp_name = weights
                    .component_name("transformer")
                    .or_else(|| weights.component_name("model"))
                    .unwrap_or("transformer");
                let dit_comp = ckpt
                    .component(comp_name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let dit_cfg = MossImageConfig::from_component(dit_comp)?;
                let quant_policy = weights
                    .resource::<QuantPolicy>("quant_policy")
                    .map(|q| (*q).clone())
                    .unwrap_or_else(QuantPolicy::auto);
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(ckpt),
                    comp_name,
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                MOSSImageTransformer::load(dit_cfg, &loader)?
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ckpt;
                return Err(ModelError::Execution(
                    "MOSS-Image live checkpoint loading requires a CUDA build (`--features cuda`)"
                        .into(),
                ));
            }
        } else if let Some(loader) = weights.loader("transformer") {
            let cfg = weights
                .resource::<MossImageConfig>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(MossImageConfig::production);
            MOSSImageTransformer::load(cfg, loader)?
        } else {
            return Err(ModelError::Weights(
                "MOSS-Image load_session requires a bound `transformer` or `model` slot".into(),
            ));
        };

        let shared_vae = weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY);
        Ok(Box::new(MossImageSession::from_transformer(
            engine,
            transformer,
            shared_vae,
        )))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = if entrypoint.is_empty() {
            "generate"
        } else {
            entrypoint
        };
        let normalized_payload = if payload.is_null() {
            json!({})
        } else {
            payload
        };
        if let Some(obj) = normalized_payload.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some(ep), k)?;
            }
        }

        let normalized = match ep {
            "generate" => {
                let inputs = MossGenerateInputs::from_wire_value(normalized_payload)?;
                consume_generate_inputs(inputs)?
            }
            "image" => {
                let inputs = MossImageCanvasInputs::from_wire_value(normalized_payload)?;
                consume_image_inputs(inputs)?
            }
            "edit" => {
                let inputs = MossEditInputs::from_wire_value(normalized_payload)?;
                consume_edit_inputs(inputs)?
            }
            "control" => {
                let inputs = MossControlInputs::from_wire_value(normalized_payload)?;
                consume_control_inputs(inputs)?
            }
            "text_to_image" => {
                let inputs = MossTextToImageInputs::from_wire_value(normalized_payload)?;
                consume_text_to_image_inputs(inputs)?
            }
            "image_to_image" | "img2img" => {
                let inputs = MossImageToImageInputs::from_wire_value(normalized_payload)?;
                consume_i2i_inputs(inputs)?
            }
            "upscale" => {
                let inputs = MossUpscaleInputs::from_wire_value(normalized_payload)?;
                consume_upscale_inputs(inputs)?
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (expected `generate`, `image`, `edit`, `control`, `text_to_image`, `image_to_image`, or `upscale`)",
                    self.spec().id
                )));
            }
        };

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
        let req = prepared
            .request
            .downcast_mut::<NormalizedMossRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "MOSS-Image received mismatched prepared request type".into(),
                )
            })?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        for (i, c) in req.controls.iter_mut().enumerate() {
            c.media
                .resolve(&format!("control[{i}].image"), MediaKind::Image, staged)?;
        }
        if let Some(ref mut init) = req.init_image {
            init.resolve("init_image", MediaKind::Image, staged)?;
        }
        let first_ref_dims = (!req.is_control())
            .then(|| req.references.first().and_then(|r| probe_staged_image_dims(&r.media)))
            .flatten();
        let first_ctrl_dims = req.controls.first().and_then(|c| probe_staged_image_dims(&c.media));
        let init_dims = req.init_image.as_ref().and_then(probe_staged_image_dims);
        if let Ok((w, h)) = req.resolve_effective_dimensions(first_ref_dims, first_ctrl_dims, init_dims) {
            prepared.geometry = Some(
                DenoiseGeometry::image(w, h)
                    .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
                    .with_reference_tokens(estimate_moss_reference_tokens(w, h, req))
                    .with_batch(if req.guidance_scale > 1.0 { 2 } else { 1 }),
            );
        }
        prepared.lora_activations = req.companion_lora_activations();
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedMossRequest>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "MOSS-Image received mismatched prepared request type".into(),
                )
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let mut req = consume_generate_inputs(inputs)?;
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
            init.resolve("init_image", MediaKind::Image, ctx.staged_inputs())?;
        }
        self.execute_normalized(ctx, req)
    }
}

#[cfg(test)]
mod plugin_regression_tests {
    use cozy_plugin_spec::ResolvedStagedMedia;

    use super::*;

    #[test]
    fn moss_control_mode_skips_subject_refs_plans_probed_tokens_and_matches_54bf79feb5_rng() {
        let plugin = MossImagePlugin::new();
        assert_eq!(
            plugin.sample_latent_noise_bf16(42, 32),
            f32_to_bf16_bytes(&strassen::noise::legacy_deterministic_normal_f32(42, 32)),
        );

        let meta = PrepareMeta::default();
        let mut staged = StagedInputs::new();
        for (id, w, h) in [("ref0", 1920, 1080), ("ctrl0", 1024, 1024)] {
            let mut m = ResolvedStagedMedia::from_path(id, MediaKind::Image, std::path::PathBuf::from(format!("/tmp/{id}.png")));
            (m.width, m.height) = (Some(w), Some(h));
            staged.insert(m);
        }

        let prompt = json!({
            "text": "restyle <hero>",
            "references": [{"key": "hero", "type": "image", "file": "ref0", "role": "edit"}]
        });
        let mut ctrl_prep = plugin
            .prepare("generate", json!({"prompt": prompt, "width": 1024, "height": 1024, "control": [{"kind": "depth", "image": {"file": "ctrl0"}}]}), &meta)
            .unwrap();
        assert!(ctrl_prep.features.get("edit_preserve").is_none());
        ModelPlugin::resolve_staged_prepared(&plugin, &mut ctrl_prep, &staged).unwrap();
        assert_eq!(ctrl_prep.geometry.as_ref().unwrap().reference_tokens, (1024 / 16) * (1024 / 16));

        let mut edit_prep = plugin
            .prepare("generate", json!({"prompt": prompt, "width": 1024, "height": 1024}), &meta)
            .unwrap();
        assert_eq!(edit_prep.features["edit_preserve"], json!(true));
        ModelPlugin::resolve_staged_prepared(&plugin, &mut edit_prep, &staged).unwrap();
        assert_eq!(edit_prep.geometry.as_ref().unwrap().reference_tokens, (512 / 16) * (288 / 16));
    }
}
