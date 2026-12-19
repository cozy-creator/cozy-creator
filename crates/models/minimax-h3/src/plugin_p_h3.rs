//! Complete Strassen v1 [`ModelPlugin`] implementation for **P-H3-Image** (Pruna AI,
//! `_/p-h3-image`, `cr-408` Wave 3C).
//!
//! Architecture invariants:
//! - Strictly `#![forbid(unsafe_code)]`, `#![deny(unused_variables)]`,
//!   `#![deny(clippy::rest_pat_in_fully_bound_structs)]`, ZERO `cozy-runtime` dependency.
//! - Single-declaration `#[derive(ModelInputs)]` contracts flattening
//!   [`cozy_model_catalog::models::p_h3_image::GenerateInput`] and
//!   [`cozy_model_catalog::models::p_h3_image::UpscaleInput`], retiring `keep_unchanged`.
//! - Live Qwen3-VL-4B layers `[12, 18, 24, 30]` + post-final-norm layer `35`
//!   (`include_final_norm = true`) -> strict-FP32 GPU/CPU [`TextConnector`] projection + token-0
//!   `sink_embedding` replacement -> shared 638-tensor [`MinimaxH3Pipeline::denoise_ref2va`]
//!   running the fixed 8-step `PH3_IMAGE_SIGMAS` schedule (with `upscale(denoise)` tail skipping
//!   and 4 dummy stereo audio rows discarded before decode) -> canonical 256×256 tiled
//!   `PH3ImageVaeBridge` (`H3ViTDecoder(PH3Image3d)`, lazy `H3VaeEncoder` on refs/upscale) with
//!   dynamic MP-scaled staged VAE headroom relief + 1× OOM retry via
//!   [`strassen_model::VramReliever`], `strassen_media::edit_frame` + `edit_preserve`,
//!   `DryRunTape`, `GraphKey`, `StepYieldGate`, and `cr-420` `TapRecorder` parity taps.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cozy_model_catalog::models::p_h3_image::{
    GenerateInput, SPEC as PH3_IMAGE_SPEC, UpscaleInput,
};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, InputFieldSpec, MediaKind, ModelInputs, ModelOutput, ModelSpec,
    OutputArtifact, PromptInput, StagedInputs, StagedMedia,
};
use serde_json::Value;
use strassen::adapter::{InferenceProfile, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphKey};
use strassen::model::RunCallbacks;
use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::toolkit::plan::{DryRunTape, TapeOp};
use strassen::weights::WeightLoader;
use strassen::{DType, DenoiseGeometry, Error, QuantLane, StepYieldGate};
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, preserve_unchanged_rgb8_masked,
};
use strassen_media::image::decode_image_file_rgb;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result as ModelResult, RunCtx, TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage,
    WarmSessionKeySpec, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::checkpoints::{
    encode_rgb8_image, estimate_reference_tokens, h3_trunk_need_set, is_vram_oom_error,
    live_weight_loader, load_base_adaln_tables_from_checkpoint, parse_output_image_format,
    resolve_h3_image_attention_policy_for_lane,
};
use crate::p_h3_image::{
    PH3_IMAGE_AUDIO_LATENTS, PH3_IMAGE_DEFAULT_MEGAPIXELS, PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
    PH3_IMAGE_DEFAULT_UPSCALE_MEGAPIXELS, PH3_IMAGE_GRID, PH3_IMAGE_MAX_PICTURES,
    PH3_IMAGE_MAX_SIDE, PH3_IMAGE_MIN_SIDE, PH3_IMAGE_PATCH_SIZE, PH3_IMAGE_PICTURE_MAX_PIXELS,
    PH3_IMAGE_PICTURE_MIN_PIXELS, PH3_IMAGE_SHIFT, PH3_IMAGE_STEPS, PH3_IMAGE_TEXT_LAYERS,
    PH3_IMAGE_UPSCALE_PROMPT, PH3_IMAGE_VISION_PIXELS, PH3ImageConfig, PH3ImageVaeBridge,
    TextConnector, TextConnectorConfig, build_ph3_image_packed_layout, draw_ph3_image_rng,
    looks_like_ph3_text_connector_component, pack_ph3_image_latents, ph3_image_sigmas_f32,
    ph3_image_step_timesteps, ph3_image_timesteps, ph3_upscale_first_step, size_at_area,
    size_in_range, unpatchify_h3_image_rows_tensor,
};
use crate::plugin_image::PreparedImageReference;
use crate::ref2va::{DeterministicNormalRng, Ref2VaPackedPlan};
use crate::runner::{MinimaxH3Pipeline, MinimaxH3Weights};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoder, H3ViTDecoderConfig};
use crate::video_vae::encoder::{H3VaeEncoder, H3VaeEncoderConfig};
use crate::{H3DualSchedule, MinimaxH3Config, MinimaxH3Modulation, MinimaxH3Scheduler};

/// Canonical `cr-420` parity tap names emitted by [`PH3ImagePlugin`].
pub const TAP_PH3_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_PH3_LATENT_FINAL: &str = "latent.final";
pub const TAP_PH3_OUTPUT: &str = "image";

// ============================================================================
// Single-Declaration Typed Wire Input Contracts
// ============================================================================

/// Wire input contract for `p-h3-image/generate` (flattening catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "P-H3-Image, 8 steps without CFG at 4 MP: text to image, or an edit of the pictures the instructions mention.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct PH3ImageGenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    #[cozy(staged_media(image), max_items = 8)]
    pub prompt: Option<PromptInput>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub upscale: bool,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    pub output_format: Option<String>,
    #[cozy(alias = "picture")]
    pub image: Option<Value>,
    #[cozy(alias = "pictures", alias = "reference_images")]
    pub references: Option<Vec<Value>>,
}

/// Wire input contract for `p-h3-image/upscale` (flattening catalog [`UpscaleInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "upscale",
    summary = "The picture larger: an edit of it at the size asked, Picture 1 Lanczos-upscaled to the canvas both as the condition and, below `denoise`, as the start.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct PH3ImageUpscaleInputs {
    #[cozy(flatten)]
    pub catalog: UpscaleInput,
    #[cozy(staged_media(image), max_items = 8, alias = "instructions")]
    pub prompt: Option<PromptInput>,
    pub aspect_ratio: Option<AspectRatio>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = true)]
    pub upscale: bool,
    pub strength: Option<f64>,
    pub edit_frame: Option<CatalogEditFrame>,
    pub output_format: Option<String>,
    pub picture: Option<Value>,
    #[cozy(alias = "pictures", alias = "reference_images")]
    pub references: Option<Vec<Value>>,
}

/// Validated, normalized request produced during `prepare()` and executed in `run_prepared()`.
#[derive(Debug, Clone)]
pub struct NormalizedPH3ImageRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub megapixels: f64,
    pub aspect_ratio: Option<String>,
    pub(crate) references: Vec<PreparedImageReference>,
    pub has_edit_target: bool,
    pub edit_frame: Option<EditFrame>,
    pub upscale: bool,
    pub denoise: f64,
    pub seed: u64,
    pub num_images: u32,
    pub output_format: ImageFormat,
}

impl NormalizedPH3ImageRequest {
    pub fn planned_steps(&self) -> usize {
        if self.upscale {
            ph3_upscale_first_step(self.denoise)
                .map(|first| PH3_IMAGE_STEPS.saturating_sub(first).max(1))
                .unwrap_or(PH3_IMAGE_STEPS)
        } else {
            PH3_IMAGE_STEPS
        }
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("width".into(), Value::from(self.width));
        f.insert("height".into(), Value::from(self.height));
        f.insert("steps".into(), Value::from(self.planned_steps()));
        f.insert("megapixels".into(), Value::from(self.megapixels));
        f.insert("upscale".into(), Value::from(self.upscale));
        if self.upscale {
            f.insert("denoise".into(), Value::from(self.denoise));
        }
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("num_images".into(), Value::from(self.num_images));
        f.insert("reference_count".into(), Value::from(self.references.len()));
        if !self.upscale && self.edit_frame.as_ref().is_some_and(EditFrame::has_outpaint) {
            f.insert("edit_preserve".into(), Value::from(true));
        }
        let fmt_str = match self.output_format {
            ImageFormat::Png => "png",
            ImageFormat::Webp => "webp",
            ImageFormat::Jpeg => "jpeg",
        };
        f.insert("output_format".into(), Value::from(fmt_str));
        if let Some(ref ar) = self.aspect_ratio {
            f.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        f
    }

    pub fn reference_count(&self) -> usize {
        self.references.len()
    }
}

/// The text P-H3-Image's encoder reads: for an edit of Picture 1, prefixed `"Edit <Picture 1>. "`
/// unless it already opens with it or with `"subject_definitions:"`.
pub fn ph3_encoded_prompt(prompt: &str, edit: bool) -> String {
    let lead = prompt.trim_start();
    if edit && !lead.starts_with("Edit <Picture 1>.") && !lead.starts_with("subject_definitions:") {
        format!("Edit <Picture 1>. {prompt}")
    } else {
        prompt.to_owned()
    }
}

/// Build the canonical P-H3-Image Qwen3-VL-4B `[12, 18, 24, 30]` + post-final-norm (`35`)
/// [`TextEncodeRequest`], matching `LlmHiddenStateQuery::p_h3_image_qwen3_vl` 100%.
pub fn p_h3_image_text_encode_request(
    prompt: &str,
    references: Vec<TextEncodeRefMedia>,
    is_edit_target: bool,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mode = if references.is_empty() {
        "t2va"
    } else {
        "ref2va"
    };
    let mut formatted = ph3_encoded_prompt(prompt, is_edit_target && !references.is_empty());
    if formatted.is_empty() && references.is_empty() {
        formatted.push(' ');
    }
    let layers: Vec<i32> = PH3_IMAGE_TEXT_LAYERS[..4]
        .iter()
        .map(|&l| l as i32)
        .collect();
    let mut req = TextEncodeRequest::new(formatted, 0)
        .with_layer_indices(layers)
        .with_hf_hidden_state_index(false)
        .with_include_final_norm(true)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true)
        .with_qwen3vl_mode(mode)
        .with_references(references);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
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

fn parse_direct_references(
    raw: Vec<Value>,
) -> ModelResult<(Vec<PreparedImageReference>, bool)> {
    if raw.len() > PH3_IMAGE_MAX_PICTURES {
        return Err(ModelError::InvalidInput(format!(
            "p-h3-image accepts at most {PH3_IMAGE_MAX_PICTURES} reference pictures (got {})",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut edit_idx: Option<usize> = None;
    for (i, item) in raw.into_iter().enumerate() {
        let field = format!("pictures[{i}]");
        let (is_edit, media) = match item {
            Value::Object(mut obj) => {
                let role_str = match obj.remove("role") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => Some(s),
                    Some(_) => {
                        return Err(ModelError::InvalidInput(format!(
                            "`{field}.role` must be a string (`reference` or `edit`)"
                        )));
                    }
                };
                let is_edit =
                    parse_role_is_edit(role_str.as_deref()).map_err(ModelError::InvalidInput)?;
                let _ = obj.remove("key");
                let _ = obj.remove("name");
                let _ = obj.remove("label");
                let media = StagedMedia::from_wire_value(&field, Value::Object(obj))?;
                (is_edit, media)
            }
            other => (false, StagedMedia::from_wire_value(&field, other)?),
        };
        if is_edit {
            if edit_idx.is_some() {
                return Err(ModelError::InvalidInput(
                    "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                ));
            }
            edit_idx = Some(out.len());
        }
        out.push(PreparedImageReference { media, is_edit });
    }
    let has_edit = if let Some(idx) = edit_idx {
        if idx > 0 {
            let edited = out.remove(idx);
            out.insert(0, edited);
        }
        true
    } else {
        false
    };
    Ok((out, has_edit))
}

fn parse_prompt_references(
    prompt: PromptInput,
) -> ModelResult<(String, Vec<PreparedImageReference>, bool)> {
    let text = prompt.text;
    if prompt.references.len() > PH3_IMAGE_MAX_PICTURES {
        return Err(ModelError::InvalidInput(format!(
            "p-h3-image accepts at most {PH3_IMAGE_MAX_PICTURES} reference pictures (got {})",
            prompt.references.len()
        )));
    }
    let mut out = Vec::with_capacity(prompt.references.len());
    let mut edit_idx: Option<usize> = None;
    for pref in prompt.references {
        let is_edit =
            parse_role_is_edit(pref.role.as_deref()).map_err(ModelError::InvalidInput)?;
        if is_edit {
            if edit_idx.is_some() {
                return Err(ModelError::InvalidInput(
                    "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                ));
            }
            edit_idx = Some(out.len());
        }
        out.push(PreparedImageReference {
            media: pref.media,
            is_edit,
        });
    }
    let has_edit = if let Some(idx) = edit_idx {
        if idx > 0 {
            let edited = out.remove(idx);
            out.insert(0, edited);
        }
        true
    } else {
        false
    };
    Ok((text, out, has_edit))
}

fn convert_edit_frame(raw: Option<CatalogEditFrame>) -> ModelResult<Option<EditFrame>> {
    let Some(f) = raw else {
        return Ok(None);
    };
    let frame = EditFrame {
        x: f.x,
        y: f.y,
        w: f.w,
        h: f.h,
    };
    frame.validate().map_err(ModelError::InvalidInput)?;
    Ok(Some(frame))
}

#[allow(clippy::too_many_arguments)]
fn build_normalized_ph3(
    upscale: bool,
    active_prompt: PromptInput,
    direct_refs: Option<Vec<Value>>,
    single_image: Option<Value>,
    required_upscale_image: Option<StagedMedia>,
    aspect_ratio_opt: Option<AspectRatio>,
    megapixels_opt: Option<f64>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    denoise_opt: Option<f64>,
    seed_opt: Option<u64>,
    num_images: u32,
    edit_frame_opt: Option<CatalogEditFrame>,
    output_format_opt: Option<String>,
    single_image_output: bool,
) -> ModelResult<NormalizedPH3ImageRequest> {
    if single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "p-h3-image entrypoint declares a single-image output schema and cannot return num_images={num_images}"
        )));
    }

    let canonical = PH3ImageConfig::canonical();
    let denoise = match denoise_opt {
        None => PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
        Some(d) => {
            if !d.is_finite() || d <= 0.0 || d > 1.0 {
                return Err(ModelError::InvalidInput(format!(
                    "p-h3-image `denoise` ({d}) must be in (0.0, 1.0]"
                )));
            }
            d
        }
    };

    let megapixels = match megapixels_opt {
        None => {
            if upscale {
                PH3_IMAGE_DEFAULT_UPSCALE_MEGAPIXELS
            } else {
                PH3_IMAGE_DEFAULT_MEGAPIXELS
            }
        }
        Some(mp) => {
            if !mp.is_finite() || mp < canonical.min_megapixels || mp > canonical.max_megapixels {
                return Err(ModelError::InvalidInput(format!(
                    "p-h3-image `megapixels` ({mp}) must be in [{}..={}]",
                    canonical.min_megapixels, canonical.max_megapixels
                )));
            }
            mp
        }
    };

    let aspect_ratio = aspect_ratio_opt
        .map(|ar| ar.as_str().trim().to_owned())
        .filter(|s| !s.is_empty());

    let (width, height, explicit_dimensions) = match (width_opt, height_opt) {
        (Some(w_raw), Some(h_raw)) => {
            if w_raw == 0 || h_raw == 0 {
                return Err(ModelError::InvalidInput(
                    "`width` and `height` must be positive integers".into(),
                ));
            }
            let rule = strassen_media::fit::SizeRule::new(
                PH3_IMAGE_GRID,
                PH3_IMAGE_MIN_SIDE,
                PH3_IMAGE_MAX_SIDE,
            );
            let (w, h, warn) = rule.snap_explicit_size(u64::from(w_raw), u64::from(h_raw));
            if let Some(msg) = warn {
                tracing::warn!(model = "p-h3-image", "{msg}");
            }
            (w, h, true)
        }
        (None, None) => {
            let (aw, ah) = match aspect_ratio.as_deref() {
                Some(ar) => strassen_media::aspect::parse_aspect_pair(ar)
                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
                None => (1.0, 1.0),
            };
            let (w, h) = canonical
                .snap_canvas(aw, ah, megapixels)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            (w, h, false)
        }
        _ => {
            return Err(ModelError::InvalidInput(
                "p-h3-image requires either both `width` and `height`, or neither (`aspect_ratio`/`megapixels`)"
                    .into(),
            ));
        }
    };

    let (raw_prompt_text, prompt_refs, prompt_has_edit) = parse_prompt_references(active_prompt)?;
    let prompt_text = if upscale && raw_prompt_text.trim().is_empty() {
        PH3_IMAGE_UPSCALE_PROMPT.to_owned()
    } else {
        raw_prompt_text
    };

    let (references, found_edit) = if let Some(img) = required_upscale_image {
        let mut refs = vec![PreparedImageReference {
            media: img,
            is_edit: false,
        }];
        if let Some(extra) = direct_refs {
            let (mut extra_refs, _) = parse_direct_references(extra)?;
            refs.append(&mut extra_refs);
        }
        if refs.len() > PH3_IMAGE_MAX_PICTURES {
            return Err(ModelError::InvalidInput(format!(
                "p-h3-image accepts at most {PH3_IMAGE_MAX_PICTURES} reference pictures (got {})",
                refs.len()
            )));
        }
        (refs, false)
    } else if let Some(direct) = direct_refs {
        parse_direct_references(direct)?
    } else if let Some(single) = single_image.filter(|v| !v.is_null()) {
        parse_direct_references(vec![single])?
    } else {
        (prompt_refs, prompt_has_edit)
    };

    let has_edit_target = !upscale && found_edit;
    if upscale && references.is_empty() {
        return Err(ModelError::InvalidInput(
            "p-h3-image `upscale` requires an input picture (`image` or `pictures[0]`)".into(),
        ));
    }

    let edit_frame = convert_edit_frame(edit_frame_opt)?;
    let output_format = parse_output_image_format(output_format_opt.as_deref())
        .map_err(ModelError::InvalidInput)?;

    Ok(NormalizedPH3ImageRequest {
        prompt: prompt_text,
        width,
        height,
        explicit_dimensions,
        megapixels,
        aspect_ratio,
        references,
        has_edit_target,
        edit_frame,
        upscale,
        denoise,
        seed: seed_opt.unwrap_or(42),
        num_images: num_images.max(1),
        output_format,
    })
}

fn normalize_generate_inputs(
    inputs: PH3ImageGenerateInputs,
    single_image_output: bool,
) -> ModelResult<NormalizedPH3ImageRequest> {
    let PH3ImageGenerateInputsFields {
        catalog,
        prompt,
        width,
        height,
        num_images,
        upscale,
        denoise,
        output_format,
        image,
        references,
    } = inputs.into_fields();

    let cozy_model_catalog::models::p_h3_image::GenerateInputFields {
        instructions,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
    } = catalog.into_fields();

    let active_prompt = if !instructions.text.is_empty() || !instructions.references.is_empty() {
        instructions
    } else {
        prompt.unwrap_or(instructions)
    };

    build_normalized_ph3(
        upscale,
        active_prompt,
        references,
        image,
        None,
        aspect_ratio,
        megapixels,
        width,
        height,
        denoise,
        seed,
        num_images,
        edit_frame,
        output_format,
        single_image_output,
    )
}

fn normalize_upscale_inputs(
    inputs: PH3ImageUpscaleInputs,
    single_image_output: bool,
) -> ModelResult<NormalizedPH3ImageRequest> {
    let PH3ImageUpscaleInputsFields {
        catalog,
        prompt,
        aspect_ratio,
        width,
        height,
        num_images,
        upscale,
        strength,
        edit_frame,
        output_format,
        picture,
        references,
    } = inputs.into_fields();

    let cozy_model_catalog::models::p_h3_image::UpscaleInputFields {
        image,
        megapixels,
        denoise,
        seed,
    } = catalog.into_fields();

    let eff_denoise = strength.unwrap_or(denoise);
    build_normalized_ph3(
        upscale,
        prompt.unwrap_or_default(),
        references,
        picture,
        Some(image),
        aspect_ratio,
        Some(megapixels),
        width,
        height,
        Some(eff_denoise),
        seed,
        num_images,
        edit_frame,
        output_format,
        single_image_output,
    )
}

// ============================================================================
// Canvas Sizing, Edit Frame & Dynamic Staged VAE Headroom Relief
// ============================================================================

/// Resolve the effective output canvas `(width, height)` for `p-h3-image`.
pub fn resolve_ph3_target_canvas(
    req: &NormalizedPH3ImageRequest,
    first_ref_wh: Option<(u32, u32)>,
    vae_grid: u32,
) -> strassen::Result<(u32, u32)> {
    if vae_grid == PH3_IMAGE_GRID
        && let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            req.explicit_dimensions || req.aspect_ratio.is_some(),
            req.upscale || req.has_edit_target,
            req.edit_frame,
            first_ref_wh,
        )
    {
        return PH3ImageConfig::canonical()
            .snap_canvas(f64::from(fw), f64::from(fh), req.megapixels)
            .map_err(|e| Error::Config(e.to_string()));
    }
    Ok((req.width, req.height))
}

/// Compute the VAE input `(width, height)` for reference picture `ref_idx`.
pub fn resolve_ph3_reference_vae_size(
    upscale: bool,
    ref_idx: usize,
    src_w: u32,
    src_h: u32,
    target_width: u32,
    target_height: u32,
    vae_grid: u32,
) -> strassen::Result<(u32, u32)> {
    if upscale && ref_idx == 0 {
        return Ok((target_width, target_height));
    }
    if vae_grid == PH3_IMAGE_GRID {
        size_in_range(
            src_w,
            src_h,
            PH3_IMAGE_PICTURE_MIN_PIXELS,
            PH3_IMAGE_PICTURE_MAX_PIXELS,
        )
        .map_err(|e| Error::Config(e.to_string()))
    } else {
        let sw = ((src_w / vae_grid).max(1)) * vae_grid;
        let sh = ((src_h / vae_grid).max(1)) * vae_grid;
        Ok((sw, sh))
    }
}

/// Dynamic post-denoise VAE decode headroom target (bytes) scaled by output megapixels:
/// `<= 1 MP`: `1.0 GiB`; `1..=2 MP`: `1.0..=1.5 GiB`; `2..8 MP`: `1.5..4.0 GiB`; `>= 8 MP`: `4.0 GiB`.
pub fn ph3_vae_decode_headroom_bytes(width: u32, height: u32) -> u64 {
    const MIB: u64 = 1024 * 1024;
    const HEADROOM_1MP: u64 = 1024 * MIB;
    const HEADROOM_2MP: u64 = 1536 * MIB;
    const HEADROOM_8MP: u64 = 4096 * MIB;
    const MP1: u64 = 1024 * 1024;
    const MP2: u64 = 2 * MP1;
    const MP8: u64 = 8 * MP1;

    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels <= MP1 {
        HEADROOM_1MP
    } else if pixels <= MP2 {
        HEADROOM_1MP
            .saturating_add((HEADROOM_2MP - HEADROOM_1MP).saturating_mul(pixels - MP1) / (MP2 - MP1))
    } else if pixels < MP8 {
        HEADROOM_2MP
            .saturating_add((HEADROOM_8MP - HEADROOM_2MP).saturating_mul(pixels - MP2) / (MP8 - MP2))
    } else {
        HEADROOM_8MP
    }
}

/// Staged post-denoise VAE decode VRAM relief ladder (returns highest stage executed `0..=3`).
pub fn relieve_ph3_vae_headroom_with(
    required_bytes: u64,
    query_free: impl Fn() -> Option<u64>,
    mut trim_ephemera: impl FnMut(),
    mut clear_cached_ctx: impl FnMut(),
    mut relieve_vmm_weights: impl FnMut(),
) -> u8 {
    let Some(free0) = query_free() else {
        return 0;
    };
    if free0 >= required_bytes {
        return 0;
    }

    trim_ephemera();
    if query_free().is_some_and(|free| free >= required_bytes) {
        return 1;
    }

    clear_cached_ctx();
    if query_free().is_some_and(|free| free >= required_bytes) {
        return 2;
    }

    relieve_vmm_weights();
    3
}

/// Apply explicit Dual-Box Crop/Outpaint framing (`req.edit_frame`) to Picture 1.
pub fn apply_explicit_ph3_image_edit_frame(
    req: &NormalizedPH3ImageRequest,
    ref_decoded: &mut [(u32, u32, Vec<u8>)],
    target_width: u32,
    target_height: u32,
) -> strassen::Result<Option<Vec<u8>>> {
    if req.upscale {
        return Ok(None);
    }
    let Some(frame) = req.edit_frame else {
        return Ok(None);
    };
    let mut outpaint_mask = None;
    if let Some((w0, h0, rgb0)) = ref_decoded.first_mut()
        && (!frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, target_width, target_height))
    {
        let prepared = prepare_edit_frame(rgb0, *w0, *h0, &frame, target_width, target_height)
            .map_err(Error::Config)?;
        outpaint_mask = prepared.mask_gray;
        *w0 = prepared.width;
        *h0 = prepared.height;
        *rgb0 = prepared.rgb;
    }
    Ok(outpaint_mask)
}

/// Resolve `(connector_ck, connector_comp, vae_ck, vae_comp)` from [`WeightSlots`].
pub fn resolve_p_h3_image_components_from_weights(
    weights: &WeightSlots,
) -> strassen::Result<(Arc<Checkpoint>, String, Arc<Checkpoint>, &'static str)> {
    let primary_ck = weights
        .checkpoint("transformer")
        .ok_or_else(|| Error::Weights("p-h3-image missing primary `transformer` checkpoint".into()))?;
    let find_text_connector = |ck: &Arc<Checkpoint>| -> Option<String> {
        if let Some(c) = ck.header().component("text_connector")
            && looks_like_ph3_text_connector_component(c)
        {
            return Some(c.name.clone());
        }
        ck.header()
            .components()
            .iter()
            .find(|c| looks_like_ph3_text_connector_component(c))
            .map(|c| c.name.clone())
    };

    let (conn_ck, conn_name) = if let Some(tck) = weights.checkpoint("text_connector") {
        let name = find_text_connector(tck).ok_or_else(|| {
            Error::Config(
                "p-h3-image text_connector binding does not contain a valid 6-tensor FP32 `text_connector` component"
                    .into(),
            )
        })?;
        (Arc::clone(tck), name)
    } else if let Some(name) = find_text_connector(primary_ck) {
        (Arc::clone(primary_ck), name)
    } else {
        return Err(Error::Config(
            "p-h3-image is missing required FP32 `text_connector` component in Load.models".into(),
        ));
    };

    let (vae_ck, vae_comp_name) = if let Some(vck) = weights.checkpoint("vae") {
        let name = if vck.header().component("vae").is_some() {
            "vae"
        } else {
            "video_vae"
        };
        (Arc::clone(vck), name)
    } else if primary_ck.header().component("vae").is_some() {
        (Arc::clone(primary_ck), "vae")
    } else if primary_ck.header().component("video_vae").is_some() {
        (Arc::clone(primary_ck), "video_vae")
    } else {
        return Err(Error::Config(
            "p-h3-image is missing required `vae`/`video_vae` component in Load.models".into(),
        ));
    };

    Ok((conn_ck, conn_name, vae_ck, vae_comp_name))
}

// ============================================================================
// DryRunTape & GraphKey Builders
// ============================================================================

/// Build a deterministic `DryRunTape` modeling an 8-step P-H3-Image denoise execution.
pub fn build_ph3_image_dry_run_tape(width: u32, height: u32, num_refs: usize) -> DryRunTape {
    let mut tape = DryRunTape::new("p-h3-image");
    let cfg = MinimaxH3Config::fl2va();
    let h_dim = cfg.hidden_size as usize;
    let lat_h = (height / 16).max(2) as usize;
    let lat_w = (width / 16).max(2) as usize;
    let target_tokens = (lat_h / 2) * (lat_w / 2);
    let total_tokens = 128 + num_refs * target_tokens.min(1024) + 4 + target_tokens;
    tape.record_op(TapeOp::new(
        "ph3_image.step.packed_dit",
        vec![vec![total_tokens, h_dim]],
        vec![vec![total_tokens, h_dim]],
        DType::Bf16,
    ));
    tape
}

/// Build the canonical [`GraphKey`] for P-H3-Image CUDA Graph caching.
pub fn build_ph3_image_graph_key(
    width: u32,
    height: u32,
    text_tokens: usize,
    ref_tokens: usize,
    upscale: bool,
    lora_epoch: u64,
    scratch_gen: u64,
) -> GraphKey {
    let target_tokens = ((width / 32).max(1) * (height / 32).max(1)) as usize;
    let total_tokens = text_tokens + ref_tokens + 4 + target_tokens;
    let regime = if upscale { "ph3_upscale" } else { "ph3_gen" };
    GraphKey::builder(total_tokens, text_tokens.min(u16::MAX as usize) as u16)
        .regime(&ExecutionRegime::new(regime))
        .lora_epoch(lora_epoch)
        .scratch_gen(scratch_gen)
        .build()
}

// ============================================================================
// Resident Warm Session
// ============================================================================

/// Resident warm [`ModelSession`] for `p-h3-image` (`TextConnector` + `MinimaxH3Pipeline` +
/// `PH3ImageVaeBridge` + lazy `H3VaeEncoder`).
pub struct PH3ImageSession {
    pub connector: TextConnector,
    pub pipeline: MinimaxH3Pipeline,
    pub dit_lane: QuantLane,
    pub vae_bridge: PH3ImageVaeBridge,
}

impl PH3ImageSession {
    pub fn new(
        connector: TextConnector,
        pipeline: MinimaxH3Pipeline,
        dit_lane: QuantLane,
        vae_bridge: PH3ImageVaeBridge,
    ) -> Self {
        Self {
            connector,
            pipeline,
            dit_lane,
            vae_bridge,
        }
    }
}

impl ModelSession for PH3ImageSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.pipeline.engine())]
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> ModelResult<()> {
        self.pipeline
            .set_loras((!loras.is_empty()).then_some(loras));
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.vae_bridge.clear_graph_state();
        self.pipeline.clear_cached_ctx();
        self.pipeline.engine().release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct PH3ProgressCallbacks<'a> {
    sink: &'a mut dyn strassen_model::RunProgressSink,
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<StepYieldGate>>,
    step_offset: usize,
    total_steps: usize,
}

impl RunCallbacks for PH3ProgressCallbacks<'_> {
    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.clone()
    }

    fn on_progress(&mut self, step: usize, _total_steps: usize, sigma: f64) {
        self.sink
            .on_progress(self.step_offset + step.max(1), self.total_steps, Some(sigma));
    }
}

// ============================================================================
// PH3ImagePlugin Implementation
// ============================================================================

/// Complete Strassen v1 [`ModelPlugin`] for **P-H3-Image** (`_/p-h3-image`).
#[derive(Debug, Default, Clone, Copy)]
pub struct PH3ImagePlugin;

impl PH3ImagePlugin {
    pub const fn new() -> Self {
        Self
    }

    fn run_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedPH3ImageRequest,
    ) -> ModelResult<ModelOutput> {
        if req.upscale && req.references.is_empty() {
            return Err(ModelError::InvalidInput(
                "p-h3-image `upscale` requires Picture 1 in `references`".into(),
            ));
        }

        // Resolve VAE checkpoint upfront for lazy `H3VaeEncoder` when references/upscale present.
        let vae_for_lazy_enc = if !req.references.is_empty() || req.upscale {
            resolve_p_h3_image_components_from_weights(ctx.weights())
                .ok()
                .map(|(_, _, vck, vname)| (vck, vname))
        } else {
            None
        };

        let (dit_cfg, dit_lane, ratio, engine, expected_conn_in_dim) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<PH3ImageSession>())
                .ok_or_else(|| {
                    ModelError::Execution("p-h3-image requires a loaded PH3ImageSession".into())
                })?;
            let dit_cfg = sess.pipeline.config().clone();
            if sess.connector.config.out_channels != dit_cfg.text_dim as usize {
                return Err(ModelError::InvalidInput(format!(
                    "p-h3-image TextConnector out_channels ({}) != H3 DiT text_dim ({})",
                    sess.connector.config.out_channels, dit_cfg.text_dim
                )));
            }
            if (!req.references.is_empty() || req.upscale) && !sess.vae_bridge.has_encoder() {
                let (vae_ck, vae_comp_name) = vae_for_lazy_enc.ok_or_else(|| {
                    ModelError::Weights(
                        "p-h3-image reference/upscale request requires `vae` weights in Load.models"
                            .into(),
                    )
                })?;
                let enc_loader = live_weight_loader(
                    Arc::clone(sess.pipeline.engine()),
                    vae_ck,
                    vae_comp_name,
                    QuantPolicy::force_bf16(),
                )?;
                let encoder = H3VaeEncoder::load(H3VaeEncoderConfig::canonical(), &enc_loader)
                    .map_err(|e| {
                        ModelError::Execution(format!(
                            "p-h3-image VAE encoder init for reference/upscale request (component `{vae_comp_name}`): {e}"
                        ))
                    })?;
                sess.vae_bridge.set_encoder(encoder);
            }
            (
                dit_cfg,
                sess.dit_lane,
                sess.vae_bridge.spatial_compression_ratio() as u32,
                Arc::clone(sess.pipeline.engine()),
                sess.connector.config.input_dim(),
            )
        };
        let vae_grid = ratio * 2;

        // 1. Decode staged reference pictures upfront & resolve target canvas / edit_frame.
        let mut ref_decoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(req.references.len());
        let mut bound_refs: Vec<BoundReferenceRecord> = Vec::with_capacity(req.references.len());
        for r in &req.references {
            let resolved = r.media.resolved().ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "p-h3-image reference `{}` was not resolved against StagedInputs",
                    r.media.id()
                ))
            })?;
            let path = resolved.path.as_deref().ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "p-h3-image reference `{}` has no local staged path",
                    r.media.id()
                ))
            })?;
            let (img_w, img_h, img_data) =
                decode_image_file_rgb(path).map_err(ModelError::Media)?;
            ref_decoded.push((img_w, img_h, img_data));
            let digest = resolved
                .sha256
                .clone()
                .map(|h| format!("sha256:{h}"))
                .unwrap_or_else(|| r.media.id().to_owned());
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: if r.is_edit {
                    "edit".to_owned()
                } else {
                    "reference".to_owned()
                },
            });
        }

        let (target_width, target_height) = resolve_ph3_target_canvas(
            &req,
            ref_decoded.first().map(|&(w, h, _)| (w, h)),
            vae_grid,
        )?;
        let picture1_dims = ref_decoded.first().map(|(w, h, _)| (*w, *h));
        let outpaint_mask =
            apply_explicit_ph3_image_edit_frame(&req, &mut ref_decoded, target_width, target_height)?;
        let paste_allowed = match (req.edit_frame, picture1_dims) {
            (Some(frame), Some((w, h))) if !req.upscale => outpaint_paste_allowed(
                outpaint_mask.as_deref(),
                &frame,
                w,
                h,
                target_width,
                target_height,
            ),
            _ => false,
        };
        let raw_edit_source = if paste_allowed {
            ref_decoded
                .first()
                .map(|(w, h, rgb)| SourceImage::from_rgb8(*w as usize, *h as usize, rgb.clone()))
                .transpose()
                .map_err(ModelError::Media)?
        } else {
            None
        };

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let is_edit_target = req.has_edit_target || req.upscale;
        let encoded_prompt = ph3_encoded_prompt(&req.prompt, is_edit_target && !ref_decoded.is_empty());

        let target_lat_h = target_height / ratio;
        let target_lat_w = target_width / ratio;
        if target_lat_h == 0
            || target_lat_w == 0
            || !target_lat_h.is_multiple_of(2)
            || !target_lat_w.is_multiple_of(2)
        {
            return Err(ModelError::InvalidInput(format!(
                "p-h3-image target latent grid ({target_lat_h}x{target_lat_w}) must be positive and even"
            )));
        }

        // Size reference pictures for VAE encoding (`upscale` Picture 1 -> full target canvas).
        let mut ref_vae_resized: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(ref_decoded.len());
        for (ref_idx, (w, h, rgb)) in ref_decoded.iter().enumerate() {
            let (vw, vh) = resolve_ph3_reference_vae_size(
                req.upscale,
                ref_idx,
                *w,
                *h,
                target_width,
                target_height,
                vae_grid,
            )?;
            let vae_rgb = if vw == *w && vh == *h {
                rgb.clone()
            } else {
                resize_cover_crop_rgb8(
                    rgb,
                    *w as usize,
                    *h as usize,
                    vw as usize,
                    vh as usize,
                    RoundingMode::HalfAwayFromZero,
                )
                .map_err(ModelError::Media)?
            };
            ref_vae_resized.push((vw, vh, vae_rgb));
        }

        // 2. Extract Qwen3-VL-4B [12, 18, 24, 30] + FinalNorm via `TextEncoderService` and project
        //    through strict-FP32 `TextConnector` (GPU cuBLASLt FP32 on CUDA).
        let mut te_refs = Vec::with_capacity(ref_decoded.len());
        for (w, h, rgb) in &ref_decoded {
            let (vw, vh) = if *w >= PH3_IMAGE_GRID && *h >= PH3_IMAGE_GRID {
                size_at_area(*w, *h, PH3_IMAGE_VISION_PIXELS)
                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?
            } else {
                (*w, *h)
            };
            let resized = if vw == *w && vh == *h {
                rgb.clone()
            } else {
                resize_cover_crop_rgb8(
                    rgb,
                    *w as usize,
                    *h as usize,
                    vw as usize,
                    vh as usize,
                    RoundingMode::HalfAwayFromZero,
                )
                .map_err(ModelError::Media)?
            };
            te_refs.push(TextEncodeRefMedia::Image(TextEncodeRgbImage::new(
                vw, vh, resized, None,
            )));
        }
        let te_req = p_h3_image_text_encode_request(
            &req.prompt,
            te_refs,
            is_edit_target,
            Some(expected_conn_in_dim),
        );
        let (raw_text_out, text_tags) = ctx.encode_text_with_tags_staged(&te_req)?;
        let raw_bf16 = raw_text_out.to_bf16_bytes();
        let seq_len = raw_text_out.token_count;
        let raw_hidden_dim = raw_text_out.shape.last().copied().unwrap_or(0);
        if raw_hidden_dim != expected_conn_in_dim {
            return Err(ModelError::TextEncoder(format!(
                "p-h3-image Qwen3-VL concatenated hidden_dim ({raw_hidden_dim}) != TextConnector input_dim ({expected_conn_in_dim})"
            )));
        }
        let expected_bytes = seq_len * expected_conn_in_dim * 2;
        if raw_bf16.len() != expected_bytes {
            return Err(ModelError::TextEncoder(format!(
                "p-h3-image hidden_states_bf16 len ({}) != expected ({expected_bytes})",
                raw_bf16.len()
            )));
        }

        let vae_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
        let projected_f32: Vec<f32> = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<PH3ImageSession>())
                .expect("PH3ImageSession verified above");
            if engine.is_cuda() {
                sess.connector
                    .forward_concat_bf16_on_ctx(&vae_ctx, &raw_bf16, seq_len)
                    .map_err(|e| {
                        ModelError::Execution(format!("p-h3-image TextConnector forward: {e}"))
                    })?
            } else {
                let n_layers = sess.connector.config.text_layers.len();
                let h_dim = sess.connector.config.text_hidden_size;
                let mut per_layer: Vec<Vec<f32>> = vec![vec![0.0f32; seq_len * h_dim]; n_layers];
                let chunks = raw_bf16.as_chunks::<2>().0;
                for tok in 0..seq_len {
                    let row_base = tok * expected_conn_in_dim;
                    for (l_idx, layer_buf) in per_layer.iter_mut().enumerate() {
                        let src_base = row_base + l_idx * h_dim;
                        let dst = &mut layer_buf[tok * h_dim..(tok + 1) * h_dim];
                        for (c, slot) in dst.iter_mut().enumerate() {
                            *slot = bf16_bits_to_f32(u16::from_le_bytes(chunks[src_base + c]));
                        }
                    }
                }
                let layer_refs: Vec<&[f32]> = per_layer.iter().map(Vec::as_slice).collect();
                sess.connector
                    .forward_selected_layers_f32(&layer_refs, seq_len)
                    .map_err(|e| {
                        ModelError::Execution(format!("p-h3-image TextConnector forward: {e}"))
                    })?
            }
        };
        if ctx.tap_enabled() {
            ctx.tap_f32(
                TAP_PH3_TEXT_HIDDEN,
                None,
                vec![seq_len, dit_cfg.text_dim as usize],
                &projected_f32,
            );
        }
        let mut projected_prompt_bf16 = Vec::with_capacity(projected_f32.len() * 2);
        for &v in &projected_f32 {
            projected_prompt_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }

        // 3. Encode reference pictures via shared `H3VaeEncoder` (`ENCODE_SEED = 42`).
        if !ref_vae_resized.is_empty() {
            ctx.set_stage("encoding reference images");
        }
        let mut ref_latents_owned: Vec<(u32, u32, Vec<f32>)> =
            Vec::with_capacity(ref_vae_resized.len());
        let mut ref_grids: Vec<(u32, u32)> = Vec::with_capacity(ref_vae_resized.len());
        if !ref_vae_resized.is_empty() {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<PH3ImageSession>())
                .expect("PH3ImageSession verified above");
            for (vw, vh, vae_rgb) in &ref_vae_resized {
                let (lh, lw, vals) = vae_ctx.scope(|s| {
                    let lat_t = sess
                        .vae_bridge
                        .encode_picture_rgb8(s, vae_rgb, *vw as usize, *vh as usize, true)
                        .map_err(|e| Error::Kernel(format!("p-h3-image ref VAE encode: {e}")))?;
                    let lh = lat_t.dim(3)? as u32;
                    let lw = lat_t.dim(4)? as u32;
                    let vals = s.to_host_f32(&lat_t.contiguous(s)?)?;
                    Ok((lh, lw, vals))
                })?;
                ref_grids.push((lh, lw));
                ref_latents_owned.push((lh, lw, vals));
            }
        }
        drop(vae_ctx);

        // 4. For `upscale`, reuse `conditions[0]` directly as `start`.
        let first_step = if req.upscale {
            ph3_upscale_first_step(req.denoise)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?
        } else {
            0
        };
        let upscale_start: Option<&[f32]> = if req.upscale && first_step > 0 {
            Some(ref_latents_owned[0].2.as_slice())
        } else {
            None
        };

        // 5. Build fixed 8-step `PH3_IMAGE_SIGMAS[first_step..]` dual schedule + packed layout.
        let all_sigmas = ph3_image_sigmas_f32();
        let all_timesteps = ph3_image_timesteps();
        let sched_part = MinimaxH3Scheduler {
            shift: PH3_IMAGE_SHIFT,
            sigmas: all_sigmas[first_step..].to_vec(),
            timesteps: all_timesteps[first_step..].to_vec(),
        };
        let steps_per_img = sched_part.num_evaluations().max(1);
        let schedule = H3DualSchedule {
            turbo: true,
            video: sched_part.clone(),
            audio: sched_part,
            sol_dense_steps: steps_per_img,
        };

        let layout =
            build_ph3_image_packed_layout(&text_tags, &ref_grids, target_lat_h, target_lat_w)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let mut row_timestep_plan = Vec::with_capacity(steps_per_img);
        for step_idx in first_step..PH3_IMAGE_STEPS {
            row_timestep_plan.push(
                ph3_image_step_timesteps(&layout, step_idx)
                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
            );
        }

        let num_images = req.num_images.max(1);
        let total_steps_all = steps_per_img * (num_images as usize);
        engine.set_planned_denoise_steps(Some(steps_per_img));
        let attn_policy = resolve_h3_image_attention_policy_for_lane(
            engine.arch(),
            ctx.profile(),
            ctx.attention_backend(),
            dit_lane,
        )?;
        let cancel_token = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();
        let reliever = ctx.vram_reliever();

        let mut peak_vram_bytes = 0u64;
        let mut artifacts = Vec::with_capacity(num_images as usize);

        for img_idx in 0..num_images {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let mut rng = DeterministicNormalRng::new(img_seed);
            let draws = draw_ph3_image_rng(&mut rng, &ref_grids, target_lat_h, target_lat_w)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

            let ref_slices: Vec<(u32, u32, &[f32])> = ref_latents_owned
                .iter()
                .map(|(h, w, v)| (*h, *w, v.as_slice()))
                .collect();
            let ref_noise_slices: Vec<(u32, u32, &[f32])> = draws
                .reference_noise
                .iter()
                .map(|(h, w, v)| (*h, *w, v.as_slice()))
                .collect();
            let (packed_video_latents, cond_rows) = pack_ph3_image_latents(
                &ref_slices,
                &ref_noise_slices,
                &draws.target_noise,
                upscale_start,
                first_step,
                target_lat_h,
                target_lat_w,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

            let mut plan = Ref2VaPackedPlan {
                width: target_width,
                height: target_height,
                num_frames: 1,
                num_latent_frames: 1,
                latent_height: target_lat_h,
                latent_width: target_lat_w,
                num_audio_latents: PH3_IMAGE_AUDIO_LATENTS,
                patch_size: PH3_IMAGE_PATCH_SIZE,
                video_patch_dim: dit_cfg.video_patch_dim() as usize,
                audio_in_channels: dit_cfg.audio_in_channels as usize,
                position_ids: layout.position_ids.clone(),
                token_tags: layout.token_tags.clone(),
                text_indices: layout.text_indices.clone().collect(),
                video_indices: layout.video_indices.clone(),
                audio_indices: layout.audio_indices.clone().collect(),
                num_condition_video_rows: cond_rows,
                num_condition_audio_rows: 0,
                carried_video_rows: 0,
                guide_video_rows: 0,
                video_latents: packed_video_latents,
                audio_latents: draws.dummy_audio_noise,
                row_timestep_plan: row_timestep_plan.clone(),
            };

            // 6. Execute H3 DiT denoising via `MinimaxH3Pipeline::denoise_ref2va`.
            ctx.set_stage("denoising");
            let step_offset = (img_idx as usize) * steps_per_img;
            let denoise_out = {
                let (sess_opt, sink, _) = ctx.split_session_sink_and_taps_mut();
                let sess = sess_opt
                    .and_then(|s| s.as_any_mut().downcast_mut::<PH3ImageSession>())
                    .expect("PH3ImageSession verified above");
                let mut cbs = PH3ProgressCallbacks {
                    sink,
                    cancel: Arc::clone(&cancel_token),
                    yield_gate: yield_gate.clone(),
                    step_offset,
                    total_steps: total_steps_all,
                };
                sess.pipeline.denoise_ref2va(
                    &mut plan,
                    None,
                    &schedule,
                    &projected_prompt_bf16,
                    QuantPolicy::auto(),
                    attn_policy.clone(),
                    &mut cbs,
                )?
            };
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            peak_vram_bytes =
                peak_vram_bytes.max(denoise_out.telemetry.scratch_high_water_bytes as u64);
            if let Some((used, _)) = engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }

            if ctx.tap_enabled() && img_idx == 0 {
                let tap_ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024)?;
                let host_vals = tap_ctx.to_host_f32(&denoise_out.target_video)?;
                let sample: Vec<f32> = host_vals.iter().copied().take(4096).collect();
                ctx.tap_f32(
                    TAP_PH3_LATENT_FINAL,
                    Some(steps_per_img),
                    vec![host_vals.len()],
                    &sample,
                );
            }

            // 7. Dynamic MP-scaled staged VAE headroom relief + canonical 256×256 tiled
            //    `H3ViTDecoder(PH3Image3d)` decode + 1× aggressive-relief retry on OOM.
            ctx.set_stage_phase("decoding", "peak_decode");
            let vae_headroom = ph3_vae_decode_headroom_bytes(target_width, target_height);
            let chunk = {
                let sess = ctx
                    .session_mut()
                    .and_then(|s| s.as_any_mut().downcast_mut::<PH3ImageSession>())
                    .expect("PH3ImageSession verified above");
                if engine.is_cuda() {
                    let eng_q = Arc::clone(&engine);
                    let eng_s1 = Arc::clone(&engine);
                    let eng_s2 = Arc::clone(&engine);
                    let eng_s3 = Arc::clone(&engine);
                    relieve_ph3_vae_headroom_with(
                        vae_headroom,
                        || {
                            eng_q
                                .mem_info()
                                .map(|(used, total)| total.saturating_sub(used))
                        },
                        || {
                            eng_s1.release_ephemeral_buffers();
                            let _ = eng_s1.trim_device_graph_mempool();
                        },
                        || {
                            sess.pipeline.clear_cached_ctx();
                            eng_s2.release_ephemeral_buffers();
                            let _ = eng_s2.release_cudnn_scratch();
                        },
                        || {
                            if let Some(rel) = reliever {
                                rel.relieve_for_decode(&eng_s3, vae_headroom, false);
                            } else {
                                let _ = eng_s3.reclaim_own_vmm_weights();
                            }
                        },
                    );
                }

                let map_ph3_vae_err = |e: crate::MinimaxH3Error| match e {
                    crate::MinimaxH3Error::Strassen(Error::OutOfMemory(msg)) => {
                        Error::OutOfMemory(format!("p-h3-image VAE decode: {msg}"))
                    }
                    other => Error::Kernel(format!("p-h3-image VAE decode: {other}")),
                };
                let run_decode_attempt = |bridge: &mut PH3ImageVaeBridge| {
                    let mut dec_ctx =
                        StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
                    let z_5d = unpatchify_h3_image_rows_tensor(
                        &dec_ctx,
                        &denoise_out.target_video,
                        target_lat_h,
                        target_lat_w,
                    )
                    .map_err(|e| Error::Kernel(e.to_string()))?;
                    bridge
                        .decode_image_rgb8(&mut dec_ctx, &z_5d, true)
                        .map_err(map_ph3_vae_err)
                };
                match run_decode_attempt(&mut sess.vae_bridge) {
                    Ok(c) => c,
                    Err(err) if is_vram_oom_error(&err) => {
                        tracing::warn!(
                            error = %err,
                            "p-h3-image VAE decode hit VRAM OOM; relieving VRAM and retrying with canonical 256x256 tiling"
                        );
                        sess.vae_bridge.clear_graph_state();
                        if let Some(rel) = reliever {
                            rel.relieve_for_decode(&engine, vae_headroom, true);
                        } else {
                            sess.pipeline.clear_cached_ctx();
                            engine.release_ephemeral_buffers();
                            let _ = engine.reclaim_own_vmm_weights();
                        }
                        run_decode_attempt(&mut sess.vae_bridge)?
                    }
                    Err(err) => return Err(ModelError::Strassen(err)),
                }
            };
            if let Some((used, _)) = engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }

            let out_w = chunk.width as u32;
            let out_h = chunk.height as u32;
            let rgb = if let (Some(src), Some(mask)) =
                (raw_edit_source.as_ref(), outpaint_mask.as_deref())
            {
                let (preserved, _kept) = preserve_unchanged_rgb8_masked(
                    src,
                    Some(mask),
                    &chunk.data,
                    out_w as usize,
                    out_h as usize,
                    &KeepUnchangedConfig::default(),
                )
                .map_err(ModelError::Media)?;
                preserved
            } else {
                chunk.data
            };

            if ctx.tap_enabled() && img_idx == 0 {
                let sample: Vec<f32> = rgb
                    .iter()
                    .take(4096)
                    .map(|&b| f32::from(b) / 255.0)
                    .collect();
                ctx.tap_f32(
                    TAP_PH3_OUTPUT,
                    None,
                    vec![out_h as usize, out_w as usize, 3],
                    &sample,
                );
            }

            let encoded = encode_rgb8_image(&rgb, out_w, out_h, req.output_format)?;
            ctx.progress(img_idx as usize + 1, num_images as usize);
            let art = ctx.emit_image(
                encoded,
                req.output_format,
                out_w,
                out_h,
                Some(img_seed),
                Some(encoded_prompt.clone()),
            )?;
            artifacts.push(art);
        }

        let (out_w, out_h) = artifacts
            .first()
            .map_or((target_width, target_height), |a| (a.width, a.height));
        {
            let meta = ctx.run_meta_mut();
            meta.prompt = encoded_prompt;
            meta.width = out_w;
            meta.height = out_h;
            meta.steps = req.planned_steps();
            meta.guidance_scale = 1.0;
            meta.seed = req.seed;
            meta.format = req.output_format;
            meta.references = bound_refs;
            meta.peak_vram_bytes = peak_vram_bytes;
        }

        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi {
                artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect(),
            })
        }
    }
}

impl ModelPlugin for PH3ImagePlugin {
    type Inputs = PH3ImageGenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &PH3_IMAGE_SPEC
    }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        match entrypoint {
            "" | "generate" | "image" => Some(PH3ImageGenerateInputs::FIELDS),
            "upscale" => Some(PH3ImageUpscaleInputs::FIELDS),
            _ => None,
        }
    }

    fn warm_session_key(
        &self,
        _prepared: &PreparedInvocation,
        weights: &WeightSlots,
        _profile: InferenceProfile,
    ) -> Option<WarmSessionKeySpec> {
        let primary_ck = weights.checkpoint("transformer")?;
        match resolve_p_h3_image_components_from_weights(weights) {
            Ok((conn_ck, conn_name, vae_ck, vae_comp_name)) => Some(
                WarmSessionKeySpec::new()
                    .with_primary_sha(primary_ck.id().sha256.clone())
                    .with_vae_tag(vae_ck.id().sha256.clone())
                    .with_flag("vae_comp", vae_comp_name)
                    .with_flag("text_connector", conn_ck.id().sha256.clone())
                    .with_flag("text_connector_comp", conn_name),
            ),
            Err(_) => Some(
                WarmSessionKeySpec::new()
                    .with_primary_sha(primary_ck.id().sha256.clone())
                    .with_vae_tag(primary_ck.id().sha256.clone())
                    .with_flag("vae_comp", "missing")
                    .with_flag("text_connector", primary_ck.id().sha256.clone())
                    .with_flag("text_connector_comp", "missing"),
            ),
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> ModelResult<Box<dyn ModelSession>> {
        let primary_ck = weights.require_checkpoint("transformer")?;
        let (conn_ck, conn_name, vae_ck, vae_comp_name) =
            resolve_p_h3_image_components_from_weights(weights)?;
        let dit_comp = primary_ck
            .component("transformer")
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let mut dit_cfg = MinimaxH3Config::from_component(dit_comp)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        if let Some(needs) = h3_trunk_need_set(primary_ck, "transformer")? {
            WeightLoader::prefetch_needed(primary_ck, &needs)?;
            dit_cfg.modulation = MinimaxH3Modulation::AdalnPruned;
        }
        let adaln_tables =
            load_base_adaln_tables_from_checkpoint(primary_ck, "transformer", &dit_cfg)?;
        if dit_cfg.modulation == MinimaxH3Modulation::AdalnPruned && adaln_tables.is_none() {
            return Err(ModelError::Weights(
                "p-h3-image AdaLN-pruned transformer checkpoint is missing required baked AdaLN tables (`norm_out.table` / `*.adaln_proj.table`)"
                    .into(),
            ));
        }
        let vae_comp = vae_ck
            .component(vae_comp_name)
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let dec_cfg = H3ViTDecoderConfig::from_component(vae_comp, H3DecoderMode::PH3Image3d)
            .map_err(|e| {
                ModelError::InvalidInput(format!("p-h3-image VAE PH3Image3d decoder config: {e}"))
            })?;
        let conn_comp = conn_ck.component(&conn_name).map_err(|e| {
            ModelError::Weights(format!("p-h3-image TextConnector component `{conn_name}`: {e}"))
        })?;
        let _ = TextConnectorConfig::from_component(conn_comp)
            .map_err(|e| ModelError::InvalidInput(format!("p-h3-image TextConnector config: {e}")))?;

        let connector = TextConnector::from_checkpoint_on_engine(
            Arc::clone(&conn_ck),
            &conn_name,
            Arc::clone(&engine),
        )
        .map_err(|e| ModelError::Weights(format!("p-h3-image TextConnector load failed: {e}")))?;

        let quant_policy = weights
            .resource::<QuantPolicy>("quant_policy")
            .map(|p| (*p).clone())
            .unwrap_or_else(QuantPolicy::auto);
        let dit_loader = live_weight_loader(
            Arc::clone(&engine),
            Arc::clone(primary_ck),
            "transformer",
            quant_policy,
        )?
        .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
        let dit_weights = MinimaxH3Weights::load(&dit_cfg, &dit_loader)?;
        let dit_lane = dit_loader.dominant_lane();
        let mut pipeline = MinimaxH3Pipeline::new(Arc::clone(&engine), dit_weights, true);
        if let Some(tables) = adaln_tables {
            pipeline.set_adaln_tables(Some(tables));
        }

        let vae_loader = live_weight_loader(
            Arc::clone(&engine),
            Arc::clone(&vae_ck),
            vae_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        let decoder = H3ViTDecoder::load(dec_cfg, &vae_loader).map_err(|e| {
            ModelError::Execution(format!("p-h3-image VAE PH3Image3d decoder init: {e}"))
        })?;
        let vae_bridge = PH3ImageVaeBridge::decoder_only(decoder)
            .map_err(|e| ModelError::Execution(e.to_string()))?;

        Ok(Box::new(PH3ImageSession::new(
            connector, pipeline, dit_lane, vae_bridge,
        )))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> ModelResult<PreparedInvocation> {
        let ep_lower = entrypoint.trim().to_ascii_lowercase();
        let canonical_ep = match ep_lower.as_str() {
            "" | "generate" | "image" => "generate",
            "upscale" => "upscale",
            _ => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{entrypoint}` (expected `generate` or `upscale`)",
                    self.spec().id
                )));
            }
        };
        if let Some(obj) = payload.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some(canonical_ep), k)?;
            }
        }
        let req = match canonical_ep {
            "upscale" => {
                let wire = PH3ImageUpscaleInputs::from_wire_value(payload)?;
                normalize_upscale_inputs(wire, meta.single_image_output)?
            }
            _ => {
                let wire = PH3ImageGenerateInputs::from_wire_value(payload)?;
                normalize_generate_inputs(wire, meta.single_image_output)?
            }
        };

        let mut features = req.summary_features();
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        let geometry = Some(
            DenoiseGeometry::image(req.width, req.height)
                .with_text_tokens(128)
                .with_reference_tokens(estimate_reference_tokens(
                    req.width,
                    req.height,
                    req.references.len() as u32,
                )),
        );
        let text_pre_encode = if req.references.is_empty() {
            Some(p_h3_image_text_encode_request(
                &req.prompt,
                Vec::new(),
                false,
                None,
            ))
        } else {
            None
        };

        Ok(PreparedInvocation {
            entrypoint: canonical_ep.to_owned(),
            request: Box::new(req),
            features,
            geometry,
            adjustments: Vec::new(),
            text_pre_encode,
            turbo: false,
            variant_override: None,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> ModelResult<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedPH3ImageRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "p-h3-image received mismatched prepared request type".into(),
                )
            })?;
        for r in &mut req.references {
            r.media.resolve("references", MediaKind::Image, staged)?;
        }
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> ModelResult<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedPH3ImageRequest>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "p-h3-image received mismatched prepared request type".into(),
                )
            })?;
        self.run_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> ModelResult<ModelOutput> {
        let mut req = normalize_generate_inputs(inputs, false)?;
        for r in &mut req.references {
            r.media
                .resolve("references", MediaKind::Image, ctx.staged_inputs())?;
        }
        self.run_normalized(ctx, req)
    }
}

// ============================================================================
// Migrated Unit Tests (100% original invariants from p_h3_image_app.rs)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia};
    use serde_json::json;
    use strassen::adapter::AttentionBackend;
    use strassen::SmArch;
    use strassen_model::{ErasedModelPlugin, LocalRunHarness};

    use super::*;

    fn prepare_ph3(entrypoint: &str, payload: Value) -> ModelResult<NormalizedPH3ImageRequest> {
        let plugin = PH3ImagePlugin::new();
        let prep = plugin.prepare(entrypoint, payload, &PrepareMeta::default())?;
        Ok(*prep
            .request
            .downcast::<NormalizedPH3ImageRequest>()
            .expect("NormalizedPH3ImageRequest"))
    }

    #[test]
    fn ph3_image_request_validation_and_missing_conditioning_refusal() {
        let req_default_sq =
            prepare_ph3("generate", json!({"prompt": "cobalt glass teapot"})).unwrap();
        assert_eq!(req_default_sq.megapixels, 4.0);
        assert_eq!((req_default_sq.width, req_default_sq.height), (2048, 2048));
        assert!(!req_default_sq.upscale);

        let req_default_16_9 = prepare_ph3(
            "generate",
            json!({"prompt": "cobalt glass teapot", "aspect_ratio": "16:9"}),
        )
        .unwrap();
        assert_eq!(req_default_16_9.megapixels, 4.0);
        assert_eq!(
            (req_default_16_9.width, req_default_16_9.height),
            (2720, 1536)
        );

        let req_up_default = prepare_ph3("upscale", json!({"image": "img_ref"})).unwrap();
        assert!(req_up_default.upscale);
        assert_eq!(req_up_default.megapixels, 8.0);
        assert_eq!((req_up_default.width, req_up_default.height), (2912, 2912));

        let req_8mp = prepare_ph3(
            "generate",
            json!({"prompt": "cobalt glass teapot", "aspect_ratio": "16:9", "megapixels": 8.0}),
        )
        .unwrap();
        assert_eq!((req_8mp.width, req_8mp.height), (3872, 2176));
        assert!(!req_8mp.upscale);

        assert!(prepare_ph3("generate", json!({"megapixels": 0.5})).is_err());
        assert!(prepare_ph3("upscale", json!({})).is_err());

        // Retired `keep_unchanged` and unknown fields are refused loudly.
        let retired = prepare_ph3("generate", json!({"prompt": "hi", "keep_unchanged": true}))
            .unwrap_err();
        assert!(retired.to_string().contains("keep_unchanged"));
        let rogue =
            prepare_ph3("generate", json!({"prompt": "hi", "rogue_field": 1})).unwrap_err();
        assert!(rogue.to_string().contains("rogue_field"));

        // Refuses silent fallback when no session / text encoder is wired.
        let plugin = PH3ImagePlugin::new();
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();
        assert!(
            plugin
                .run_wire(&mut ctx, "generate", json!({"prompt": "missing llm"}))
                .is_err()
        );
    }

    #[test]
    fn ph3_image_upscale_16mp_sizing_and_edit_clamping() {
        let up_size = resolve_ph3_reference_vae_size(
            true,
            0,
            1024,
            1024,
            4096,
            4096,
            PH3_IMAGE_GRID,
        )
        .unwrap();
        assert_eq!(up_size, (4096, 4096));

        let edit_size = resolve_ph3_reference_vae_size(
            false,
            0,
            4096,
            4096,
            4096,
            4096,
            PH3_IMAGE_GRID,
        )
        .unwrap();
        assert_eq!(edit_size, (2912, 2912));
    }

    #[test]
    fn ph3_image_rewrites_mentions_enforces_max_pictures_and_inherits_aspect_ratio() {
        let mut staged = StagedInputs::new();
        for i in 0..=PH3_IMAGE_MAX_PICTURES {
            staged.insert(ResolvedStagedMedia::from_path(
                format!("in{i}"),
                MediaKind::Image,
                PathBuf::from(format!("/tmp/ref_{i}.png")),
            ));
        }

        let plugin = PH3ImagePlugin::new();
        let mut prep = plugin
            .prepare(
                "image",
                json!({
                    "instructions": {
                        "text": "put <Picture 1> next to <Picture 2> while keeping <Picture 1> smiling",
                        "references": [
                            {"key": "hero.1", "type": "image", "file": "in0"},
                            {"key": "castle", "type": "image", "file": "in1"}
                        ]
                    },
                    "megapixels": 8.0
                }),
                &PrepareMeta::default(),
            )
            .unwrap();
        ModelPlugin::resolve_staged_prepared(&plugin, &mut prep, &staged).unwrap();
        let req = *prep
            .request
            .downcast::<NormalizedPH3ImageRequest>()
            .unwrap();
        assert_eq!(
            req.prompt,
            "put <Picture 1> next to <Picture 2> while keeping <Picture 1> smiling"
        );
        assert_eq!(req.references.len(), 2);
        assert!(req.aspect_ratio.is_none());
        assert!(!req.explicit_dimensions);
        assert!(!req.has_edit_target);

        let (rw, rh) = resolve_ph3_target_canvas(&req, Some((1920, 1080)), PH3_IMAGE_GRID).unwrap();
        assert_eq!(rw, rh, "plain reference-only must stay neutral 1:1, got {rw}x{rh}");

        let req_edit = prepare_ph3(
            "image",
            json!({
                "instructions": {
                    "text": "put <Picture 1> next to <Picture 2> while keeping <Picture 1> smiling",
                    "references": [
                        {"key": "hero.1", "type": "image", "file": "in0", "role": "edit"},
                        {"key": "castle", "type": "image", "file": "in1"}
                    ]
                },
                "megapixels": 8.0
            }),
        )
        .unwrap();
        assert!(req_edit.has_edit_target);
        let (tw, th) =
            resolve_ph3_target_canvas(&req_edit, Some((1920, 1080)), PH3_IMAGE_GRID).unwrap();
        assert!(tw > th);
        assert_eq!((tw, th), (3872, 2176));

        let req_explicit_ar = prepare_ph3(
            "upscale",
            json!({
                "image": {"file": "in0"},
                "aspect_ratio": "1:1",
                "megapixels": 8.0
            }),
        )
        .unwrap();
        let (sw, sh) =
            resolve_ph3_target_canvas(&req_explicit_ar, Some((1920, 1080)), PH3_IMAGE_GRID)
                .unwrap();
        assert_eq!(sw, sh);

        let too_many_refs: Vec<Value> = (0..=PH3_IMAGE_MAX_PICTURES)
            .map(|i| json!({"key": format!("k{i}"), "type": "image", "file": format!("in{i}")}))
            .collect();
        let err = prepare_ph3(
            "generate",
            json!({
                "prompt": {
                    "text": "collage",
                    "references": too_many_refs
                }
            }),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("at most") || err.contains("exceed") || err.contains("maximum"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn ph3_dynamic_vae_headroom_and_staged_relief() {
        let mib = 1024u64 * 1024;
        let gib = 1024 * mib;

        let h_1024 = ph3_vae_decode_headroom_bytes(1024, 1024);
        let h_2mp = ph3_vae_decode_headroom_bytes(1448, 1448);
        let h_4mp = ph3_vae_decode_headroom_bytes(2048, 2048);
        let h_8mp = ph3_vae_decode_headroom_bytes(3872, 2176);
        let h_16mp = ph3_vae_decode_headroom_bytes(4096, 4096);
        assert_eq!(h_1024, gib);
        assert!(h_1024 <= 1536 * mib);
        assert!((1530 * mib..=1550 * mib).contains(&h_2mp));
        assert!(h_2mp < h_4mp && h_4mp < h_8mp);
        assert_eq!(h_8mp, 4 * gib);
        assert_eq!(h_16mp, 4 * gib);

        let free_1_3g = std::cell::Cell::new(1331 * mib);
        let (mut trimmed, mut cleared, mut relieved) = (0u32, 0u32, 0u32);
        let stage = relieve_ph3_vae_headroom_with(
            h_1024,
            || Some(free_1_3g.get()),
            || trimmed += 1,
            || cleared += 1,
            || relieved += 1,
        );
        assert_eq!(stage, 0);
        assert_eq!((trimmed, cleared, relieved), (0, 0, 0));

        let free_2mp = std::cell::Cell::new(1331 * mib);
        let (mut trimmed, mut cleared, mut relieved) = (0u32, 0u32, 0u32);
        let stage = relieve_ph3_vae_headroom_with(
            h_2mp,
            || Some(free_2mp.get()),
            || {
                trimmed += 1;
                free_2mp.set(free_2mp.get() + 512 * mib);
            },
            || cleared += 1,
            || relieved += 1,
        );
        assert_eq!(stage, 1);
        assert_eq!((trimmed, cleared, relieved), (1, 0, 0));

        let free_8mp = std::cell::Cell::new(512 * mib);
        let (mut trimmed, mut cleared, mut relieved) = (0u32, 0u32, 0u32);
        let stage = relieve_ph3_vae_headroom_with(
            h_8mp,
            || Some(free_8mp.get()),
            || {
                trimmed += 1;
                free_8mp.set(free_8mp.get() + 256 * mib);
            },
            || {
                cleared += 1;
                free_8mp.set(free_8mp.get() + 256 * mib);
            },
            || relieved += 1,
        );
        assert_eq!(stage, 3);
        assert_eq!((trimmed, cleared, relieved), (1, 1, 1));
    }

    #[test]
    fn ph3_image_edit_frame_and_plain_edit_target_and_dry_run() {
        let framed = prepare_ph3(
            "generate",
            json!({
                "prompt": "extend sky",
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
            }),
        )
        .unwrap();
        assert_eq!(
            framed.edit_frame,
            Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            })
        );
        let (fw, fh) =
            resolve_ph3_target_canvas(&framed, Some((1024, 1024)), PH3_IMAGE_GRID).unwrap();
        assert!(fw > fh);

        let portrait_rgb = vec![42u8; 8 * 16 * 3];
        let mut plain_edit_refs = vec![(8u32, 16u32, portrait_rgb.clone())];
        let plain_edit_req = NormalizedPH3ImageRequest {
            prompt: "place <Picture 1> on a wide sunlit terrace".into(),
            width: 2720,
            height: 1536,
            explicit_dimensions: false,
            megapixels: 4.0,
            aspect_ratio: Some("16:9".into()),
            references: Vec::new(),
            has_edit_target: true,
            edit_frame: None,
            upscale: false,
            denoise: PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
            seed: 42,
            num_images: 1,
            output_format: ImageFormat::Webp,
        };
        let mask = apply_explicit_ph3_image_edit_frame(
            &plain_edit_req,
            &mut plain_edit_refs,
            2720,
            1536,
        )
        .unwrap();
        assert!(mask.is_none());
        assert_eq!((plain_edit_refs[0].0, plain_edit_refs[0].1), (8, 16));
        assert_eq!(plain_edit_refs[0].2, portrait_rgb);
        assert!(!plain_edit_req.summary_features().contains_key("edit_preserve"));

        let mut outpaint_refs = vec![(32u32, 32u32, vec![120u8; 32 * 32 * 3])];
        let outpaint_req = NormalizedPH3ImageRequest {
            width: 64,
            height: 32,
            explicit_dimensions: true,
            aspect_ratio: None,
            edit_frame: Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            }),
            ..plain_edit_req.clone()
        };
        let outpaint_mask =
            apply_explicit_ph3_image_edit_frame(&outpaint_req, &mut outpaint_refs, 64, 32)
                .unwrap()
                .expect("explicit outpaint edit_frame must emit outpaint_mask");
        assert_eq!((outpaint_refs[0].0, outpaint_refs[0].1), (64, 32));
        assert_eq!(outpaint_mask.len(), 64 * 32);
        assert!(outpaint_mask.contains(&0));
        assert!(outpaint_mask.contains(&255));
        assert_eq!(
            outpaint_req.summary_features().get("edit_preserve"),
            Some(&Value::Bool(true))
        );

        let mut crop_refs = vec![(32u32, 32u32, vec![90u8; 32 * 32 * 3])];
        let crop_req = NormalizedPH3ImageRequest {
            width: 16,
            height: 16,
            explicit_dimensions: true,
            aspect_ratio: None,
            edit_frame: Some(EditFrame {
                x: 0.25,
                y: 0.25,
                w: 0.5,
                h: 0.5,
            }),
            ..plain_edit_req
        };
        let crop_mask =
            apply_explicit_ph3_image_edit_frame(&crop_req, &mut crop_refs, 16, 16).unwrap();
        assert_eq!((crop_refs[0].0, crop_refs[0].1), (16, 16));
        assert!(crop_mask.is_none());
        assert!(!crop_req.summary_features().contains_key("edit_preserve"));

        let q_int8 = resolve_h3_image_attention_policy_for_lane(
            SmArch::Sm120,
            InferenceProfile::Quality,
            None,
            QuantLane::Int8ConvRot,
        )
        .unwrap();
        assert_eq!(q_int8.backend, AttentionBackend::Int8Mma);
        assert_eq!(q_int8.outlier_layers, vec![0]);

        let tape = build_ph3_image_dry_run_tape(2048, 2048, 1);
        assert_eq!(tape.ops.len(), 1);
        let k_gen = build_ph3_image_graph_key(2048, 2048, 128, 0, false, 1, 0);
        let k_up = build_ph3_image_graph_key(2048, 2048, 128, 0, true, 1, 0);
        assert_ne!(k_gen, k_up);
    }

    #[test]
    fn ph3_image_progress_callbacks_stream_live_during_denoise_not_buffered() {
        use crate::{H3DualSchedule, MinimaxH3Config, MinimaxH3Modulation, MinimaxH3Variant};
        use strassen::adapter::AttentionPolicy;
        use strassen_model::RunProgressSink;

        struct CancelAtStepSink {
            events: Vec<(usize, usize)>,
            cancel: Arc<AtomicBool>,
            cancel_on_step: usize,
        }

        impl RunProgressSink for CancelAtStepSink {
            fn on_progress(&mut self, step: usize, total: usize, _sigma: Option<f64>) {
                self.events.push((step, total));
                if step >= self.cancel_on_step {
                    self.cancel.store(true, std::sync::atomic::Ordering::Release);
                }
            }
        }

        let dit_cfg = MinimaxH3Config {
            variant: MinimaxH3Variant::Ref2va,
            modulation: MinimaxH3Modulation::Full,
            hidden_size: 32,
            num_attention_heads: 2,
            attention_head_dim: 16,
            num_layers: 1,
            num_refiner_layers: 1,
            ffn_dim: 64,
            in_channels: 4,
            audio_in_channels: 4,
            patch_size: [1, 2, 2],
            text_dim: 16,
            freq_dim: 16,
            time_embed_hidden_dim: 16,
            time_embed_dim: 16,
            rope_freq_dim: 2,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
            qk_norm_eps: 1e-6,
            final_norm_eps: 1e-6,
        };
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 808);
        let weights = MinimaxH3Weights::load(&dit_cfg, &loader).unwrap();
        let mut pipe = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, false);

        let target_lat_h = 4u32;
        let target_lat_w = 4u32;
        let text_tags = [1u8; 4];
        let layout =
            build_ph3_image_packed_layout(&text_tags, &[], target_lat_h, target_lat_w).unwrap();
        let all_sigmas = ph3_image_sigmas_f32();
        let all_timesteps = ph3_image_timesteps();
        let sched_part = MinimaxH3Scheduler {
            shift: PH3_IMAGE_SHIFT,
            sigmas: all_sigmas[..5].to_vec(),
            timesteps: all_timesteps[..4].to_vec(),
        };
        let schedule = H3DualSchedule {
            turbo: true,
            video: sched_part.clone(),
            audio: sched_part,
            sol_dense_steps: 4,
        };
        let row_ts: Vec<_> = (0..4)
            .map(|step_idx| ph3_image_step_timesteps(&layout, step_idx).unwrap())
            .collect();
        let v_dim = dit_cfg.video_patch_dim() as usize;
        let a_dim = dit_cfg.audio_in_channels as usize;
        let mut plan = Ref2VaPackedPlan {
            width: 64,
            height: 64,
            num_frames: 1,
            num_latent_frames: 1,
            latent_height: target_lat_h,
            latent_width: target_lat_w,
            num_audio_latents: PH3_IMAGE_AUDIO_LATENTS,
            patch_size: PH3_IMAGE_PATCH_SIZE,
            video_patch_dim: v_dim,
            audio_in_channels: a_dim,
            position_ids: layout.position_ids.clone(),
            token_tags: layout.token_tags.clone(),
            text_indices: layout.text_indices.clone().collect(),
            video_indices: layout.video_indices.clone(),
            audio_indices: layout.audio_indices.clone().collect(),
            num_condition_video_rows: 0,
            num_condition_audio_rows: 0,
            carried_video_rows: 0,
            guide_video_rows: 0,
            video_latents: vec![0.1_f32; layout.video_indices.len() * v_dim],
            audio_latents: vec![0.0_f32; layout.audio_indices.len() * a_dim],
            row_timestep_plan: row_ts,
        };
        let prompt_bf16 = vec![0u8; 4 * (dit_cfg.text_dim as usize) * 2];

        // Cancelling from inside `RunProgressSink::on_progress` on step 2 (global step 6 with
        // `step_offset = 4`) can ONLY halt steps 3..4 if progress is streamed live!
        let cancel = Arc::new(AtomicBool::new(false));
        let mut sink = CancelAtStepSink {
            events: Vec::new(),
            cancel: Arc::clone(&cancel),
            cancel_on_step: 6,
        };
        let mut cbs = PH3ProgressCallbacks {
            sink: &mut sink,
            cancel: Arc::clone(&cancel),
            yield_gate: None,
            step_offset: 4,
            total_steps: 8,
        };
        let res = pipe.denoise_ref2va(
            &mut plan,
            None,
            &schedule,
            &prompt_bf16,
            QuantPolicy::force_bf16(),
            AttentionPolicy::auto(),
            &mut cbs,
        );
        assert!(
            res.is_err(),
            "live cancel from step-2 callback must abort denoise_ref2va before steps 3..4"
        );
        assert_eq!(
            sink.events,
            vec![(5, 8), (6, 8)],
            "P-H3-Image must stream step progress live during denoise_ref2va (not buffered)"
        );
    }
}
