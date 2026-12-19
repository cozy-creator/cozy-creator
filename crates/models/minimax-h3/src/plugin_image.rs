//! Complete Strassen v1 [`ModelPlugin`] implementation for **MiniMax-H3-Image**
//! (`_/minimax-h3-image`, `cr-408` Wave 3C).
//!
//! Architecture invariants:
//! - Strictly `#![forbid(unsafe_code)]`, `#![deny(unused_variables)]`,
//!   `#![deny(clippy::rest_pat_in_fully_bound_structs)]`, ZERO `cozy-runtime` dependency.
//! - Single-declaration `#[derive(ModelInputs)]` flattening
//!   [`cozy_model_catalog::models::minimax_h3_image::GenerateInput`], retiring `keep_unchanged`.
//! - Live Qwen3-VL layer-50 (`l_out-49`) multimodal text+vision encoding via
//!   [`strassen_model::TextEncoderService`], 6-step PDD flow-matching DiT
//!   ([`MinimaxH3ImagePipeline::denoise_6step`]), optional multi-GPU Ulysses via
//!   [`strassen_model::UlyssesDriver`] (DiT-only followers on GPUs `1..P-1`), lazy `H3VaeEncoder`
//!   (pure T2I never requires `vae_encoder`), canonical 256×256 tiled 2D `H3ViTDecoder(Image2d)`
//!   (refusing 3D `video_vae`), dynamic pre-decode VRAM guard + 1× OOM retry via
//!   [`strassen_model::VramReliever`], `strassen_media::edit_frame` + `edit_preserve`, `DryRunTape`,
//!   `GraphKey`, `StepYieldGate`, and `cr-420` `TapRecorder` parity taps.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cozy_model_catalog::models::minimax_h3_image::{GenerateInput, SPEC as MINIMAX_H3_IMAGE_SPEC};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{
    ImageFormat, InputFieldSpec, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::Value;
use strassen::adapter::{AttentionPolicy, InferenceProfile, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphKey};
use strassen::model::RunCallbacks;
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
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result as ModelResult, RunCtx, TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage,
    WarmSessionKeySpec, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::checkpoints::{
    decode_with_vram_guard_and_retry, encode_rgb8_image, estimate_reference_tokens,
    h3_trunk_need_set, live_weight_loader, load_side_file_adaln_tables, parse_output_image_format,
    resolve_h3_image_attention_policy_for_lane,
};
use crate::image_h3::{
    H3_IMAGE_DEFAULT_MEGAPIXELS, H3_IMAGE_GRID, H3_IMAGE_MAX_PICTURES, H3_IMAGE_MAX_SIDE,
    H3_IMAGE_MIN_SIDE, H3_IMAGE_STEPS, H3_IMAGE_VAE_SHORT_EDGES, H3_IMAGE_VISION_SHORT_EDGES,
    H3ImageVaeBridge, MinimaxH3ImageConfig, MinimaxH3ImagePipeline, MinimaxH3ImageWeights,
    bound_short_edge, build_h3_image_packed_layout, draw_h3_image_rng, pack_h3_image_latents,
    reference_latent_grid, unpatchify_h3_image_rows,
};
use crate::ref2va::DeterministicNormalRng;
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoder, H3ViTDecoderConfig};
use crate::video_vae::encoder::{H3VaeEncoder, H3VaeEncoderConfig};

/// Canonical Qwen3-VL layer-50 (`l_out-49`) extraction constants matching `llm_client.rs`.
const H3_IMAGE_QWEN3_VL_LAYER_OUT: i32 = 49;
const H3_IMAGE_QWEN3_VL_MAX_LAYER: usize = 50;

/// Supported Ulysses multi-GPU degrees for `minimax-h3-image`.
pub const MINIMAX_H3_IMAGE_PARALLEL_DEGREES: &[usize] = &[1, 2, 4, 8];

/// Canonical `cr-420` parity tap names emitted by [`MinimaxH3ImagePlugin`].
pub const TAP_H3_IMAGE_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_H3_IMAGE_LATENT_FINAL: &str = "latent.final";
pub const TAP_H3_IMAGE_OUTPUT: &str = "image";

// ============================================================================
// Single-Declaration Typed Wire Input Contract
// ============================================================================

/// Wire input contract for `minimax-h3-image/generate` (flattening catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "MiniMax-H3-Image, 6 steps without CFG at 4 MP (up to 20 MP): text to image, or an edit of the pictures the instructions mention.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct MinimaxH3ImageInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    #[cozy(staged_media(image), max_items = 16)]
    pub prompt: Option<PromptInput>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    pub output_format: Option<String>,
    pub image: Option<Value>,
    #[cozy(alias = "pictures", alias = "reference_images")]
    pub references: Option<Vec<Value>>,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedImageReference {
    pub(crate) media: StagedMedia,
    pub(crate) is_edit: bool,
}

/// Validated, normalized request produced during `prepare()` and executed in `run_prepared()`.
#[derive(Debug, Clone)]
pub struct NormalizedMinimaxH3ImageRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub megapixels: f64,
    pub aspect_ratio: Option<String>,
    pub(crate) references: Vec<PreparedImageReference>,
    pub has_edit_target: bool,
    pub edit_frame: Option<EditFrame>,
    pub seed: u64,
    pub num_images: u32,
    pub output_format: ImageFormat,
}

impl NormalizedMinimaxH3ImageRequest {
    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("width".into(), Value::from(self.width));
        f.insert("height".into(), Value::from(self.height));
        f.insert("steps".into(), Value::from(H3_IMAGE_STEPS));
        f.insert("megapixels".into(), Value::from(self.megapixels));
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("num_images".into(), Value::from(self.num_images));
        f.insert("reference_count".into(), Value::from(self.references.len()));
        if self.edit_frame.as_ref().is_some_and(EditFrame::has_outpaint) {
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
    max_pics: usize,
) -> ModelResult<(Vec<PreparedImageReference>, bool)> {
    if raw.len() > max_pics {
        return Err(ModelError::InvalidInput(format!(
            "minimax-h3-image accepts at most {max_pics} reference pictures (got {})",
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
    max_pics: usize,
) -> ModelResult<(String, Vec<PreparedImageReference>, bool)> {
    let text = prompt.text;
    if prompt.references.len() > max_pics {
        return Err(ModelError::InvalidInput(format!(
            "minimax-h3-image accepts at most {max_pics} reference pictures (got {})",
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

fn normalize_inputs(
    inputs: MinimaxH3ImageInputs,
    single_image_output: bool,
) -> ModelResult<NormalizedMinimaxH3ImageRequest> {
    let MinimaxH3ImageInputsFields {
        catalog,
        prompt,
        width: width_opt,
        height: height_opt,
        num_images,
        output_format: output_format_opt,
        image: single_image_opt,
        references: direct_refs_opt,
    } = inputs.into_fields();

    let cozy_model_catalog::models::minimax_h3_image::GenerateInputFields {
        instructions,
        aspect_ratio: aspect_ratio_opt,
        megapixels: megapixels_opt,
        seed: seed_opt,
        edit_frame: edit_frame_opt,
    } = catalog.into_fields();

    if single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint \"generate\" declares a single-image output schema and cannot return num_images={num_images}"
        )));
    }

    let canonical = MinimaxH3ImageConfig::canonical();
    let megapixels = match megapixels_opt {
        None => H3_IMAGE_DEFAULT_MEGAPIXELS,
        Some(mp) => {
            if !mp.is_finite() || mp < canonical.min_megapixels || mp > canonical.max_megapixels {
                return Err(ModelError::InvalidInput(format!(
                    "minimax-h3-image `megapixels` ({mp}) must be in [{}..={}]",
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
                H3_IMAGE_GRID,
                H3_IMAGE_MIN_SIDE,
                H3_IMAGE_MAX_SIDE,
            );
            let (w, h, warn) = rule.snap_explicit_size(u64::from(w_raw), u64::from(h_raw));
            if let Some(msg) = warn {
                tracing::warn!(model = "minimax-h3-image", "{msg}");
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
                "minimax-h3-image requires either both `width` and `height`, or neither (`aspect_ratio`/`megapixels`)"
                    .into(),
            ));
        }
    };

    // Prefer `instructions` when populated, otherwise fall back to `prompt`.
    let active_prompt = if !instructions.text.is_empty() || !instructions.references.is_empty() {
        instructions
    } else {
        prompt.unwrap_or(instructions)
    };
    let (prompt_text, prompt_refs, prompt_has_edit) =
        parse_prompt_references(active_prompt, H3_IMAGE_MAX_PICTURES)?;

    let (references, has_edit_target) = if let Some(direct) = direct_refs_opt {
        parse_direct_references(direct, H3_IMAGE_MAX_PICTURES)?
    } else if let Some(single) = single_image_opt.filter(|v| !v.is_null()) {
        parse_direct_references(vec![single], H3_IMAGE_MAX_PICTURES)?
    } else {
        (prompt_refs, prompt_has_edit)
    };

    let edit_frame = convert_edit_frame(edit_frame_opt)?;
    let output_format = parse_output_image_format(output_format_opt.as_deref())
        .map_err(ModelError::InvalidInput)?;
    let seed = seed_opt.unwrap_or(42);

    Ok(NormalizedMinimaxH3ImageRequest {
        prompt: prompt_text,
        width,
        height,
        explicit_dimensions,
        megapixels,
        aspect_ratio,
        references,
        has_edit_target,
        edit_frame,
        seed,
        num_images: num_images.max(1),
        output_format,
    })
}

/// Build the canonical MiniMax-H3-Image Qwen3-VL layer-50 (`l_out-49`) [`TextEncodeRequest`].
pub fn minimax_h3_image_text_encode_request(
    prompt: &str,
    references: Vec<TextEncodeRefMedia>,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mode = if references.is_empty() {
        "t2va"
    } else {
        "minimax_h3_image"
    };
    let mut text = prompt.to_owned();
    if text.is_empty() && references.is_empty() {
        text.push(' ');
    }
    let mut req = TextEncodeRequest::new(text, 0)
        .with_layer_indices(vec![H3_IMAGE_QWEN3_VL_LAYER_OUT])
        .with_max_layer(H3_IMAGE_QWEN3_VL_MAX_LAYER)
        .with_hf_hidden_state_index(false)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true)
        .with_qwen3vl_mode(mode)
        .with_references(references);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

/// Resolve the effective output canvas `(width, height)` for `minimax-h3-image`:
/// inherits Picture 1's (framed) aspect ratio ONLY when `<edit:name>` (`has_edit_target`) or
/// `edit_frame` is set and caller omitted explicit dimensions & `aspect_ratio`.
pub fn resolve_minimax_h3_image_target_canvas(
    req: &NormalizedMinimaxH3ImageRequest,
    first_ref_wh: Option<(u32, u32)>,
    vae_grid: u32,
) -> strassen::Result<(u32, u32)> {
    if vae_grid == H3_IMAGE_GRID
        && let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            req.explicit_dimensions || req.aspect_ratio.is_some(),
            req.has_edit_target,
            req.edit_frame,
            first_ref_wh,
        )
    {
        return MinimaxH3ImageConfig::canonical()
            .fit_canvas(f64::from(fw), f64::from(fh), req.megapixels)
            .map_err(|e| Error::Config(e.to_string()));
    }
    Ok((req.width, req.height))
}

/// Canvas override and optional outpaint mask produced by applying `edit_frame`.
pub type EditFrameResult = (Option<(u32, u32)>, Option<Vec<u8>>);

/// Apply explicit Dual-Box Crop/Outpaint framing (`req.edit_frame`) to Picture 1.
pub fn apply_explicit_h3_image_edit_frame(
    req: &NormalizedMinimaxH3ImageRequest,
    ref_decoded: &mut [(u32, u32, Vec<u8>)],
    vae_grid: u32,
) -> strassen::Result<EditFrameResult> {
    let Some(frame) = req.edit_frame else {
        return Ok((None, None));
    };
    let (tw, th) = resolve_minimax_h3_image_target_canvas(
        req,
        ref_decoded.first().map(|(w, h, _)| (*w, *h)),
        vae_grid,
    )?;
    let mut outpaint_mask = None;
    if let Some((w0, h0, rgb0)) = ref_decoded.first_mut()
        && (!frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, tw, th))
    {
        let prepared =
            prepare_edit_frame(rgb0, *w0, *h0, &frame, tw, th).map_err(Error::Config)?;
        outpaint_mask = prepared.mask_gray;
        *w0 = prepared.width;
        *h0 = prepared.height;
        *rgb0 = prepared.rgb;
    }
    Ok((Some((tw, th)), outpaint_mask))
}

/// Estimate the GPU working-set bytes required by `H3ViTDecoder(Image2d)` directly from its tile
/// geometry, hidden width, and FFN expansion (zero magic constants).
pub fn estimate_h3_image_vae_decode_bytes(
    dec_cfg: &H3ViTDecoderConfig,
    target_width: u32,
    target_height: u32,
) -> u64 {
    let ratio = (dec_cfg.patch_size_s as u64).max(1);
    let max_side = u64::from(target_width.max(target_height).max(1));
    let tile_px = (dec_cfg.tile_size.max(dec_cfg.patch_size_s.max(1)) as u64).min(max_side);
    let tile_lat = tile_px.div_ceil(ratio).max(1);
    let tokens_per_tile = tile_lat
        .saturating_mul(tile_lat)
        .saturating_add(dec_cfg.num_register_tokens as u64);
    let hidden = (dec_cfg.num_attention_heads as u64)
        .saturating_mul(dec_cfg.attention_head_dim as u64);
    let ffn = hidden.saturating_mul(dec_cfg.ffn_mult.max(1) as u64);
    let tile_batch = dec_cfg.tile_batch_size.max(1) as u64;
    let vit_act_bytes = tile_batch
        .saturating_mul(tokens_per_tile)
        .saturating_mul(hidden.saturating_mul(6).saturating_add(ffn.saturating_mul(2)))
        .saturating_mul(2);
    let pixels = u64::from(target_width).saturating_mul(u64::from(target_height));
    let output_bytes = pixels
        .saturating_mul(dec_cfg.out_channels.max(3) as u64)
        .saturating_mul(8);
    vit_act_bytes
        .saturating_add(output_bytes)
        .saturating_add(64 * 1024 * 1024)
        .saturating_mul(2)
}

fn map_h3_image_vae_decode_err(err: crate::MinimaxH3Error) -> Error {
    match err {
        crate::MinimaxH3Error::Strassen(Error::OutOfMemory(msg)) => {
            Error::OutOfMemory(format!("minimax-h3-image VAE decode: {msg}"))
        }
        other => Error::Kernel(format!("minimax-h3-image VAE decode: {other}")),
    }
}

/// Resolved `(optional encoder, required 2D decoder)` VAE checkpoints and component names.
pub struct ResolvedH3ImageVae {
    pub encoder: Option<(Arc<Checkpoint>, String)>,
    pub decoder_checkpoint: Arc<Checkpoint>,
    pub decoder_component: String,
}

/// Resolve the `(optional encoder, required 2D decoder)` VAE checkpoints and component names for
/// `minimax-h3-image`. Explicitly refuses 3D `video_vae` for `H3DecoderMode::Image2d`.
pub fn resolve_h3_image_vae_components(
    primary_checkpoint: &Arc<Checkpoint>,
    vae_checkpoint: Option<&Arc<Checkpoint>>,
    vae_encoder_checkpoint: Option<&Arc<Checkpoint>>,
) -> strassen::Result<ResolvedH3ImageVae> {
    let find_comp = |cks: &[&Arc<Checkpoint>], names: &[&str]| -> Option<(Arc<Checkpoint>, String)> {
        for &ck in cks {
            for &name in names {
                if ck.header().component(name).is_some() {
                    return Some((Arc::clone(ck), name.to_owned()));
                }
            }
        }
        None
    };

    let mut enc_cks: Vec<&Arc<Checkpoint>> = vec![primary_checkpoint];
    if let Some(enc) = vae_encoder_checkpoint {
        enc_cks.push(enc);
    }
    if let Some(vae) = vae_checkpoint {
        enc_cks.push(vae);
    }
    let encoder = find_comp(&enc_cks, &["vae_encoder", "vae", "video_vae"]);

    let mut dec_cks: Vec<&Arc<Checkpoint>> = vec![primary_checkpoint];
    if let Some(vae) = vae_checkpoint {
        dec_cks.push(vae);
    }
    let (decoder_checkpoint, decoder_component) =
        find_comp(&dec_cks, &["vae_decoder", "vae"]).ok_or_else(|| {
            Error::Config(
                "minimax-h3-image is missing required 2D `vae_decoder`/`vae` component in Load.models (3D `video_vae` is incompatible with H3DecoderMode::Image2d)"
                    .into(),
            )
        })?;
    Ok(ResolvedH3ImageVae {
        encoder,
        decoder_checkpoint,
        decoder_component,
    })
}

// ============================================================================
// DryRunTape & GraphKey Builders
// ============================================================================

/// Build a deterministic `DryRunTape` modeling a 6-step MiniMax-H3-Image denoise execution.
pub fn build_h3_image_dry_run_tape(
    width: u32,
    height: u32,
    num_refs: usize,
) -> DryRunTape {
    let mut tape = DryRunTape::new("minimax-h3-image");
    let cfg = MinimaxH3ImageConfig::canonical();
    let h_dim = cfg.dit.hidden_size as usize;
    let lat_h = (height / 16).max(2) as usize;
    let lat_w = (width / 16).max(2) as usize;
    let target_tokens = (lat_h / 2) * (lat_w / 2);
    let total_tokens = 128 + num_refs * target_tokens.min(1024) + target_tokens;
    tape.record_op(TapeOp::new(
        "h3_image.step.packed_dit",
        vec![vec![total_tokens, h_dim]],
        vec![vec![total_tokens, h_dim]],
        DType::Bf16,
    ));
    tape
}

/// Build the canonical [`GraphKey`] for MiniMax-H3-Image CUDA Graph caching.
pub fn build_h3_image_graph_key(
    width: u32,
    height: u32,
    text_tokens: usize,
    ref_tokens: usize,
    step_idx: usize,
    lora_epoch: u64,
    scratch_gen: u64,
) -> GraphKey {
    let target_tokens = ((width / 32).max(1) * (height / 32).max(1)) as usize;
    let total_tokens = text_tokens + ref_tokens + target_tokens;
    GraphKey::builder(total_tokens, text_tokens.min(u16::MAX as usize) as u16)
        .regime(&ExecutionRegime::new(format!("pdd6_step{step_idx}")))
        .lora_epoch(lora_epoch)
        .scratch_gen(scratch_gen)
        .build()
}

// ============================================================================
// Resident Warm Sessions (Rank-0 + DiT-only Ulysses Follower)
// ============================================================================

/// Resident warm [`ModelSession`] for `minimax-h3-image` (`MinimaxH3ImagePipeline` + 2D
/// `H3ImageVaeBridge` + lazy `H3VaeEncoder`).
pub struct MinimaxH3ImageSession {
    pub pipeline: MinimaxH3ImagePipeline,
    pub dit_lane: QuantLane,
    pub vae_bridge: H3ImageVaeBridge,
}

impl MinimaxH3ImageSession {
    pub fn new(
        pipeline: MinimaxH3ImagePipeline,
        dit_lane: QuantLane,
        vae_bridge: H3ImageVaeBridge,
    ) -> Self {
        Self {
            pipeline,
            dit_lane,
            vae_bridge,
        }
    }
}

impl ModelSession for MinimaxH3ImageSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.pipeline.engine())]
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> ModelResult<()> {
        self.pipeline.set_loras(loras);
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.pipeline.set_dist(None);
        self.vae_bridge.clear_graph_state();
        self.pipeline.engine().release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// DiT-only follower [`ModelSession`] cached on Ulysses follower GPUs `1..P-1` (zero VAE weights).
struct MinimaxH3ImageFollowerSession {
    pipeline: MinimaxH3ImagePipeline,
    active_lora_ptr: usize,
}

impl ModelSession for MinimaxH3ImageFollowerSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.pipeline.engine())]
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> ModelResult<()> {
        self.active_lora_ptr = Arc::as_ptr(&loras) as usize;
        self.pipeline.set_loras(loras);
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.pipeline.set_dist(None);
        self.pipeline.engine().release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct H3ImageProgressCallbacks<'a> {
    sink: &'a mut dyn strassen_model::RunProgressSink,
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<StepYieldGate>>,
    step_offset: usize,
    total_steps: usize,
}

impl RunCallbacks for H3ImageProgressCallbacks<'_> {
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

struct H3ImageFollowerCallbacks {
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<StepYieldGate>>,
}

impl RunCallbacks for H3ImageFollowerCallbacks {
    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.clone()
    }

    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}
}

// ============================================================================
// MinimaxH3ImagePlugin Implementation
// ============================================================================

/// Complete Strassen v1 [`ModelPlugin`] for **MiniMax-H3-Image** (`_/minimax-h3-image`).
#[derive(Debug, Default, Clone, Copy)]
pub struct MinimaxH3ImagePlugin;

impl MinimaxH3ImagePlugin {
    pub const fn new() -> Self {
        Self
    }

    fn run_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedMinimaxH3ImageRequest,
    ) -> ModelResult<ModelOutput> {
        let primary_ck = ctx.weights().checkpoint("transformer").cloned();
        let vae_ck = ctx.weights().checkpoint("vae").cloned();
        let vae_enc_ck = ctx.weights().checkpoint_by_leaf("vae_encoder").cloned();

        // Ensure lazy `H3VaeEncoder` is attached on the warm session when references are supplied.
        let (cfg, dit_lane, ratio, engine) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<MinimaxH3ImageSession>())
                .ok_or_else(|| {
                    ModelError::Execution(
                        "minimax-h3-image requires a loaded MinimaxH3ImageSession".into(),
                    )
                })?;
            if !req.references.is_empty() && !sess.vae_bridge.has_encoder() {
                let pck = primary_ck.as_ref().ok_or_else(|| {
                    ModelError::Weights(
                        "minimax-h3-image missing primary `transformer` checkpoint for lazy VAE encoder"
                            .into(),
                    )
                })?;
                let resolved =
                    resolve_h3_image_vae_components(pck, vae_ck.as_ref(), vae_enc_ck.as_ref())?;
                let (enc_ck, enc_comp_name) = resolved.encoder.ok_or_else(|| {
                    ModelError::Weights(
                        "minimax-h3-image reference request requires `vae_encoder` weights, but no `vae_encoder`/`vae` component was bound in Load.models"
                            .into(),
                    )
                })?;
                let enc_loader = live_weight_loader(
                    Arc::clone(sess.pipeline.engine()),
                    enc_ck,
                    &enc_comp_name,
                    QuantPolicy::force_bf16(),
                )?;
                let encoder = H3VaeEncoder::load(H3VaeEncoderConfig::canonical(), &enc_loader)
                    .map_err(|e| {
                        ModelError::Execution(format!(
                            "minimax-h3-image VAE encoder init for reference request (component `{enc_comp_name}`): {e}"
                        ))
                    })?;
                sess.vae_bridge.set_encoder(encoder);
            }
            (
                sess.pipeline.config().clone(),
                sess.dit_lane,
                sess.vae_bridge.spatial_compression_ratio() as u32,
                Arc::clone(sess.pipeline.engine()),
            )
        };
        let vae_grid = ratio * 2;

        // 1. Decode staged reference pictures upfront and apply explicit `edit_frame` if requested.
        let mut ref_decoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(req.references.len());
        let mut bound_refs: Vec<BoundReferenceRecord> = Vec::with_capacity(req.references.len());
        for r in &req.references {
            let resolved = r.media.resolved().ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "minimax-h3-image reference `{}` was not resolved against StagedInputs",
                    r.media.id()
                ))
            })?;
            let path = resolved.path.as_deref().ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "minimax-h3-image reference `{}` has no local staged path",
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

        let picture1_dims = ref_decoded.first().map(|(w, h, _)| (*w, *h));
        let (pre_resolved_edit_canvas, outpaint_mask) =
            apply_explicit_h3_image_edit_frame(&req, &mut ref_decoded, vae_grid)?;
        let paste_allowed = match (req.edit_frame, picture1_dims, pre_resolved_edit_canvas) {
            (Some(frame), Some((w, h)), Some((tw, th))) => {
                outpaint_paste_allowed(outpaint_mask.as_deref(), &frame, w, h, tw, th)
            }
            _ => false,
        };

        let mut ref_vae_resized: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(ref_decoded.len());
        let mut ref_raw_grids: Vec<(u32, u32)> = Vec::with_capacity(ref_decoded.len());
        for (w, h, rgb) in &ref_decoded {
            let (w, h) = (*w, *h);
            let (vw, vh, grid) = if vae_grid == H3_IMAGE_GRID {
                let (vw, vh) = bound_short_edge(w, h, H3_IMAGE_VAE_SHORT_EDGES)
                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                let grid = reference_latent_grid(vw, vh)
                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                (vw, vh, grid)
            } else {
                let vw = (w / vae_grid).max(1) * vae_grid;
                let vh = (h / vae_grid).max(1) * vae_grid;
                (vw, vh, (vh / ratio, vw / ratio))
            };
            let vae_rgb = if vw == w && vh == h {
                rgb.clone()
            } else {
                prepare_edit_frame(rgb, w, h, &EditFrame::identity(), vw, vh)
                    .map_err(ModelError::InvalidInput)?
                    .rgb
            };
            ref_raw_grids.push(grid);
            ref_vae_resized.push((vw, vh, vae_rgb));
        }

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let raw_edit_source = if paste_allowed {
            ref_decoded
                .first()
                .map(|(w, h, rgb)| SourceImage::from_rgb8(*w as usize, *h as usize, rgb.clone()))
                .transpose()
                .map_err(ModelError::Media)?
        } else {
            None
        };

        let (target_width, target_height) = match pre_resolved_edit_canvas {
            Some(dims) => dims,
            None => resolve_minimax_h3_image_target_canvas(
                &req,
                ref_decoded.first().map(|&(w, h, _)| (w, h)),
                vae_grid,
            )?,
        };
        let target_lat_h = target_height / ratio;
        let target_lat_w = target_width / ratio;
        if target_lat_h == 0
            || target_lat_w == 0
            || !target_lat_h.is_multiple_of(2)
            || !target_lat_w.is_multiple_of(2)
        {
            return Err(ModelError::InvalidInput(format!(
                "minimax-h3-image target latent grid ({target_lat_h}x{target_lat_w}) must be positive and even"
            )));
        }

        // 2. Encode Qwen3-VL layer-50 text + vision hidden states via `TextEncoderService`.
        let mut te_refs = Vec::with_capacity(ref_decoded.len());
        for (w, h, rgb) in &ref_decoded {
            let (vw, vh) = bound_short_edge(*w, *h, H3_IMAGE_VISION_SHORT_EDGES)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let resized = if vw == *w && vh == *h {
                rgb.clone()
            } else {
                prepare_edit_frame(rgb, *w, *h, &EditFrame::identity(), vw, vh)
                    .map_err(ModelError::InvalidInput)?
                    .rgb
            };
            te_refs.push(TextEncodeRefMedia::Image(TextEncodeRgbImage::new(
                vw, vh, resized, None,
            )));
        }
        let te_req = minimax_h3_image_text_encode_request(
            &req.prompt,
            te_refs,
            Some(cfg.dit.text_dim as usize),
        );
        let (text_out, token_tags) = ctx.encode_text_with_tags_staged(&te_req)?;
        let text_hidden_bf16 = text_out.to_bf16_bytes();
        let hidden_dim = text_out.shape.last().copied().unwrap_or(0);
        if hidden_dim != cfg.dit.text_dim as usize {
            return Err(ModelError::TextEncoder(format!(
                "minimax-h3-image Qwen3-VL hidden_dim ({hidden_dim}) != expected ({})",
                cfg.dit.text_dim
            )));
        }
        if ctx.tap_enabled() {
            let f32_vals = text_out.to_f32_vec();
            ctx.tap_f32(
                TAP_H3_IMAGE_TEXT_HIDDEN,
                None,
                text_out.shape.clone(),
                &f32_vals,
            );
        }

        let num_images = req.num_images.max(1);
        let total_steps_all = H3_IMAGE_STEPS * (num_images as usize);
        engine.set_planned_denoise_steps(Some(H3_IMAGE_STEPS));

        let attn_policy: AttentionPolicy = resolve_h3_image_attention_policy_for_lane(
            engine.arch(),
            ctx.profile(),
            ctx.attention_backend(),
            dit_lane,
        )?;
        let cancel_token = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();
        let active_loras = Arc::clone(ctx.loras());
        let quant_policy = ctx.quant_policy().clone();
        let ulysses = ctx.ulysses_driver().cloned();

        let mut peak_vram_bytes = 0u64;
        let mut artifacts = Vec::with_capacity(num_images as usize);

        for img_idx in 0..num_images {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let mut rng = DeterministicNormalRng::new(img_seed);
            let draws = draw_h3_image_rng(&mut rng, &ref_raw_grids, target_lat_h, target_lat_w)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

            // 3. Encode each reference picture inside a scoped StepCtx dropped BEFORE denoise.
            let mut ref_latents_owned: Vec<(u32, u32, Vec<f32>)> =
                Vec::with_capacity(ref_vae_resized.len());
            let mut ref_even_grids: Vec<(u32, u32)> = Vec::with_capacity(ref_vae_resized.len());
            if !ref_vae_resized.is_empty() {
                ctx.set_stage("encoding reference images");
                let enc_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
                let sess = ctx
                    .session_mut()
                    .and_then(|s| s.as_any_mut().downcast_mut::<MinimaxH3ImageSession>())
                    .expect("MinimaxH3ImageSession verified above");
                for (idx, (vw, vh, vae_rgb)) in ref_vae_resized.iter().enumerate() {
                    if cancel_token.load(Ordering::Acquire) {
                        return Err(ModelError::Cancelled);
                    }
                    let (lh, lw, vals) = enc_ctx.scope(|s| {
                        let lat_t = sess
                            .vae_bridge
                            .encode_reference_rgb8(
                                s,
                                vae_rgb,
                                *vw as usize,
                                *vh as usize,
                                &draws.posterior_noise[idx].2,
                                true,
                            )
                            .map_err(|e| {
                                Error::Kernel(format!("minimax-h3-image ref VAE encode: {e}"))
                            })?;
                        let lh = lat_t.dim(2)? as u32;
                        let lw = lat_t.dim(3)? as u32;
                        let vals = s.to_host_f32(&lat_t.contiguous(s)?)?;
                        Ok((lh, lw, vals))
                    })?;
                    ref_even_grids.push((lh, lw));
                    ref_latents_owned.push((lh, lw, vals));
                }
            }

            // 4. Pack `[ref_pic_0..k | target_image]` latents with exact FP64 layout.
            let layout = build_h3_image_packed_layout(
                &token_tags,
                &ref_even_grids,
                target_lat_h,
                target_lat_w,
            )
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
            let (packed_image_rows, ref_row_count) = pack_h3_image_latents(
                &ref_slices,
                &ref_noise_slices,
                &draws.target_noise,
                target_lat_h,
                target_lat_w,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

            let patch_dim = cfg.dit.video_patch_dim() as usize;
            let (ref_rows_f32, target_rows_f32) =
                packed_image_rows.split_at(ref_row_count * patch_dim);

            // 5. Execute 6-step PDD denoising (single-GPU or multi-GPU Ulysses via `UlyssesDriver`).
            ctx.set_stage("denoising");
            let step_offset = (img_idx as usize) * H3_IMAGE_STEPS;
            let denoised_rows: Vec<f32> = if let Some(ref driver) = ulysses
                && driver.target_devices().len() > 1
                && let Some(ref pck) = primary_ck
            {
                let shared_layout = Arc::new(layout.clone());
                let shared_text = Arc::new(text_hidden_bf16.clone());
                let shared_ref = Arc::new(ref_rows_f32.to_vec());
                let shared_tgt = Arc::new(target_rows_f32.to_vec());
                let follower_driver = Arc::clone(driver);
                let follower_ck = Arc::clone(pck);
                let follower_loras = Arc::clone(&active_loras);
                let follower_quant = quant_policy.clone();
                let follower_attn = attn_policy.clone();
                let follower_cancel = Arc::clone(&cancel_token);
                let follower_gate = yield_gate.clone();
                let follower_tag = format!("minimax-h3-image:{}", follower_ck.id().sha256);

                let mut rank0_rows: Option<Vec<f32>> = None;
                let (sess_opt, sink, _) = ctx.split_session_sink_and_taps_mut();
                let sess = sess_opt
                    .and_then(|s| s.as_any_mut().downcast_mut::<MinimaxH3ImageSession>())
                    .expect("MinimaxH3ImageSession verified above");

                let gang_res = driver.run_gang(
                    Arc::clone(&cancel_token),
                    yield_gate.clone(),
                    &mut |_dev0, pg0| {
                        sess.pipeline.engine().make_current()?;
                        sess.pipeline.set_dist(Some(pg0));
                        let mut cbs = H3ImageProgressCallbacks {
                            sink,
                            cancel: Arc::clone(&cancel_token),
                            yield_gate: yield_gate.clone(),
                            step_offset,
                            total_steps: total_steps_all,
                        };
                        let (rows, _ms) = sess.pipeline.denoise_6step(
                            &layout,
                            &text_hidden_bf16,
                            ref_rows_f32,
                            target_rows_f32,
                            QuantPolicy::auto(),
                            attn_policy.clone(),
                            &mut cbs,
                        )?;
                        rank0_rows = Some(rows);
                        Ok(())
                    },
                    Arc::new(move |_rank, dev, pg| {
                        let ck_build = Arc::clone(&follower_ck);
                        let q_build = follower_quant.clone();
                        let loras_build = Arc::clone(&follower_loras);
                        let loras_run = Arc::clone(&follower_loras);
                        let lay_run = Arc::clone(&shared_layout);
                        let txt_run = Arc::clone(&shared_text);
                        let ref_run = Arc::clone(&shared_ref);
                        let tgt_run = Arc::clone(&shared_tgt);
                        let attn_run = follower_attn.clone();
                        let cancel_run = Arc::clone(&follower_cancel);
                        let gate_run = follower_gate.clone();

                        follower_driver.with_follower_session(
                            dev,
                            &follower_tag,
                            &mut |f_eng| {
                                let dit_comp = ck_build
                                    .component("transformer")
                                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                                let f_cfg = MinimaxH3ImageConfig::from_component(dit_comp)
                                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                                let side_tables = if let Some(needs) =
                                    h3_trunk_need_set(&ck_build, "transformer")?
                                {
                                    WeightLoader::prefetch_needed(&ck_build, &needs)?;
                                    load_side_file_adaln_tables(
                                        &ck_build,
                                        "transformer",
                                        "default",
                                        &f_cfg.dit,
                                    )?
                                } else {
                                    None
                                };
                                let dit_loader = live_weight_loader(
                                    Arc::clone(&f_eng),
                                    Arc::clone(&ck_build),
                                    "transformer",
                                    q_build.clone(),
                                )?
                                .with_vram_budget(f_eng.vram_budget_bytes(), 512 * 1024 * 1024);
                                let weights = MinimaxH3ImageWeights::load_with_adaln_tables(
                                    &f_cfg,
                                    &dit_loader,
                                    side_tables,
                                )?;
                                let ptr = Arc::as_ptr(&loras_build) as usize;
                                let pipe = MinimaxH3ImagePipeline::new(f_eng, weights)
                                    .with_loras(Arc::clone(&loras_build));
                                Ok(Box::new(MinimaxH3ImageFollowerSession {
                                    pipeline: pipe,
                                    active_lora_ptr: ptr,
                                }))
                            },
                            &mut |f_sess| {
                                let fs = f_sess
                                    .as_any_mut()
                                    .downcast_mut::<MinimaxH3ImageFollowerSession>()
                                    .ok_or_else(|| {
                                        ModelError::Execution(
                                            "follower slot held wrong ModelSession type".into(),
                                        )
                                    })?;
                                let want_ptr = Arc::as_ptr(&loras_run) as usize;
                                if fs.active_lora_ptr != want_ptr {
                                    fs.pipeline.set_loras(Arc::clone(&loras_run));
                                    fs.active_lora_ptr = want_ptr;
                                }
                                fs.pipeline.engine().make_current()?;
                                fs.pipeline.set_dist(Some(Arc::clone(&pg)));
                                let mut cb = H3ImageFollowerCallbacks {
                                    cancel: Arc::clone(&cancel_run),
                                    yield_gate: gate_run.clone(),
                                };
                                let res = fs
                                    .pipeline
                                    .denoise_6step(
                                        &lay_run,
                                        &txt_run,
                                        &ref_run,
                                        &tgt_run,
                                        QuantPolicy::auto(),
                                        attn_run.clone(),
                                        &mut cb,
                                    )
                                    .map(|_| ());
                                fs.pipeline.set_dist(None);
                                fs.pipeline.engine().release_ephemeral_buffers();
                                res.map_err(ModelError::Strassen)
                            },
                        )
                    }),
                );
                sess.pipeline.set_dist(None);
                if let Err(err) = gang_res {
                    driver.release_follower_scratch();
                    return Err(err);
                }
                if ctx.is_cancelled() {
                    return Err(ModelError::Cancelled);
                }
                rank0_rows.ok_or_else(|| {
                    ModelError::Execution("minimax-h3-image rank 0 produced no output".into())
                })?
            } else {
                let rows = {
                    let (sess_opt, sink, _) = ctx.split_session_sink_and_taps_mut();
                    let sess = sess_opt
                        .and_then(|s| s.as_any_mut().downcast_mut::<MinimaxH3ImageSession>())
                        .expect("MinimaxH3ImageSession verified above");
                    sess.pipeline.set_dist(None);
                    let mut cbs = H3ImageProgressCallbacks {
                        sink,
                        cancel: Arc::clone(&cancel_token),
                        yield_gate: yield_gate.clone(),
                        step_offset,
                        total_steps: total_steps_all,
                    };
                    let (rows, _ms) = sess.pipeline.denoise_6step(
                        &layout,
                        &text_hidden_bf16,
                        ref_rows_f32,
                        target_rows_f32,
                        QuantPolicy::auto(),
                        attn_policy.clone(),
                        &mut cbs,
                    )?;
                    rows
                };
                if ctx.is_cancelled() {
                    return Err(ModelError::Cancelled);
                }
                rows
            };

            if let Some((used, _)) = engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }

            // 6. Unpatchify -> 256×256 tiled 2D `H3ViTDecoder(Image2d)` decode with dynamic VRAM
            //    guard & 1× aggressive-relief retry on OOM -> optional outpaint paste-over -> encode.
            let latent_4d = unpatchify_h3_image_rows(&denoised_rows, target_lat_h, target_lat_w)
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            let lc = cfg.dit.in_channels as usize;
            if ctx.tap_enabled() && img_idx == 0 {
                ctx.tap_f32(
                    TAP_H3_IMAGE_LATENT_FINAL,
                    Some(H3_IMAGE_STEPS),
                    vec![1, lc, target_lat_h as usize, target_lat_w as usize],
                    &latent_4d,
                );
            }
            ctx.set_stage_phase("decoding", "peak_decode");
            let needed_decode_bytes =
                estimate_h3_image_vae_decode_bytes(&cfg.vae_decoder, target_width, target_height);
            let reliever = ctx.vram_reliever();
            let chunk = {
                let sess = ctx
                    .session_mut()
                    .and_then(|s| s.as_any_mut().downcast_mut::<MinimaxH3ImageSession>())
                    .expect("MinimaxH3ImageSession verified above");
                decode_with_vram_guard_and_retry(
                    "minimax-h3-image",
                    needed_decode_bytes,
                    || {
                        engine
                            .mem_info()
                            .map(|(used, total)| total.saturating_sub(used))
                    },
                    |force_aggressive| {
                        if let Some(rel) = reliever {
                            rel.relieve_for_decode(&engine, needed_decode_bytes, force_aggressive);
                        } else {
                            engine.release_ephemeral_buffers();
                        }
                    },
                    |_is_retry| {
                        let mut dec_ctx =
                            StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
                        let z_t = dec_ctx.from_host_f32(
                            &latent_4d,
                            [1, lc, target_lat_h as usize, target_lat_w as usize],
                        )?;
                        sess.vae_bridge
                            .decode_image_rgb8(&mut dec_ctx, &z_t, true)
                            .map_err(map_h3_image_vae_decode_err)
                    },
                )?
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
                    TAP_H3_IMAGE_OUTPUT,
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
                Some(req.prompt.clone()),
            )?;
            artifacts.push(art);
        }

        let (out_w, out_h) = artifacts
            .first()
            .map_or((target_width, target_height), |a| (a.width, a.height));
        {
            let meta = ctx.run_meta_mut();
            meta.prompt = req.prompt;
            meta.width = out_w;
            meta.height = out_h;
            meta.steps = H3_IMAGE_STEPS;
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

impl ModelPlugin for MinimaxH3ImagePlugin {
    type Inputs = MinimaxH3ImageInputs;

    fn spec(&self) -> &'static ModelSpec {
        &MINIMAX_H3_IMAGE_SPEC
    }

    fn parallel_degrees(&self) -> &'static [usize] {
        MINIMAX_H3_IMAGE_PARALLEL_DEGREES
    }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        match entrypoint {
            "" | "generate" | "image" => Some(MinimaxH3ImageInputs::FIELDS),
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
        let vae_ck = weights.checkpoint("vae");
        let vae_enc_ck = weights.checkpoint_by_leaf("vae_encoder");
        match resolve_h3_image_vae_components(primary_ck, vae_ck, vae_enc_ck) {
            Ok(ResolvedH3ImageVae {
                encoder,
                decoder_checkpoint,
                decoder_component,
            }) => Some(
                WarmSessionKeySpec::new()
                    .with_primary_sha(primary_ck.id().sha256.clone())
                    .with_vae_tag(decoder_checkpoint.id().sha256.clone())
                    .with_flag(
                        "vae_encoder",
                        encoder
                            .as_ref()
                            .map_or("none", |(ck, _)| ck.id().sha256.as_str()),
                    )
                    .with_flag(
                        "vae_encoder_comp",
                        encoder.as_ref().map_or("none", |(_, name)| name.as_str()),
                    )
                    .with_flag("vae_decoder_comp", decoder_component),
            ),
            Err(_) => Some(
                WarmSessionKeySpec::new()
                    .with_primary_sha(primary_ck.id().sha256.clone())
                    .with_vae_tag(primary_ck.id().sha256.clone())
                    .with_flag("vae_encoder", "none")
                    .with_flag("vae_encoder_comp", "none")
                    .with_flag("vae_decoder_comp", "missing"),
            ),
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> ModelResult<Box<dyn ModelSession>> {
        let primary_ck = weights.require_checkpoint("transformer")?;
        let vae_ck = weights.checkpoint("vae");
        let vae_enc_ck = weights.checkpoint_by_leaf("vae_encoder");
        let ResolvedH3ImageVae {
            decoder_checkpoint: dec_ck,
            decoder_component: dec_comp_name,
            ..
        } = resolve_h3_image_vae_components(primary_ck, vae_ck, vae_enc_ck)?;

        let dit_comp = primary_ck
            .component("transformer")
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let cfg = MinimaxH3ImageConfig::from_component(dit_comp)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let side_file_tables = if let Some(needs) = h3_trunk_need_set(primary_ck, "transformer")? {
            WeightLoader::prefetch_needed(primary_ck, &needs)?;
            load_side_file_adaln_tables(primary_ck, "transformer", "default", &cfg.dit)?
        } else {
            None
        };
        let dec_comp = dec_ck
            .component(&dec_comp_name)
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let dec_cfg = H3ViTDecoderConfig::from_component(dec_comp, H3DecoderMode::Image2d)
            .map_err(|e| {
                ModelError::InvalidInput(format!("minimax-h3-image VAE 2D decoder config: {e}"))
            })?;

        let quant_policy = weights
            .resource::<QuantPolicy>("quant_policy")
            .map(|p| (*p).clone())
            .unwrap_or_else(QuantPolicy::auto);
        let dit_loader = live_weight_loader(
            Arc::clone(&engine),
            Arc::clone(primary_ck),
            "transformer",
            quant_policy.clone(),
        )?
        .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
        let dit_weights =
            MinimaxH3ImageWeights::load_with_adaln_tables(&cfg, &dit_loader, side_file_tables)?;
        let dit_lane = dit_loader.dominant_lane();
        let pipeline = MinimaxH3ImagePipeline::new(Arc::clone(&engine), dit_weights);

        let dec_loader = live_weight_loader(
            Arc::clone(&engine),
            dec_ck,
            &dec_comp_name,
            quant_policy,
        )?;
        let decoder = H3ViTDecoder::load(dec_cfg, &dec_loader).map_err(|e| {
            ModelError::Execution(format!("minimax-h3-image VAE 2D decoder init: {e}"))
        })?;
        let vae_bridge = H3ImageVaeBridge::decoder_only(decoder)
            .map_err(|e| ModelError::Execution(e.to_string()))?;

        Ok(Box::new(MinimaxH3ImageSession::new(
            pipeline, dit_lane, vae_bridge,
        )))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> ModelResult<PreparedInvocation> {
        let ep_lower = entrypoint.trim().to_ascii_lowercase();
        if !matches!(ep_lower.as_str(), "" | "generate" | "image") {
            return Err(ModelError::InvalidInput(format!(
                "plugin `{}` does not support entrypoint `{entrypoint}` (expected `generate`)",
                self.spec().id
            )));
        }
        if let Some(obj) = payload.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some("generate"), k)?;
            }
        }
        let wire = MinimaxH3ImageInputs::from_wire_value(payload)?;
        let req = normalize_inputs(wire, meta.single_image_output)?;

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
            Some(minimax_h3_image_text_encode_request(
                &req.prompt,
                Vec::new(),
                None,
            ))
        } else {
            None
        };

        Ok(PreparedInvocation {
            entrypoint: "generate".to_owned(),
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
            .downcast_mut::<NormalizedMinimaxH3ImageRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "minimax-h3-image received mismatched prepared request type".into(),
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
            .downcast::<NormalizedMinimaxH3ImageRequest>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "minimax-h3-image received mismatched prepared request type".into(),
                )
            })?;
        self.run_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> ModelResult<ModelOutput> {
        let mut req = normalize_inputs(inputs, false)?;
        for r in &mut req.references {
            r.media
                .resolve("references", MediaKind::Image, ctx.staged_inputs())?;
        }
        self.run_normalized(ctx, req)
    }
}

// ============================================================================
// Migrated Unit Tests (100% original invariants from minimax_h3_image_app.rs)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cozy_plugin_spec::ResolvedStagedMedia;
    use serde_json::json;
    use strassen::SmArch;
    use strassen::adapter::AttentionBackend;
    use strassen_model::{ErasedModelPlugin, LocalRunHarness};

    use super::*;
    use crate::checkpoints::is_vram_oom_error;

    fn prepare_h3_image(
        entrypoint: &str,
        payload: Value,
    ) -> ModelResult<NormalizedMinimaxH3ImageRequest> {
        let plugin = MinimaxH3ImagePlugin::new();
        let prep = plugin.prepare(entrypoint, payload, &PrepareMeta::default())?;
        Ok(*prep
            .request
            .downcast::<NormalizedMinimaxH3ImageRequest>()
            .expect("NormalizedMinimaxH3ImageRequest"))
    }

    #[test]
    fn minimax_h3_image_request_validation_and_missing_conditioning_refusal() {
        // 1. Default 4 MP canvas, explicit 16 MP aspect snapping, & refusal of out-of-range megapixels.
        let req_default =
            prepare_h3_image("generate", json!({"prompt": "emerald teapot"})).unwrap();
        assert_eq!(req_default.megapixels, 4.0);
        assert_eq!((req_default.width, req_default.height), (2048, 2048));

        let req_default_16_9 = prepare_h3_image(
            "generate",
            json!({"prompt": "emerald teapot", "aspect_ratio": "16:9"}),
        )
        .unwrap();
        assert_eq!(req_default_16_9.megapixels, 4.0);
        assert_eq!(
            (req_default_16_9.width, req_default_16_9.height),
            (2720, 1536)
        );

        let req_16mp = prepare_h3_image(
            "generate",
            json!({"prompt": "emerald teapot", "aspect_ratio": "16:9", "megapixels": 16.0}),
        )
        .unwrap();
        assert_eq!(req_16mp.megapixels, 16.0);
        assert_eq!((req_16mp.width, req_16mp.height), (5472, 3072));
        assert!(prepare_h3_image("generate", json!({"megapixels": 2.0})).is_err());

        // Retired `keep_unchanged` and unknown fields are refused loudly.
        let retired = prepare_h3_image("generate", json!({"prompt": "hi", "keep_unchanged": true}))
            .unwrap_err();
        assert!(retired.to_string().contains("keep_unchanged"));
        let rogue = prepare_h3_image("generate", json!({"prompt": "hi", "rogue_field": 1}))
            .unwrap_err();
        assert!(rogue.to_string().contains("rogue_field"));

        // 2. Refuses silent fallback when no text encoder / session is wired.
        let plugin = MinimaxH3ImagePlugin::new();
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();
        assert!(
            plugin
                .run_wire(&mut ctx, "generate", json!({"prompt": "missing llm"}))
                .is_err()
        );
    }

    #[test]
    fn resolve_h3_image_vae_prefers_primary_checkpoint_and_refuses_3d_video_vae_decoder() {
        use tensorfs::format::{ClassRef, Component, Config, Header, Metadata};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let mk_ck = |comp_names: &[&str]| -> Arc<Checkpoint> {
            let comps = comp_names
                .iter()
                .map(|&name| Component {
                    name: name.to_owned(),
                    class: ClassRef::new("diffusers", "0.36.0", "Dummy"),
                    config: Config::new(),
                    tensors: Vec::new(),
                    assets: BTreeMap::new(),
                    config_file: None,
                })
                .collect();
            let header = Header::new(Vec::new(), None, comps, Metadata::new()).unwrap();
            let obj = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint(&obj).unwrap())
        };

        // 1. Primary has split `vae_encoder` + `vae_decoder`, companion has 3D `video_vae`.
        let primary_split = mk_ck(&["transformer", "vae_encoder", "vae_decoder"]);
        let companion_3d = mk_ck(&["video_vae"]);
        let resolved =
            resolve_h3_image_vae_components(&primary_split, Some(&companion_3d), None).unwrap();
        let (enc_ck, enc_comp) = resolved.encoder.as_ref().expect("encoder resolved");
        assert!(Arc::ptr_eq(enc_ck, &primary_split));
        assert_eq!(enc_comp, "vae_encoder");
        assert!(Arc::ptr_eq(&resolved.decoder_checkpoint, &primary_split));
        assert_eq!(resolved.decoder_component, "vae_decoder");

        // 2. Primary has only `transformer`, companion has only 3D `video_vae`:
        //    decoder MUST refuse `video_vae` loudly!
        let primary_dit_only = mk_ck(&["transformer"]);
        let Err(err) = resolve_h3_image_vae_components(&primary_dit_only, Some(&companion_3d), None)
        else {
            panic!("3D video_vae must never be selected for Image2d decoder");
        };
        let msg = err.to_string();
        assert!(
            msg.contains("video_vae") && msg.contains("Image2d"),
            "unexpected error message: {msg}"
        );

        // 3. Companion with 2D `vae_decoder` + `vae_encoder` works when primary has only `transformer`.
        let companion_2d = mk_ck(&["vae_encoder", "vae_decoder"]);
        let resolved2 =
            resolve_h3_image_vae_components(&primary_dit_only, Some(&companion_2d), None).unwrap();
        let (enc_ck2, enc_comp2) = resolved2
            .encoder
            .as_ref()
            .expect("companion encoder resolved");
        assert!(Arc::ptr_eq(enc_ck2, &companion_2d));
        assert_eq!(enc_comp2, "vae_encoder");
        assert!(Arc::ptr_eq(&resolved2.decoder_checkpoint, &companion_2d));
        assert_eq!(resolved2.decoder_component, "vae_decoder");

        // 4. Pure T2I: primary has ONLY `transformer` + `vae_decoder` (no `vae_encoder` bound).
        let primary_t2i = mk_ck(&["transformer", "vae_decoder"]);
        let resolved3 = resolve_h3_image_vae_components(&primary_t2i, None, None).unwrap();
        assert!(resolved3.encoder.is_none());
        assert!(Arc::ptr_eq(&resolved3.decoder_checkpoint, &primary_t2i));
        assert_eq!(resolved3.decoder_component, "vae_decoder");
    }

    #[test]
    fn minimax_h3_image_rewrites_mentions_and_inherits_picture_1_aspect_ratio() {
        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "in0",
            MediaKind::Image,
            PathBuf::from("/tmp/portrait.png"),
        ));
        staged.insert(ResolvedStagedMedia::from_path(
            "in1",
            MediaKind::Image,
            PathBuf::from("/tmp/jacket.png"),
        ));

        let plugin = MinimaxH3ImagePlugin::new();
        let mut prep = plugin
            .prepare(
                "image",
                json!({
                    "instructions": {
                        "text": "dress <Picture 1> in <Picture 2> on a rooftop",
                        "references": [
                            {"key": "model.1", "type": "image", "file": "in0"},
                            {"key": "jacket", "type": "image", "file": "in1"}
                        ]
                    },
                    "megapixels": 16.0
                }),
                &PrepareMeta::default(),
            )
            .unwrap();
        ModelPlugin::resolve_staged_prepared(&plugin, &mut prep, &staged).unwrap();
        let req = *prep
            .request
            .downcast::<NormalizedMinimaxH3ImageRequest>()
            .unwrap();
        assert_eq!(req.prompt, "dress <Picture 1> in <Picture 2> on a rooftop");
        assert!(req.aspect_ratio.is_none());
        assert!(!req.explicit_dimensions);
        assert!(!req.has_edit_target);

        // Plain reference-only keeps neutral 1:1 default canvas (Owner decision 2026-12-17).
        let (rw, rh) =
            resolve_minimax_h3_image_target_canvas(&req, Some((1080, 1920)), H3_IMAGE_GRID)
                .unwrap();
        assert_eq!((rw, rh), (4096, 4096));

        // Explicit `<edit:name>` (`role: "edit"`) inherits Picture 1's 9:16 portrait aspect ratio.
        let req_edit = prepare_h3_image(
            "image",
            json!({
                "instructions": {
                    "text": "dress <Picture 1> in <Picture 2> on a rooftop",
                    "references": [
                        {"key": "model.1", "type": "image", "file": "in0", "role": "edit"},
                        {"key": "jacket", "type": "image", "file": "in1"}
                    ]
                },
                "megapixels": 16.0
            }),
        )
        .unwrap();
        assert!(req_edit.has_edit_target);
        let (tw, th) =
            resolve_minimax_h3_image_target_canvas(&req_edit, Some((1080, 1920)), H3_IMAGE_GRID)
                .unwrap();
        assert!(th > tw, "expected portrait canvas, got {tw}x{th}");
        assert_eq!((tw, th), (3072, 5472));

        // Explicit `aspect_ratio` overrides Picture 1's aspect ratio.
        let req_square = prepare_h3_image(
            "generate",
            json!({
                "prompt": "editorial portrait",
                "aspect_ratio": "1:1",
                "megapixels": 16.0
            }),
        )
        .unwrap();
        let (sw, sh) =
            resolve_minimax_h3_image_target_canvas(&req_square, Some((1080, 1920)), H3_IMAGE_GRID)
                .unwrap();
        assert_eq!(sw, sh);

        // `edit_frame` parses cleanly, rejects invalid frames, and drives framed target canvas.
        let req_framed = prepare_h3_image(
            "generate",
            json!({
                "prompt": {
                    "text": "extend <portrait> into cinema wide shot",
                    "references": [{"key": "portrait", "type": "image", "file": "in0", "role": "edit"}]
                },
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
            }),
        )
        .unwrap();
        assert!(req_framed.has_edit_target);
        assert_eq!(
            req_framed.edit_frame,
            Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            })
        );
        let (fw, fh) =
            resolve_minimax_h3_image_target_canvas(&req_framed, Some((768, 1024)), H3_IMAGE_GRID)
                .unwrap();
        assert!(
            fw > fh,
            "2x horizontal outpaint of 3:4 must stay landscape, got {fw}x{fh}"
        );
        assert!(
            prepare_h3_image(
                "generate",
                json!({"prompt": "bad", "edit_frame": {"x": 2.0, "y": 0.0, "w": 0.5, "h": 1.0}}),
            )
            .is_err()
        );
    }

    #[test]
    fn pre_vae_decode_vram_guard_uses_actual_decode_working_set_and_retries_once_on_oom() {
        let gib = 1024u64 * 1024 * 1024;
        let dec_cfg = MinimaxH3ImageConfig::canonical().vae_decoder;
        let need_4mp = estimate_h3_image_vae_decode_bytes(&dec_cfg, 2048, 2048);
        let need_16mp = estimate_h3_image_vae_decode_bytes(&dec_cfg, 4096, 4096);
        assert!(need_4mp > 128 * 1024 * 1024);
        assert!(need_16mp > need_4mp);

        let mut relieves = Vec::new();
        let mut attempts = 0usize;
        let out = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp + 2 * gib),
            |force| relieves.push(force),
            |_| {
                attempts += 1;
                Ok::<_, Error>("decoded-ok")
            },
        )
        .unwrap();
        assert_eq!(out, "decoded-ok");
        assert!(relieves.is_empty());
        assert_eq!(attempts, 1);

        let mut relieves = Vec::new();
        let mut attempts = 0usize;
        let out = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp / 2),
            |force| relieves.push(force),
            |_| {
                attempts += 1;
                Ok::<_, Error>("decoded-after-soft-reclaim")
            },
        )
        .unwrap();
        assert_eq!(out, "decoded-after-soft-reclaim");
        assert_eq!(relieves, vec![false]);
        assert_eq!(attempts, 1);

        let mut relieves = Vec::new();
        let mut attempts = 0usize;
        let out = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp + 2 * gib),
            |force| relieves.push(force),
            |_| {
                attempts += 1;
                if attempts == 1 {
                    Err(map_h3_image_vae_decode_err(
                        crate::MinimaxH3Error::Strassen(Error::OutOfMemory(
                            "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY".into(),
                        )),
                    ))
                } else {
                    Ok("decoded-on-retry")
                }
            },
        )
        .unwrap();
        assert_eq!(out, "decoded-on-retry");
        assert_eq!(relieves, vec![true]);
        assert_eq!(attempts, 2);

        let mut relieves = Vec::new();
        let mut attempts = 0usize;
        let err = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp + 2 * gib),
            |force| relieves.push(force),
            |_| {
                attempts += 1;
                Err::<(), _>(Error::Kernel("bad tensor shape".into()))
            },
        )
        .unwrap_err();
        assert!(!is_vram_oom_error(&err));
        assert!(relieves.is_empty());
        assert_eq!(attempts, 1);

        let mut relieves = Vec::new();
        let mut attempts = 0usize;
        let err = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp / 2),
            |force| relieves.push(force),
            |_| {
                attempts += 1;
                Err::<(), _>(Error::OutOfMemory("still oom".into()))
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::OutOfMemory(_)));
        assert_eq!(relieves, vec![false, true]);
        assert_eq!(attempts, 2);
    }

    #[test]
    fn plain_edit_target_preserves_native_reference_aspect_and_skips_pixel_paste_over() {
        let portrait_rgb = vec![42u8; 8 * 16 * 3];
        let mut plain_edit_refs = vec![(8u32, 16u32, portrait_rgb.clone())];
        let plain_edit_req = NormalizedMinimaxH3ImageRequest {
            prompt: "place <Picture 1> on a wide sunlit terrace".into(),
            width: 2720,
            height: 1536,
            explicit_dimensions: false,
            megapixels: 4.0,
            aspect_ratio: Some("16:9".into()),
            references: Vec::new(),
            has_edit_target: true,
            edit_frame: None,
            seed: 42,
            num_images: 1,
            output_format: ImageFormat::Png,
        };
        let (canvas, mask) =
            apply_explicit_h3_image_edit_frame(&plain_edit_req, &mut plain_edit_refs, H3_IMAGE_GRID)
                .unwrap();
        assert!(canvas.is_none());
        assert!(mask.is_none());
        assert_eq!((plain_edit_refs[0].0, plain_edit_refs[0].1), (8, 16));
        assert_eq!(plain_edit_refs[0].2, portrait_rgb);
        assert!(!plain_edit_req.summary_features().contains_key("edit_preserve"));

        let mut outpaint_refs = vec![(32u32, 32u32, vec![120u8; 32 * 32 * 3])];
        let outpaint_req = NormalizedMinimaxH3ImageRequest {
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
        let (outpaint_canvas, outpaint_mask) =
            apply_explicit_h3_image_edit_frame(&outpaint_req, &mut outpaint_refs, 8).unwrap();
        assert_eq!(outpaint_canvas, Some((64, 32)));
        assert_eq!((outpaint_refs[0].0, outpaint_refs[0].1), (64, 32));
        let mask = outpaint_mask.expect("explicit outpaint edit_frame must emit outpaint_mask");
        assert_eq!(mask.len(), 64 * 32);
        assert!(mask.contains(&0));
        assert!(mask.contains(&255));
        assert_eq!(
            outpaint_req.summary_features().get("edit_preserve"),
            Some(&Value::Bool(true))
        );

        let mut crop_refs = vec![(32u32, 32u32, vec![90u8; 32 * 32 * 3])];
        let crop_req = NormalizedMinimaxH3ImageRequest {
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
        let (crop_canvas, crop_mask) =
            apply_explicit_h3_image_edit_frame(&crop_req, &mut crop_refs, 8).unwrap();
        assert_eq!(crop_canvas, Some((16, 16)));
        assert_eq!((crop_refs[0].0, crop_refs[0].1), (16, 16));
        assert!(crop_mask.is_none());
        assert!(!crop_req.summary_features().contains_key("edit_preserve"));
    }

    #[test]
    fn minimax_h3_image_attention_policy_and_dry_run_tape_and_graph_key() {
        let q_int8 = resolve_h3_image_attention_policy_for_lane(
            SmArch::Sm120,
            InferenceProfile::Quality,
            None,
            QuantLane::Int8ConvRot,
        )
        .unwrap();
        assert_eq!(q_int8.backend, AttentionBackend::Int8Mma);
        assert_eq!(q_int8.outlier_layers, vec![0]);

        let q_bf16 = resolve_h3_image_attention_policy_for_lane(
            SmArch::Sm120,
            InferenceProfile::Quality,
            None,
            QuantLane::Bf16,
        )
        .unwrap();
        assert_eq!(q_bf16.backend, AttentionBackend::Auto);

        let q_h100 = resolve_h3_image_attention_policy_for_lane(
            SmArch::Sm90,
            InferenceProfile::Quality,
            None,
            QuantLane::Int8ConvRot,
        )
        .unwrap();
        assert_eq!(q_h100.backend, AttentionBackend::Auto);

        let tape = build_h3_image_dry_run_tape(2048, 2048, 2);
        assert_eq!(tape.ops.len(), 1);
        let k0 = build_h3_image_graph_key(2048, 2048, 128, 0, 0, 1, 0);
        let k1 = build_h3_image_graph_key(2048, 2048, 128, 0, 1, 1, 0);
        assert_ne!(k0, k1);
        assert_eq!(
            ModelPlugin::parallel_degrees(&MinimaxH3ImagePlugin::new()),
            &[1, 2, 4, 8]
        );
    }

    #[test]
    fn h3_image_progress_callbacks_stream_live_during_denoise_not_buffered() {
        use crate::image_h3::{
            MinimaxH3ImageConfig, MinimaxH3ImagePipeline, MinimaxH3ImageWeights,
            build_h3_image_packed_layout,
        };
        use crate::{MinimaxH3Config, MinimaxH3Modulation, MinimaxH3Variant};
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

        let mut cfg = MinimaxH3ImageConfig::canonical();
        cfg.dit = MinimaxH3Config {
            variant: MinimaxH3Variant::Fl2va,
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
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 707);
        let weights = MinimaxH3ImageWeights::load(&cfg, &loader).unwrap();
        let mut pipe = MinimaxH3ImagePipeline::new(Arc::clone(&engine), weights);

        let text_tags = [1u8; 4];
        let layout = build_h3_image_packed_layout(&text_tags, &[], 4, 4).unwrap();
        let text_bf16 = vec![0u8; 4 * (cfg.dit.text_dim as usize) * 2];
        let tgt_f32 = vec![0.1_f32; layout.target_rows * (cfg.dit.video_patch_dim() as usize)];

        // Cancelling from inside `RunProgressSink::on_progress` on step 2 (global step 8 in a
        // 2-image batch with `step_offset = 6`) can ONLY halt steps 3..6 if progress is streamed
        // live during `denoise_6step` rather than buffered until after denoise returns!
        let cancel = Arc::new(AtomicBool::new(false));
        let mut sink = CancelAtStepSink {
            events: Vec::new(),
            cancel: Arc::clone(&cancel),
            cancel_on_step: 8,
        };
        let mut cbs = H3ImageProgressCallbacks {
            sink: &mut sink,
            cancel: Arc::clone(&cancel),
            yield_gate: None,
            step_offset: 6,
            total_steps: 12,
        };
        let (_rows, step_ms) = pipe
            .denoise_6step(
                &layout,
                &text_bf16,
                &[],
                &tgt_f32,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &mut cbs,
            )
            .unwrap();
        assert_eq!(
            sink.events,
            vec![(7, 12), (8, 12)],
            "H3-Image must stream step progress live during denoise_6step (not buffered)"
        );
        assert_eq!(step_ms.len(), 2, "live cancel from step-2 callback must stop steps 3..6");
    }
}
