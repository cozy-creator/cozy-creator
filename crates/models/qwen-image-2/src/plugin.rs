//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for Qwen-Image 2.1
//! (`_/qwen-image-2`, `cr-407` Wave 2A).
//!
//! Single-source-of-truth schema flattened directly from
//! [`cozy_model_catalog::models::qwen_image_2`], compiled under `#![forbid(unsafe_code)]`,
//! `#![deny(unreachable_pub)]`, `#![deny(unused_variables)]`, and
//! `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every advertised field is guaranteed to
//! be consumed.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cozy_model_catalog::models::qwen_image_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as QWEN_IMAGE_2_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, SchemaError, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, InferenceProfile, LoraSet, ModelWorkload, parse_lora_key};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphCache, GraphKey, GraphOwner, TensorSig};
use strassen::tensor::DType;
use strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::model::RunCallbacks;
use strassen::noise::Noise;
use strassen::scheduler::f32_to_bf16_bits;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::{DenoiseGeometry, Error};
use strassen_components::media::{ImageOutputFormat, SourceImage, encode_image_rgba};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    prepare_edit_frame_rgba8, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{KeepUnchangedConfig, preserve_unchanged_rgba8_masked};
use strassen_media::fit::SizeRule;
use strassen_media::image::composite_rgba8_over_white;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8, resize_cover_crop_rgba8};
use strassen_model::{
    ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, BoundReferenceRecord, ModelError,
    ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx, RunProgressSink,
    SlotPool, TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage, WarmSessionKeySpec,
    WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::pdd::{
    FunAccPddOverlay, QWEN2_PDD_HEADS_KEY, Qwen2AdapterStack, load_composed_view_adapters,
    load_qwen2_lora_from_checkpoint,
};
use crate::runner::{Qwen2DenoiseHooks, Qwen2DenoiseOptions, QwenImage2Pipeline};
#[cfg(feature = "cuda")]
use crate::runner::QwenImage2Weights;
use crate::vae::{QwenImage21Vae, RowStripConfig};
#[cfg(feature = "cuda")]
use crate::vae::QwenImage21VaeConfig;
#[cfg(feature = "cuda")]
use crate::QwenImage2Config;
use crate::{
    QWEN2_DEFAULT_STEPS, QWEN2_FUN_ACC_SIGMAS, QWEN2_SIZE_MULTIPLE, QWEN2_VAE_SCALE_FACTOR,
    QwenImage2Error, QwenImage2SchedulerConfig, build_qwen2_schedule,
};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const QWEN2_SEED_SALT: u64 = 0x5157_454e_3200_0001;

/// Maximum number of reference images supported by Qwen-Image 2.1.
pub const QWEN2_MAX_REFERENCES: usize = 10;

/// Maximum number of extra prompt references on `qwen-image-2/upscale` (reserving slot 0 for
/// the primary restoration `image`).
pub const QWEN2_UPSCALE_MAX_EXTRA_REFERENCES: usize = QWEN2_MAX_REFERENCES - 1;

/// Actionable Rule #2 refusal message for retired `keep_unchanged`.
const QWEN2_RETIRED_KEEP_UNCHANGED_MSG: &str = "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.";

/// Official Qwen-Image 2.1 transparency prompt prefix (`Qwen/Qwen-Image-2.1/README.md`).
pub const QWEN2_TRANSPARENT_PROMPT_PREFIX: &str = "This is an RGBA image with transparency. ";

/// Official Qwen-Image 2.1 transparency prompt suffix (`Qwen/Qwen-Image-2.1/README.md`).
pub const QWEN2_TRANSPARENT_PROMPT_SUFFIX: &str =
    " The image has alpha channel and the background is transparent.";

/// Maximum pixel area supported by Qwen-Image 2.1 (`16 MiP`).
const QWEN2_MAX_PIXELS: u64 = 16 * 1024 * 1024;
const QWEN2_REFERENCE_TARGET_AREA: f64 = (1024 * 1024) as f64;
const QWEN2_REFERENCE_ALIGN: u32 = 32;

// ============================================================================
// Public Helpers
// ============================================================================

/// Default step count for Qwen-Image 2.1 Base (`40`) or Fun Acc PDD Turbo (`4`).
pub fn default_steps(turbo: bool) -> usize {
    if turbo {
        QWEN2_FUN_ACC_SIGMAS.len().saturating_sub(1)
    } else {
        QWEN2_DEFAULT_STEPS
    }
}

/// Estimate Qwen-Image 2.1 Qwen3-VL text-token budget for VRAM/eviction planning.
pub fn estimate_qwen2_text_tokens(prompt: &str) -> u32 {
    let approx = prompt.len().div_ceil(3).saturating_add(64);
    (approx as u32).clamp(256, 8192)
}

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on Qwen-Image 2.1's `QWEN2_SIZE_MULTIPLE` (32 px) grid within `64..=8192` px sides and `<= 16 MiP`.
pub fn resolve_qwen_image_2_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    const MIN_SIDE: u32 = 64;
    const MAX_SIDE: u32 = 8192;
    const GRID: u32 = QWEN2_SIZE_MULTIPLE;
    const MIN_PIXELS: u64 = (MIN_SIDE as u64) * (MIN_SIDE as u64);
    const MAX_PIXELS: u64 = QWEN2_MAX_PIXELS;

    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "Qwen-Image 2.1 aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "Qwen-Image 2.1 `megapixels` ({target_megapixels}) must be finite and positive"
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
    if u64::from(w) * u64::from(h) > MAX_PIXELS {
        let mut best: Option<(u32, u32, f64, u64)> = None;
        for dw in [-1i32, 0, 1] {
            let cw_i = (w as i32).saturating_add(dw * (GRID as i32));
            if cw_i < (MIN_SIDE as i32) || cw_i > (MAX_SIDE as i32) {
                continue;
            }
            let cw = cw_i as u32;
            for dh in [-1i32, 0, 1] {
                let ch_i = (h as i32).saturating_add(dh * (GRID as i32));
                if ch_i < (MIN_SIDE as i32) || ch_i > (MAX_SIDE as i32) {
                    continue;
                }
                let ch = ch_i as u32;
                let cand_area = u64::from(cw) * u64::from(ch);
                if cand_area > MAX_PIXELS {
                    continue;
                }
                let cand_err = ((f64::from(cw) / f64::from(ch)) / ratio - 1.0).abs();
                let is_better = match best {
                    None => true,
                    Some((_, _, best_err, best_area)) => {
                        cand_err + 1e-12 < best_err
                            || ((cand_err - best_err).abs() <= 1e-12 && cand_area > best_area)
                    }
                };
                if is_better {
                    best = Some((cw, ch, cand_err, cand_area));
                }
            }
        }
        if let Some((bw, bh, _, _)) = best {
            w = bw;
            h = bh;
        } else {
            while u64::from(w) * u64::from(h) > MAX_PIXELS {
                if w >= h && w > MIN_SIDE {
                    w -= GRID;
                } else if h > MIN_SIDE {
                    h -= GRID;
                } else {
                    break;
                }
            }
        }
    }
    Ok((w, h))
}

/// Diffusers `calculate_dimensions(1024 * 1024, w / h)` snapped to multiples of `32` (min `32`).
pub fn calculate_qwen2_reference_dimensions(width: u32, height: u32) -> strassen::Result<(u32, u32)> {
    if width == 0 || height == 0 {
        return Err(Error::Config(format!(
            "Qwen-Image 2.1 reference image has zero dimension: {width}x{height}"
        )));
    }
    let ratio = f64::from(width) / f64::from(height);
    let raw_w = (QWEN2_REFERENCE_TARGET_AREA * ratio).sqrt();
    let raw_h = raw_w / ratio;
    let align_f = f64::from(QWEN2_REFERENCE_ALIGN);
    let snapped_w = ((raw_w / align_f).round() as u32)
        .saturating_mul(QWEN2_REFERENCE_ALIGN)
        .max(QWEN2_REFERENCE_ALIGN);
    let snapped_h = ((raw_h / align_f).round() as u32)
        .saturating_mul(QWEN2_REFERENCE_ALIGN)
        .max(QWEN2_REFERENCE_ALIGN);
    Ok((snapped_w, snapped_h))
}

/// Wrap `prompt` with Qwen-Image 2.1's official upstream transparency wrapper strictly when
/// `transparent == true` (never sniffing prompt text).
pub fn wrap_qwen_image_2_transparent_prompt(prompt: &str, transparent: bool) -> String {
    if !transparent {
        return prompt.to_owned();
    }
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return format!(
            "{}{}",
            QWEN2_TRANSPARENT_PROMPT_PREFIX.trim_end(),
            QWEN2_TRANSPARENT_PROMPT_SUFFIX
        );
    }
    let has_prefix = trimmed.starts_with(QWEN2_TRANSPARENT_PROMPT_PREFIX);
    let has_suffix = trimmed.ends_with(QWEN2_TRANSPARENT_PROMPT_SUFFIX.trim_start());
    if has_prefix && has_suffix {
        return trimmed.to_owned();
    }
    let body = if has_prefix {
        trimmed.to_owned()
    } else {
        format!("{QWEN2_TRANSPARENT_PROMPT_PREFIX}{trimmed}")
    };
    if has_suffix {
        return body;
    }
    let ends_punct = body.ends_with('.') || body.ends_with('!') || body.ends_with('?');
    if ends_punct {
        format!("{body}{QWEN2_TRANSPARENT_PROMPT_SUFFIX}")
    } else {
        format!("{body}.{QWEN2_TRANSPARENT_PROMPT_SUFFIX}")
    }
}

/// Build the canonical Qwen-Image 2.1 Qwen3-VL [`TextEncodeRequest`] (`qwen_image_2` mode,
/// `pre_final_norm = true`, `return_image_pad_mask = true`, optional multimodal references).
pub fn qwen_image_2_text_encode_request(
    prompt: impl Into<String>,
    references: Vec<TextEncodeRefMedia>,
    drop_idx: usize,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mut req = TextEncodeRequest::new(prompt, 0)
        .with_pre_final_norm(true)
        .with_concat_layers(true)
        .with_hf_hidden_state_index(false)
        .with_chat_template_tokens(false, true)
        .with_qwen3vl_mode("qwen_image_2")
        .with_drop_idx(drop_idx)
        .with_return_image_pad_mask(true)
        .with_references(references);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

// ============================================================================
// Typed `#[derive(ModelInputs)]` Entrypoint Contracts (Single Source of Truth)
// ============================================================================

/// Wire input contract for `qwen-image-2/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "Qwen-Image-2.1, the 40-step base model.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct QwenImage2GenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub image: Option<Value>,
    pub output_format: Option<String>,
}

/// Wire input contract for `qwen-image-2/generate_turbo` (flattens catalog [`GenerateTurboInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate_turbo",
    summary = "Qwen-Image-2.1 with Alibaba PAI's Fun Acc: the same inputs, in 4 steps.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct QwenImage2GenerateTurboInputs {
    #[cozy(flatten)]
    pub catalog: GenerateTurboInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub image: Option<Value>,
    pub output_format: Option<String>,
}

/// Wire input contract for `qwen-image-2/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "Qwen Image 2.1 on a canvas: Turbo (the base model and its Fun Acc overlay), or the full 40 steps.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct QwenImage2ImageInputs {
    #[cozy(flatten)]
    pub catalog: ImageInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub image: Option<Value>,
    pub output_format: Option<String>,
}

/// Wire input contract for `qwen-image-2/upscale` (flattens catalog [`UpscaleInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "upscale",
    summary = "Qwen Image 2.1 restores the picture at the size asked: Turbo with the Restore LoRA edits it from noise, the picture its reference at the canvas's size.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct QwenImage2UpscaleInputs {
    #[cozy(flatten)]
    pub catalog: UpscaleInput,
    pub aspect_ratio: Option<AspectRatio>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = true)]
    pub turbo: bool,
    pub edit_frame: Option<cozy_model_catalog::shared::EditFrame>,
    #[cozy(default = false)]
    pub transparent: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub output_format: Option<String>,
}

// ============================================================================
// Adapter Slots & O(1) Adapter Stack Cache
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QwenImage2AdapterKind {
    FunAccPdd,
    StandardLora,
    ComposedView,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveQwen2AdapterKey {
    slot_name: String,
    sha256: String,
    kind: &'static str,
}

#[derive(Debug, Clone)]
struct QwenImage2AdapterSlot {
    slot_name: String,
    kind: QwenImage2AdapterKind,
    checkpoint: Arc<Checkpoint>,
    sha256: String,
}

#[inline]
fn is_builtin_turbo_slot(slot_name: &str) -> bool {
    slot_name
        .rsplit('.')
        .next()
        .unwrap_or(slot_name)
        == "turbo_lora"
}

fn is_optional_companion_slot_name(slot_name: &str) -> bool {
    let tail = slot_name.rsplit('.').next().unwrap_or(slot_name);
    matches!(
        tail,
        "turbo"
            | "turbo_lora"
            | "distill_lora"
            | "face_identity"
            | "birefnet"
            | "upscaler"
            | "rewriter"
            | "expander_i2i"
            | "expander_t2i"
    )
}

fn extract_qwen_image_2_adapter_slots(
    primary_checkpoint: Option<&Arc<Checkpoint>>,
    primary_sha: &str,
    slots: &[AdapterCheckpointSlot],
    turbo: bool,
) -> Vec<QwenImage2AdapterSlot> {
    let mut out = Vec::new();
    if let Some(primary) = primary_checkpoint
        && primary
            .header()
            .component("transformer")
            .is_some_and(|tf| tf.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
    {
        out.push(QwenImage2AdapterSlot {
            slot_name: "__composed_view__".to_owned(),
            kind: QwenImage2AdapterKind::ComposedView,
            checkpoint: Arc::clone(primary),
            sha256: primary.id().sha256.clone(),
        });
    }
    for slot in slots {
        if !turbo && is_builtin_turbo_slot(&slot.slot_name) {
            continue;
        }
        let ck = &slot.checkpoint;
        if ck.id().sha256 == primary_sha {
            continue;
        }
        let Some(tf) = ck.header().component("transformer") else {
            continue;
        };
        let has_pdd_heads = tf
            .tensors
            .iter()
            .any(|t| t.key == "proj_out.heads" || t.key == QWEN2_PDD_HEADS_KEY);
        let has_pdd_config = tf.assets.contains_key("pdd_config.json")
            || tf.assets.contains_key("transformer/pdd_config.json");
        let kind = if has_pdd_heads || has_pdd_config {
            QwenImage2AdapterKind::FunAccPdd
        } else if !is_optional_companion_slot_name(&slot.slot_name)
            && tf.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
        {
            QwenImage2AdapterKind::StandardLora
        } else {
            continue;
        };
        out.push(QwenImage2AdapterSlot {
            slot_name: slot.slot_name.clone(),
            kind,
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

fn qwen_image_2_adapter_keys(
    adapter_slots: &[QwenImage2AdapterSlot],
    turbo: bool,
) -> Vec<ActiveQwen2AdapterKey> {
    adapter_slots
        .iter()
        .filter_map(|slot| match slot.kind {
            QwenImage2AdapterKind::ComposedView => Some(ActiveQwen2AdapterKey {
                slot_name: slot.slot_name.clone(),
                sha256: slot.sha256.clone(),
                kind: "composed_view",
            }),
            QwenImage2AdapterKind::FunAccPdd if !turbo && is_builtin_turbo_slot(&slot.slot_name) => {
                None
            }
            QwenImage2AdapterKind::FunAccPdd => Some(ActiveQwen2AdapterKey {
                slot_name: slot.slot_name.clone(),
                sha256: slot.sha256.clone(),
                kind: "fun_acc_pdd",
            }),
            QwenImage2AdapterKind::StandardLora => Some(ActiveQwen2AdapterKey {
                slot_name: slot.slot_name.clone(),
                sha256: slot.sha256.clone(),
                kind: "standard_lora",
            }),
        })
        .collect()
}

fn load_qwen_image_2_adapter_stack(
    adapter_slots: &[QwenImage2AdapterSlot],
    turbo: bool,
) -> Result<Qwen2AdapterStack> {
    let mut adapters = Qwen2AdapterStack::empty();
    for slot in adapter_slots {
        match slot.kind {
            QwenImage2AdapterKind::ComposedView => {
                let composed = load_composed_view_adapters(&slot.checkpoint).map_err(|e| {
                    ModelError::Weights(format!(
                        "failed to load Qwen-Image 2.1 composed adapter view ({}): {e}",
                        slot.sha256
                    ))
                })?;
                if let Some(overlay) = composed.turbo_lora {
                    adapters.set_fun_acc(overlay);
                }
                if let Some(restore) = composed.restore_lora {
                    adapters.restore_lora = Some(restore);
                }
                for caller in composed.caller_loras {
                    adapters.push_caller_lora(caller);
                }
            }
            QwenImage2AdapterKind::FunAccPdd => {
                if !turbo && is_builtin_turbo_slot(&slot.slot_name) {
                    continue;
                }
                let mut overlay =
                    FunAccPddOverlay::from_checkpoint(&slot.checkpoint, 1.0).map_err(|e| {
                        ModelError::Weights(format!(
                            "failed to load Qwen-Image 2.1 Fun Acc PDD slot {:?} ({}): {e}",
                            slot.slot_name, slot.sha256
                        ))
                    })?;
                overlay.lora.name = format!("{}:{}", slot.slot_name, slot.sha256);
                adapters.set_fun_acc(overlay);
            }
            QwenImage2AdapterKind::StandardLora => {
                let adapter_name = format!("{}:{}", slot.slot_name, slot.sha256);
                let adapter =
                    load_qwen2_lora_from_checkpoint(&slot.checkpoint, adapter_name, 1.0).map_err(
                        |e| {
                            ModelError::Weights(format!(
                                "failed to load Qwen-Image 2.1 LoRA slot {:?} ({}): {e}",
                                slot.slot_name, slot.sha256
                            ))
                        },
                    )?;
                adapters.push_caller_lora(adapter);
            }
        }
    }
    Ok(adapters)
}

/// Bounded LRU cache of pre-parsed `(Qwen2AdapterStack, Arc<LoraSet>)` bundles kept on a warm
/// [`QwenImage2Session`] so toggling `turbo=true <-> turbo=false` swaps in O(1) (`< 1 ms`).
struct Qwen2AdapterStackCache {
    capacity: usize,
    entries: Vec<(Vec<ActiveQwen2AdapterKey>, Qwen2AdapterStack, Arc<LoraSet>)>,
}

impl Qwen2AdapterStackCache {
    const DEFAULT_CAPACITY: usize = 4;

    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
        }
    }

    fn take(
        &mut self,
        key: &[ActiveQwen2AdapterKey],
    ) -> Option<(Qwen2AdapterStack, Arc<LoraSet>)> {
        let pos = self.entries.iter().position(|(k, _, _)| k.as_slice() == key)?;
        let (_, stack, lora_set) = self.entries.remove(pos);
        Some((stack, lora_set))
    }

    fn stash(
        &mut self,
        key: Vec<ActiveQwen2AdapterKey>,
        stack: Qwen2AdapterStack,
        lora_set: Arc<LoraSet>,
    ) {
        if key.is_empty() && stack.is_empty() {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _, _)| k == &key) {
            self.entries.remove(pos);
        }
        if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, stack, lora_set));
    }

    fn swap_on_pipeline<F>(
        &mut self,
        pipeline: &mut QwenImage2Pipeline,
        active_key: &mut Vec<ActiveQwen2AdapterKey>,
        requested_key: &[ActiveQwen2AdapterKey],
        load_fn: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> Result<Qwen2AdapterStack>,
    {
        if active_key.as_slice() == requested_key {
            return Ok(true);
        }
        let (prev_stack, prev_loras) = pipeline.take_adapter_state();
        let prev_key = std::mem::take(active_key);
        self.stash(prev_key, prev_stack, prev_loras);

        if let Some((cached_stack, cached_loras)) = self.take(requested_key) {
            pipeline.set_adapter_state(cached_stack, cached_loras);
            *active_key = requested_key.to_vec();
            return Ok(true);
        }
        let stack = load_fn()?;
        let lora_set = stack.compose_lora_set();
        pipeline.set_adapter_state(stack, lora_set);
        *active_key = requested_key.to_vec();
        Ok(false)
    }
}

// ============================================================================
// Prompt Label Alignment Helpers
// ============================================================================

fn parse_qwen2_angle_ref_parts(inner: &str) -> Option<(usize, usize, usize)> {
    let bytes = inner.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() && bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let trimmed = &inner[start..end];
    let lower = trimmed.to_ascii_lowercase();
    let prefix_len = if lower.starts_with("image") {
        "image".len()
    } else if lower.starts_with("picture") {
        "picture".len()
    } else {
        return None;
    };
    let mut digit_start = start + prefix_len;
    while digit_start < end && matches!(bytes[digit_start], b' ' | b'_') {
        digit_start += 1;
    }
    if digit_start >= end || !bytes[digit_start..end].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let n = inner[digit_start..end]
        .parse::<usize>()
        .ok()
        .filter(|&v| v >= 1)?;
    Some((digit_start, end, n))
}

fn parse_qwen2_angle_ref_index(inner: &str) -> Option<usize> {
    parse_qwen2_angle_ref_parts(inner).map(|(_, _, n)| n)
}

fn renumber_qwen_image_2_promoted_edit_labels(
    prompt: &str,
    orig_edit_idx: usize,
    ref_count: usize,
) -> String {
    if orig_edit_idx == 0 || orig_edit_idx >= ref_count || prompt.is_empty() {
        return prompt.to_owned();
    }
    let orig_1 = orig_edit_idx + 1;
    let remap = |n: usize| -> usize {
        if n == orig_1 {
            1
        } else if n < orig_1 {
            n + 1
        } else {
            n
        }
    };

    let bytes = prompt.as_bytes();
    let mut out = String::with_capacity(prompt.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let after_open = i + 1;
            if let Some(rel_close) = prompt[after_open..].find('>') {
                let close = after_open + rel_close;
                let inner = &prompt[after_open..close];
                if !inner.contains('<')
                    && let Some((d_start, d_end, n)) = parse_qwen2_angle_ref_parts(inner)
                    && n <= ref_count
                {
                    out.push('<');
                    out.push_str(&inner[..d_start]);
                    out.push_str(&remap(n).to_string());
                    out.push_str(&inner[d_end..]);
                    out.push('>');
                    i = close + 1;
                    continue;
                }
            }
        } else {
            let at_word_start =
                i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_');
            if at_word_start
                && bytes.len() - i > "picture ".len()
                && bytes[i..i + 7].eq_ignore_ascii_case(b"picture")
                && bytes[i + 7] == b' '
            {
                let mut d_start = i + 7;
                while d_start < bytes.len() && bytes[d_start] == b' ' {
                    d_start += 1;
                }
                let mut d_end = d_start;
                while d_end < bytes.len() && bytes[d_end].is_ascii_digit() {
                    d_end += 1;
                }
                let at_word_end =
                    d_end == bytes.len() || !bytes[d_end].is_ascii_alphanumeric();
                if d_end > d_start
                    && at_word_end
                    && let Ok(n) = prompt[d_start..d_end].parse::<usize>()
                    && (1..=ref_count).contains(&n)
                {
                    out.push_str(&prompt[i..d_start]);
                    out.push_str(&remap(n).to_string());
                    i = d_end;
                    continue;
                }
            }
        }
        let ch = prompt[i..].chars().next().expect("valid utf-8 char");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn shift_qwen_image_2_upscale_ref_labels(prompt: &str, extra_refs: usize) -> String {
    if extra_refs == 0 {
        return prompt.to_owned();
    }
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    let mut max_seen = 0usize;
    while let Some(rel_open) = prompt[cursor..].find('<') {
        let open = cursor + rel_open;
        let after_open = open + 1;
        let Some(rel_close) = prompt[after_open..].find('>') else {
            break;
        };
        let close = after_open + rel_close;
        if let Some(n) = parse_qwen2_angle_ref_index(&prompt[after_open..close]) {
            max_seen = max_seen.max(n);
            spans.push((open, close + 1, n));
            cursor = close + 1;
        } else {
            cursor = after_open;
        }
    }
    if spans.is_empty() || max_seen > extra_refs {
        return prompt.to_owned();
    }
    let mut out = String::with_capacity(prompt.len() + spans.len());
    let mut last = 0usize;
    for (start, end, n) in spans {
        out.push_str(&prompt[last..start]);
        out.push_str(&format!("<image{}>", n + 1));
        last = end;
    }
    out.push_str(&prompt[last..]);
    out
}

// ============================================================================
// Normalized Internal Request
// ============================================================================

/// Noise PRNG selection for Qwen-Image 2.1 initial latents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QwenImage2NoiseSource {
    /// Legacy xorshift64* + Box-Muller (`Noise::xorshift64star` with `QWEN2_SEED_SALT`,
    /// reproducing Cozy 0.28 / `54bf79feb5` saved seeds bit-for-bit).
    #[default]
    Xorshift64Star,
    /// Explicit SplitMix64 + Box-Muller (`Noise::splitmix64` with Qwen-Image 2.1 salt).
    SplitMix64,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, parity mode).
    TorchCpu,
}

#[derive(Debug, Clone)]
struct PreparedReference {
    media: StagedMedia,
    is_edit: bool,
}

#[derive(Debug, Clone)]
struct NormalizedQwenImage2Request {
    entrypoint: String,
    prompt_text: String,
    width: u32,
    height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    explicit_dimensions: bool,
    steps: usize,
    seed: u64,
    num_images: u32,
    turbo: bool,
    upscale: bool,
    upscale_source_prepended: bool,
    references: Vec<PreparedReference>,
    has_edit_target: bool,
    promoted_edit_from_index: Option<usize>,
    edit_frame: Option<EditFrame>,
    transparent: bool,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

impl NormalizedQwenImage2Request {
    fn effective_prompt(&self) -> String {
        let prompt_ref_count = self
            .references
            .len()
            .saturating_sub(usize::from(self.upscale_source_prepended));
        let renumbered = match self.promoted_edit_from_index {
            Some(orig_idx) => renumber_qwen_image_2_promoted_edit_labels(
                &self.prompt_text,
                orig_idx,
                prompt_ref_count,
            ),
            None => self.prompt_text.clone(),
        };
        let aligned = if self.upscale_source_prepended && self.references.len() > 1 {
            shift_qwen_image_2_upscale_ref_labels(&renumbered, self.references.len() - 1)
        } else {
            renumbered
        };
        wrap_qwen_image_2_transparent_prompt(&aligned, self.transparent)
    }

    fn resolve_effective_dimensions(&self, src_dims: Option<(u32, u32)>) -> Result<(u32, u32)> {
        if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            self.explicit_dimensions,
            self.upscale || self.has_edit_target,
            if self.upscale { None } else { self.edit_frame },
            src_dims,
        ) {
            let target_mp = self.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS);
            return resolve_qwen_image_2_size(fw, fh, target_mp).map_err(ModelError::InvalidInput);
        }
        Ok((self.width, self.height))
    }

    fn resolve_reference_encode_dimensions(
        &self,
        idx: usize,
        src_w: u32,
        src_h: u32,
        canvas_w: u32,
        canvas_h: u32,
    ) -> Result<(u32, u32)> {
        if src_w == 0 || src_h == 0 {
            return Err(ModelError::InvalidInput(format!(
                "Qwen-Image 2.1 reference image has zero dimension: {src_w}x{src_h}"
            )));
        }
        if idx == 0 && (self.upscale || self.has_edit_target || self.edit_frame.is_some()) {
            if canvas_w == 0 || canvas_h == 0 {
                return Err(ModelError::InvalidInput(format!(
                    "Qwen-Image 2.1 canvas has zero dimension: {canvas_w}x{canvas_h}"
                )));
            }
            let cap_canvas = || -> Result<(u32, u32)> {
                if u64::from(canvas_w).saturating_mul(u64::from(canvas_h)) <= QWEN2_MAX_PIXELS {
                    Ok((canvas_w, canvas_h))
                } else {
                    resolve_qwen_image_2_size(canvas_w, canvas_h, 16.0)
                        .map_err(ModelError::InvalidInput)
                }
            };
            if self.upscale
                || self.edit_frame.is_some()
                || !aspect_ratio_mismatches(src_w, src_h, canvas_w, canvas_h)
            {
                return cap_canvas();
            }
            let canvas_mp = (f64::from(canvas_w) * f64::from(canvas_h)) / ((1u64 << 20) as f64);
            return resolve_qwen_image_2_size(src_w, src_h, canvas_mp)
                .map_err(ModelError::InvalidInput);
        }
        Ok(calculate_qwen2_reference_dimensions(src_w, src_h)?)
    }

    fn resolve_staged(&mut self, staged: &StagedInputs) -> Result<()> {
        for (i, r) in self.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("reference_images[{i}]"), MediaKind::Image, staged)?;
        }
        Ok(())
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

fn parse_single_wire_ref(field: &str, item: Value) -> Result<PreparedReference> {
    match item {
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
            let media = StagedMedia::from_wire_value(field, Value::Object(obj))?;
            Ok(PreparedReference { media, is_edit })
        }
        other => {
            let media = StagedMedia::from_wire_value(field, other)?;
            Ok(PreparedReference {
                media,
                is_edit: false,
            })
        }
    }
}

fn collect_references(
    prompt: PromptInput,
    explicit_refs: Option<Vec<Value>>,
) -> Result<(String, Vec<PreparedReference>, bool, Option<usize>)> {
    let mut out = Vec::new();
    let mut edit_idx: Option<usize> = None;
    let mut promoted_from: Option<usize> = None;

    if let Some(arr) = explicit_refs
        && !arr.is_empty()
    {
        if arr.len() > QWEN2_MAX_REFERENCES {
            return Err(ModelError::InvalidInput(format!(
                "Qwen-Image 2.1 supports at most {QWEN2_MAX_REFERENCES} reference images (got {})",
                arr.len()
            )));
        }
        for (i, item) in arr.into_iter().enumerate() {
            let parsed = parse_single_wire_ref(&format!("reference_images[{i}]"), item)?;
            if parsed.is_edit {
                if edit_idx.is_some() {
                    return Err(ModelError::InvalidInput(
                        "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                    ));
                }
                edit_idx = Some(out.len());
            }
            out.push(parsed);
        }
    } else if !prompt.references.is_empty() {
        if prompt.references.len() > QWEN2_MAX_REFERENCES {
            return Err(ModelError::InvalidInput(format!(
                "Qwen-Image 2.1 supports at most {QWEN2_MAX_REFERENCES} reference images (got {})",
                prompt.references.len()
            )));
        }
        for r in prompt.references {
            let is_edit =
                parse_role_is_edit(r.role.as_deref()).map_err(ModelError::InvalidInput)?;
            if is_edit {
                if edit_idx.is_some() {
                    return Err(ModelError::InvalidInput(
                        "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                    ));
                }
                edit_idx = Some(out.len());
            }
            out.push(PreparedReference {
                media: r.media,
                is_edit,
            });
        }
    }

    if let Some(idx) = edit_idx
        && idx > 0
    {
        let edited = out.remove(idx);
        out.insert(0, edited);
        edit_idx = Some(0);
        promoted_from = Some(idx);
    }

    Ok((prompt.text, out, edit_idx.is_some(), promoted_from))
}

fn convert_catalog_edit_frame(
    frame: Option<cozy_model_catalog::shared::EditFrame>,
) -> Result<Option<EditFrame>> {
    let Some(f) = frame else {
        return Ok(None);
    };
    let ef = EditFrame {
        x: f.x,
        y: f.y,
        w: f.w,
        h: f.h,
    };
    ef.validate().map_err(ModelError::InvalidInput)?;
    Ok(Some(ef))
}

fn parse_aspect_pair_u32(aspect: Option<&AspectRatio>) -> (u32, u32) {
    match aspect {
        None => (1, 1),
        Some(ar) => {
            let w = (ar.width_part() * 1000.0).round().max(1.0) as u32;
            let h = (ar.height_part() * 1000.0).round().max(1.0) as u32;
            (w, h)
        }
    }
}

struct CommonQwen2Fields {
    prompt: PromptInput,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    width: Option<u32>,
    height: Option<u32>,
    seed: Option<u64>,
    steps: Option<i64>,
    turbo: bool,
    num_images: u32,
    upscale: bool,
    upscale_image: Option<StagedMedia>,
    disallowed_image: Option<Value>,
    edit_frame: Option<cozy_model_catalog::shared::EditFrame>,
    transparent: bool,
    references: Option<Vec<Value>>,
    output_format: Option<String>,
}

fn normalize_qwen2(
    entrypoint: &str,
    fields: CommonQwen2Fields,
    meta: &PrepareMeta,
) -> Result<NormalizedQwenImage2Request> {
    let CommonQwen2Fields {
        prompt,
        aspect_ratio,
        megapixels,
        width: explicit_w,
        height: explicit_h,
        seed,
        steps: raw_steps,
        turbo,
        num_images,
        upscale,
        upscale_image,
        disallowed_image,
        edit_frame: edit_frame_raw,
        transparent,
        references: explicit_refs,
        output_format,
    } = fields;

    if !upscale && disallowed_image.is_some_and(|v| !v.is_null()) {
        return Err(ModelError::InvalidInput(
            "`image` is only accepted by `qwen-image-2/upscale`; use `<edit:name>` or `reference_images` on `generate`/`image`"
                .into(),
        ));
    }
    if let Some(mp) = megapixels
        && (!mp.is_finite() || mp <= 0.0)
    {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({mp}) must be finite and positive"
        )));
    }

    let (prompt_text, mut references, has_edit_ref, promoted_edit_from_index) =
        collect_references(prompt, explicit_refs)?;

    let mut upscale_source_prepended = false;
    if upscale && let Some(img) = upscale_image {
        if references.len() > QWEN2_UPSCALE_MAX_EXTRA_REFERENCES {
            return Err(ModelError::InvalidInput(format!(
                "qwen-image-2/upscale accepts at most {QWEN2_UPSCALE_MAX_EXTRA_REFERENCES} extra reference images in addition to `image` (got {} total)",
                references.len() + 1
            )));
        }
        references.insert(
            0,
            PreparedReference {
                media: img,
                is_edit: false,
            },
        );
        upscale_source_prepended = true;
    }

    let has_edit_target = !upscale && has_edit_ref;
    let edit_frame = convert_catalog_edit_frame(edit_frame_raw)?;
    let eff_turbo = entrypoint.contains("turbo") || turbo;
    let explicit_dimensions =
        explicit_w.is_some() || explicit_h.is_some() || aspect_ratio.is_some();

    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let (rw, rh) = parse_aspect_pair_u32(aspect_ratio.as_ref());
    let target_mp = megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS);
    let (ar_w, ar_h) =
        resolve_qwen_image_2_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;

    let mut adjustments = Vec::new();
    let (width, height) = if explicit_w.is_some() || explicit_h.is_some() {
        let req_w = u64::from(explicit_w.unwrap_or(ar_w));
        let req_h = u64::from(explicit_h.unwrap_or(ar_h));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput(
                "`width` and `height` must be positive integers".into(),
            ));
        }
        let size_rule = SizeRule::new(QWEN2_SIZE_MULTIPLE, 64, 4096);
        let (sw, sh, warning) = size_rule.snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            adjustments.push(json!({
                "field": "size",
                "kind": "adjusted",
                "requested": format!("{req_w}x{req_h}"),
                "applied": format!("{sw}x{sh}"),
                "reason": msg,
                "source": "handler",
            }));
        }
        (sw, sh)
    } else {
        (ar_w, ar_h)
    };

    let steps = match raw_steps {
        Some(s) if s > 0 => s as usize,
        Some(s) => {
            return Err(ModelError::InvalidInput(format!(
                "`steps` must be >= 1, got {s}"
            )));
        }
        None => default_steps(eff_turbo),
    };

    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {entrypoint:?} declares a single-image output schema and cannot return num_images={num_images}"
        )));
    }

    let output_format = match output_format.as_deref() {
        Some(s) => ImageFormat::parse(s)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "Qwen-Image 2.1 supports lossless `webp` or `png` output_format".into(),
        ));
    }

    let seed = seed.unwrap_or(42);

    Ok(NormalizedQwenImage2Request {
        entrypoint: entrypoint.to_owned(),
        prompt_text,
        width,
        height,
        aspect_ratio: aspect_ratio_str,
        megapixels: if upscale {
            Some(megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS))
        } else {
            megapixels
        },
        explicit_dimensions,
        steps,
        seed,
        num_images,
        turbo: eff_turbo,
        upscale,
        upscale_source_prepended,
        references,
        has_edit_target,
        promoted_edit_from_index,
        edit_frame,
        transparent,
        output_format,
        adjustments,
    })
}

fn consume_generate_inputs(
    inputs: QwenImage2GenerateInputs,
    explicit_mp_present: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedQwenImage2Request> {
    let QwenImage2GenerateInputsFields {
        catalog,
        width,
        height,
        steps,
        num_images,
        turbo,
        references,
        image,
        output_format,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        transparent,
    } = catalog.into_fields();
    normalize_qwen2(
        "generate",
        CommonQwen2Fields {
            prompt,
            aspect_ratio,
            megapixels: explicit_mp_present.then_some(megapixels),
            width,
            height,
            seed,
            steps,
            turbo,
            num_images,
            upscale: false,
            upscale_image: None,
            disallowed_image: image,
            edit_frame,
            transparent,
            references,
            output_format,
        },
        meta,
    )
}

fn consume_generate_turbo_inputs(
    inputs: QwenImage2GenerateTurboInputs,
    explicit_mp_present: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedQwenImage2Request> {
    let QwenImage2GenerateTurboInputsFields {
        catalog,
        width,
        height,
        steps,
        num_images,
        turbo,
        references,
        image,
        output_format,
    } = inputs.into_fields();
    let GenerateTurboInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        transparent,
    } = catalog.into_fields();
    normalize_qwen2(
        "generate_turbo",
        CommonQwen2Fields {
            prompt,
            aspect_ratio,
            megapixels: explicit_mp_present.then_some(megapixels),
            width,
            height,
            seed,
            steps,
            turbo,
            num_images,
            upscale: false,
            upscale_image: None,
            disallowed_image: image,
            edit_frame,
            transparent,
            references,
            output_format,
        },
        meta,
    )
}

fn consume_image_inputs(
    inputs: QwenImage2ImageInputs,
    explicit_mp_present: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedQwenImage2Request> {
    let QwenImage2ImageInputsFields {
        catalog,
        width,
        height,
        steps,
        num_images,
        references,
        image,
        output_format,
    } = inputs.into_fields();
    let ImageInputFields {
        instructions,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        transparent,
    } = catalog.into_fields();
    normalize_qwen2(
        "image",
        CommonQwen2Fields {
            prompt: instructions,
            aspect_ratio,
            megapixels: explicit_mp_present.then_some(megapixels),
            width,
            height,
            seed,
            steps,
            turbo,
            num_images,
            upscale: false,
            upscale_image: None,
            disallowed_image: image,
            edit_frame,
            transparent,
            references,
            output_format,
        },
        meta,
    )
}

fn consume_upscale_inputs(
    inputs: QwenImage2UpscaleInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedQwenImage2Request> {
    let QwenImage2UpscaleInputsFields {
        catalog,
        aspect_ratio,
        width,
        height,
        steps,
        num_images,
        turbo,
        edit_frame,
        transparent,
        references,
        output_format,
    } = inputs.into_fields();
    let UpscaleInputFields {
        image,
        prompt,
        megapixels,
        seed,
    } = catalog.into_fields();
    normalize_qwen2(
        "upscale",
        CommonQwen2Fields {
            prompt,
            aspect_ratio,
            megapixels: Some(megapixels),
            width,
            height,
            seed,
            steps,
            turbo,
            num_images,
            upscale: true,
            upscale_image: Some(image),
            disallowed_image: None,
            edit_frame,
            transparent,
            references,
            output_format,
        },
        meta,
    )
}

// ============================================================================
// Image Decoding / Resize / VAE Retry Helpers
// ============================================================================

fn decode_staged_image_rgba(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>, String)> {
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
    let (w, h, rgba) = strassen_media::image::decode_image_file_rgba(path).map_err(|e| {
        ModelError::Execution(format!("decode staged image {}: {e}", path.display()))
    })?;
    Ok((w, h, rgba, digest))
}

fn resize_rgba8_and_rgb8(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let expected_rgba = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ModelError::InvalidInput("Qwen-Image 2.1 RGBA byte length overflow".into()))?;
    if rgba.len() != expected_rgba {
        return Err(ModelError::InvalidInput(format!(
            "Qwen-Image 2.1 RGBA buffer length {} != expected {expected_rgba} for {src_w}x{src_h}",
            rgba.len()
        )));
    }
    let rgb_over_white = composite_rgba8_over_white(rgba);
    if src_w == dst_w && src_h == dst_h {
        return Ok((rgba.to_vec(), rgb_over_white));
    }
    let resized_rgba = resize_cover_crop_rgba8(
        rgba,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        RoundingMode::TiesToEven,
    )
    .map_err(|e| {
        ModelError::InvalidInput(format!("Qwen-Image 2.1 premultiplied RGBA resize failed: {e}"))
    })?;
    let resized_rgb_over_white = resize_cover_crop_rgb8(
        &rgb_over_white,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        RoundingMode::TiesToEven,
    )
    .map_err(|e| ModelError::InvalidInput(format!("Qwen-Image 2.1 VLM RGB resize failed: {e}")))?;
    Ok((resized_rgba, resized_rgb_over_white))
}

fn normalize_qwen2_attention_mask(mask: Option<&[u8]>) -> Option<Vec<bool>> {
    mask.and_then(|m| {
        if m.iter().all(|&b| b != 0) {
            None
        } else {
            Some(m.iter().map(|&b| b != 0).collect())
        }
    })
}

fn is_qwen2_oom(err: &QwenImage2Error) -> bool {
    match err {
        QwenImage2Error::Executor(Error::OutOfMemory(_)) => true,
        other => {
            let msg = other.to_string().to_ascii_lowercase();
            msg.contains("out of memory") || msg.contains("cuda_error_out_of_memory")
        }
    }
}

fn map_qwen2_vae_err(stage: &str, err: QwenImage2Error) -> ModelError {
    match err {
        QwenImage2Error::Executor(Error::OutOfMemory(msg)) => {
            ModelError::Strassen(Error::OutOfMemory(format!("Qwen-Image 2.1 VAE {stage}: {msg}")))
        }
        other if is_qwen2_oom(&other) => {
            ModelError::Strassen(Error::OutOfMemory(format!("Qwen-Image 2.1 VAE {stage}: {other}")))
        }
        other => ModelError::Execution(format!("Qwen-Image 2.1 VAE {stage}: {other}")),
    }
}

/// Run a Qwen-Image 2.1 VAE op with pre-op VRAM relief, halo row-strip fallback on OOM even when
/// `initial_strips.is_some()`, and preserved `ModelError::Strassen(Error::OutOfMemory(_))`.
fn run_qwen2_vae_with_oom_retry<T>(
    ctx: &mut RunCtx<'_>,
    engine: &Engine,
    stage: &str,
    needed_bytes: u64,
    mut op: impl FnMut(&mut QwenImage2Session, Option<&RowStripConfig>) -> std::result::Result<T, QwenImage2Error>,
) -> Result<T> {
    if query_engine_free_vram(engine).is_some_and(|free| free < needed_bytes) {
        ctx.relieve_vram_for_decode(engine, needed_bytes, false);
    }
    let initial_strips = query_engine_free_vram(engine)
        .is_some_and(|free| free < needed_bytes)
        .then(RowStripConfig::default);
    let first = {
        let sess = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<QwenImage2Session>())
            .expect("QwenImage2Session attached");
        op(sess, initial_strips.as_ref())
    };
    match first {
        Ok(val) => Ok(val),
        Err(err) if is_qwen2_oom(&err) => {
            tracing::warn!(
                stage,
                error = %err,
                was_striped = initial_strips.is_some(),
                "qwen-image-2 VAE hit OOM; aggressively relieving VRAM and retrying with halo row-strips"
            );
            ctx.relieve_vram_for_decode(engine, needed_bytes, true);
            let _ = engine.release_cudnn_scratch();
            let fallback = RowStripConfig::default();
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<QwenImage2Session>())
                .expect("QwenImage2Session attached");
            op(sess, Some(&fallback)).map_err(|e| map_qwen2_vae_err(stage, e))
        }
        Err(err) => Err(map_qwen2_vae_err(stage, err)),
    }
}

fn query_engine_free_vram(engine: &Engine) -> Option<u64> {
    engine
        .mem_info()
        .map(|(used, total)| total.saturating_sub(used))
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

/// Live [`RunCallbacks`] bridging Qwen-Image 2.1's per-step progress and cooperative cancel.
struct ProgressCallbacks<'a> {
    cancel: Arc<AtomicBool>,
    sink: &'a mut dyn RunProgressSink,
}

impl RunCallbacks for ProgressCallbacks<'_> {
    fn on_progress(&mut self, step: usize, total: usize, sigma: f64) {
        self.sink.on_progress(step, total, Some(sigma));
    }

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

// ============================================================================
// Warm `ModelSession` + `ModelPlugin`
// ============================================================================

/// Warm GPU/CPU session for Qwen-Image 2.1 (`_/qwen-image-2`).
///
/// Field declaration order is safety-critical: `graph_cache`, `slots`, and `pipeline` drop
/// BEFORE `engine`.
pub struct QwenImage2Session {
    graph_owner: GraphOwner<()>,
    graph_cache: GraphCache<()>,
    slots: SlotPool,
    pipeline: QwenImage2Pipeline,
    primary_checkpoint: Option<Arc<Checkpoint>>,
    primary_sha256: String,
    active_adapters: Vec<ActiveQwen2AdapterKey>,
    adapter_cache: Qwen2AdapterStackCache,
    lora_epoch: u64,
    instance_id: u64,
    engine: Arc<Engine>,
}

impl QwenImage2Session {
    /// Construct a warm Qwen-Image 2.1 session from an already-constructed [`QwenImage2Pipeline`].
    pub fn from_pipeline(
        engine: Arc<Engine>,
        pipeline: QwenImage2Pipeline,
        primary_checkpoint: Option<Arc<Checkpoint>>,
        primary_sha256: impl Into<String>,
    ) -> Self {
        let graph_cache = GraphCache::new(16);
        let graph_owner = graph_cache.create_owner();
        Self {
            graph_owner,
            graph_cache,
            slots: SlotPool::new(),
            pipeline,
            primary_checkpoint,
            primary_sha256: primary_sha256.into(),
            active_adapters: Vec::new(),
            adapter_cache: Qwen2AdapterStackCache::new(Qwen2AdapterStackCache::DEFAULT_CAPACITY),
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            engine,
        }
    }

    fn sync_adapters(&mut self, weights: &WeightSlots, turbo: bool) -> Result<()> {
        let bound_slots_arc = weights.resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY);
        let bound_slots = bound_slots_arc
            .as_deref()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let primary_ckpt = self
            .primary_checkpoint
            .as_ref()
            .or_else(|| weights.checkpoint("transformer"));
        let adapter_slots =
            extract_qwen_image_2_adapter_slots(primary_ckpt, &self.primary_sha256, bound_slots, turbo);
        let requested_keys = qwen_image_2_adapter_keys(&adapter_slots, turbo);
        if self.active_adapters != requested_keys {
            let t_swap = std::time::Instant::now();
            let cache_hit = self.adapter_cache.swap_on_pipeline(
                &mut self.pipeline,
                &mut self.active_adapters,
                &requested_keys,
                || load_qwen_image_2_adapter_stack(&adapter_slots, turbo),
            )?;
            self.lora_epoch = self.lora_epoch.wrapping_add(1);
            self.graph_cache.clear();
            tracing::info!(
                adapters = requested_keys.len(),
                turbo,
                cache_hit,
                swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                "Qwen-Image 2.1 hot-swapped runtime adapter stack on warm session (0 base weight reload)"
            );
        }
        Ok(())
    }
}

impl ModelSession for QwenImage2Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        self.engine.use_vmm_streaming()
    }

    fn handles_own_adapters(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.slots.clear();
        self.graph_cache.clear();
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] implementation for `_/qwen-image-2`.
#[derive(Debug, Clone)]
pub struct QwenImage2Plugin {
    noise_source: QwenImage2NoiseSource,
    use_graphs: bool,
}

impl Default for QwenImage2Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl QwenImage2Plugin {
    pub fn new() -> Self {
        Self {
            noise_source: QwenImage2NoiseSource::Xorshift64Star,
            use_graphs: true,
        }
    }

    pub fn with_noise_source(mut self, source: QwenImage2NoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    fn sample_noise_f32(&self, seed: u64, count: usize) -> Vec<f32> {
        match self.noise_source {
            QwenImage2NoiseSource::Xorshift64Star => {
                Noise::xorshift64star(seed ^ QWEN2_SEED_SALT).randn_f32(count)
            }
            QwenImage2NoiseSource::SplitMix64 => {
                Noise::splitmix64(seed ^ QWEN2_SEED_SALT).randn_f32(count)
            }
            QwenImage2NoiseSource::TorchCpu => Noise::torch_cpu(seed).randn_f32(count),
        }
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedQwenImage2Request,
    ) -> Result<ModelOutput> {
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }

        // Hot-swap Fun Acc PDD, Restore LoRA, composed views, and caller LoRAs in O(1).
        let (cfg, dit_dominant_lane, vae_scale, has_pdd, pdd_sigmas, lora_epoch, instance_id) = {
            let weights = ctx.weights().clone();
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<QwenImage2Session>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not a QwenImage2Session".into())
                })?;
            sess.sync_adapters(&weights, req.turbo)?;
            let pdd_plan = sess.pipeline.adapters().pdd_plan();
            (
                sess.pipeline.config().clone(),
                sess.pipeline.dominant_lane(),
                sess.pipeline
                    .vae()
                    .map(|v| v.config.spatial_scale_factor())
                    .unwrap_or(QWEN2_VAE_SCALE_FACTOR),
                pdd_plan.is_some(),
                pdd_plan.map(|p| p.sigmas.clone()),
                sess.lora_epoch,
                sess.instance_id,
            )
        };

        // Fail loudly BEFORE decoding/encoding any media if `turbo: true` lacks a PDD adapter.
        if req.turbo && !has_pdd {
            return Err(ModelError::InvalidInput(
                "Qwen-Image 2.1 `turbo: true` requires a bound Fun Acc PDD turbo adapter (`turbo_lora`), but none is loaded; bind `turbo_lora` or set `turbo: false` to run the 40-step base model".into(),
            ));
        }

        let align = vae_scale.max(QWEN2_SIZE_MULTIPLE.min(vae_scale * 2));

        // 1. Decode staged RGBA reference images & resolve target canvas dimensions.
        let mut ref_decoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(req.references.len());
        let mut bound_refs: Vec<BoundReferenceRecord> = Vec::with_capacity(req.references.len());
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgba, digest) = decode_staged_image_rgba(&r.media)?;
            ref_decoded.push((w, h, rgba));
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: if req.has_edit_target && idx == 0 {
                    "edit".to_owned()
                } else {
                    "reference".to_owned()
                },
            });
        }

        let edit_src_raw_dims = ref_decoded.first().map(|(w, h, _)| (*w, *h));
        let (eff_w, eff_h) = req.resolve_effective_dimensions(edit_src_raw_dims)?;
        if !eff_w.is_multiple_of(align) || !eff_h.is_multiple_of(align) {
            return Err(ModelError::InvalidInput(format!(
                "Qwen-Image 2.1 dimensions ({eff_w}x{eff_h}) must be multiples of {align}"
            )));
        }

        let mut ref_sources: Vec<SourceImage> = Vec::with_capacity(ref_decoded.len());
        let mut ref_rgb_for_llm: Vec<TextEncodeRefMedia> = Vec::with_capacity(ref_decoded.len());
        let mut raw_edit_source: Option<SourceImage> = None;
        let mut outpaint_mask: Option<Vec<u8>> = None;

        for (idx, (w, h, rgba)) in ref_decoded.into_iter().enumerate() {
            let is_primary_edit =
                idx == 0 && !req.upscale && (req.has_edit_target || req.edit_frame.is_some());
            if is_primary_edit && let Some(effective_frame) = req.edit_frame {
                let needs_framing = !effective_frame.is_identity()
                    || aspect_ratio_mismatches(w, h, eff_w, eff_h);
                if needs_framing {
                    let rgb_over_white = composite_rgba8_over_white(&rgba);
                    let prepared_full = prepare_edit_frame(
                        &rgb_over_white,
                        w,
                        h,
                        &effective_frame,
                        eff_w,
                        eff_h,
                    )
                    .map_err(ModelError::InvalidInput)?;
                    outpaint_mask = prepared_full.mask_gray;
                    let full_rgba = prepare_edit_frame_rgba8(
                        &rgba,
                        w,
                        h,
                        &effective_frame,
                        eff_w,
                        eff_h,
                    )
                    .map_err(ModelError::InvalidInput)?;
                    if req.has_edit_target
                        && outpaint_paste_allowed(
                            outpaint_mask.as_deref(),
                            &effective_frame,
                            w,
                            h,
                            eff_w,
                            eff_h,
                        )
                    {
                        raw_edit_source = Some(
                            SourceImage::rgba8(eff_w as usize, eff_h as usize, full_rgba.clone())
                                .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
                        );
                    }
                    let (ref_w, ref_h) =
                        req.resolve_reference_encode_dimensions(idx, w, h, eff_w, eff_h)?;
                    let (vlm_rgb, vae_rgba) = if (ref_w, ref_h) == (eff_w, eff_h) {
                        (prepared_full.rgb, full_rgba)
                    } else {
                        let prepared_ref = prepare_edit_frame(
                            &rgb_over_white,
                            w,
                            h,
                            &effective_frame,
                            ref_w,
                            ref_h,
                        )
                        .map_err(ModelError::InvalidInput)?;
                        let ref_rgba = prepare_edit_frame_rgba8(
                            &rgba,
                            w,
                            h,
                            &effective_frame,
                            ref_w,
                            ref_h,
                        )
                        .map_err(ModelError::InvalidInput)?;
                        (prepared_ref.rgb, ref_rgba)
                    };
                    ref_rgb_for_llm.push(TextEncodeRefMedia::Image(TextEncodeRgbImage::validated(
                        ref_w, ref_h, vlm_rgb,
                    )?));
                    ref_sources.push(
                        SourceImage::rgba8(ref_w as usize, ref_h as usize, vae_rgba)
                            .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
                    );
                    continue;
                }
            }
            let (target_w, target_h) =
                req.resolve_reference_encode_dimensions(idx, w, h, eff_w, eff_h)?;
            let (resized_rgba, resized_rgb) =
                resize_rgba8_and_rgb8(&rgba, w, h, target_w, target_h)?;
            ref_rgb_for_llm.push(TextEncodeRefMedia::Image(TextEncodeRgbImage::validated(
                target_w,
                target_h,
                resized_rgb,
            )?));
            ref_sources.push(
                SourceImage::rgba8(target_w as usize, target_h as usize, resized_rgba)
                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
            );
        }

        // 2. Encode the prompt via Qwen3-VL `qwen_image_2` mode (`pre_final_norm = true`,
        //    `return_image_pad_mask = true`).
        let effective_prompt = req.effective_prompt();
        let expected_ctx_dim = cfg.context_in_dim as usize;
        let text_out = ctx
            .text_encoder()
            .encode(&qwen_image_2_text_encode_request(
                &effective_prompt,
                ref_rgb_for_llm,
                0,
                Some(expected_ctx_dim),
            ))?;
        if text_out.shape.len() != 2
            || text_out.shape[0] == 0
            || text_out.shape[1] != expected_ctx_dim
        {
            return Err(ModelError::TextEncoder(format!(
                "Qwen-Image 2.1 Qwen3-VL hidden states shape {:?} != expected [S>0, {expected_ctx_dim}]",
                text_out.shape
            )));
        }
        let text_seq_len = text_out.shape[0];
        let text_bf16 = text_out.to_bf16_bytes();
        let image_pad_mask = text_out.image_pad_mask.clone();
        let attn_mask_bool = normalize_qwen2_attention_mask(text_out.attention_mask.as_deref());
        if ctx.tap_enabled() {
            let tf32 = text_out.to_f32_vec();
            ctx.tap_f32(
                "text.hidden",
                None,
                vec![text_seq_len, expected_ctx_dim],
                &tf32,
            );
        }

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let engine = Arc::clone(ctx.engine());
        let quant_policy = ctx.quant_policy().clone();
        let dit_lane = quant_policy.resolve_lane("", dit_dominant_lane, engine.arch());
        let mut attn_policy = AttentionPolicy::from_table_for_lane(
            ModelWorkload::ImageDit,
            ctx.profile(),
            engine.arch(),
            dit_lane,
        );
        if let Some(backend) = ctx.attention_backend() {
            attn_policy = attn_policy.with_validated_backend(backend, engine.arch())?;
        }
        let attn_policy_hash = hash_attention_policy(&attn_policy);

        // 3. Encode optional reference images via `QwenImage21Vae` with VRAM guard + exact halo
        //    row-strip OOM fallback.
        let (ref_grids, ref_latents_bf16) = if !ref_sources.is_empty() {
            let refs: Vec<&SourceImage> = ref_sources.iter().collect();
            let max_ref_w = ref_sources.iter().map(|s| s.width as u32).max().unwrap_or(0);
            let max_ref_h = ref_sources.iter().map(|s| s.height as u32).max().unwrap_or(0);
            let needed = QwenImage21Vae::estimate_untiled_encode_vram_bytes(max_ref_w, max_ref_h);
            let (grids, bytes) =
                run_qwen2_vae_with_oom_retry(ctx, &engine, "encode", needed, |sess, strip| {
                    sess.pipeline
                        .encode_reference_images_with_strip_cfg(&refs, strip)
                })?;
            (grids, Some(bytes))
        } else {
            (Vec::new(), None)
        };

        let h_lat = (eff_h / vae_scale) as usize;
        let w_lat = (eff_w / vae_scale) as usize;
        let img_tokens = h_lat * w_lat;
        let in_c = cfg.packed_in_channels() as usize;

        let sigmas = match pdd_sigmas {
            Some(s) => s,
            None => build_qwen2_schedule(
                &QwenImage2SchedulerConfig::base_21(),
                req.steps.max(1),
                img_tokens,
            ),
        };
        let actual_steps = sigmas.len().saturating_sub(1).max(1);
        engine.set_planned_denoise_steps(Some(actual_steps));

        // Track structural GraphKey on `QwenImage2Session::graph_cache`.
        let regime_tag = if has_pdd {
            "qwen2_pdd_turbo"
        } else {
            "qwen2_base"
        };
        let mut key_builder = GraphKey::builder(0, 0)
            .model_instance_id(instance_id)
            .regime(&ExecutionRegime::new(regime_tag))
            .lora_epoch(lora_epoch)
            .attention_policy_hash(attn_policy_hash);
        if let Ok(sig) = TensorSig::from_contiguous(&[1, eff_h as usize, eff_w as usize], DType::Bf16, 0) {
            key_builder = key_builder.push_io_sig(sig);
        }
        let graph_key = key_builder.build();
        if let Some(sess) = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<QwenImage2Session>())
        {
            let _ = sess
                .graph_owner
                .get_or_capture(graph_key, |_| Ok(((), ())), |_, _| Ok(()));
        }

        let num_images = req.num_images.max(1);
        let media_format = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };
        let cancel_arc = Arc::clone(ctx.cancellation());
        let yield_gate_arc = ctx.yield_gate().cloned();
        let tap_enabled = ctx.tap_enabled();
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;

        for img_idx in 0..num_images {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let noise_f32 = self.sample_noise_f32(img_seed, img_tokens * in_c);
            let latents_bf16: Vec<u8> = noise_f32
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();

            let opts = Qwen2DenoiseOptions {
                reference_latents_bf16: ref_latents_bf16.as_deref(),
                reference_grids: &ref_grids,
                image_pad_mask: image_pad_mask.as_deref(),
                encoder_hidden_states_mask: attn_mask_bool.as_deref(),
                ..Qwen2DenoiseOptions::default()
            };

            let mut v0_captured: Option<(Vec<f32>, usize, usize)> = None;
            let mut lat_captured: Option<(Vec<f32>, usize, usize)> = None;
            let mut tap_v0_fn = |v: Vec<f32>, tokens: usize, ch: usize| {
                v0_captured = Some((v, tokens, ch));
            };
            let mut tap_lat_fn = |lat: Vec<f32>, tokens: usize, ch: usize| {
                lat_captured = Some((lat, tokens, ch));
            };
            ctx.set_stage("denoising");
            let (denoised_latents, _step_ms, telemetry, _kv_spec) = {
                let mut hooks = Qwen2DenoiseHooks {
                    yield_gate: yield_gate_arc.as_ref(),
                    cancel_flag: Some(cancel_arc.as_ref()),
                    on_step0_velocity: tap_enabled
                        .then_some(&mut tap_v0_fn as &mut dyn FnMut(Vec<f32>, usize, usize)),
                    on_final_latents: tap_enabled
                        .then_some(&mut tap_lat_fn as &mut dyn FnMut(Vec<f32>, usize, usize)),
                };
                let (_, sess_opt, sink) = ctx.run_parts_mut();
                let sess = sess_opt
                    .and_then(|s| s.as_any_mut().downcast_mut::<QwenImage2Session>())
                    .expect("QwenImage2Session attached");
                let mut cbs = ProgressCallbacks {
                    cancel: Arc::clone(&cancel_arc),
                    sink,
                };
                sess.pipeline.denoise_with_options_and_hooks(
                    &latents_bf16,
                    &text_bf16,
                    eff_w,
                    eff_h,
                    text_seq_len,
                    &sigmas,
                    quant_policy.clone(),
                    attn_policy.clone(),
                    &opts,
                    &mut hooks,
                    &mut cbs,
                )?
            };
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            peak_vram_bytes = peak_vram_bytes.max(telemetry.scratch_high_water_bytes as u64);
            if let Some((used, _)) = engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }
            if let Some((v0, tokens, ch)) = v0_captured {
                ctx.tap_f32("v.step0", Some(0), vec![tokens, ch], &v0);
            }
            if let Some((lf, tokens, ch)) = lat_captured {
                ctx.tap_f32("latent.final", None, vec![tokens, ch], &lf);
            }

            // 4. Decode latents via `QwenImage21Vae` with VRAM guard + halo row-strip OOM fallback.
            ctx.set_stage("decoding");
            let needed_decode_bytes =
                QwenImage21Vae::estimate_untiled_decode_vram_bytes(eff_w, eff_h);
            let (decoded, _raw_f32) = run_qwen2_vae_with_oom_retry(
                ctx,
                &engine,
                "decode",
                needed_decode_bytes,
                |sess, strip| sess.pipeline.decode_latents(&denoised_latents, eff_w, eff_h, strip),
            )?;

            let out_w = decoded.width;
            let out_h = decoded.height;
            let mut rgba = decoded.into_rgba8();
            let keep_src = if req.has_edit_target && !req.upscale {
                raw_edit_source.as_ref()
            } else {
                None
            };
            if let Some(mask) = outpaint_mask.as_deref()
                && let Some(src) = keep_src
            {
                let cfg_keep = KeepUnchangedConfig::default();
                let (preserved, _kept) = preserve_unchanged_rgba8_masked(
                    src,
                    Some(mask),
                    rgba,
                    out_w as usize,
                    out_h as usize,
                    &cfg_keep,
                )
                .map_err(|e| {
                    ModelError::Execution(format!("qwen-image-2 edit pixel preservation failed: {e}"))
                })?;
                rgba = preserved;
            }

            if ctx.tap_enabled() {
                let img_f32: Vec<f32> = rgba.iter().map(|&b| f32::from(b) / 255.0).collect();
                ctx.tap_f32(
                    "image",
                    None,
                    vec![out_h as usize, out_w as usize, 4],
                    &img_f32,
                );
                let mut rgb8 = Vec::with_capacity((out_w as usize) * (out_h as usize) * 3);
                for px in rgba.as_chunks::<4>().0 {
                    rgb8.extend_from_slice(&px[..3]);
                }
                ctx.tap_recorder_mut().set_decoded_rgb(rgb8);
            }

            let encoded = encode_image_rgba(&rgba, out_w, out_h, media_format)
                .map_err(|e| ModelError::Execution(format!("image encode failed: {e}")))?;
            ctx.progress((img_idx as usize) + 1, num_images as usize);

            let artifact = ctx.emit_image(
                encoded,
                req.output_format,
                out_w,
                out_h,
                Some(img_seed),
                Some(effective_prompt.clone()),
            )?;
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = effective_prompt;
        meta_mut.width = eff_w;
        meta_mut.height = eff_h;
        meta_mut.steps = actual_steps;
        meta_mut.guidance_scale = 1.0;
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

impl ModelPlugin for QwenImage2Plugin {
    type Inputs = QwenImage2GenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &QWEN_IMAGE_2_SPEC
    }

    fn manages_own_adapters(&self) -> bool {
        true
    }

    /// Base-only warm session key (primary DiT + VAE), intentionally excluding `turbo_lora`,
    /// `restore_lora`, user LoRAs, and `turbo` so toggling `turbo: false <-> true` hot-swaps
    /// `Qwen2AdapterStack` in place without reloading the 297-tensor DiT (`54bf79feb5` #4296).
    fn warm_session_key(
        &self,
        _prepared: &PreparedInvocation,
        weights: &WeightSlots,
        _profile: InferenceProfile,
    ) -> Option<WarmSessionKeySpec> {
        let primary_ck = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
            .or_else(|| weights.checkpoint("primary"))?;
        let vae_ck = weights
            .checkpoint("vae")
            .filter(|ck| ck.header().component("vae").is_some())
            .or_else(|| {
                primary_ck
                    .header()
                    .component("vae")
                    .is_some()
                    .then_some(primary_ck)
            })
            .or_else(|| weights.checkpoint("vae"));
        let mut spec = WarmSessionKeySpec::new().with_primary_sha(primary_ck.id().sha256.clone());
        if let Some(vae) = vae_ck {
            spec = spec.with_vae_tag(vae.id().sha256.clone());
        }
        Some(spec)
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        #[cfg(feature = "cuda")]
        {
            let active_dit = weights.checkpoint("transformer").ok_or_else(|| {
                ModelError::Weights(
                    "Qwen-Image 2.1 requires `transformer` checkpoint slot".into(),
                )
            })?;
            let vae_source = weights
                .checkpoint("vae")
                .filter(|ck| ck.header().component("vae").is_some())
                .or_else(|| {
                    active_dit
                        .header()
                        .component("vae")
                        .is_some()
                        .then_some(active_dit)
                })
                .ok_or_else(|| {
                    ModelError::Weights(
                        "Qwen-Image 2.1 checkpoint is missing required `vae` component and no companion VAE binding was provided"
                            .into(),
                    )
                })?;

            let dit_comp = active_dit
                .component("transformer")
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let dit_cfg = QwenImage2Config::from_component(dit_comp)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let quant_policy = weights
                .resource::<QuantPolicy>("quant_policy")
                .map(|q| (*q).clone())
                .unwrap_or_else(QuantPolicy::auto);
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(active_dit),
                "transformer",
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let dit_weights = QwenImage2Weights::load(&dit_cfg, &dit_loader)?;

            let vae_comp = vae_source
                .component("vae")
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
                .unwrap_or_else(|_| QwenImage21VaeConfig::qwen_image_21());
            let vae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(vae_source),
                "vae",
                QuantPolicy::force_bf16(),
            )?;
            let vae = Arc::new(
                QwenImage21Vae::load(vae_cfg, &vae_loader)
                    .map_err(|e| ModelError::Weights(format!("Qwen-Image 2.1 VAE load failed: {e}")))?,
            );

            let pipeline = QwenImage2Pipeline::new(Arc::clone(&engine), dit_weights, self.use_graphs)
                .with_vae(vae)
                .with_adapters(Qwen2AdapterStack::default());

            Ok(Box::new(QwenImage2Session::from_pipeline(
                engine,
                pipeline,
                Some(Arc::clone(active_dit)),
                active_dit.id().sha256.clone(),
            )))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, weights);
            Err(ModelError::Execution(
                "Qwen-Image 2.1 live checkpoint loading requires a CUDA build (`--features cuda`)"
                    .into(),
            ))
        }
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let normalized_payload = if payload.is_null() {
            json!({})
        } else {
            payload
        };
        let ep_name = match entrypoint {
            "" | "generate" => "generate",
            "generate_turbo" => "generate_turbo",
            "image" => "image",
            "upscale" => "upscale",
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}`",
                    QWEN_IMAGE_2_SPEC.id
                )));
            }
        };
        if let Some(obj) = normalized_payload.as_object()
            && obj.contains_key("keep_unchanged")
        {
            return Err(ModelError::Schema(SchemaError::RetiredField {
                entrypoint: ep_name,
                field: "keep_unchanged".to_owned(),
                reason: QWEN2_RETIRED_KEEP_UNCHANGED_MSG.to_owned(),
            }));
        }

        let explicit_mp_present = normalized_payload
            .as_object()
            .and_then(|o| o.get("megapixels"))
            .is_some_and(|v| !v.is_null());

        let req = match ep_name {
            "generate" => {
                let inputs = QwenImage2GenerateInputs::from_wire_value(normalized_payload)?;
                consume_generate_inputs(inputs, explicit_mp_present, meta)?
            }
            "generate_turbo" => {
                let inputs = QwenImage2GenerateTurboInputs::from_wire_value(normalized_payload)?;
                consume_generate_turbo_inputs(inputs, explicit_mp_present, meta)?
            }
            "image" => {
                let inputs = QwenImage2ImageInputs::from_wire_value(normalized_payload)?;
                consume_image_inputs(inputs, explicit_mp_present, meta)?
            }
            "upscale" => {
                let inputs = QwenImage2UpscaleInputs::from_wire_value(normalized_payload)?;
                consume_upscale_inputs(inputs, meta)?
            }
            _ => unreachable!(),
        };

        // Plan memory using Qwen-Image 2.1's actual resolved dimensions, per-picture reference
        // tokens, and estimated prompt tokens.
        let mut ref_tokens = 0u32;
        for (idx, _r) in req.references.iter().enumerate() {
            let (tw, th) = if idx == 0
                && (req.upscale || req.has_edit_target || req.edit_frame.is_some())
            {
                if u64::from(req.width).saturating_mul(u64::from(req.height)) <= QWEN2_MAX_PIXELS {
                    (req.width, req.height)
                } else {
                    resolve_qwen_image_2_size(req.width, req.height, 16.0)
                        .unwrap_or((req.width, req.height))
                }
            } else {
                (1024, 1024)
            };
            let pic_tokens = (tw / QWEN2_VAE_SCALE_FACTOR)
                .max(1)
                .saturating_mul((th / QWEN2_VAE_SCALE_FACTOR).max(1));
            ref_tokens = ref_tokens.saturating_add(pic_tokens);
        }
        let effective_prompt = req.effective_prompt();
        let geometry = DenoiseGeometry::image(req.width, req.height)
            .with_text_tokens(estimate_qwen2_text_tokens(&effective_prompt))
            .with_reference_tokens(ref_tokens);

        let text_pre_encode = if req.references.is_empty() {
            Some(qwen_image_2_text_encode_request(
                effective_prompt,
                Vec::new(),
                0,
                None,
            ))
        } else {
            None
        };

        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(req.width));
        features.insert("height".into(), Value::from(req.height));
        features.insert("steps".into(), Value::from(req.steps));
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
        if req.has_edit_target && req.edit_frame.is_some_and(|f| f.has_outpaint()) {
            features.insert("edit_preserve".into(), Value::from(true));
        }
        if req.transparent {
            features.insert("transparent".into(), Value::from(true));
        }

        let adjustments = req.adjustments.clone();
        let turbo = req.turbo;
        Ok(PreparedInvocation {
            entrypoint: req.entrypoint.clone(),
            request: Box::new(req),
            features,
            geometry: Some(geometry),
            adjustments,
            text_pre_encode,
            turbo,
            variant_override: None,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedQwenImage2Request>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "QwenImage2Plugin received mismatched prepared request".into(),
                )
            })?;
        req.resolve_staged(staged)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedQwenImage2Request>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "QwenImage2Plugin received mismatched prepared request".into(),
                )
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req = consume_generate_inputs(inputs, false, &meta)?;
        req.resolve_staged(ctx.staged_inputs())?;
        self.execute_normalized(ctx, req)
    }
}

#[cfg(test)]
mod plugin_tests {
    use super::*;

    #[test]
    fn qwen_image_2_plugin_prepare_enforces_contracts_and_label_renumbering() {
        let plugin = QwenImage2Plugin::new();
        let meta = PrepareMeta {
            application: "qwen_image_2:app".into(),
            variant_name: "qwen-image-2.1".into(),
            block_count: 32,
            residency_mode: Some(json!("vmm")),
            single_image_output: false,
        };

        // 1. Default `generate`: 4 MP (2048x2048), 40 steps, `qwen_image_2` pre_encode.
        let prep = plugin
            .prepare("generate", json!({"prompt": "editorial fashion photo"}), &meta)
            .expect("prepare generate");
        assert!(!prep.turbo);
        assert_eq!(prep.features["width"], json!(2048));
        assert_eq!(prep.features["height"], json!(2048));
        assert_eq!(prep.features["steps"], json!(40));
        let te = prep.text_pre_encode.expect("text-only pre_encode");
        assert_eq!(te.qwen3vl_mode.as_deref(), Some("qwen_image_2"));
        assert!(te.pre_final_norm);
        assert!(te.return_image_pad_mask);

        // 2. Retired `keep_unchanged` fails loudly even when false or null.
        for v in [json!(true), json!(false), Value::Null] {
            let err = plugin
                .prepare("generate", json!({"prompt": "hi", "keep_unchanged": v}), &meta)
                .unwrap_err();
            assert!(err.to_string().contains("keep_unchanged"));
        }

        // 3. Top-level `image` rejected on non-upscale entrypoints.
        assert!(
            plugin
                .prepare("generate", json!({"prompt": "hi", "image": {"asset": "x"}}), &meta)
                .is_err()
        );

        // 4. `transparent: true` wraps prompt verbatim.
        let prep_tr = plugin
            .prepare(
                "generate_turbo",
                json!({"prompt": "floating glass orb", "transparent": true}),
                &meta,
            )
            .expect("prepare generate_turbo transparent");
        assert!(prep_tr.turbo);
        assert_eq!(prep_tr.features["steps"], json!(4));
        assert_eq!(prep_tr.features["transparent"], json!(true));
        let te_tr = prep_tr.text_pre_encode.expect("transparent pre_encode");
        assert!(te_tr.prompt.starts_with(QWEN2_TRANSPARENT_PROMPT_PREFIX));
        assert!(te_tr.prompt.ends_with(QWEN2_TRANSPARENT_PROMPT_SUFFIX.trim_start()));

        // 5. Reference dimension snapping matches Diffusers `1500x2000 -> 896x1184`.
        assert_eq!(
            calculate_qwen2_reference_dimensions(1500, 2000).unwrap(),
            (896, 1184)
        );

        // 6. Promoted edit label renumbering swaps `<image1>` <-> `<image2>` cleanly.
        assert_eq!(
            renumber_qwen_image_2_promoted_edit_labels("add <image1> onto <image2>", 1, 2),
            "add <image2> onto <image1>"
        );
        assert_eq!(
            renumber_qwen_image_2_promoted_edit_labels("Keep Picture 1's hat on Picture 2", 1, 2),
            "Keep Picture 2's hat on Picture 1"
        );
        // 7. Default seed is deterministic `42` (not clock-based).
        assert_eq!(prep.features["seed"], json!(42));
        assert_eq!(prep_tr.features["seed"], json!(42));
    }

    #[test]
    fn qwen2_warm_key_stable_across_turbo_toggle_rng_progress_and_oom_preserved() {
        use strassen_model::RecordingProgressSink;
        use tensorfs::format::{ClassRef, Component, Config, Header, Metadata};
        use tensorfs::store::Store;

        let plugin = QwenImage2Plugin::new();
        assert_eq!(
            plugin.sample_noise_f32(42, 32),
            strassen::noise::legacy_xorshift64star_gaussian_f32(42 ^ QWEN2_SEED_SALT, 32),
        );

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let mk = |name: &str, cls: &str| {
            let comp = Component {
                name: name.into(), class: ClassRef::new("qwen2", "1", cls),
                config: Config::default(), tensors: Vec::new(), assets: BTreeMap::new(), ..Default::default()
            };
            let r = store.put_bytes(&Header::new(Vec::new(), None, vec![comp], Metadata::new()).unwrap().to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&r.sha256).unwrap())
        };
        let (dit_ck, vae_ck) = (mk("transformer", "Dit"), mk("vae", "Vae"));
        let meta = PrepareMeta::default();
        let p_base = plugin.prepare("generate", json!({"prompt": "fox", "turbo": false}), &meta).unwrap();
        let p_turbo = plugin.prepare("generate", json!({"prompt": "fox", "turbo": true}), &meta).unwrap();

        let mut w_base = WeightSlots::new();
        w_base.insert_checkpoint("transformer", Arc::clone(&dit_ck), Some("transformer".into()));
        w_base.insert_checkpoint("vae", Arc::clone(&vae_ck), Some("vae".into()));
        let mut w_turbo = w_base.clone();
        w_turbo.insert_checkpoint("turbo_lora", mk("transformer", "Pdd"), None);
        w_turbo.insert_checkpoint("restore_lora", mk("transformer", "Restore"), None);

        let k_base = plugin.warm_session_key(&p_base, &w_base, InferenceProfile::Quality).unwrap();
        let k_turbo = plugin.warm_session_key(&p_turbo, &w_turbo, InferenceProfile::Quality).unwrap();
        assert_eq!(k_base, k_turbo, "warm_session_key must exclude turbo/adapters");
        assert_eq!(k_base.primary_sha.as_deref(), Some(dit_ck.id().sha256.as_str()));
        assert_eq!(k_base.vae_tag.as_deref(), Some(vae_ck.id().sha256.as_str()));

        let mut sink = RecordingProgressSink::default();
        let mut cbs = ProgressCallbacks { cancel: Arc::new(AtomicBool::new(false)), sink: &mut sink };
        cbs.on_progress(1, 4, 0.95);
        cbs.on_progress(2, 4, 0.70);
        assert_eq!(sink.progress_events, vec![(1, 4, Some(0.95)), (2, 4, Some(0.70))]);

        let oom = map_qwen2_vae_err("decode", QwenImage2Error::Executor(Error::OutOfMemory("oom".into())));
        assert!(matches!(oom, ModelError::Strassen(Error::OutOfMemory(_))));
    }
}
