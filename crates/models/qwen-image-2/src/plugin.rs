//! Thin [`ModelPlugin`] and warm [`ModelSession`] adapter for Qwen-Image 2.1 (`_/qwen-image-2`).
//!
//! Delegates all DiT planning, residency, streaming, OOM step-down, and CUDA Graph capture to
//! [`QwenImage2Pipeline`] (`strassen::author::Net` + `strassen::exec::CudaExecBackend` +
//! `OomStepDownRunner`), keeping zero hardcoded VRAM allowances, zero `StepGraph`, zero
//! `StreamedBlocks`, zero `#[cfg(feature = "cuda")]`, and explicit cold-boot stage attribution
//! (`"loading text encoder"` -> `"encoding prompt"` -> `"denoising"` -> `"decoding"`).

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cozy_model_catalog::models::qwen_image_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as QWEN_IMAGE_2_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::Value;
use strassen::adapter::{InferenceProfile, QuantPolicy, parse_lora_key};
use strassen::diffusion::f32_to_bf16_bits;
use strassen::engine::Engine;
use strassen::model::RunCallbacks;
use strassen::noise::Noise;
use strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::{DenoiseGeometry, Error};
use strassen_components::media::SourceImage;
use strassen_components::vae::qwen_image::{QwenImage21Vae, QwenImage21VaeConfig, RowStripConfig};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    prepare_edit_frame_rgba8, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{KeepUnchangedConfig, preserve_unchanged_rgba8_masked};
use strassen_media::fit::SizeRule;
use strassen_media::image::composite_rgba8_over_white;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8, resize_cover_crop_rgba8};
use strassen_model::media::decode_staged_image_rgba;
use strassen_model::output::{ImageTaps, emit_rgba8_image_with_taps};
use strassen_model::{
    ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, BoundReferenceRecord, ModelError,
    ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta, PreparedInvocation, Result,
    RunCtx, RunProgressSink, TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage,
    VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WarmSessionKeySpec, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::pdd::{
    FunAccPddOverlay, QWEN2_PDD_HEADS_KEY, Qwen2AdapterStack, load_composed_view_adapters,
    load_qwen2_lora_from_checkpoint,
};
use crate::runner::{Qwen2DenoiseHooks, Qwen2DenoiseOptions, QwenImage2Pipeline, default_hw_budget};
use crate::{
    QWEN2_DEFAULT_STEPS, QWEN2_FUN_ACC_SIGMAS, QWEN2_SIZE_MULTIPLE, QWEN2_VAE_SCALE_FACTOR,
    QwenImage2Error, QwenImage2SchedulerConfig, build_qwen2_schedule,
};

/// Maximum number of reference images supported by Qwen-Image 2.1.
pub const QWEN2_MAX_REFERENCES: usize = 10;

/// Maximum number of extra prompt references on `qwen-image-2/upscale`.
pub const QWEN2_UPSCALE_MAX_EXTRA_REFERENCES: usize = QWEN2_MAX_REFERENCES - 1;

/// Official Qwen-Image 2.1 transparency prompt prefix (`Qwen/Qwen-Image-2.1/README.md`).
pub const QWEN2_TRANSPARENT_PROMPT_PREFIX: &str = "This is an RGBA image with transparency. ";

/// Official Qwen-Image 2.1 transparency prompt suffix (`Qwen/Qwen-Image-2.1/README.md`).
pub const QWEN2_TRANSPARENT_PROMPT_SUFFIX: &str =
    " The image has alpha channel and the background is transparent.";

const QWEN2_MAX_PIXELS: u64 = 16 * 1024 * 1024;
const QWEN2_REFERENCE_TARGET_AREA: f64 = (1024 * 1024) as f64;
const QWEN2_REFERENCE_ALIGN: u32 = 32;

// ============================================================================
// Public Domain Helpers
// ============================================================================

/// Default step count for Qwen-Image 2.1 Base (`40`) or Fun Acc PDD Turbo (`4`).
pub fn default_steps(turbo: bool) -> usize {
    if turbo {
        QWEN2_FUN_ACC_SIGMAS.len().saturating_sub(1)
    } else {
        QWEN2_DEFAULT_STEPS
    }
}

/// Estimate Qwen-Image 2.1 Qwen3-VL text-token budget for scheduler planning.
pub fn estimate_qwen2_text_tokens(prompt: &str) -> u32 {
    let approx = prompt.len().div_ceil(3).saturating_add(64);
    (approx as u32).clamp(256, 8192)
}

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` on Qwen-Image 2.1's 32 px grid.
pub fn resolve_qwen_image_2_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    const MIN_SIDE: u32 = 64;
    const MAX_SIDE: u32 = 8192;
    const GRID: u32 = QWEN2_SIZE_MULTIPLE;
    const MIN_PIXELS: u64 = (MIN_SIDE as u64) * (MIN_SIDE as u64);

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
    let area =
        (target_megapixels * (1u64 << 20) as f64).clamp(MIN_PIXELS as f64, QWEN2_MAX_PIXELS as f64);
    let ratio = f64::from(aspect_w) / f64::from(aspect_h);
    let snap = |v: f64| -> u32 {
        let clamped = v.clamp(f64::from(MIN_SIDE), f64::from(MAX_SIDE));
        (((clamped / f64::from(GRID)).round() as u32) * GRID).clamp(MIN_SIDE, MAX_SIDE)
    };
    let mut w = snap((area * ratio).sqrt());
    let mut h = snap((area / ratio).sqrt());
    if u64::from(w) * u64::from(h) > QWEN2_MAX_PIXELS {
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
                if cand_area > QWEN2_MAX_PIXELS {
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
            while u64::from(w) * u64::from(h) > QWEN2_MAX_PIXELS {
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
/// `transparent == true`.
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
    if body.ends_with('.') || body.ends_with('!') || body.ends_with('?') {
        format!("{body}{QWEN2_TRANSPARENT_PROMPT_SUFFIX}")
    } else {
        format!("{body}.{QWEN2_TRANSPARENT_PROMPT_SUFFIX}")
    }
}

/// Build the canonical Qwen-Image 2.1 Qwen3-VL [`TextEncodeRequest`].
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
// Adapter Slot Extraction & O(1) Adapter Stack Cache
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
    slot_name.rsplit('.').next().unwrap_or(slot_name) == "turbo_lora"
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
        let has_pdd = tf
            .tensors
            .iter()
            .any(|t| t.key == "proj_out.heads" || t.key == QWEN2_PDD_HEADS_KEY)
            || tf.assets.contains_key("pdd_config.json")
            || tf.assets.contains_key("transformer/pdd_config.json");
        let kind = if has_pdd {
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
    out.sort_by(|a, b| a.slot_name.cmp(&b.slot_name).then_with(|| a.sha256.cmp(&b.sha256)));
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

struct Qwen2AdapterStackCache(
    strassen_model::AdapterStackCache<Vec<ActiveQwen2AdapterKey>, Qwen2AdapterStack>,
);

impl Qwen2AdapterStackCache {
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
        let requested = requested_key.to_vec();
        let cached = self.0.take(&requested);
        let hit = cached.is_some();
        let stack = match cached {
            Some(s) => s,
            None => load_fn()?,
        };
        let previous = pipeline.take_adapter_stack();
        pipeline
            .set_adapters(stack)
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let old_key = std::mem::replace(active_key, requested);
        if !old_key.is_empty() || !previous.is_empty() {
            self.0.stash(old_key, previous);
        }
        Ok(hit)
    }
}

// ============================================================================
// Prompt Reference Label Alignment Helpers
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
    let lower = inner[start..end].to_ascii_lowercase();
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
    let n = inner[digit_start..end].parse::<usize>().ok().filter(|&v| v >= 1)?;
    Some((digit_start, end, n))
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
                let at_word_end = d_end == bytes.len() || !bytes[d_end].is_ascii_alphanumeric();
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
        if let Some((_, _, n)) = parse_qwen2_angle_ref_parts(&prompt[after_open..close]) {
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
// Normalized Request & Input Decoding
// ============================================================================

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
    references: Vec<StagedMedia>,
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
            if self.upscale
                || self.edit_frame.is_some()
                || !aspect_ratio_mismatches(src_w, src_h, canvas_w, canvas_h)
            {
                return if u64::from(canvas_w).saturating_mul(u64::from(canvas_h)) <= QWEN2_MAX_PIXELS
                {
                    Ok((canvas_w, canvas_h))
                } else {
                    resolve_qwen_image_2_size(canvas_w, canvas_h, 16.0)
                        .map_err(ModelError::InvalidInput)
                };
            }
            let canvas_mp = (f64::from(canvas_w) * f64::from(canvas_h)) / ((1u64 << 20) as f64);
            return resolve_qwen_image_2_size(src_w, src_h, canvas_mp)
                .map_err(ModelError::InvalidInput);
        }
        Ok(calculate_qwen2_reference_dimensions(src_w, src_h)?)
    }

    fn resolve_staged(&mut self, staged: &StagedInputs) -> Result<()> {
        for (i, r) in self.references.iter_mut().enumerate() {
            r.resolve(&format!("reference_images[{i}]"), MediaKind::Image, staged)?;
        }
        Ok(())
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
    upscale: bool,
    upscale_image: Option<StagedMedia>,
    edit_frame: Option<cozy_model_catalog::shared::EditFrame>,
    transparent: bool,
}

fn normalize_qwen2(
    entrypoint: &str,
    fields: CommonQwen2Fields,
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
        upscale,
        upscale_image,
        edit_frame: edit_frame_raw,
        transparent,
    } = fields;

    strassen_model::geometry::validate_megapixels(megapixels)?;
    let (prompt_text, mut references, edit) =
        strassen_model::media::take_edit_references(prompt, "Qwen-Image 2.1", QWEN2_MAX_REFERENCES)?;
    let has_edit_ref = edit.is_some();
    let promoted_edit_from_index = edit.filter(|&i| i > 0);

    let mut upscale_source_prepended = false;
    if upscale && let Some(img) = upscale_image {
        if references.len() > QWEN2_UPSCALE_MAX_EXTRA_REFERENCES {
            return Err(ModelError::InvalidInput(format!(
                "qwen-image-2/upscale accepts at most {QWEN2_UPSCALE_MAX_EXTRA_REFERENCES} extra reference images in addition to `image` (got {} total)",
                references.len() + 1
            )));
        }
        references.insert(0, img);
        upscale_source_prepended = true;
    }

    let has_edit_target = !upscale && has_edit_ref;
    let edit_frame = strassen_model::geometry::validated_edit_frame(
        edit_frame_raw.map(|f| [f.x, f.y, f.w, f.h]),
    )?;
    let eff_turbo = entrypoint.contains("turbo") || turbo;
    let explicit_dimensions =
        explicit_w.is_some() || explicit_h.is_some() || aspect_ratio.is_some();

    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let (rw, rh) = strassen_model::geometry::aspect_pair_u32(aspect_ratio.as_ref());
    let target_mp = megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS);
    let (ar_w, ar_h) =
        resolve_qwen_image_2_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;

    let ((width, height), adjustments) = strassen_model::geometry::resolve_image_overrides(
        (explicit_w, explicit_h),
        (ar_w, ar_h),
        SizeRule::new(QWEN2_SIZE_MULTIPLE, 64, 4096),
    )?;
    let steps = strassen_model::prepare::positive_steps(raw_steps, default_steps(eff_turbo))?;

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
        seed: seed.unwrap_or(42),
        num_images: 1,
        turbo: eff_turbo,
        upscale,
        upscale_source_prepended,
        references,
        has_edit_target,
        promoted_edit_from_index,
        edit_frame,
        transparent,
        output_format: ImageFormat::Webp,
        adjustments,
    })
}

fn consume_generate_inputs(
    inputs: GenerateInput,
    width: Option<u32>,
    height: Option<u32>,
    explicit_mp_present: bool,
) -> Result<NormalizedQwenImage2Request> {
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        transparent,
    } = inputs.into_fields();
    normalize_qwen2(
        "generate",
        CommonQwen2Fields {
            prompt,
            aspect_ratio,
            megapixels: explicit_mp_present.then_some(megapixels),
            width,
            height,
            seed,
            steps: None,
            turbo: false,
            upscale: false,
            upscale_image: None,
            edit_frame,
            transparent,
        },
    )
}

fn consume_generate_turbo_inputs(
    inputs: GenerateTurboInput,
    steps: Option<i64>,
    explicit_mp_present: bool,
) -> Result<NormalizedQwenImage2Request> {
    let GenerateTurboInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        transparent,
    } = inputs.into_fields();
    normalize_qwen2(
        "generate_turbo",
        CommonQwen2Fields {
            prompt,
            aspect_ratio,
            megapixels: explicit_mp_present.then_some(megapixels),
            width: None,
            height: None,
            seed,
            steps,
            turbo: true,
            upscale: false,
            upscale_image: None,
            edit_frame,
            transparent,
        },
    )
}

fn consume_image_inputs(
    inputs: ImageInput,
    explicit_mp_present: bool,
) -> Result<NormalizedQwenImage2Request> {
    let ImageInputFields {
        prompt,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        transparent,
    } = inputs.into_fields();
    normalize_qwen2(
        "image",
        CommonQwen2Fields {
            prompt,
            aspect_ratio,
            megapixels: explicit_mp_present.then_some(megapixels),
            width: None,
            height: None,
            seed,
            steps: None,
            turbo,
            upscale: false,
            upscale_image: None,
            edit_frame,
            transparent,
        },
    )
}

fn consume_upscale_inputs(inputs: UpscaleInput) -> Result<NormalizedQwenImage2Request> {
    let UpscaleInputFields {
        image,
        prompt,
        megapixels,
        seed,
    } = inputs.into_fields();
    normalize_qwen2(
        "upscale",
        CommonQwen2Fields {
            prompt,
            aspect_ratio: None,
            megapixels: Some(megapixels),
            width: None,
            height: None,
            seed,
            steps: None,
            turbo: true,
            upscale: true,
            upscale_image: Some(image),
            edit_frame: None,
            transparent: false,
        },
    )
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

fn map_qwen2_vae_err(stage: &str, err: QwenImage2Error) -> ModelError {
    match err {
        QwenImage2Error::Executor(Error::Cancelled) => ModelError::Cancelled,
        QwenImage2Error::Executor(Error::OutOfMemory(msg)) => {
            ModelError::Strassen(Error::OutOfMemory(format!("Qwen-Image 2.1 VAE {stage}: {msg}")))
        }
        other => ModelError::Execution(format!("Qwen-Image 2.1 VAE {stage}: {other}")),
    }
}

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
// Warm `ModelSession` + Thin `ModelPlugin`
// ============================================================================

/// Warm GPU/CPU session for Qwen-Image 2.1 (`_/qwen-image-2`).
///
/// Persists compiled `PlanLadder`s, `CudaExecBackend` pinned weights & captured CUDA Graphs,
/// step-invariant prefix KV states, and hot-swapped adapter stacks across warm invocations.
/// Field order is safety-critical: `pipeline` drops BEFORE `engine`.
pub struct QwenImage2Session {
    pipeline: QwenImage2Pipeline,
    primary_checkpoint: Option<Arc<Checkpoint>>,
    primary_sha256: String,
    active_adapters: Vec<ActiveQwen2AdapterKey>,
    adapter_cache: Qwen2AdapterStackCache,
    text_encoder_warmed: bool,
    engine: Arc<Engine>,
}

impl QwenImage2Session {
    pub fn from_pipeline(
        engine: Arc<Engine>,
        pipeline: QwenImage2Pipeline,
        primary_checkpoint: Option<Arc<Checkpoint>>,
        primary_sha256: impl Into<String>,
    ) -> Self {
        Self {
            pipeline,
            primary_checkpoint,
            primary_sha256: primary_sha256.into(),
            active_adapters: Vec::new(),
            adapter_cache: Qwen2AdapterStackCache(strassen_model::AdapterStackCache::new(4)),
            text_encoder_warmed: false,
            engine,
        }
    }

    fn sync_adapters(&mut self, weights: &WeightSlots, turbo: bool) -> Result<()> {
        let bound_slots_arc = weights.resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY);
        let bound_slots = bound_slots_arc.as_deref().map(Vec::as_slice).unwrap_or(&[]);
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
        true
    }

    fn handles_own_adapters(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.pipeline.drain_ephemeral();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Thin [`ModelPlugin`] for `_/qwen-image-2` delegating all execution to `strassen::author::Net` +
/// `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.
#[derive(Debug, Clone)]
pub struct QwenImage2Plugin {
    use_graphs: bool,
}

impl Default for QwenImage2Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl QwenImage2Plugin {
    pub fn new() -> Self {
        Self { use_graphs: true }
    }

    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    fn sample_noise_f32(seed: u64, count: usize) -> Vec<f32> {
        Noise::torch_cpu(seed).randn_f32(count)
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedQwenImage2Request,
    ) -> Result<ModelOutput> {
        strassen_model::require_exact_dense_policies(ctx, QWEN_IMAGE_2_SPEC.id)?;
        let engine = Arc::clone(ctx.engine());
        let usable_vram_hint = ctx
            .weights()
            .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
            .map(|v| *v);
        let vram_cap_hint = ctx
            .invoke_meta()
            .vram_cap_bytes
            .or_else(|| ctx.weights().resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).map(|v| *v));
        let hw_budget = default_hw_budget(&engine, usable_vram_hint, vram_cap_hint);

        let (cfg, vae_scale, has_pdd, pdd_sigmas, te_warmed) = {
            let weights = ctx.weights().clone();
            let sess = ctx.ensure_session::<QwenImage2Session>(self)?;
            sess.pipeline.set_hw_budget(hw_budget);
            sess.sync_adapters(&weights, req.turbo)?;
            let pdd_plan = sess.pipeline.adapters().pdd_plan();
            (
                sess.pipeline.config().clone(),
                sess.pipeline
                    .vae()
                    .map(|v| v.config.spatial_scale_factor())
                    .unwrap_or(QWEN2_VAE_SCALE_FACTOR),
                pdd_plan.is_some(),
                pdd_plan.map(|p| p.sigmas.clone()),
                sess.text_encoder_warmed,
            )
        };

        if req.turbo && !has_pdd {
            return Err(ModelError::InvalidInput(
                "Qwen-Image 2.1 `turbo: true` requires a bound Fun Acc PDD turbo adapter (`turbo_lora`), but none is loaded; bind `turbo_lora` or set `turbo: false` to run the 40-step base model"
                    .into(),
            ));
        }

        let align = vae_scale.max(QWEN2_SIZE_MULTIPLE.min(vae_scale * 2));

        // 1. Decode staged RGBA reference images & resolve target canvas dimensions.
        let mut ref_decoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(req.references.len());
        let mut bound_refs: Vec<BoundReferenceRecord> = Vec::with_capacity(req.references.len());
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgba, digest) = decode_staged_image_rgba(r)?;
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
                    let prepared_full =
                        prepare_edit_frame(&rgb_over_white, w, h, &effective_frame, eff_w, eff_h)
                            .map_err(ModelError::InvalidInput)?;
                    outpaint_mask = prepared_full.mask_gray;
                    let full_rgba =
                        prepare_edit_frame_rgba8(&rgba, w, h, &effective_frame, eff_w, eff_h)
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
                        let ref_rgba =
                            prepare_edit_frame_rgba8(&rgba, w, h, &effective_frame, ref_w, ref_h)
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

        // 2. Encode the prompt via Qwen3-VL with explicit `"loading text encoder"` / `"encoding prompt"`
        //    stage attribution BEFORE `"denoising"`.
        let effective_prompt = req.effective_prompt();
        let expected_ctx_dim = cfg.context_in_dim as usize;
        let te_req = qwen_image_2_text_encode_request(
            &effective_prompt,
            ref_rgb_for_llm,
            0,
            Some(expected_ctx_dim),
        );
        let (text_out, _) = {
            let mut saw_loading_te = false;
            let mut saw_encoding_prompt = false;
            let (te, sink) = ctx.text_encoder_and_sink_mut();
            if !te_warmed {
                sink.on_stage("loading text encoder");
                saw_loading_te = true;
            }
            let res = te.encode_with_tags_and_stage(&te_req, &mut |stage| {
                if stage.starts_with("loading text encoder") {
                    if saw_loading_te && stage == "loading text encoder" {
                        return;
                    }
                    saw_loading_te = true;
                }
                if stage == "encoding prompt" {
                    saw_encoding_prompt = true;
                }
                sink.on_stage(stage);
            })?;
            if !saw_encoding_prompt {
                sink.on_stage("encoding prompt");
            }
            res
        };
        if let Ok(sess) = ctx.session_as_mut::<QwenImage2Session>() {
            sess.text_encoder_warmed = true;
        }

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
            ctx.tap_f32("text.hidden", None, vec![text_seq_len, expected_ctx_dim], &tf32);
        }

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 3. Encode optional reference images via `QwenImage21Vae` using exact halo row-strips.
        let (ref_grids, ref_latents_bf16) = if !ref_sources.is_empty() {
            let refs: Vec<&SourceImage> = ref_sources.iter().collect();
            let strip_cfg = RowStripConfig::default();
            let sess = ctx.session_as_mut::<QwenImage2Session>()?;
            let (grids, bytes) = sess
                .pipeline
                .encode_reference_images_with_strip_cfg(&refs, Some(&strip_cfg))
                .map_err(|e| map_qwen2_vae_err("encode", e))?;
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

        let num_images = req.num_images.max(1);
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
            let noise_f32 = Self::sample_noise_f32(img_seed, img_tokens * in_c);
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
            let (denoised_latents_f32, receipt) = {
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
                    &opts,
                    &mut hooks,
                    &mut cbs,
                )?
            };
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            peak_vram_bytes = peak_vram_bytes.max(receipt.planned_peak_vram_bytes);
            if let Some((used, _)) = engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }
            if let Some((v0, tokens, ch)) = v0_captured {
                ctx.tap_f32("v.step0", Some(0), vec![tokens, ch], &v0);
            }
            if let Some((lf, tokens, ch)) = lat_captured {
                ctx.tap_f32("latent.final", None, vec![tokens, ch], &lf);
            }

            // 4. Decode latents via `QwenImage21Vae` using exact halo row-strips.
            ctx.set_stage("decoding");
            let strip_cfg = RowStripConfig::default();
            let (decoded, _raw_f32) = {
                let sess = ctx.session_as_mut::<QwenImage2Session>()?;
                sess.pipeline
                    .decode_latents_f32(&denoised_latents_f32, eff_w, eff_h, Some(&strip_cfg))
                    .map_err(|e| map_qwen2_vae_err("decode", e))?
            };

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

            let artifact = emit_rgba8_image_with_taps(
                ctx,
                &rgba,
                out_w,
                out_h,
                req.output_format,
                Some(img_seed),
                Some(effective_prompt.clone()),
                false,
                ImageTaps::Every,
            )?;
            ctx.progress((img_idx as usize) + 1, num_images as usize);
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = effective_prompt;
        meta_mut.width = eff_w;
        meta_mut.height = eff_h;
        meta_mut.echo_input("steps", actual_steps);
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
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &QWEN_IMAGE_2_SPEC
    }

    fn manages_own_adapters(&self) -> bool {
        true
    }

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
        let active_dit = weights.checkpoint("transformer").ok_or_else(|| {
            ModelError::Weights("Qwen-Image 2.1 requires `transformer` checkpoint slot".into())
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

        let usable_hint = weights
            .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
            .map(|v| *v);
        let cap_hint = weights
            .resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY)
            .map(|v| *v);
        let hw_budget = default_hw_budget(&engine, usable_hint, cap_hint);

        let vae_comp = vae_source
            .component("vae")
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
            .unwrap_or_else(|_| QwenImage21VaeConfig::qwen_image_21());
        let vae_loader = strassen_model::open_component_loader(
            &engine,
            vae_source,
            "vae",
            QuantPolicy::force_bf16(),
        )?;
        let vae = Arc::new(
            QwenImage21Vae::load(vae_cfg, &vae_loader)
                .map_err(|e| ModelError::Weights(format!("Qwen-Image 2.1 VAE load failed: {e}")))?,
        );

        let pipeline = QwenImage2Pipeline::from_checkpoint(
            Arc::clone(&engine),
            Arc::clone(active_dit),
            self.use_graphs,
            hw_budget,
        )
        .map_err(|e| ModelError::Weights(e.to_string()))?
        .with_vae(vae);

        Ok(Box::new(QwenImage2Session::from_pipeline(
            engine,
            pipeline,
            Some(Arc::clone(active_dit)),
            active_dit.id().sha256.clone(),
        )))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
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
        let mut normalized_payload = self.normalize_request(ep_name, payload)?;
        let explicit_mp_present = !normalized_payload["megapixels"].is_null();

        let req = match ep_name {
            "generate" => {
                let width = strassen_model::prepare::take_wire_field(
                    &mut normalized_payload,
                    "generate",
                    "width",
                    &[],
                )?;
                let height = strassen_model::prepare::take_wire_field(
                    &mut normalized_payload,
                    "generate",
                    "height",
                    &[],
                )?;
                let inputs = GenerateInput::from_wire_value(normalized_payload)?;
                consume_generate_inputs(inputs, width, height, explicit_mp_present)?
            }
            "generate_turbo" => {
                let steps = strassen_model::prepare::take_wire_field(
                    &mut normalized_payload,
                    "generate_turbo",
                    "steps",
                    &[],
                )?;
                let inputs = GenerateTurboInput::from_wire_value(normalized_payload)?;
                consume_generate_turbo_inputs(inputs, steps, explicit_mp_present)?
            }
            "image" => {
                let inputs = ImageInput::from_wire_value(normalized_payload)?;
                consume_image_inputs(inputs, explicit_mp_present)?
            }
            "upscale" => {
                let inputs = UpscaleInput::from_wire_value(normalized_payload)?;
                consume_upscale_inputs(inputs)?
            }
            _ => unreachable!(),
        };

        let mut ref_tokens = 0u32;
        for (idx, _r) in req.references.iter().enumerate() {
            let (tw, th) =
                if idx == 0 && (req.upscale || req.has_edit_target || req.edit_frame.is_some()) {
                    if u64::from(req.width).saturating_mul(u64::from(req.height)) <= QWEN2_MAX_PIXELS
                    {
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
            features,
            geometry: Some(geometry),
            adjustments,
            text_pre_encode,
            turbo,
            ..PreparedInvocation::new(req.entrypoint.clone(), req)
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        prepared
            .request_mut::<NormalizedQwenImage2Request>()?
            .resolve_staged(staged)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        self.execute_normalized(ctx, prepared.into_request::<NormalizedQwenImage2Request>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let mut req = consume_generate_inputs(inputs, None, None, false)?;
        req.resolve_staged(ctx.staged_inputs())?;
        self.execute_normalized(ctx, req)
    }
}

#[cfg(test)]
mod plugin_tests {
    use serde_json::json;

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
            encode_only: false,
        };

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

        for v in [json!(true), json!(false), Value::Null] {
            let err = plugin
                .prepare("generate", json!({"prompt": "hi", "keep_unchanged": v}), &meta)
                .unwrap_err();
            assert!(err.to_string().contains("keep_unchanged"));
        }

        assert!(
            plugin
                .prepare("generate", json!({"prompt": "hi", "image": {"asset": "x"}}), &meta)
                .is_err()
        );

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

        assert_eq!(
            calculate_qwen2_reference_dimensions(1500, 2000).unwrap(),
            (896, 1184)
        );
        assert_eq!(
            renumber_qwen_image_2_promoted_edit_labels("add <image1> onto <image2>", 1, 2),
            "add <image2> onto <image1>"
        );
        assert_eq!(
            renumber_qwen_image_2_promoted_edit_labels("Keep Picture 1's hat on Picture 2", 1, 2),
            "Keep Picture 2's hat on Picture 1"
        );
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
            QwenImage2Plugin::sample_noise_f32(42, 32),
            Noise::torch_cpu(42).randn_f32(32),
        );

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let mk = |name: &str, cls: &str| {
            let comp = Component {
                name: name.into(),
                class: ClassRef::new("qwen2", "1", cls),
                config: Config::default(),
                tensors: Vec::new(),
                assets: BTreeMap::new(),
                ..Default::default()
            };
            let r = store
                .put_bytes(
                    &Header::new(Vec::new(), None, vec![comp], Metadata::new())
                        .unwrap()
                        .to_cbor()
                        .unwrap(),
                )
                .unwrap();
            Arc::new(store.checkpoint_by_digest(&r.sha256).unwrap())
        };
        let (dit_ck, vae_ck) = (mk("transformer", "Dit"), mk("vae", "Vae"));
        let meta = PrepareMeta::default();
        let p_base = plugin
            .prepare("image", json!({"prompt": "fox", "turbo": false}), &meta)
            .unwrap();
        let p_turbo = plugin
            .prepare("image", json!({"prompt": "fox", "turbo": true}), &meta)
            .unwrap();

        let mut w_base = WeightSlots::new();
        w_base.insert_checkpoint("transformer", Arc::clone(&dit_ck), Some("transformer".into()));
        w_base.insert_checkpoint("vae", Arc::clone(&vae_ck), Some("vae".into()));
        let mut w_turbo = w_base.clone();
        w_turbo.insert_checkpoint("turbo_lora", mk("transformer", "Pdd"), None);
        w_turbo.insert_checkpoint("restore_lora", mk("transformer", "Restore"), None);

        let k_base = plugin
            .warm_session_key(&p_base, &w_base, InferenceProfile::Quality)
            .unwrap();
        let k_turbo = plugin
            .warm_session_key(&p_turbo, &w_turbo, InferenceProfile::Quality)
            .unwrap();
        assert_eq!(k_base, k_turbo, "warm_session_key must exclude turbo/adapters");
        assert_eq!(k_base.primary_sha.as_deref(), Some(dit_ck.id().sha256.as_str()));
        assert_eq!(k_base.vae_tag.as_deref(), Some(vae_ck.id().sha256.as_str()));

        let mut sink = RecordingProgressSink::default();
        let mut cbs = ProgressCallbacks {
            cancel: Arc::new(AtomicBool::new(false)),
            sink: &mut sink,
        };
        cbs.on_progress(1, 4, 0.95);
        cbs.on_progress(2, 4, 0.70);
        assert_eq!(
            sink.progress_events,
            vec![(1, 4, Some(0.95)), (2, 4, Some(0.70))]
        );

        let oom = map_qwen2_vae_err(
            "decode",
            QwenImage2Error::Executor(Error::OutOfMemory("oom".into())),
        );
        assert!(matches!(oom, ModelError::Strassen(Error::OutOfMemory(_))));
    }

    fn adapter_fixture() -> QwenImage2Session {
        let engine = Engine::cpu(strassen::SmArch::Sm89);
        let cfg = crate::QwenImage2Config {
            variant: crate::QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 8,
            out_channels: 8,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 16,
            context_in_dim: 32,
            timestep_embed_dim: 16,
            mlp_ratio: 2,
            axes_dims_rope: [4, 6, 6],
            eps: 1e-6,
            causal_condition: true,
        };
        let pipeline = QwenImage2Pipeline::synthetic(
            Arc::clone(&engine),
            cfg,
            strassen::QuantLane::Bf16,
            42,
            false,
        )
        .unwrap();
        QwenImage2Session::from_pipeline(engine, pipeline, None, "fixture")
    }

    #[test]
    fn adapter_replacement_failure_keeps_active_state_and_cached_restore() {
        use strassen::adapter::{LoraAdapter, LoraFormat};

        let mut session = adapter_fixture();
        let key = |sha: &str| {
            vec![ActiveQwen2AdapterKey {
                slot_name: "user".into(),
                sha256: sha.into(),
                kind: "standard_lora",
            }]
        };
        let stack = |name: &str| {
            Qwen2AdapterStack::empty().with_caller_lora(LoraAdapter::from_layers(
                name,
                LoraFormat::DiffusersLora,
                -0.5,
                Vec::new(),
            ))
        };
        let active = &mut session.active_adapters;
        let pipeline = &mut session.pipeline;
        let cache = &mut session.adapter_cache;
        assert!(
            !cache
                .swap_on_pipeline(pipeline, active, &key("a"), || Ok(stack("a")))
                .unwrap()
        );
        let failure = cache.swap_on_pipeline(pipeline, active, &key("b"), || {
            Err(ModelError::Weights("unreadable replacement".into()))
        });
        assert!(matches!(failure, Err(ModelError::Weights(_))));
        assert_eq!(*active, key("a"));
        assert_eq!(pipeline.adapters().caller_loras[0].name, "a");
        assert!(
            !cache
                .swap_on_pipeline(pipeline, active, &key("b"), || Ok(stack("b")))
                .unwrap()
        );
        assert!(
            cache
                .swap_on_pipeline(pipeline, active, &key("a"), || panic!(
                    "lost cached adapter"
                ))
                .unwrap()
        );
        assert_eq!(pipeline.adapters().caller_loras[0].name, "a");
        assert_eq!(pipeline.adapters().caller_loras[0].strength, -0.5);
    }

    #[test]
    fn cold_and_warm_runs_emit_explicit_text_encoder_and_prompt_stages_before_denoising() {
        use strassen::weights::WeightLoader;
        use strassen_components::vae::qwen_image::QwenImageVaeVariant;
        use strassen_model::{LocalRunHarness, TextEncodeOutput, TextEncoderService};

        struct DummyQwenTe;
        impl TextEncoderService for DummyQwenTe {
            fn encode(&self, _req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
                Ok(TextEncodeOutput {
                    hidden_states: vec![0.1_f32; 4 * 32],
                    hidden_states_bf16: None,
                    shape: vec![4, 32],
                    attention_mask: Some(vec![1u8; 4]),
                    image_pad_mask: None,
                    pooled: None,
                    token_count: 4,
                })
            }
        }

        let engine = Engine::cpu(strassen::SmArch::Sm120);
        let vae_cfg = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 4,
            out_channels: 4,
            z_dim: 8,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 1, 1, 1, 1],
            num_res_blocks: 1,
            temperal_downsample: vec![false, false, false, false],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: crate::QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.0; 8],
            latents_std: vec![1.0; 8],
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), strassen::QuantLane::Bf16, 17);
        let vae = Arc::new(QwenImage21Vae::load(vae_cfg, &vae_loader).unwrap());

        let dit_cfg = crate::QwenImage2Config {
            variant: crate::QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 8,
            out_channels: 8,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 16,
            context_in_dim: 32,
            timestep_embed_dim: 16,
            mlp_ratio: 2,
            axes_dims_rope: [4, 6, 6],
            eps: 1e-6,
            causal_condition: true,
        };
        let pipeline = QwenImage2Pipeline::synthetic(
            Arc::clone(&engine),
            dit_cfg,
            strassen::QuantLane::Bf16,
            19,
            false,
        )
        .unwrap()
        .with_scratch_bytes(8 * 1024 * 1024)
        .with_vae(vae);
        let session = QwenImage2Session::from_pipeline(Arc::clone(&engine), pipeline, None, "test");

        let mut harness = LocalRunHarness::new()
            .with_engine(engine)
            .with_text_encoder(DummyQwenTe)
            .with_session(Box::new(session));

        let plugin = QwenImage2Plugin::new();
        let req = NormalizedQwenImage2Request {
            entrypoint: "generate".into(),
            prompt_text: "a small red apple".into(),
            width: 32,
            height: 32,
            aspect_ratio: None,
            megapixels: None,
            explicit_dimensions: true,
            steps: 2,
            seed: 42,
            num_images: 1,
            turbo: false,
            upscale: false,
            upscale_source_prepended: false,
            references: Vec::new(),
            has_edit_target: false,
            promoted_edit_from_index: None,
            edit_frame: None,
            transparent: false,
            output_format: ImageFormat::Png,
            adjustments: Vec::new(),
        };

        // Cold run: emits `"loading text encoder"` -> `"encoding prompt"` -> `"denoising"` -> `"decoding"`.
        {
            let mut ctx = harness.ctx().unwrap();
            let _ = plugin.execute_normalized(&mut ctx, req.clone()).unwrap();
        }
        assert_eq!(
            harness.sink.stages,
            vec!["loading text encoder", "encoding prompt", "denoising", "decoding"]
        );

        // Warm run: skips `"loading text encoder"` and emits `"encoding prompt"` -> `"denoising"` -> `"decoding"`.
        harness.sink.stages.clear();
        {
            let mut ctx = harness.ctx().unwrap();
            let _ = plugin.execute_normalized(&mut ctx, req.clone()).unwrap();
        }
        assert_eq!(
            harness.sink.stages,
            vec!["encoding prompt", "denoising", "decoding"]
        );

        // The warm session cannot run Fast's 8-bit attention on sm_120: refused before any stage.
        harness.sink.stages.clear();
        harness.profile = InferenceProfile::Fast;
        let err = {
            let mut ctx = harness.ctx().unwrap();
            plugin.execute_normalized(&mut ctx, req).expect_err("Fast must be refused")
        };
        assert!(
            matches!(err, ModelError::Strassen(Error::Unsupported(ref m)) if m.contains("profile")),
            "{err:?}"
        );
        assert!(harness.sink.stages.is_empty(), "{:?}", harness.sink.stages);
    }
}
