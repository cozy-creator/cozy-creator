//! Thin [`ModelPlugin`] and warm [`ModelSession`] for Qwen-Image 2.1 (`_/qwen-image-2`) built
//! strictly on `strassen::prelude` (`Request<'r>`, `Tensor<'r>`, `State<'r>`, `Sampler`, `NdRope`,
//! `HostTensor`), `strassen_model::HostAuthorSession`, `strassen_model::diffusion`, and unified
//! `strassen_components::vae::{qwen_image_vae_encode_packed_on_request,
//! qwen_image_vae_decode_packed_on_request}` (`#5398`, `#5400`, `cr-434`).
//!
//! Zero duplicated runtime plumbing: zero `CudaExecBackend`, zero `HardwareBudget`, zero
//! `PlanLadder`, zero `OomStepDownRunner`, zero `StepCtx`, zero `WeightLoader`, zero host K/V
//! cloning, zero `#[cfg(feature = "cuda")]`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use cozy_model_catalog::models::qwen_image_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as QWEN_IMAGE_2_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::Value;
use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, LoraSet, ModelWorkload, QuantPreference,
    parse_lora_key,
};
use strassen::author::{AdapterOverlay, CheckpointMount, CheckpointWeightStore};
use strassen::engine::Engine;
use strassen::exec::{StagePrefetchPolicy, WeightEncoding};
use strassen::kernels::QuantLane;
use strassen::prelude::{
    AuthorError, AuthorResult, DType, HostTensor, Layout, Prompt, Request, Sampler, SamplerKind,
    State, Tensor, TensorDesc, WeightSlot,
};
use strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::{DenoiseGeometry, Error};
use strassen_components::media::SourceImage;
use strassen_components::vae::{
    QWEN2_VAE_SCALE_FACTOR, QwenImage21VaeConfig, postprocess_decoded_nchw_f32,
    qwen_image_vae_decode_packed_on_request, qwen_image_vae_encode_packed_on_request,
};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    prepare_edit_frame_rgba8, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{KeepUnchangedConfig, preserve_unchanged_rgba8_masked};
use strassen_media::fit::SizeRule;
use strassen_media::image::composite_rgba8_over_white;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8, resize_cover_crop_rgba8};
use strassen_model::diffusion::{
    DecodedImagePixels, FloatTapView, ImageTaps, STAGE_DECODING, STAGE_DENOISING,
    StandardDiffusionTaps, SupportedPolicies, rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1,
};
use strassen_model::media::decode_staged_image_rgba;
use strassen_model::{
    ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, BoundReferenceRecord, HostAuthorSession,
    ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta, PreparedInvocation,
    Result, RunCtx, TextEncodeMeta, TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage,
    VRAM_CAP_BYTES_RESOURCE_KEY, WarmSessionKeySpec, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::model::{forward_prefix, forward_step};
use crate::pdd::{
    LoadedPddOverlay, QWEN2_PDD_HEADS_KEY, QWEN2_PDD_SLOT, load_composed_view_adapters,
    load_lora_from_checkpoint, load_pdd_overlay_from_checkpoint,
};
use crate::{
    PddPlan, QWEN2_DEFAULT_STEPS, QWEN2_FUN_ACC_SIGMAS, QWEN2_SIZE_MULTIPLE, QwenImage2Config,
    QwenImage2Model, QwenImage2SchedulerConfig, build_joint_layout, build_qwen2_schedule,
    qwen2_model_timestep, timestep_sinusoidal_bf16,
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

const QWEN2_VAE_SLOT: &str = "vae";
const QWEN2_MAX_PIXELS: u64 = 16 * 1024 * 1024;
const QWEN2_REFERENCE_TARGET_AREA: f64 = (1024 * 1024) as f64;
const QWEN2_REFERENCE_ALIGN: u32 = 32;

// ============================================================================
// Public Domain Helpers
// ============================================================================

/// Default step count for Qwen-Image 2.1 Base (`40`) or Fun-Acc PDD Turbo (`4`).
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
pub fn calculate_qwen2_reference_dimensions(
    width: u32,
    height: u32,
) -> strassen::Result<(u32, u32)> {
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
// Adapter Slot Discovery (Synced Directly into `HostAuthorSession`)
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
            QwenImage2AdapterKind::FunAccPdd
                if !turbo && is_builtin_turbo_slot(&slot.slot_name) =>
            {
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
    let n = inner[digit_start..end]
        .parse::<usize>()
        .ok()
        .filter(|&v| v >= 1)?;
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
                return if u64::from(canvas_w).saturating_mul(u64::from(canvas_h))
                    <= QWEN2_MAX_PIXELS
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
    let (prompt_text, mut references, edit) = strassen_model::media::take_edit_references(
        prompt,
        "Qwen-Image 2.1",
        QWEN2_MAX_REFERENCES,
    )?;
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
        .ok_or_else(|| {
            ModelError::InvalidInput("Qwen-Image 2.1 RGBA byte length overflow".into())
        })?;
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
        ModelError::InvalidInput(format!(
            "Qwen-Image 2.1 premultiplied RGBA resize failed: {e}"
        ))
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

fn rgba8_to_vae_host_tensor(
    rgba: &[u8],
    width: u32,
    height: u32,
    dst_channels: usize,
) -> Result<HostTensor> {
    let bytes = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(rgba, 4, dst_channels, width, height)?;
    HostTensor::from_raw(
        TensorDesc::new(
            vec![1, dst_channels, height as usize, width as usize],
            DType::Bf16,
            Layout::Nchw,
        ),
        bytes,
    )
    .map_err(|e| ModelError::Execution(e.to_string()))
}

fn resolve_step_attention_policy(
    ctx: &RunCtx<'_>,
    dominant_lane: QuantLane,
    head_dim: usize,
    target_len: usize,
) -> Result<(bool, Vec<usize>)> {
    let table = AttentionPolicy::from_table_for_lane(
        ModelWorkload::ImageDit,
        ctx.profile(),
        ctx.engine().arch(),
        dominant_lane,
    );
    let (allowed_prefs, allowed_lanes): (&'static [QuantPreference], &'static [QuantLane]) =
        match dominant_lane {
            QuantLane::Int8ConvRot => (&[QuantPreference::ForceInt8], &[QuantLane::Int8ConvRot]),
            QuantLane::Fp8Rowwise => (&[QuantPreference::ForceFp8], &[QuantLane::Fp8Rowwise]),
            QuantLane::Nvfp4 => (&[QuantPreference::ForceNvfp4], &[QuantLane::Nvfp4]),
            QuantLane::Fp16 => (&[QuantPreference::ForceFp16], &[QuantLane::Fp16]),
            _ => (&[QuantPreference::ForceBf16], &[QuantLane::Bf16]),
        };
    let int8_attn_supported = matches!(head_dim, 64 | 128 | 256);
    let allowed_backends: &'static [AttentionBackend] = if int8_attn_supported {
        &[AttentionBackend::FlashAttention, AttentionBackend::Int8Mma]
    } else {
        &[AttentionBackend::FlashAttention]
    };
    let supported = SupportedPolicies {
        workload: ModelWorkload::ImageDit,
        active_lane: dominant_lane,
        allowed_attention_backends: allowed_backends,
        allows_lossy_profile_attention: int8_attn_supported
            && table.backend == AttentionBackend::Int8Mma
            && table.dense_step_backend == AttentionBackend::Int8Mma,
        strict_lossless_profiles_only: false,
        allowed_quant_preferences: allowed_prefs,
        allowed_layer_override_lanes: allowed_lanes,
    };
    ctx.validate_author_policy("qwen-image-2", &supported)?;

    let use_int8 = match ctx.attention_backend() {
        Some(AttentionBackend::Int8Mma) => int8_attn_supported,
        Some(AttentionBackend::FlashAttention) => false,
        _ => {
            int8_attn_supported
                && table.backend == AttentionBackend::Int8Mma
                && target_len >= table.min_seq_len
        }
    };
    let exact_layers = if matches!(ctx.attention_backend(), Some(AttentionBackend::Int8Mma)) {
        Vec::new()
    } else {
        table.outlier_layers
    };
    Ok((use_int8, exact_layers))
}

// ============================================================================
// On-Device Request Execution (`Request<'r>` + Unified VAE)
// ============================================================================

struct RunRequestEnv {
    cfg: QwenImage2Config,
    vae_cfg: QwenImage21VaeConfig,
    prompt: Prompt,
    te_meta: Arc<Mutex<Option<TextEncodeMeta>>>,
    ref_tensors: Vec<HostTensor>,
    ref_grids: Vec<(u32, u32)>,
    eff_w: u32,
    eff_h: u32,
    target_grid: (u32, u32),
    sigmas_f64: Vec<f64>,
    sampler: Sampler,
    pdd_steps: Option<usize>,
    use_int8_attn: bool,
    exact_attn_layers: Vec<usize>,
    seed: u64,
    num_images: u32,
    tap_enabled: bool,
}

struct SingleImageOutput {
    seed: u64,
    decoded_nchw: HostTensor,
    init_noise_f32: Option<Vec<f32>>,
    v0_f32: Option<Vec<f32>>,
    final_latent_f32: Option<Vec<f32>>,
}

struct RequestRunOutput {
    text_meta: TextEncodeMeta,
    images: Vec<SingleImageOutput>,
}

async fn run_qwen2_request<'a, 'r>(
    req: &'a mut Request<'r>,
    env: &'a RunRequestEnv,
) -> AuthorResult<RequestRunOutput> {
    // 1. Encode prompt (+ reference images) via Qwen3-VL onto device.
    let prompt_embeds = req.encode_text(&env.prompt).await?;
    let text_meta = env
        .te_meta
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "qwen_image_2::encode_text".into(),
            detail: "text encoder returned no metadata".into(),
        })?;
    let expected_ctx_dim = env.cfg.context_in_dim as usize;
    if text_meta.shape.len() != 2
        || text_meta.shape[0] == 0
        || text_meta.shape[1] != expected_ctx_dim
    {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_2::encode_text".into(),
            detail: format!(
                "Qwen-Image 2.1 Qwen3-VL hidden states shape {:?} != expected [S>0, {expected_ctx_dim}]",
                text_meta.shape
            ),
        });
    }
    let text_seq_len = text_meta.shape[0];
    let attn_mask_bool = normalize_qwen2_attention_mask(text_meta.attention_mask.as_deref());

    // 2. Encode optional reference images on device via unified Qwen-Image VAE (`#5398`).
    let ref_latents: Option<Tensor<'r>> = if env.ref_tensors.is_empty() {
        None
    } else {
        let mut encoded = Vec::with_capacity(env.ref_tensors.len());
        for ht in &env.ref_tensors {
            encoded.push(
                qwen_image_vae_encode_packed_on_request(req, QWEN2_VAE_SLOT, ht, &env.vae_cfg)
                    .await?,
            );
        }
        if encoded.len() == 1 {
            Some(encoded.remove(0))
        } else {
            Some(
                req.compute(&encoded, |ops, refs| ops.concat(&refs, 1))
                    .await?,
            )
        }
    };

    // 3. Derive 3-axis M-RoPE (`NdRope`) + block-causal prefix scatter layout once per request.
    let layout = build_joint_layout(
        text_seq_len,
        env.target_grid,
        &env.ref_grids,
        text_meta.image_pad_mask.as_deref(),
        attn_mask_bool.as_deref(),
        env.cfg.axes_dims_rope,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen_image_2::build_joint_layout".into(),
        detail: e.to_string(),
    })?;
    let prefix_rope = layout.rope.slice_tokens(0, layout.prefix_len)?;
    let target_rope = layout
        .rope
        .slice_tokens(layout.prefix_len, layout.target_len)?;
    let cos_prefix = req.import(prefix_rope.cos_host_tensor(DType::F32)?).await?;
    let sin_prefix = req.import(prefix_rope.sin_host_tensor(DType::F32)?).await?;
    let cos_target = req.import(target_rope.cos_host_tensor(DType::F32)?).await?;
    let sin_target = req.import(target_rope.sin_host_tensor(DType::F32)?).await?;

    let d = env.cfg.hidden_dim() as usize;
    let t_dim = env.cfg.timestep_embed_dim as usize;
    let zero_shift = req
        .import(HostTensor::from_raw(
            TensorDesc::contiguous(vec![1, d], DType::Bf16),
            vec![0u8; d * 2],
        )?)
        .await?;
    let t_zero_sin = req
        .import(HostTensor::from_raw(
            TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
            timestep_sinusoidal_bf16(&[0.0], t_dim),
        )?)
        .await?;

    // 4. Run `forward_prefix` ONCE: all 64 `(k_prefix, v_prefix)` tensors remain 100% on device!
    let prefix_runs = &layout.prefix_runs;
    let prefix_segments = &layout.token_metadata.prefix_segments;
    let prefix_kv: Vec<Tensor<'r>> = req
        .compute_many(
            &(
                (&prompt_embeds, &ref_latents),
                (&t_zero_sin, &cos_prefix, &sin_prefix, &zero_shift),
            ),
            |ops, ((p, refs), (t0, cp, sp, zs))| {
                forward_prefix(
                    ops,
                    p,
                    refs,
                    t0,
                    cp,
                    sp,
                    zs,
                    prefix_runs,
                    prefix_segments,
                    &env.cfg,
                )
            },
        )
        .await?;

    // 5. Pre-import per-step sinusoidal timestep embeddings BEFORE step 0 (0 B H2D in loop).
    let steps = env.sampler.steps();
    let mut step_t_sins = Vec::with_capacity(steps.len());
    for step in &steps {
        let sigma_f64 = env
            .sigmas_f64
            .get(step.index)
            .copied()
            .unwrap_or_else(|| f64::from(step.sigma));
        let t_val = qwen2_model_timestep(sigma_f64);
        step_t_sins.push(
            req.import(HostTensor::from_raw(
                TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
                timestep_sinusoidal_bf16(&[t_val], t_dim),
            )?)
            .await?,
        );
    }

    // 6. Denoise (exact F32 latent + F32 AdaLN + F32 tanh gate + optional PDD heads) + VAE decode.
    let in_c = env.cfg.packed_in_channels() as usize;
    let num_images = env.num_images.max(1);
    let mut images = Vec::with_capacity(num_images as usize);
    for img_idx in 0..num_images {
        req.check_cancelled()?;
        let img_seed = env.seed.wrapping_add(u64::from(img_idx));
        let init_tensor = req.noise(img_seed, (vec![1, layout.target_len, in_c], DType::F32))?;
        let init_noise_f32 = if env.tap_enabled {
            Some(req.readback(&init_tensor).await?.to_f32()?)
        } else {
            None
        };
        let mut latent: State<'r> = req.state(init_tensor).await?;
        let mut v0_f32: Option<Vec<f32>> = None;

        req.progress(0, 0, STAGE_DENOISING);
        for step in &steps {
            req.check_cancelled()?;
            let pdd_step = env.pdd_steps.map(|n| step.index.min(n.saturating_sub(1)));
            let pred = req
                .compute(
                    &(
                        (latent.value(), &step_t_sins[step.index]),
                        (&cos_target, &sin_target, &zero_shift),
                        &prefix_kv,
                    ),
                    |ops, ((x, t_sin), (ct, st, zs), pkv)| {
                        forward_step(
                            ops,
                            x,
                            t_sin,
                            ct,
                            st,
                            zs,
                            &pkv,
                            &env.cfg,
                            pdd_step,
                            env.use_int8_attn,
                            &env.exact_attn_layers,
                        )
                    },
                )
                .await?;
            if env.tap_enabled && step.index == 0 {
                v0_f32 = Some(req.readback(&pred).await?.to_f32()?);
            }
            req.advance(&mut latent, &pred, |ops, x, v| {
                env.sampler.step_op(ops, x, v, *step)
            })
            .await?;
            req.progress(step.index + 1, step.total, STAGE_DENOISING);
        }

        let final_latent = latent.finish();
        let final_latent_f32 = if env.tap_enabled {
            Some(req.readback(&final_latent).await?.to_f32()?)
        } else {
            None
        };

        req.progress(0, 0, STAGE_DECODING);
        let decoded_nchw = qwen_image_vae_decode_packed_on_request(
            req,
            QWEN2_VAE_SLOT,
            &final_latent,
            env.eff_w,
            env.eff_h,
            &env.vae_cfg,
        )
        .await?;
        images.push(SingleImageOutput {
            seed: img_seed,
            decoded_nchw,
            init_noise_f32,
            v0_f32,
            final_latent_f32,
        });
    }

    Ok(RequestRunOutput { text_meta, images })
}

// ============================================================================
// Warm `ModelSession` + Thin `ModelPlugin`
// ============================================================================

/// Warm GPU session for Qwen-Image 2.1 (`_/qwen-image-2`).
///
/// Holds ONE unified [`HostAuthorSession`] owning both DiT (`"model"`) and VAE (`"vae"`) under
/// one VRAM budget, preserving compiled plans, CUDA Graphs, pinned weights, and `BakedWeightCache`
/// across warm runs. Field order is safety-critical: `host` drops BEFORE `engine`.
pub struct QwenImage2Session {
    host: HostAuthorSession,
    cfg: QwenImage2Config,
    vae_cfg: QwenImage21VaeConfig,
    dominant_lane: QuantLane,
    dit_prefetch_keys: Vec<String>,
    primary_checkpoint: Option<Arc<Checkpoint>>,
    primary_sha256: String,
    active_adapters: Vec<ActiveQwen2AdapterKey>,
    active_adapter_names: Vec<String>,
    active_pdd_plan: Option<PddPlan>,
    engine: Arc<Engine>,
}

impl QwenImage2Session {
    fn sync_adapters(&mut self, weights: &WeightSlots, turbo: bool) -> Result<()> {
        let bound_slots_arc =
            weights.resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY);
        let bound_slots = bound_slots_arc.as_deref().map(Vec::as_slice).unwrap_or(&[]);
        let primary_ckpt = self
            .primary_checkpoint
            .as_ref()
            .or_else(|| weights.checkpoint("transformer"));
        let adapter_slots = extract_qwen_image_2_adapter_slots(
            primary_ckpt,
            &self.primary_sha256,
            bound_slots,
            turbo,
        );
        let requested_keys = qwen_image_2_adapter_keys(&adapter_slots, turbo);
        if self.active_adapters == requested_keys {
            return Ok(());
        }

        let t_swap = std::time::Instant::now();
        // Load all requested overlays first so any I/O or format error leaves active state intact.
        let mut pdd_overlay: Option<(String, LoadedPddOverlay)> = None;
        let mut standard_loras: Vec<(String, Arc<LoraSet>)> = Vec::new();
        for slot in &adapter_slots {
            match slot.kind {
                QwenImage2AdapterKind::ComposedView => {
                    let composed = load_composed_view_adapters(&slot.checkpoint).map_err(|e| {
                        ModelError::Weights(format!(
                            "failed to load Qwen-Image 2.1 composed adapter view ({}): {e}",
                            slot.sha256
                        ))
                    })?;
                    if let Some(pdd) = composed.pdd {
                        pdd_overlay = Some((format!("__composed_pdd__:{}", slot.sha256), pdd));
                    }
                    standard_loras.extend(composed.loras);
                }
                QwenImage2AdapterKind::FunAccPdd => {
                    if !turbo && is_builtin_turbo_slot(&slot.slot_name) {
                        continue;
                    }
                    let name = format!("{}:{}", slot.slot_name, slot.sha256);
                    let overlay =
                        load_pdd_overlay_from_checkpoint(&slot.checkpoint, name.clone(), 1.0)
                            .map_err(|e| {
                                ModelError::Weights(format!(
                                    "failed to load Qwen-Image 2.1 Fun Acc PDD slot {:?} ({}): {e}",
                                    slot.slot_name, slot.sha256
                                ))
                            })?;
                    pdd_overlay = Some((name, overlay));
                }
                QwenImage2AdapterKind::StandardLora => {
                    let name = format!("{}:{}", slot.slot_name, slot.sha256);
                    let loras = load_lora_from_checkpoint(&slot.checkpoint, name.clone(), 1.0)
                        .map_err(|e| {
                            ModelError::Weights(format!(
                                "failed to load Qwen-Image 2.1 LoRA slot {:?} ({}): {e}",
                                slot.slot_name, slot.sha256
                            ))
                        })?;
                    standard_loras.push((name, loras));
                }
            }
        }

        for old_name in std::mem::take(&mut self.active_adapter_names) {
            let _ = self.host.remove_adapter(&old_name)?;
        }

        let mut new_names =
            Vec::with_capacity(standard_loras.len() + usize::from(pdd_overlay.is_some()));
        if let Some((name, overlay)) = pdd_overlay {
            self.host
                .store()
                .bind_dim0_slices(QWEN2_PDD_SLOT, "pdd_head", &overlay.heads)
                .map_err(|e| ModelError::Weights(format!("bind PDD output heads failed: {e}")))?;
            self.host.push_adapter(
                name.clone(),
                AdapterOverlay::from_lora_set(overlay.lora).with_slot(WeightSlot::DEFAULT),
            )?;
            new_names.push(name);
            self.active_pdd_plan = Some(overlay.plan);
        } else {
            self.active_pdd_plan = None;
        }
        for (name, loras) in standard_loras {
            self.host.push_adapter(
                name.clone(),
                AdapterOverlay::from_lora_set(loras).with_slot(WeightSlot::DEFAULT),
            )?;
            new_names.push(name);
        }

        self.active_adapter_names = new_names;
        self.active_adapters = requested_keys;
        tracing::info!(
            adapters = self.active_adapters.len(),
            turbo,
            swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
            "Qwen-Image 2.1 hot-swapped runtime adapters on warm HostAuthorSession"
        );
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
        self.host.drain_for_yield();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Thin [`ModelPlugin`] for `_/qwen-image-2` built strictly on `HostAuthorSession` and
/// `strassen::prelude::Request<'r>`.
#[derive(Debug, Clone, Default)]
pub struct QwenImage2Plugin;

impl QwenImage2Plugin {
    pub fn new() -> Self {
        Self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedQwenImage2Request,
    ) -> Result<ModelOutput> {
        let weights = ctx.weights().clone();
        let (cfg, vae_cfg, dominant_lane, pdd_plan) = {
            let sess = ctx.ensure_session::<QwenImage2Session>(self)?;
            sess.sync_adapters(&weights, req.turbo)?;
            (
                sess.cfg.clone(),
                sess.vae_cfg.clone(),
                sess.dominant_lane,
                sess.active_pdd_plan.clone(),
            )
        };

        if req.turbo && pdd_plan.is_none() {
            return Err(ModelError::InvalidInput(
                "Qwen-Image 2.1 `turbo: true` requires a bound Fun Acc PDD turbo adapter (`turbo_lora`), but none is loaded; bind `turbo_lora` or set `turbo: false` to run the 40-step base model"
                    .into(),
            ));
        }

        let vae_scale = vae_cfg.spatial_scale_factor();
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

        let mut ref_tensors: Vec<HostTensor> = Vec::with_capacity(ref_decoded.len());
        let mut ref_grids: Vec<(u32, u32)> = Vec::with_capacity(ref_decoded.len());
        let mut ref_rgb_for_llm: Vec<TextEncodeRefMedia> = Vec::with_capacity(ref_decoded.len());
        let mut raw_edit_source: Option<SourceImage> = None;
        let mut outpaint_mask: Option<Vec<u8>> = None;

        for (idx, (w, h, rgba)) in ref_decoded.into_iter().enumerate() {
            let is_primary_edit =
                idx == 0 && !req.upscale && (req.has_edit_target || req.edit_frame.is_some());
            if is_primary_edit && let Some(effective_frame) = req.edit_frame {
                let needs_framing =
                    !effective_frame.is_identity() || aspect_ratio_mismatches(w, h, eff_w, eff_h);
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
                    ref_tensors.push(rgba8_to_vae_host_tensor(
                        &vae_rgba,
                        ref_w,
                        ref_h,
                        vae_cfg.in_channels,
                    )?);
                    ref_grids.push((ref_h / vae_scale, ref_w / vae_scale));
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
            ref_tensors.push(rgba8_to_vae_host_tensor(
                &resized_rgba,
                target_w,
                target_h,
                vae_cfg.in_channels,
            )?);
            ref_grids.push((target_h / vae_scale, target_w / vae_scale));
        }

        // 2. Validate request policy (`#5355`) and build canonical FlowEuler sampler schedule.
        let target_grid = (eff_h / vae_scale, eff_w / vae_scale);
        let target_len = (target_grid.0 as usize) * (target_grid.1 as usize);
        let (use_int8_attn, exact_attn_layers) = resolve_step_attention_policy(
            ctx,
            dominant_lane,
            cfg.attention_head_dim as usize,
            target_len,
        )?;

        let sigmas_f64 = match pdd_plan.as_ref() {
            Some(plan) => plan.sigmas.clone(),
            None => build_qwen2_schedule(
                &QwenImage2SchedulerConfig::base_21(),
                req.steps.max(1),
                target_len,
            ),
        };
        let sigmas_f32: Vec<f32> = sigmas_f64.iter().map(|&s| s as f32).collect();
        let sampler = Sampler::from_sigmas(SamplerKind::FlowEuler, sigmas_f32)
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        let actual_steps = sampler.num_steps().max(1);
        ctx.engine().set_planned_denoise_steps(Some(actual_steps));

        // 3. Cold-boot DiT `LoopPrefix` prefetch (`cr-429`) + full on-device `Request<'r>` run.
        let effective_prompt = req.effective_prompt();
        let te_req = qwen_image_2_text_encode_request(
            &effective_prompt,
            ref_rgb_for_llm,
            0,
            Some(cfg.context_in_dim as usize),
        );
        let tap_enabled = ctx.tap_enabled();
        let pdd_steps = pdd_plan.as_ref().map(|p| p.steps);
        let in_c = cfg.packed_in_channels() as usize;

        let run_out = ctx
            .with_session_split(|sess_dyn, ctx| -> Result<RequestRunOutput> {
                let sess = sess_dyn
                    .as_any_mut()
                    .downcast_mut::<QwenImage2Session>()
                    .ok_or_else(|| {
                        ModelError::Execution("attached session is not QwenImage2Session".into())
                    })?;
                sess.host.set_text_encode_template(Some(te_req));
                if sess.host.resident_pinned_weight_count() == 0 {
                    let _ = sess.host.prefetch_di_t_prefix_keys(
                        ctx,
                        WeightSlot::DEFAULT,
                        &sess.dit_prefetch_keys,
                        StagePrefetchPolicy::default(),
                    );
                }
                let te_meta = sess.host.last_text_encode_meta_handle();
                let env = RunRequestEnv {
                    cfg,
                    vae_cfg: vae_cfg.clone(),
                    prompt: Prompt::from_text(effective_prompt.clone()),
                    te_meta,
                    ref_tensors,
                    ref_grids,
                    eff_w,
                    eff_h,
                    target_grid,
                    sigmas_f64,
                    sampler,
                    pdd_steps,
                    use_int8_attn,
                    exact_attn_layers,
                    seed: req.seed,
                    num_images: req.num_images,
                    tap_enabled,
                };
                sess.host.run_request_with(ctx, actual_steps, &env, |r, e| {
                    Box::pin(run_qwen2_request(r, e))
                })
            })
            .ok_or_else(|| ModelError::Execution("missing QwenImage2Session".into()))??;

        // 4. Postprocess decoded RGBA/RGB pixels, preserve outpaint source, emit taps & artifacts.
        if tap_enabled && let Some(ref tf32) = run_out.text_meta.hidden_states_f32 {
            ctx.tap_f32("text.hidden", None, run_out.text_meta.shape.clone(), tf32);
        }

        let peak_vram_bytes = ctx.engine().mem_info().map_or(0, |(used, _)| used);
        let total_images = run_out.images.len();
        let mut artifacts = Vec::with_capacity(total_images);
        for (img_idx, img) in run_out.images.into_iter().enumerate() {
            if tap_enabled {
                if let Some(ref v0) = img.v0_f32 {
                    ctx.tap_f32("v.step0", Some(0), vec![target_len, in_c], v0);
                }
                if let Some(ref lf) = img.final_latent_f32 {
                    ctx.tap_f32("latent.final", None, vec![target_len, in_c], lf);
                }
                let tap_shape = [target_len, in_c];
                ctx.emit_standard_diffusion_taps(&StandardDiffusionTaps {
                    prompt_embeds: run_out.text_meta.hidden_states_f32.as_deref().map(|vals| {
                        FloatTapView {
                            shape: &run_out.text_meta.shape,
                            values: vals,
                            step: None,
                        }
                    }),
                    init_noise: img.init_noise_f32.as_deref().map(|vals| FloatTapView {
                        shape: &tap_shape,
                        values: vals,
                        step: Some(0),
                    }),
                    final_latent: img.final_latent_f32.as_deref().map(|vals| FloatTapView {
                        shape: &tap_shape,
                        values: vals,
                        step: None,
                    }),
                    decoded_rgb: None,
                })?;
            }

            let pixels_f32 = img
                .decoded_nchw
                .to_f32()
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            let decoded = postprocess_decoded_nchw_f32(
                &pixels_f32,
                vae_cfg.out_channels,
                eff_h as usize,
                eff_w as usize,
            )
            .map_err(|e| ModelError::Execution(format!("Qwen-Image 2.1 VAE postprocess: {e}")))?;

            let (out_w, out_h) = (decoded.width, decoded.height);
            let mut rgba = decoded.into_rgba8();
            let keep_src = if req.has_edit_target && !req.upscale {
                raw_edit_source.as_ref()
            } else {
                None
            };
            if let Some(mask) = outpaint_mask.as_deref()
                && let Some(src) = keep_src
            {
                let (preserved, _kept) = preserve_unchanged_rgba8_masked(
                    src,
                    Some(mask),
                    rgba,
                    out_w as usize,
                    out_h as usize,
                    &KeepUnchangedConfig::default(),
                )
                .map_err(|e| {
                    ModelError::Execution(format!(
                        "qwen-image-2 edit pixel preservation failed: {e}"
                    ))
                })?;
                rgba = preserved;
            }

            let artifact = ctx.encode_image_artifact(
                DecodedImagePixels::Rgba8 {
                    bytes: &rgba,
                    keep_alpha: false,
                },
                out_w,
                out_h,
                req.output_format,
                Some(img.seed),
                Some(effective_prompt.clone()),
                ImageTaps::Every,
            )?;
            ctx.progress(img_idx + 1, total_images);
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

        let dit_comp = active_dit
            .component("transformer")
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let cfg = QwenImage2Config::from_component(dit_comp)
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let vae_comp = vae_source
            .component("vae")
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
            .unwrap_or_else(|_| QwenImage21VaeConfig::qwen_image_21());

        // Mount DiT (preserving native Int8/Fp8/NvFp4/Bf16) + VAE (BF16) into ONE unified store.
        let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
        store
            .mount_checkpoint(WeightSlot::DEFAULT, Arc::clone(active_dit), "transformer")
            .map_err(|e| ModelError::Weights(format!("Qwen-Image 2.1 DiT mount failed: {e}")))?;
        store
            .mount(
                CheckpointMount::new(QWEN2_VAE_SLOT, Arc::clone(vae_source), "vae")
                    .with_target_dtype(DType::Bf16),
            )
            .map_err(|e| ModelError::Weights(format!("Qwen-Image 2.1 VAE mount failed: {e}")))?;

        let dominant_lane = match store
            .weight_encoding(WeightSlot::DEFAULT, "transformer_blocks.0.attn.to_q.weight")
        {
            Some(WeightEncoding::Int8) => QuantLane::Int8ConvRot,
            Some(WeightEncoding::Fp8) => QuantLane::Fp8Rowwise,
            Some(WeightEncoding::NvFp4) => QuantLane::Nvfp4,
            Some(WeightEncoding::F16) => QuantLane::Fp16,
            _ => QuantLane::Bf16,
        };
        let dit_prefetch_keys: Vec<String> = QwenImage2Model::new(cfg.clone())
            .manifest()
            .weights
            .into_iter()
            .map(|w| w.key)
            .collect();

        let cap_hint = weights
            .resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY)
            .map(|v| *v);
        let host = HostAuthorSession::open_for_engine(Arc::clone(&engine), cap_hint, store)?;

        Ok(Box::new(QwenImage2Session {
            host,
            cfg,
            vae_cfg,
            dominant_lane,
            dit_prefetch_keys,
            primary_checkpoint: Some(Arc::clone(active_dit)),
            primary_sha256: active_dit.id().sha256.clone(),
            active_adapters: Vec::new(),
            active_adapter_names: Vec::new(),
            active_pdd_plan: None,
            engine,
        }))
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
