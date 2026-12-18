//! Real prompt-conditioned Qwen-Image 2.1 handler (`xs-238` Tier 1).
//!
//! Wires `cozy-runtime`'s `ModelFamily::QwenImage2` execution to:
//! - Live `cozy-llama` IPC Qwen3-VL hidden-state extraction via [`crate::llm_client`]
//!   (dynamic system-turn `drop_idx`, `return_image_pad_mask`, and multimodal reference images) or
//!   precomputed `.safetensors` override (refusing silent fallback!).
//! - [`qwen_image_2::runner::QwenImage2Pipeline`] (32-layer MMDiT with prefix KV-cache, multi-ref
//!   I2I edit, Fun Acc 4-step PDD, and stacked LoRAs).
//! - [`qwen_image_2::QwenImage21Vae`] exact halo row-strip encode/decode + RGB/RGBA PNG or
//!   lossless WebP output encoding (keeping raw model output, Owner decision 2026-12-18).

use std::any::Any;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use qwen_image_2::runner::{Qwen2DenoiseOptions, QwenImage2Pipeline};
use qwen_image_2::{
    FunAccPddOverlay, QWEN2_DEFAULT_STEPS, QWEN2_FUN_ACC_SIGMAS, QWEN2_PDD_HEADS_KEY,
    QWEN2_SIZE_MULTIPLE, QWEN2_VAE_SCALE_FACTOR, Qwen2AdapterStack, QwenImage21Vae,
    QwenImage2Error, QwenImage2SchedulerConfig, RowStripConfig, SourceImage, build_qwen2_schedule,
    load_composed_view_adapters, load_qwen2_lora_from_checkpoint,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{AttentionBackend, InferenceProfile, QuantPolicy, parse_lora_key};
use crate::dispatch::ModelFamily;
use strassen::engine::Engine;
use strassen::scheduler::f32_to_bf16_bits;
use strassen::adapter::LoraSet;
use strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::{DenoiseGeometry, Error, Result};
use tensorfs::store::Checkpoint;

use crate::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    prepare_edit_frame_rgba8, resolve_inherited_canvas_aspect,
};
use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, LlmRefMedia, LlmRgbImage,
    SharedLlmClientCache, resolve_hidden_states_cached,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, IpcStepCallbacks, StagedInputError, StagedInputs,
    decode_with_vram_guard_and_retry, encode_rgba_with_format, maybe_preserve_edit_rgba8_masked,
    parse_reference_role_field, query_engine_free_vram, reclaim_vram_for_vae_decode,
    record_edit_reference_index,
};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::sdxl_app::deterministic_gaussian_f32;
use crate::server::{
    GeneratedImage, GenerationParams, OutputSchema, parse_generation_params, send_progress_frame,
};
use crate::warm_cache::{WarmAdapterKey, WarmRunnerKey};

#[cfg(feature = "cuda")]
use qwen_image_2::runner::QwenImage2Weights;
#[cfg(feature = "cuda")]
use qwen_image_2::{QwenImage21VaeConfig, QwenImage2Config};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

/// Maximum number of reference images supported by Qwen-Image 2.1
/// (`packages/qwen-image-2/qwen_image_2/__init__.py:56`).
pub const QWEN2_MAX_REFERENCES: usize = 10;

/// Maximum number of extra prompt references on `qwen-image-2/upscale` (reserving slot 0 for
/// the primary restoration `image`, `QP-10`).
pub const QWEN2_UPSCALE_MAX_EXTRA_REFERENCES: usize = QWEN2_MAX_REFERENCES - 1;

/// Actionable Rule #2 refusal message for retired `keep_unchanged` (`QS-5`).
const QWEN2_RETIRED_KEEP_UNCHANGED_MSG: &str = "The `keep_unchanged` option is retired; \
    use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.";

/// Normalize an extracted byte attention mask (`0` = padding, non-zero = valid) to `None` when
/// every token is valid.
fn normalize_qwen2_attention_mask(mask: Option<&[u8]>) -> Option<Vec<bool>> {
    mask.and_then(|m| {
        if m.iter().all(|&b| b != 0) {
            None
        } else {
            Some(m.iter().map(|&b| b != 0).collect())
        }
    })
}

fn map_qwen2_vae_err(stage: &str, err: QwenImage2Error) -> Error {
    match err {
        QwenImage2Error::Executor(Error::OutOfMemory(msg)) => {
            Error::OutOfMemory(format!("Qwen-Image 2.1 VAE {stage}: {msg}"))
        }
        other => Error::Kernel(format!("Qwen-Image 2.1 VAE {stage}: {other}")),
    }
}

/// Estimate Qwen-Image 2.1 Qwen3-VL text-token budget for VRAM/eviction planning (`QP-11`).
pub(crate) fn estimate_qwen2_text_tokens(prompt: &str) -> u32 {
    let approx = prompt.len().div_ceil(3).saturating_add(64);
    (approx as u32).clamp(256, 8192)
}

/// Maximum pixel area supported by Qwen-Image 2.1 (`16 MiP`, matching `preprocessor_config.json`
/// `longest_edge = 16_777_216` and `libmtmd`'s `image_max_tokens = 16_384` ceiling).
const QWEN2_MAX_PIXELS: u64 = 16 * 1024 * 1024;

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

/// Qwen-Image 2.1 request extensions parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct QwenImage2RequestExtras {
    pub reference_images: Vec<ImageInputSource>,
    pub reference_keys: Vec<String>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) image reference is present on a
    /// non-`upscale` run. Drives canvas aspect inheritance and explicit outpaint framing.
    pub has_edit_target: bool,
    /// Original 0-based index (`> 0`) of an `edit` reference promoted to slot `0` during request
    /// parsing (`cl-1431` `QP-5`/`QC-6`), so prompt `<imageN>` / `Picture N` labels are renumbered
    /// to match the promoted order.
    pub promoted_edit_from_index: Option<usize>,
    pub output_format: ImageFormat,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
    /// Whether this request targets the `upscale` entrypoint.
    pub upscale: bool,
    /// `true` when `upscale` prepended top-level `image` into `reference_images[0]` ahead of any
    /// prompt references bound by Calcifer (which numbered them starting at `<image1>`).
    pub upscale_source_prepended: bool,
    /// Optional target output area in binary megapixels (`1024²`), defaulting to `4.0` on `upscale`.
    pub megapixels: Option<f64>,
    /// Whether the request explicitly provided `width`, `height`, or `aspect_ratio`.
    pub explicit_dimensions: bool,
    /// Optional normalized crop/outpaint framing rectangle in source image coordinates.
    pub edit_frame: Option<EditFrame>,
    /// Opt-in official Qwen-Image 2.1 native RGBA transparency prompt wrapper (default `false`).
    pub transparent: bool,
}

impl Default for QwenImage2RequestExtras {
    fn default() -> Self {
        Self {
            reference_images: Vec::new(),
            reference_keys: Vec::new(),
            has_edit_target: false,
            promoted_edit_from_index: None,
            output_format: ImageFormat::Webp,
            profile: InferenceProfile::Quality,
            attention_backend: None,
            upscale: false,
            upscale_source_prepended: false,
            megapixels: None,
            explicit_dimensions: true,
            edit_frame: None,
            transparent: false,
        }
    }
}

/// Preserve the input image's aspect ratio when `width`, `height`, and `aspect_ratio` were omitted:
/// - On `qwen-image-2/upscale`, snaps at `megapixels` (default `4.0` MP).
/// - On `<edit:name>` edits (`has_edit_target == true`) or explicit `edit_frame`, snaps the framed
///   aspect ratio at `megapixels` (default `4.0` MP, Owner decision 2026-12-18).
pub fn resolve_qwen_image_2_upscale_dimensions(
    params_w: u32,
    params_h: u32,
    extras: &QwenImage2RequestExtras,
    src_dims: Option<(u32, u32)>,
) -> std::result::Result<(u32, u32), String> {
    if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
        extras.explicit_dimensions,
        extras.upscale || extras.has_edit_target,
        if extras.upscale { None } else { extras.edit_frame },
        src_dims,
    ) {
        let target_mp = extras
            .megapixels
            .unwrap_or(strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS);
        return resolve_qwen_image_2_size(fw, fh, target_mp);
    }
    Ok((params_w, params_h))
}

/// Official Qwen-Image 2.1 transparency prompt prefix (`Qwen/Qwen-Image-2.1/README.md`).
pub const QWEN2_TRANSPARENT_PROMPT_PREFIX: &str = "This is an RGBA image with transparency. ";

/// Official Qwen-Image 2.1 transparency prompt suffix (`Qwen/Qwen-Image-2.1/README.md`).
pub const QWEN2_TRANSPARENT_PROMPT_SUFFIX: &str =
    " The image has alpha channel and the background is transparent.";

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

/// Parse a numbered Qwen-Image 2.1 reference token inside `<...>` (e.g. `image1`, `image_2`,
/// `image 3`, `Picture 1`), returning `(digit_start_offset, digit_end_offset, 1-based index)`
/// relative to `inner`.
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
    let n = inner[digit_start..end].parse::<usize>().ok().filter(|&v| v >= 1)?;
    Some((digit_start, end, n))
}

fn parse_qwen2_angle_ref_index(inner: &str) -> Option<usize> {
    parse_qwen2_angle_ref_parts(inner).map(|(_, _, n)| n)
}

/// Renumber 1-based `<imageN>`, `<Picture N>`, and bare `Picture N` labels in `prompt` when the
/// runtime promoted an `edit` reference from 0-based `orig_edit_idx > 0` to slot `0` (`cl-1431`
/// `QP-5`/`QC-6`).
///
/// Permutation on `1..=ref_count` (where `orig_1 = orig_edit_idx + 1`):
/// - `orig_1` -> `1`
/// - `1..orig_1` -> `n + 1`
/// - `(orig_1 + 1)..=ref_count` -> `n` (unchanged)
///
/// Performs a single left-to-right pass so mutual swaps (e.g. `<image1>` <-> `<image2>`) never
/// collide.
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

/// Shift 1-based `<imageN>` prompt reference labels by `+1` when `qwen-image-2/upscale`
/// prepended its primary restoration `image` at slot 0 ahead of `extra_refs` prompt references
/// (originally numbered `1..=extra_refs` by Calcifer's binder).
///
/// If the prompt already cites an index `> extra_refs` (meaning the caller already accounted for
/// the prepended source at `<image1>`), the prompt is left unchanged.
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

/// The text Qwen3-VL reads:
/// 1. If the runtime promoted a non-slot-0 `edit` reference to slot 0 (`cl-1431`), renumbers
///    `<imageN>` / `Picture N` labels to match the promoted picture order.
/// 2. Shifts any `upscale` extra-reference labels past the prepended restoration source
///    (`<image1>` -> `<image2>`).
/// 3. Wraps with Qwen-Image 2.1's official transparency wrapper strictly when `extras.transparent`.
pub fn format_qwen_image_2_effective_prompt(
    prompt: &str,
    extras: &QwenImage2RequestExtras,
) -> String {
    let prompt_ref_count = extras
        .reference_images
        .len()
        .saturating_sub(usize::from(extras.upscale_source_prepended));
    let renumbered = match extras.promoted_edit_from_index {
        Some(orig_idx) => {
            renumber_qwen_image_2_promoted_edit_labels(prompt, orig_idx, prompt_ref_count)
        }
        None => prompt.to_owned(),
    };
    let aligned = if extras.upscale_source_prepended && extras.reference_images.len() > 1 {
        shift_qwen_image_2_upscale_ref_labels(&renumbered, extras.reference_images.len() - 1)
    } else {
        renumbered
    };
    wrap_qwen_image_2_transparent_prompt(&aligned, extras.transparent)
}

impl QwenImage2RequestExtras {
    /// Parse Qwen-Image 2.1 extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        Self::from_payload_with_entrypoint(payload, "", staged)
    }

    /// Parse Qwen-Image 2.1 extensions honoring the invoked entrypoint (`upscale` routes `image`
    /// into `reference_images` so Turbo + Restore LoRA edits from pure noise matching
    /// `crates/api/builtins/qwen-image-2.json`).
    pub fn from_payload_with_entrypoint(
        payload: &Value,
        entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let ep_upscale = entrypoint.to_ascii_lowercase().contains("upscale");
        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                upscale: ep_upscale,
                megapixels: ep_upscale.then_some(4.0),
                explicit_dimensions: false,
                ..Self::default()
            });
        };
        // Rule 2 & Owner decision (2026-12-13): hard-cut raw `keep_unchanged` toggle with loud refusal.
        if obj.contains_key("keep_unchanged") {
            return Err(QWEN2_RETIRED_KEEP_UNCHANGED_MSG.to_owned());
        }
        let upscale = ep_upscale;
        let mut reference_images = Vec::new();
        let mut reference_keys = Vec::new();
        let mut edit_ref_index: Option<usize> = None;
        let mut promoted_edit_from_index: Option<usize> = None;
        if let Some(arr_val) = obj
            .get("reference_images")
            .or_else(|| obj.get("references"))
            .or_else(|| obj.get("pictures"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`reference_images` must be a JSON array".to_owned())?;
            if arr.len() > QWEN2_MAX_REFERENCES {
                return Err(format!(
                    "Qwen-Image 2.1 supports at most {QWEN2_MAX_REFERENCES} reference images (got {})",
                    arr.len()
                ));
            }
            for (i, item) in arr.iter().enumerate() {
                let role = parse_reference_role_field(item)?;
                let key = item
                    .as_object()
                    .and_then(|m| {
                        m.get("key")
                            .or_else(|| m.get("name"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("")
                    .to_owned();
                let src = ImageInputSource::from_json(
                    item,
                    staged,
                    &format!("reference_images[{i}]"),
                )?;
                let idx = reference_images.len();
                record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                reference_images.push(src);
                reference_keys.push(key);
            }
            if let Some(idx) = edit_ref_index
                && idx > 0
            {
                let img = reference_images.remove(idx);
                let key = reference_keys.remove(idx);
                reference_images.insert(0, img);
                reference_keys.insert(0, key);
                edit_ref_index = Some(0);
                promoted_edit_from_index = Some(idx);
            }
        }
        if reference_images.is_empty() {
            let mut extracted = crate::media_io::extract_prompt_and_references(obj, staged)?;
            if extracted.image_references.len() > QWEN2_MAX_REFERENCES {
                return Err(format!(
                    "Qwen-Image 2.1 supports at most {QWEN2_MAX_REFERENCES} reference images (got {})",
                    extracted.image_references.len()
                ));
            }
            let orig_edit_idx = extracted.edit_reference_index;
            if extracted.promote_edit_to_front() {
                edit_ref_index = Some(0);
                if let Some(idx) = orig_edit_idx
                    && idx > 0
                {
                    promoted_edit_from_index = Some(idx);
                }
            }
            for (key, src) in extracted.image_references {
                reference_keys.push(key);
                reference_images.push(src);
            }
        }

        // On `entrypoint == "upscale"`, `image` is the primary restoration reference (edited from
        // pure noise under `turbo_lora` + `restore_lora` per `builtins/qwen-image-2.json`).
        // Non-upscale entrypoints do not accept a top-level `image` field (`QS-3`/`QC-9`).
        let mut upscale_source_prepended = false;
        if ep_upscale {
            if let Some(img_val) = obj.get("image").filter(|v| !v.is_null()) {
                if reference_images.len() > QWEN2_UPSCALE_MAX_EXTRA_REFERENCES {
                    return Err(format!(
                        "qwen-image-2/upscale accepts at most {QWEN2_UPSCALE_MAX_EXTRA_REFERENCES} \
                         extra reference images in addition to `image` (got {} total)",
                        reference_images.len() + 1
                    ));
                }
                let src = ImageInputSource::from_json(img_val, staged, "image")?;
                reference_images.insert(0, src);
                reference_keys.insert(0, String::new());
                upscale_source_prepended = true;
            }
        } else if obj.get("image").is_some_and(|v| !v.is_null()) {
            return Err(
                "`image` is only accepted by `qwen-image-2/upscale`; use `<edit:name>` or \
                 `reference_images` on `generate`/`image`"
                    .to_owned(),
            );
        }

        let has_edit_target = !upscale && edit_ref_index.is_some();

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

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

        let edit_frame = EditFrame::parse_field(obj)?;
        let transparent = match obj.get("transparent").filter(|v| !v.is_null()) {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "`transparent` must be a boolean".to_owned())?,
        };
        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;

        Ok(Self {
            reference_images,
            reference_keys,
            has_edit_target,
            promoted_edit_from_index,
            output_format,
            profile,
            attention_backend,
            upscale,
            upscale_source_prepended,
            megapixels,
            explicit_dimensions,
            edit_frame,
            transparent,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        for r in &mut self.reference_images {
            r.resolve_inputs(staged)?;
        }
        Ok(())
    }

    pub fn default_steps(turbo: bool) -> usize {
        if turbo {
            QWEN2_FUN_ACC_SIGMAS.len().saturating_sub(1)
        } else {
            QWEN2_DEFAULT_STEPS
        }
    }
}

/// Kind of Qwen-Image 2.1 adapter checkpoint bound in `Load.models`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) enum QwenImage2AdapterKind {
    /// Alibaba PAI Fun Acc PDD Turbo overlay (`proj_out.heads` and/or `pdd_config.json`).
    FunAccPdd,
    /// Standard PEFT / Diffusers LoRA targeting Qwen-Image 2.1 `"transformer"` linears.
    StandardLora,
    /// Cozy composed adapter view (`model_adapters.json` grafted directly onto `primary_checkpoint`
    /// via `--lora ...`, carrying grafted LoRA factors and optionally PDD `proj_out.heads` +
    /// `pdd_config.json`).
    ComposedView,
}

/// Bound TensorFS adapter slot resolved from `Load.models` for a Qwen-Image 2.1 invocation.
#[derive(Debug, Clone)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct QwenImage2AdapterSlot {
    pub(crate) slot_name: String,
    pub(crate) kind: QwenImage2AdapterKind,
    pub(crate) checkpoint: Arc<Checkpoint>,
    pub(crate) sha256: String,
}

#[inline]
fn is_builtin_turbo_slot(slot_name: &str) -> bool {
    slot_name
        .rsplit('.')
        .next()
        .unwrap_or(slot_name)
        == "turbo_lora"
}

/// Extract active Qwen-Image 2.1 adapter checkpoint slot(s) from `primary_checkpoint` (if it is a
/// composed `--lora` adapter view carrying `model_adapters.json`) and bound `Load.models` slots.
///
/// Inspects non-primary checkpoints carrying a `"transformer"` component and classifies each as:
/// - [`QwenImage2AdapterKind::FunAccPdd`] when `"proj_out.heads"` (or `"transformer.proj_out.heads"`)
///   or asset `"pdd_config.json"` / `"transformer/pdd_config.json"` is present;
/// - [`QwenImage2AdapterKind::StandardLora`] when PEFT/Diffusers LoRA factor tensors are present.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn extract_qwen_image_2_adapter_slots<'a>(
    primary_checkpoint: &Arc<Checkpoint>,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> Vec<QwenImage2AdapterSlot> {
    let primary_sha = &primary_checkpoint.id().sha256;
    let mut out = Vec::new();
    if primary_checkpoint
        .header()
        .component("transformer")
        .is_some_and(|tf| tf.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
    {
        out.push(QwenImage2AdapterSlot {
            slot_name: "__composed_view__".to_owned(),
            kind: QwenImage2AdapterKind::ComposedView,
            checkpoint: Arc::clone(primary_checkpoint),
            sha256: primary_sha.clone(),
        });
    }
    for (slot_name, ck) in slots {
        if Arc::ptr_eq(ck, primary_checkpoint) || &ck.id().sha256 == primary_sha {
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
        } else if !crate::server::is_optional_companion_slot(slot_name)
            && tf.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
        {
            QwenImage2AdapterKind::StandardLora
        } else {
            continue;
        };
        out.push(QwenImage2AdapterSlot {
            slot_name: slot_name.to_owned(),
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

/// Load bound Qwen-Image 2.1 adapter slots into a [`Qwen2AdapterStack`].
///
/// - Composed `--lora` views (`model_adapters.json` on `primary_checkpoint`) are loaded via
///   [`load_composed_view_adapters`], automatically routing PDD overlays (`proj_out.heads` +
///   `pdd_config.json`) into `turbo_lora` even when `turbo == false`.
/// - When `turbo == true` (or for an explicit non-`turbo_lora` Fun Acc PDD slot), loads
///   [`FunAccPddOverlay::from_checkpoint`] and attaches it via [`Qwen2AdapterStack::set_fun_acc`].
/// - Standard LoRA slots are loaded via [`load_qwen2_lora_from_checkpoint`] and attached to the stack
///   with globally unique adapter names (`"{slot_name}:{sha256}"`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn load_qwen_image_2_adapter_stack(
    adapter_slots: &[QwenImage2AdapterSlot],
    turbo: bool,
) -> Result<Qwen2AdapterStack> {
    let mut adapters = Qwen2AdapterStack::empty();
    for slot in adapter_slots {
        match slot.kind {
            QwenImage2AdapterKind::ComposedView => {
                let composed = load_composed_view_adapters(&slot.checkpoint).map_err(|e| {
                    Error::Weights(format!(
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
                        Error::Weights(format!(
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
                            Error::Weights(format!(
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

/// Fetch and validate real Qwen-Image 2.1 Qwen3-VL conditioning via `cozy-llama` IPC or
/// precomputed `.safetensors` override (refusing silent fallback!).
pub fn prepare_qwen_image_2_conditioning_cached(
    prompt: &str,
    ref_images_rgb: &[(u32, u32, Vec<u8>)],
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let mut llm_refs = Vec::with_capacity(ref_images_rgb.len());
    for (w, h, rgb) in ref_images_rgb {
        llm_refs.push(LlmRefMedia::Image(LlmRgbImage::new(*w, *h, rgb.clone())?));
    }
    let hs = resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        &LlmHiddenStateQuery::qwen_image_2(prompt, llm_refs, 0, Some(expected_hidden_dim)),
        "Qwen-Image 2.1 Qwen3-VL hidden states",
    )?;
    if hs.hidden_dim != expected_hidden_dim {
        return Err(Error::Config(format!(
            "Qwen-Image 2.1 Qwen3-VL hidden_dim ({}) != expected ({expected_hidden_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

/// Execute Qwen-Image 2.1 end-to-end against an already-constructed [`QwenImage2Pipeline`]
/// (with wired [`qwen_image_2::QwenImage21Vae`]). Works identically on both CPU and CUDA engines.
///
/// Returns `(images, encoded_prompt, actual_steps, cancelled, peak_vram_bytes)`: `encoded_prompt`
/// is the text the text encoder received and `actual_steps` is the executed sigma step count.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn execute_qwen_image_2_with_pipeline<W: Write + Send + ?Sized>(
    request_id: &str,
    pipeline: &mut QwenImage2Pipeline,
    dit_lane: strassen::QuantLane,
    params: &GenerationParams,
    extras: &QwenImage2RequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, String, usize, bool, u64)> {
    let cfg = pipeline.config().clone();
    let vae_scale = pipeline
        .vae()
        .map(|v| v.config.spatial_scale_factor())
        .unwrap_or(QWEN2_VAE_SCALE_FACTOR);
    let align = vae_scale.max(QWEN2_SIZE_MULTIPLE.min(vae_scale * 2));

    // Validate Turbo adapter presence BEFORE decoding/encoding any media (`cm-014` `QS-4`).
    if params.turbo && pipeline.adapters().pdd_plan().is_none() {
        return Err(Error::Config(
            "Qwen-Image 2.1 `turbo: true` requires a bound Fun Acc PDD turbo adapter (`turbo_lora`), \
             but none is loaded; bind `turbo_lora` or set `turbo: false` to run the 40-step base model"
                .into(),
        ));
    }

    // 1. Decode optional reference images upfront to resolve the target canvas (`edit_frame`,
    //    or Picture 1's ratio when no size was asked) and prepare edit inputs with zero stretch.
    let mut ref_decoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(extras.reference_images.len());
    for src in &extras.reference_images {
        ref_decoded.push(src.decode_rgba()?);
    }

    let edit_src_raw_dims: Option<(u32, u32)> = ref_decoded.first().map(|(w, h, _)| (*w, *h));

    let mut effective_params = params.clone();
    let (eff_w, eff_h) = resolve_qwen_image_2_upscale_dimensions(
        params.width,
        params.height,
        extras,
        edit_src_raw_dims,
    )
    .map_err(Error::Config)?;
    effective_params.width = eff_w;
    effective_params.height = eff_h;
    let params = &effective_params;
    if !params.width.is_multiple_of(align) || !params.height.is_multiple_of(align) {
        return Err(Error::Config(format!(
            "Qwen-Image 2.1 dimensions ({}x{}) must be multiples of {align}",
            params.width, params.height
        )));
    }

    let mut ref_sources: Vec<SourceImage> = Vec::with_capacity(ref_decoded.len());
    let mut ref_rgb_for_llm: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(ref_decoded.len());
    let mut raw_edit_source: Option<SourceImage> = None;
    let mut outpaint_mask: Option<Vec<u8>> = None;
    for (idx, (w, h, rgba)) in ref_decoded.into_iter().enumerate() {
        let is_primary_edit =
            idx == 0 && !extras.upscale && (extras.has_edit_target || extras.edit_frame.is_some());
        // Only an explicit `edit_frame` crops or outpaints Picture 1; an `<edit:>` picture whose
        // shape differs from an asked canvas goes to the model as it is.
        if is_primary_edit && let Some(effective_frame) = extras.edit_frame {
            let needs_framing = !effective_frame.is_identity()
                || aspect_ratio_mismatches(w, h, params.width, params.height);
            if needs_framing {
                let rgb_over_white = strassen_media::image::composite_rgba8_over_white(&rgba);
                let prepared_full = prepare_edit_frame(
                    &rgb_over_white,
                    w,
                    h,
                    &effective_frame,
                    params.width,
                    params.height,
                )
                .map_err(Error::Config)?;
                outpaint_mask = prepared_full.mask_gray;
                let full_rgba = prepare_edit_frame_rgba8(
                    &rgba,
                    w,
                    h,
                    &effective_frame,
                    params.width,
                    params.height,
                )
                .map_err(Error::Config)?;
                if extras.has_edit_target
                    && outpaint_paste_allowed(
                        outpaint_mask.as_deref(),
                        &effective_frame,
                        w,
                        h,
                        params.width,
                        params.height,
                    )
                {
                    raw_edit_source = Some(
                        SourceImage::rgba8(
                            params.width as usize,
                            params.height as usize,
                            full_rgba.clone(),
                        )
                        .map_err(|e| Error::Config(e.to_string()))?,
                    );
                }
                let (ref_w, ref_h) = resolve_qwen2_reference_encode_dimensions(
                    idx,
                    w,
                    h,
                    params.width,
                    params.height,
                    extras,
                )?;
                // QC-7 + cm-013 (QS-1/QP-3): frame premultiplied RGBA for the 4-channel VAE while
                // keeping the composited-over-white RGB copy for Qwen3-VL, both at the canvas-aligned
                // `(ref_w, ref_h)` so MRoPE coordinates match the output grid 1:1.
                let (vlm_rgb, vae_rgba) = if (ref_w, ref_h) == (params.width, params.height) {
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
                    .map_err(Error::Config)?;
                    let ref_rgba =
                        prepare_edit_frame_rgba8(&rgba, w, h, &effective_frame, ref_w, ref_h)
                            .map_err(Error::Config)?;
                    (prepared_ref.rgb, ref_rgba)
                };
                ref_rgb_for_llm.push((ref_w, ref_h, vlm_rgb));
                ref_sources.push(
                    SourceImage::rgba8(ref_w as usize, ref_h as usize, vae_rgba)
                        .map_err(|e| Error::Config(e.to_string()))?,
                );
                continue;
            }
        }
        // cr-399 + cm-013 (QS-1/QP-3): pass the exact same dimensions to BOTH Qwen3-VL and the VAE
        // (matching upstream `pipeline_qwenimage21.py:665-672`) so Qwen3-VL `<|image_pad|>` slots
        // align 1:4 with the VAE latent grid and `upscale` / `<edit:>` slot 0 MRoPE coordinates
        // align 1:1 with the output canvas. Plain references and secondary references stay 1 MP.
        let (target_w, target_h) = resolve_qwen2_reference_encode_dimensions(
            idx,
            w,
            h,
            params.width,
            params.height,
            extras,
        )?;
        let (resized_rgba, resized_rgb) = resize_rgba8_and_rgb8(&rgba, w, h, target_w, target_h)?;
        ref_rgb_for_llm.push((target_w, target_h, resized_rgb));
        ref_sources.push(
            SourceImage::rgba8(target_w as usize, target_h as usize, resized_rgba)
                .map_err(|e| Error::Config(e.to_string()))?,
        );
    }

    if !ref_sources.is_empty() {
        let ref_dims: Vec<String> = ref_sources
            .iter()
            .map(|s| format!("{}x{}", s.width, s.height))
            .collect();
        tracing::info!(
            canvas_w = params.width,
            canvas_h = params.height,
            has_edit_target = extras.has_edit_target,
            upscale = extras.upscale,
            has_edit_frame = extras.edit_frame.is_some(),
            ref_encode_dims = ?ref_dims,
            "Qwen-Image 2.1 resolved canvas and reference encode dimensions"
        );
    }

    // 2. Encode the prompt (with cl-1431 renumbered labels / upscale shift / transparent wrapper).
    let effective_prompt = format_qwen_image_2_effective_prompt(&params.prompt, extras);
    let text_hs = prepare_qwen_image_2_conditioning_cached(
        &effective_prompt,
        &ref_rgb_for_llm,
        cfg.context_in_dim as usize,
        llm_cfg,
        llm_cache,
        None,
    )?;

    // 3. Encode optional reference images via wired QwenImage21Vae with VRAM guard + exact halo
    //    row-strip OOM fallback (`QV-7`, keeping 4 MP `upscale` under 6 GiB VRAM).
    let (ref_grids, ref_latents_bf16) = if !ref_sources.is_empty() {
        let refs: Vec<&SourceImage> = ref_sources.iter().collect();
        let engine_for_encode = Arc::clone(pipeline.engine());
        let max_ref_w = ref_sources.iter().map(|s| s.width as u32).max().unwrap_or(0);
        let max_ref_h = ref_sources.iter().map(|s| s.height as u32).max().unwrap_or(0);
        let needed_encode_bytes =
            QwenImage21Vae::estimate_untiled_encode_vram_bytes(max_ref_w, max_ref_h);
        let (grids, bytes) = decode_with_vram_guard_and_retry(
            "qwen-image-2-vae-encode",
            needed_encode_bytes,
            || query_engine_free_vram(&engine_for_encode),
            |force_llm| {
                reclaim_vram_for_vae_decode(
                    &engine_for_encode,
                    needed_encode_bytes,
                    llm_cache,
                    force_llm,
                );
            },
            |is_retry| {
                let use_strips = is_retry
                    || query_engine_free_vram(&engine_for_encode)
                        .is_some_and(|free| free < needed_encode_bytes);
                let strip_cfg = use_strips.then(RowStripConfig::default);
                pipeline
                    .encode_reference_images_with_strip_cfg(&refs, strip_cfg.as_ref())
                    .map_err(|e| map_qwen2_vae_err("encode", e))
            },
        )?;
        (grids, Some(bytes))
    } else {
        (Vec::new(), None)
    };

    let h_lat = (params.height / vae_scale) as usize;
    let w_lat = (params.width / vae_scale) as usize;
    let img_tokens = h_lat * w_lat;
    let in_c = cfg.packed_in_channels() as usize;

    let sigmas = if let Some(plan) = pipeline.adapters().pdd_plan() {
        plan.sigmas.clone()
    } else {
        build_qwen2_schedule(
            &QwenImage2SchedulerConfig::base_21(),
            params.steps.max(1),
            img_tokens,
        )
    };
    let steps_per_img = sigmas.len().saturating_sub(1).max(1) as u64;
    let actual_steps = steps_per_img as usize;
    // LoRA execution mode follows the real step count (#4812).
    pipeline.engine().set_planned_denoise_steps(Some(actual_steps));
    let num_images = params.num_images.max(1);
    let total_steps_all = steps_per_img * u64::from(num_images);

    let attn_mask_bool = normalize_qwen2_attention_mask(text_hs.attention_mask.as_deref());

    let mut images = Vec::with_capacity(num_images as usize);
    let mut peak_vram_bytes = 0u64;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), String::new(), actual_steps, true, peak_vram_bytes));
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let noise_f32 = deterministic_gaussian_f32(img_seed ^ 0x5157_454e_3200_0001, img_tokens * in_c);
        let latents_bf16: Vec<u8> = noise_f32
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();

        let opts = Qwen2DenoiseOptions {
            reference_latents_bf16: ref_latents_bf16.as_deref(),
            reference_grids: &ref_grids,
            image_pad_mask: text_hs.image_pad_mask.as_deref(),
            encoder_hidden_states_mask: attn_mask_bool.as_deref(),
            ..Qwen2DenoiseOptions::default()
        };

        let mut cbs = IpcStepCallbacks::new(
            request_id,
            "denoising",
            u64::from(img_idx) * steps_per_img,
            Some(total_steps_all),
            Arc::clone(&cancel_flag),
            writer,
        );

        let attn_policy = crate::resolve_image_attention_policy_for_lane(
            extras.profile,
            extras.attention_backend,
            pipeline.engine().arch(),
            dit_lane,
        )?;
        let denoise_res = pipeline.denoise_with_options(
            &latents_bf16,
            &text_hs.hidden_states_bf16,
            params.width,
            params.height,
            text_hs.seq_len,
            &sigmas,
            QuantPolicy::auto(),
            attn_policy,
            &opts,
            &mut cbs,
        );
        if let Some(io_err) = cbs.take_io_error() {
            return Err(Error::Io(io_err));
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), String::new(), actual_steps, true, peak_vram_bytes));
        }
        let (denoised_latents, _step_ms, telemetry, _kv_spec) = denoise_res?;
        peak_vram_bytes = peak_vram_bytes.max(telemetry.scratch_high_water_bytes as u64);

        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), String::new(), actual_steps, true, peak_vram_bytes));
        }

        let decode_t0 = Instant::now();
        // Owner decision (2026-12-18): keep raw model output (no paste-back); the original goes
        // back only inside an explicit outpaint's own region (`raw_edit_source` is set only then).
        let keep_src = if extras.has_edit_target && !extras.upscale {
            raw_edit_source.as_ref()
        } else {
            None
        };
        let engine_for_decode = Arc::clone(pipeline.engine());
        let needed_decode_bytes =
            QwenImage21Vae::estimate_untiled_decode_vram_bytes(params.width, params.height);
        let (decoded, _raw_f32) = decode_with_vram_guard_and_retry(
            "qwen-image-2",
            needed_decode_bytes,
            || query_engine_free_vram(&engine_for_decode),
            |force_llm| {
                reclaim_vram_for_vae_decode(
                    &engine_for_decode,
                    needed_decode_bytes,
                    llm_cache,
                    force_llm,
                );
            },
            |is_retry| {
                let strip_cfg = is_retry.then(RowStripConfig::default);
                pipeline
                    .decode_latents(
                        &denoised_latents,
                        params.width,
                        params.height,
                        strip_cfg.as_ref(),
                    )
                    .map_err(|e| map_qwen2_vae_err("decode", e))
            },
        )?;
        let out_w = decoded.width;
        let out_h = decoded.height;
        let mut rgba = decoded.into_rgba8();
        if let Some(mask) = outpaint_mask.as_deref()
            && keep_src.is_some()
        {
            rgba = maybe_preserve_edit_rgba8_masked(
                keep_src,
                Some(mask),
                rgba,
                out_w,
                out_h,
                "qwen-image-2",
            )?;
        }

        let encoded_bytes = encode_rgba_with_format(&rgba, out_w, out_h, extras.output_format)?;
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), String::new(), actual_steps, true, peak_vram_bytes));
        }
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
            png_bytes: encoded_bytes,
            width: out_w,
            height: out_h,
            seed: img_seed,
        });
    }

    Ok((images, effective_prompt, actual_steps, false, peak_vram_bytes))
}

/// Build the deterministic runtime adapter fingerprint list for hot-swapping
/// [`Qwen2AdapterStack`] on a warm [`WarmQwenImage2Runner`] without invalidating base DiT weights.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn qwen_image_2_adapter_keys(
    adapter_slots: &[QwenImage2AdapterSlot],
    turbo: bool,
) -> Vec<WarmAdapterKey> {
    adapter_slots
        .iter()
        .filter_map(|slot| match slot.kind {
            QwenImage2AdapterKind::ComposedView => Some(WarmAdapterKey::new(
                slot.slot_name.clone(),
                slot.sha256.clone(),
                "composed_view",
                1.0,
            )),
            QwenImage2AdapterKind::FunAccPdd if !turbo && is_builtin_turbo_slot(&slot.slot_name) => {
                None
            }
            QwenImage2AdapterKind::FunAccPdd => Some(WarmAdapterKey::new(
                slot.slot_name.clone(),
                slot.sha256.clone(),
                "fun_acc_pdd",
                1.0,
            )),
            QwenImage2AdapterKind::StandardLora => Some(WarmAdapterKey::new(
                slot.slot_name.clone(),
                slot.sha256.clone(),
                "standard_lora",
                1.0,
            )),
        })
        .collect()
}

/// Bounded LRU cache of pre-parsed `(Qwen2AdapterStack, Arc<LoraSet>)` bundles kept on a warm
/// [`WarmQwenImage2Runner`] so toggling `turbo=true <-> turbo=false` (or swapping between cached
/// LoRA stacks) moves parsed `FunAccPddOverlay` weights in O(1) (`< 1 ms`, zero checkpoint re-read
/// and zero 690 MB host tensor clone).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Qwen2AdapterStackCache {
    capacity: usize,
    entries: Vec<(Vec<WarmAdapterKey>, Qwen2AdapterStack, Arc<LoraSet>)>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl Qwen2AdapterStackCache {
    const DEFAULT_CAPACITY: usize = 4;

    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
        }
    }

    pub(crate) fn take(
        &mut self,
        key: &[WarmAdapterKey],
    ) -> Option<(Qwen2AdapterStack, Arc<LoraSet>)> {
        let pos = self.entries.iter().position(|(k, _, _)| k.as_slice() == key)?;
        let (_, stack, lora_set) = self.entries.remove(pos);
        Some((stack, lora_set))
    }

    pub(crate) fn stash(
        &mut self,
        key: Vec<WarmAdapterKey>,
        stack: Qwen2AdapterStack,
        lora_set: Arc<LoraSet>,
    ) {
        // Don't waste a cache slot on an empty stack (trivial to recreate in nanoseconds).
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

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Hot-swap `pipeline`'s active adapter state from `active_key` to `requested_key`:
    /// - Stashes the outgoing non-empty `(Qwen2AdapterStack, Arc<LoraSet>)` in O(1) without cloning.
    /// - Reuses a cached entry for `requested_key` on hit (`< 1 ms`), otherwise invokes `load_fn`.
    /// Returns `Ok(true)` on cache hit and `Ok(false)` on cache miss.
    pub(crate) fn swap_on_pipeline<F>(
        &mut self,
        pipeline: &mut QwenImage2Pipeline,
        active_key: &mut Vec<WarmAdapterKey>,
        requested_key: &[WarmAdapterKey],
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

/// Build the base-only [`WarmRunnerKey`] for Qwen-Image 2.1 (`QwenImage2Pipeline` + `QwenImage21Vae`).
///
/// Owner decision (2026-12-10, #4296): `adapter_slots` and `turbo` are intentionally excluded
/// because Qwen-Image 2.1 base weights are immutable and `Qwen2AdapterStack` hot-swaps in place.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_qwen_image_2_warm_key(
    device: i32,
    _vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    _adapter_slots: &[QwenImage2AdapterSlot],
    _turbo: bool,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::QwenImage2,
        device,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
}

/// Resident GPU runner for `ModelFamily::QwenImage2` cached across warm invokes.
#[cfg(feature = "cuda")]
pub struct WarmQwenImage2Runner {
    engine: Arc<Engine>,
    pipeline: QwenImage2Pipeline,
    dit_lane: strassen::QuantLane,
    active_adapters: Vec<WarmAdapterKey>,
    adapter_cache: Qwen2AdapterStackCache,
}

#[cfg(not(feature = "cuda"))]
pub struct WarmQwenImage2Runner {
    _unused: (),
}

impl Runner for WarmQwenImage2Runner {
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

/// Strict serde wire schema for `qwen-image-2` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct QwenImage2WireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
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
    turbo: Option<Value>,
    #[serde(default)]
    num_images: Option<Value>,
    #[serde(default)]
    batch_size: Option<Value>,
    #[serde(default)]
    edit_frame: Option<Value>,
    #[serde(default)]
    transparent: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    reference_images: Option<Value>,
    #[serde(default)]
    references: Option<Value>,
    #[serde(default)]
    pictures: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
}

/// Strongly-typed `qwen-image-2` request parsed and validated by [`QwenImage2App`].
#[derive(Debug, Clone)]
pub struct QwenImage2AppRequest {
    pub params: GenerationParams,
    pub extras: QwenImage2RequestExtras,
}

impl<'de> Deserialize<'de> for QwenImage2AppRequest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let sanitized = strip_unconsumed_host_fields(
            &normalized,
            &["edit_frame", "profile", "attention_backend", "attention_kernel"],
        );
        if sanitized
            .as_object()
            .is_some_and(|o| o.contains_key("keep_unchanged"))
        {
            return Err(serde::de::Error::custom(QWEN2_RETIRED_KEEP_UNCHANGED_MSG));
        }
        let _wire: QwenImage2WireRequest = serde_json::from_value(sanitized.clone())
            .map_err(serde::de::Error::custom)?;
        let extras = QwenImage2RequestExtras::from_payload_with_entrypoint(
            &sanitized,
            "generate",
            &StagedInputs::empty(),
        )
        .map_err(serde::de::Error::custom)?;
        let params = parse_generation_params(
            &sanitized,
            "generate",
            ModelFamily::QwenImage2,
            "qwen-image-2.1",
        )
        .map_err(serde::de::Error::custom)?;
        Ok(Self { params, extras })
    }
}

/// `ModelApp` implementation for `qwen-image-2` (`cr-362`).
pub struct QwenImage2App;

const QWEN_IMAGE_2_COMMON_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "aspect_ratio",
    "megapixels",
    "width",
    "height",
    "seed",
    "steps",
    "num_inference_steps",
    "turbo",
    "num_images",
    "batch_size",
    "edit_frame",
    "transparent",
    "reference_images",
    "references",
    "pictures",
    "output_format",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const QWEN_IMAGE_2_UPSCALE_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "aspect_ratio",
    "megapixels",
    "width",
    "height",
    "seed",
    "steps",
    "num_inference_steps",
    "turbo",
    "num_images",
    "batch_size",
    "edit_frame",
    "transparent",
    "image",
    "reference_images",
    "references",
    "pictures",
    "output_format",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const QWEN_IMAGE_2_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: QWEN_IMAGE_2_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "generate_turbo",
        aliases: &[],
        fields: QWEN_IMAGE_2_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "image",
        aliases: &[],
        fields: QWEN_IMAGE_2_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "upscale",
        aliases: &[],
        fields: QWEN_IMAGE_2_UPSCALE_FIELDS,
    },
];

impl ModelApp for QwenImage2App {
    const FAMILY: &'static str = "qwen-image-2";
    type Request = QwenImage2AppRequest;
    type Runner = WarmQwenImage2Runner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: QWEN_IMAGE_2_ENTRYPOINTS,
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
        // Rule #2: check retired `keep_unchanged` before `deny_unknown_fields` so callers receive
        // the explicit actionable refusal message.
        if normalized
            .as_object()
            .is_some_and(|o| o.contains_key("keep_unchanged"))
        {
            return Err(QWEN2_RETIRED_KEEP_UNCHANGED_MSG.to_owned());
        }
        let _wire: QwenImage2WireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid qwen-image-2 request: {e}"))?;
        let extras =
            QwenImage2RequestExtras::from_payload_with_entrypoint(&normalized, entrypoint, staged)?;
        let params = parse_generation_params(
            &normalized,
            entrypoint,
            ModelFamily::QwenImage2,
            meta.variant_name,
        )?;
        if matches!(meta.output_schema, Some(OutputSchema::Single(_))) && params.num_images > 1 {
            return Err(format!(
                "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                entrypoint, params.num_images
            ));
        }
        let pre_encode_query = if !extras.reference_images.is_empty() {
            None
        } else {
            let effective_prompt = format_qwen_image_2_effective_prompt(&params.prompt, &extras);
            Some(LlmHiddenStateQuery::qwen_image_2(
                &effective_prompt,
                Vec::new(),
                0,
                None,
            ))
        };
        let adjustments = params.adjustments.clone();
        Ok((
            QwenImage2AppRequest { params, extras },
            adjustments,
            pre_encode_query,
        ))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.extras.resolve_inputs(staged)
    }

    fn denoise_geometry(req: &Self::Request) -> Option<DenoiseGeometry> {
        // QP-11 / cm-013: plan memory using Qwen-Image 2.1's actual resolved canvas dimensions,
        // real per-picture token counts (canvas-aligned for `upscale` / `<edit:>` / `edit_frame`
        // slot 0 via `resolve_qwen2_reference_encode_dimensions`; ~1 MP per other reference),
        // and actual prompt text budget rather than FLUX.2's placeholder.
        let src_dims = req
            .extras
            .reference_images
            .first()
            .and_then(ImageInputSource::probe_dimensions);
        let (eff_w, eff_h) = resolve_qwen_image_2_upscale_dimensions(
            req.params.width,
            req.params.height,
            &req.extras,
            src_dims,
        )
        .unwrap_or((req.params.width, req.params.height));
        let mut ref_tokens = 0u32;
        for (idx, src) in req.extras.reference_images.iter().enumerate() {
            let (tw, th) = match src.probe_dimensions() {
                Some((rw, rh)) => resolve_qwen2_reference_encode_dimensions(
                    idx,
                    rw,
                    rh,
                    eff_w,
                    eff_h,
                    &req.extras,
                )
                .unwrap_or((eff_w, eff_h)),
                None if idx == 0
                    && (req.extras.upscale
                        || req.extras.has_edit_target
                        || req.extras.edit_frame.is_some()) =>
                {
                    if u64::from(eff_w).saturating_mul(u64::from(eff_h)) <= QWEN2_MAX_PIXELS {
                        (eff_w, eff_h)
                    } else {
                        resolve_qwen_image_2_size(eff_w, eff_h, 16.0).unwrap_or((eff_w, eff_h))
                    }
                }
                // Default 1 MP reference (`1024×1024 / 16² = 4,096` latent tokens).
                None => (1024, 1024),
            };
            let pic_tokens = (tw / QWEN2_VAE_SCALE_FACTOR)
                .max(1)
                .saturating_mul((th / QWEN2_VAE_SCALE_FACTOR).max(1));
            ref_tokens = ref_tokens.saturating_add(pic_tokens);
        }
        let effective_prompt =
            format_qwen_image_2_effective_prompt(&req.params.prompt, &req.extras);
        Some(
            DenoiseGeometry::image(eff_w, eff_h)
                .with_text_tokens(estimate_qwen2_text_tokens(&effective_prompt))
                .with_reference_tokens(ref_tokens),
        )
    }

    fn summary_features(req: &Self::Request, meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(req.params.width));
        features.insert("height".into(), Value::from(req.params.height));
        features.insert("steps".into(), Value::from(req.params.steps));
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
        features.insert(
            "reference_count".into(),
            Value::from(req.extras.reference_images.len()),
        );
        if req.extras.has_edit_target
            && req.extras.edit_frame.is_some_and(|f| f.has_outpaint())
        {
            features.insert("edit_preserve".into(), Value::from(true));
        }
        if req.extras.transparent {
            features.insert("transparent".into(), Value::from(true));
        }
        features
    }

    fn key(bind: &AppBinding<'_>, req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let (active_dit, active_vae) = bind.select_dit_and_vae(req.params.turbo);
        let vae_sha = active_vae
            .as_ref()
            .map(|ck| ck.id().sha256.as_str())
            .or_else(|| {
                active_dit
                    .header()
                    .component("vae")
                    .is_some()
                    .then_some(active_dit.id().sha256.as_str())
            })
            .unwrap_or("");
        build_qwen_image_2_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            &active_dit.id().sha256,
            vae_sha,
            &[],
            req.params.turbo,
            QuantPolicy::auto(),
        )
    }

    fn load(bind: &AppBinding<'_>, key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let active_dit = bind
                .find_checkpoint_by_sha(&key.primary_sha256)
                .unwrap_or_else(|| Arc::clone(&bind.primary_checkpoint));
            let vae_source = bind
                .find_checkpoint_by_sha(&key.vae_sha256)
                .or_else(|| {
                    active_dit
                        .header()
                        .component("vae")
                        .is_some()
                        .then(|| Arc::clone(&active_dit))
                })
                .ok_or_else(|| {
                    Error::Config(
                        "Qwen-Image 2.1 checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                            .into(),
                    )
                })?;

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let dit_comp = active_dit
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = QwenImage2Config::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&active_dit),
                "transformer",
                QuantPolicy::auto(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let weights = QwenImage2Weights::load(&dit_cfg, &dit_loader)?;
            let dit_lane = dit_loader.dominant_lane();

            let vae_comp = vae_source
                .component("vae")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
                .unwrap_or_else(|_| QwenImage21VaeConfig::qwen_image_21());
            let vae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                vae_source,
                "vae",
                QuantPolicy::force_bf16(),
            )?;
            let vae = Arc::new(
                QwenImage21Vae::load(vae_cfg, &vae_loader)
                    .map_err(|e| Error::Weights(format!("Qwen-Image 2.1 VAE load failed: {e}")))?,
            );

            let pipeline = QwenImage2Pipeline::new(Arc::clone(&engine), weights, true)
                .with_vae(vae)
                .with_adapters(Qwen2AdapterStack::default());
            Ok(WarmQwenImage2Runner {
                engine,
                pipeline,
                dit_lane,
                active_adapters: Vec::new(),
                adapter_cache: Qwen2AdapterStackCache::new(
                    Qwen2AdapterStackCache::DEFAULT_CAPACITY,
                ),
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, key, ctx);
            Err(Error::Unsupported(
                "Qwen-Image 2.1 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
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
            let bind = ctx.binding();
            let (active_dit, _) = bind.select_dit_and_vae(req.params.turbo);
            let adapter_slots = extract_qwen_image_2_adapter_slots(
                &active_dit,
                bind.active_slots().filter(|(k, _)| {
                    req.params.turbo || k.rsplit('.').next().unwrap_or(k) != "turbo_lora"
                }),
            );
            let requested_adapters = qwen_image_2_adapter_keys(&adapter_slots, req.params.turbo);
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let cache_hit = runner.adapter_cache.swap_on_pipeline(
                    &mut runner.pipeline,
                    &mut runner.active_adapters,
                    &requested_adapters,
                    || load_qwen_image_2_adapter_stack(&adapter_slots, req.params.turbo),
                )?;
                tracing::info!(
                    adapters = requested_adapters.len(),
                    turbo = req.params.turbo,
                    cache_hit,
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "Qwen-Image 2.1 hot-swapped runtime adapter stack on warm base runner (0 base weight reload)"
                );
            }

            let llm_cfg = ctx
                .llm_cfg()
                .ok_or_else(|| Error::Config("Qwen-Image 2.1 RunCtx missing llm_cfg".into()))?
                .clone();
            let llm_cache = ctx.llm_cache();
            let _incoming_engine_guard = llm_cache
                .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&runner.engine)));

            let request_id = ctx.request_id().to_owned();
            let cancel = ctx.cancel_token();
            let (images, encoded_prompt, actual_steps, cancelled, peak_vram_bytes) =
                execute_qwen_image_2_with_pipeline(
                    &request_id,
                    &mut runner.pipeline,
                    runner.dit_lane,
                    &req.params,
                    &req.extras,
                    &llm_cfg,
                    llm_cache,
                    cancel,
                    ctx.writer_mut(),
                )?;
            if cancelled {
                return Ok(AppOutputs::Cancelled { peak_vram_bytes });
            }
            let out_w = images.first().map_or(req.params.width, |i| i.width);
            let out_h = images.first().map_or(req.params.height, |i| i.height);
            let references =
                crate::media_io::bound_references(&req.extras.reference_images, req.extras.has_edit_target)?;
            Ok(AppOutputs::GeneratedImages {
                images,
                format: req.extras.output_format,
                prompt: encoded_prompt,
                width: out_w,
                height: out_h,
                steps: actual_steps,
                guidance_scale: 1.0,
                seed: req.params.seed,
                references,
                peak_vram_bytes,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (runner, req, ctx);
            Err(Error::Unsupported(
                "Qwen-Image 2.1 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

const QWEN2_REFERENCE_TARGET_AREA: f64 = (1024 * 1024) as f64;
const QWEN2_REFERENCE_ALIGN: u32 = 32;

/// Diffusers `calculate_dimensions(1024 * 1024, w / h)` snapped to multiples of `32` (min `32`).
pub(crate) fn calculate_qwen2_reference_dimensions(width: u32, height: u32) -> Result<(u32, u32)> {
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

/// Resolve the `(width, height)` used to encode reference picture `idx` for BOTH Qwen3-VL and
/// [`QwenImage21Vae`] (`cm-013` `QS-1`/`QP-3`, `cr-399`).
///
/// - `upscale` slot `0`: exact `(canvas_w, canvas_h)` (capped to `QWEN2_MAX_PIXELS` if a raw
///   request exceeds 16 MiP so `libmtmd` never silently shrinks the VLM copy).
/// - `<edit:>` / `edit_frame` slot `0` (`!extras.upscale`):
///   - When `edit_frame` is present or the source matches the canvas aspect ratio
///     (`!aspect_ratio_mismatches`), encodes at exact `(canvas_w, canvas_h)` (capped to
///     `QWEN2_MAX_PIXELS`) so MRoPE spatial coordinates `(r, c)` of the output grid and edited
///     reference grid align 1:1.
///   - When no `edit_frame` is present and the caller explicitly asked for a mismatched canvas
///     aspect ratio, preserves the edit source's own aspect ratio at the canvas's pixel area
///     (on the 32 px grid, `<= 16 MiP`) rather than cover-cropping the subject.
/// - Plain references (`!extras.has_edit_target && !extras.upscale && extras.edit_frame.is_none()`,
///   honoring Owner decision 2026-12-17 / 2026-12-18 neutral canvas) and secondary references
///   (`idx > 0`): 1 MP at the picture's own aspect ratio (`calculate_qwen2_reference_dimensions`).
pub(crate) fn resolve_qwen2_reference_encode_dimensions(
    idx: usize,
    src_w: u32,
    src_h: u32,
    canvas_w: u32,
    canvas_h: u32,
    extras: &QwenImage2RequestExtras,
) -> Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(Error::Config(format!(
            "Qwen-Image 2.1 reference image has zero dimension: {src_w}x{src_h}"
        )));
    }
    if idx == 0 && (extras.upscale || extras.has_edit_target || extras.edit_frame.is_some()) {
        if canvas_w == 0 || canvas_h == 0 {
            return Err(Error::Config(format!(
                "Qwen-Image 2.1 canvas has zero dimension: {canvas_w}x{canvas_h}"
            )));
        }
        let cap_canvas = || -> Result<(u32, u32)> {
            if u64::from(canvas_w).saturating_mul(u64::from(canvas_h)) <= QWEN2_MAX_PIXELS {
                Ok((canvas_w, canvas_h))
            } else {
                resolve_qwen_image_2_size(canvas_w, canvas_h, 16.0).map_err(Error::Config)
            }
        };
        if extras.upscale
            || extras.edit_frame.is_some()
            || !aspect_ratio_mismatches(src_w, src_h, canvas_w, canvas_h)
        {
            return cap_canvas();
        }
        let canvas_mp = (f64::from(canvas_w) * f64::from(canvas_h)) / ((1u64 << 20) as f64);
        return resolve_qwen_image_2_size(src_w, src_h, canvas_mp).map_err(Error::Config);
    }
    calculate_qwen2_reference_dimensions(src_w, src_h)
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
        .ok_or_else(|| Error::Config("Qwen-Image 2.1 RGBA byte length overflow".into()))?;
    if rgba.len() != expected_rgba {
        return Err(Error::Config(format!(
            "Qwen-Image 2.1 RGBA buffer length {} != expected {expected_rgba} for {src_w}x{src_h}",
            rgba.len()
        )));
    }
    let rgb_over_white = strassen_media::image::composite_rgba8_over_white(rgba);
    if src_w == dst_w && src_h == dst_h {
        return Ok((rgba.to_vec(), rgb_over_white));
    }
    let resized_rgba = strassen_media::resize::resize_cover_crop_rgba8(
        rgba,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        strassen_media::resize::RoundingMode::TiesToEven,
    )
    .map_err(|e| Error::Config(format!("Qwen-Image 2.1 premultiplied RGBA resize failed: {e}")))?;
    let resized_rgb_over_white = strassen_media::resize::resize_cover_crop_rgb8(
        &rgb_over_white,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        strassen_media::resize::RoundingMode::TiesToEven,
    )
    .map_err(|e| Error::Config(format!("Qwen-Image 2.1 VLM RGB resize failed: {e}")))?;
    Ok((resized_rgba, resized_rgb_over_white))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use qwen_image_2::{QwenImage2Config, QwenImage2Variant};
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};

    use std::path::PathBuf;

    use super::*;

    #[test]
    fn qwen_image_2_refuses_missing_conditioning_endpoint() {
        // Refuses silent fallback when no cozy-llama socket or precomputed file is configured.
        assert!(
            prepare_qwen_image_2_conditioning_cached(
                "missing llm",
                &[],
                32,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn qwen_image_2_reference_dimensions_snap_1500x2000_to_896x1184_multiple_of_32() {
        let (w, h) = calculate_qwen2_reference_dimensions(1500, 2000).unwrap();
        assert_eq!((w, h), (896, 1184));
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert_eq!(w % 16, 0);
        assert_eq!(h % 16, 0);

        // Square input snaps to 1024x1024; extreme aspect ratios clamp to min 32; zero dims fail.
        assert_eq!(calculate_qwen2_reference_dimensions(1024, 1024).unwrap(), (1024, 1024));
        let (min_w, min_h) = calculate_qwen2_reference_dimensions(1, 5000).unwrap();
        assert!(min_w >= 32 && min_w % 32 == 0);
        assert!(min_h >= 32 && min_h % 32 == 0);
        assert!(calculate_qwen2_reference_dimensions(0, 100).is_err());

        // Resizing RGBA8 preserves full RGBA for the 64-ch VAE while compositing VLM RGB over pure white!
        let src_rgba = [64u8, 128, 192, 200].repeat(15 * 20);
        let (out_rgba, out_rgb) = resize_rgba8_and_rgb8(&src_rgba, 15, 20, 32, 64).unwrap();
        assert_eq!(out_rgba.len(), 32 * 64 * 4);
        assert_eq!(out_rgb.len(), 32 * 64 * 3);
        assert!(out_rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 200));
        // Expected white-composited channels for (64, 128, 192, a=200):
        // R=(64*200+255*55+127)/255=105, G=(128*200+255*55+127)/255=155, B=(192*200+255*55+127)/255=206
        assert!(out_rgb.as_chunks::<3>().0.iter().all(|px| {
            (i16::from(px[0]) - 105).abs() <= 1
                && (i16::from(px[1]) - 155).abs() <= 1
                && (i16::from(px[2]) - 206).abs() <= 1
        }));

        // Same-size RGBA8 with alpha=0 black background composites to pure white [255, 255, 255] for VLM
        // while keeping original RGBA untouched for the RGBA VAE.
        let cutout_rgba = vec![
            0, 0, 0, 0,       // transparent black background -> white [255, 255, 255]
            100, 50, 0, 128,  // semi-transparent -> composited over white
            10, 20, 30, 255,  // opaque -> unchanged [10, 20, 30]
            0, 0, 0, 0,       // transparent black background -> white [255, 255, 255]
        ];
        let (same_rgba, same_rgb) = resize_rgba8_and_rgb8(&cutout_rgba, 2, 2, 2, 2).unwrap();
        assert_eq!(same_rgba, cutout_rgba);
        assert_eq!(&same_rgb[0..3], &[255, 255, 255]);
        assert_eq!(&same_rgb[3..6], &[177, 152, 127]);
        assert_eq!(&same_rgb[6..9], &[10, 20, 30]);
        assert_eq!(&same_rgb[9..12], &[255, 255, 255]);
    }

    #[test]
    fn qwen_image_2_retires_keep_unchanged_and_wires_edit_role_and_reference_framing() {
        let inputs = StagedInputs::empty();
        // 1. Plain T2I -> has_edit_target == false
        let t2i = QwenImage2RequestExtras::from_payload(&serde_json::json!({}), &inputs).unwrap();
        assert!(!t2i.has_edit_target);

        // 2. Plain `<name>` reference-only run: the prompt reaches Qwen3-VL as written; a
        //    reference's description is never appended.
        let ref_only = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": {
                    "text": "place <hero> in a sunlit alpine meadow",
                    "references": [
                        {
                            "key": "hero",
                            "type": "image",
                            "file": "hero.png",
                            "description": "woman in a cobalt coat",
                            "role": "reference"
                        }
                    ]
                }
            }),
            &inputs,
        )
        .unwrap();
        assert!(!ref_only.has_edit_target);
        assert_eq!(ref_only.reference_keys, vec!["hero"]);
        let framed = format_qwen_image_2_effective_prompt(
            "place <image1> in a sunlit alpine meadow",
            &ref_only,
        );
        assert_eq!(framed, "place <image1> in a sunlit alpine meadow");

        // 3. `<edit:name>` run (`role == "edit"`) at index 1 promotes to index 0, sets
        //    `has_edit_target == true`, and renumbers `<imageN>` / `Picture N` labels so words
        //    still point at the exact same pictures (`cl-1431` `QP-5`/`QC-6`).
        let edit_req = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": {
                    "text": "add <image1> onto <image2>",
                    "references": [
                        { "key": "hat", "type": "image", "file": "hat.png", "role": "reference", "description": "felt hat" },
                        { "key": "scene", "type": "image", "file": "scene.png", "role": "edit" }
                    ]
                }
            }),
            &inputs,
        )
        .unwrap();
        assert!(edit_req.has_edit_target);
        assert_eq!(edit_req.promoted_edit_from_index, Some(1));
        assert_eq!(edit_req.reference_keys, vec!["scene", "hat"]);
        assert_eq!(
            format_qwen_image_2_effective_prompt("add <image1> onto <image2>", &edit_req),
            "add <image2> onto <image1>"
        );
        assert_eq!(
            format_qwen_image_2_effective_prompt("Keep Picture 1's hat on Picture 2", &edit_req),
            "Keep Picture 2's hat on Picture 1"
        );

        // When `edit` is already at slot 0, labels stay untouched.
        let edit_slot0 = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": {
                    "text": "add <image2> onto <image1>",
                    "references": [
                        { "key": "scene", "type": "image", "file": "scene.png", "role": "edit" },
                        { "key": "hat", "type": "image", "file": "hat.png", "role": "reference" }
                    ]
                }
            }),
            &inputs,
        )
        .unwrap();
        assert_eq!(edit_slot0.promoted_edit_from_index, None);
        assert_eq!(
            format_qwen_image_2_effective_prompt("add <image2> onto <image1>", &edit_slot0),
            "add <image2> onto <image1>"
        );

        // 4. Rule-2 retired-key refusal: `keep_unchanged` fails loudly even when `false` or `null`!
        for retired_val in [
            serde_json::json!(true),
            serde_json::json!(false),
            serde_json::Value::Null,
        ] {
            let err = QwenImage2RequestExtras::from_payload(
                &serde_json::json!({ "keep_unchanged": retired_val }),
                &inputs,
            )
            .unwrap_err();
            assert!(err.contains("keep_unchanged"), "{err}");
            assert!(err.contains("<edit:name>"), "{err}");
            assert!(!err.contains("automatic detail preservation"), "{err}");
            assert!(!err.contains("Owner decision"), "{err}");
            assert!(!err.contains("2026-"), "{err}");
        }

        // 5. Top-level `image` is rejected on non-upscale entrypoints (`QS-3`/`QC-9`).
        assert!(
            QwenImage2RequestExtras::from_payload(
                &serde_json::json!({ "image": { "file": "plate.png", "role": "edit" } }),
                &inputs,
            )
            .is_err()
        );
    }

    #[test]
    fn qwen_image_2_adapter_slot_extraction_and_fun_acc_pdd_stack_loading() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let bf16 = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect()
        };

        // 1. Primary base checkpoint (must be skipped by slot extraction).
        let base_obj = store.put_bytes(&[0u8; 64]).unwrap();
        let base_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("qwen-image-2", "1", "QwenImage21Transformer2DModel"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "img_in.weight".into(),
                dtype: TfDtype::BF16,
                shape: vec![8, 4],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 64,
                }),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let base_hdr =
            Header::new(vec![base_obj], None, vec![base_comp], Metadata::new()).unwrap();
        let base_ref = store.put_bytes(&base_hdr.to_cbor().unwrap()).unwrap();
        let primary_ck = Arc::new(store.checkpoint_by_digest(&base_ref.sha256).unwrap());

        // 2. Fun Acc PDD checkpoint (`proj_out.heads` + `pdd_config.json` + LoRA pair).
        let (steps, out_c, d, r) = (4usize, 4usize, 8usize, 2usize);
        let mut fun_chunk = Vec::new();
        let mut push = |vals: &[f32]| -> (u64, u64) {
            let rem = fun_chunk.len() % 4096;
            if rem != 0 {
                fun_chunk.resize(fun_chunk.len() + (4096 - rem), 0);
            }
            let off = fun_chunk.len() as u64;
            let raw = bf16(vals);
            fun_chunk.extend_from_slice(&raw);
            (off, raw.len() as u64)
        };
        let (h_off, h_len) = push(&vec![0.1_f32; steps * out_c * d]);
        let (a_off, a_len) = push(&vec![0.25_f32; r * d]);
        let (b_off, b_len) = push(&vec![-0.25_f32; d * r]);
        let fun_obj = store.put_bytes(&fun_chunk).unwrap();
        let pdd_json = serde_json::json!({
            "pdd_num_steps": 4,
            "pdd_block_size": 1,
            "pdd_sigmas": [1.0, 0.85, 0.65, 0.35, 0.0],
        });
        let pdd_asset = store
            .put_bytes(&serde_json::to_vec(&pdd_json).unwrap())
            .unwrap();
        let mut fun_cfg = Config::new();
        fun_cfg.insert("r".into(), serde_json::json!(r));
        fun_cfg.insert("lora_alpha".into(), serde_json::json!(4.0));
        let mut fun_assets = BTreeMap::new();
        fun_assets.insert("pdd_config.json".into(), pdd_asset);
        let fun_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("qwenimage21.lora", "1", "FunAccPdd"),
            config: fun_cfg,
            tensors: vec![
                TfTensor {
                    key: "proj_out.heads".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![steps as u64, out_c as u64, d as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: h_off,
                        length: h_len,
                    }),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_A.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, d as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_B.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![d as u64, r as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: b_len,
                    }),
                },
            ],
            assets: fun_assets,
            ..Default::default()
        };
        let fun_hdr =
            Header::new(vec![fun_obj.clone()], None, vec![fun_comp], Metadata::new()).unwrap();
        let fun_ref = store.put_bytes(&fun_hdr.to_cbor().unwrap()).unwrap();
        let fun_ck = Arc::new(store.checkpoint_by_digest(&fun_ref.sha256).unwrap());

        // 3. Standard LoRA checkpoint (no `proj_out.heads`, no `pdd_config.json`).
        let std_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("qwenimage21.lora", "1", "RestoreLora"),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "transformer_blocks.0.attn.to_k.lora_A.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, d as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_k.lora_B.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![d as u64, r as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: b_len,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let std_hdr =
            Header::new(vec![fun_obj.clone()], None, vec![std_comp], Metadata::new()).unwrap();
        let std_ref = store.put_bytes(&std_hdr.to_cbor().unwrap()).unwrap();
        let std_ck = Arc::new(store.checkpoint_by_digest(&std_ref.sha256).unwrap());

        let slots = extract_qwen_image_2_adapter_slots(
            &primary_ck,
            [
                ("model", &primary_ck),
                ("turbo_lora", &fun_ck),
                ("restore_lora", &std_ck),
            ],
        );
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].slot_name, "restore_lora");
        assert_eq!(slots[0].kind, QwenImage2AdapterKind::StandardLora);
        assert_eq!(slots[1].slot_name, "turbo_lora");
        assert_eq!(slots[1].kind, QwenImage2AdapterKind::FunAccPdd);

        // Turbo=true attaches BOTH Fun Acc PDD (with custom sigmas) AND standard LoRA.
        let turbo_stack = load_qwen_image_2_adapter_stack(&slots, true).unwrap();
        assert_eq!(
            turbo_stack.pdd_plan().unwrap().sigmas,
            vec![1.0, 0.85, 0.65, 0.35, 0.0]
        );
        assert!(turbo_stack.pdd_heads().is_some());
        assert_eq!(turbo_stack.caller_loras.len(), 1);
        assert_eq!(turbo_stack.compose_lora_set().len(), 2);

        // Turbo=false skips Fun Acc PDD while keeping standard LoRA.
        let base_stack = load_qwen_image_2_adapter_stack(&slots, false).unwrap();
        assert!(base_stack.pdd_plan().is_none());
        assert!(base_stack.pdd_heads().is_none());
        assert_eq!(base_stack.caller_loras.len(), 1);

        // Broken Fun Acc PDD slot (has proj_out.heads but missing pdd_config.json) fails loudly!
        let broken_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("qwenimage21.lora", "1", "FunAccPdd"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "proj_out.heads".into(),
                dtype: TfDtype::BF16,
                shape: vec![steps as u64, out_c as u64, d as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: h_off,
                    length: h_len,
                }),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let broken_hdr =
            Header::new(vec![fun_obj], None, vec![broken_comp], Metadata::new()).unwrap();
        let broken_ref = store.put_bytes(&broken_hdr.to_cbor().unwrap()).unwrap();
        let broken_ck = Arc::new(store.checkpoint_by_digest(&broken_ref.sha256).unwrap());
        let broken_slots =
            extract_qwen_image_2_adapter_slots(&primary_ck, [("turbo_lora", &broken_ck)]);
        assert_eq!(broken_slots.len(), 1);
        assert_eq!(broken_slots[0].kind, QwenImage2AdapterKind::FunAccPdd);
        assert!(load_qwen_image_2_adapter_stack(&broken_slots, true).is_err());
    }

    #[test]
    fn qwen_image_2_adapter_cache_reuses_parsed_fun_acc_pdd_overlay_across_turbo_toggles() {
        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = QwenImage2Config {
            variant: QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 4,
            out_channels: 4,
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
        let mut pipeline =
            QwenImage2Pipeline::synthetic(engine, dit_cfg.clone(), QuantLane::Bf16, 42, false)
                .unwrap();

        let turbo_key = vec![WarmAdapterKey::new(
            "turbo_lora",
            "sha256:fun-acc-0.1.1",
            "fun_acc_pdd",
            1.0,
        )];
        let base_key: Vec<WarmAdapterKey> = Vec::new();
        let mut active_key: Vec<WarmAdapterKey> = Vec::new();
        let mut cache = Qwen2AdapterStackCache::new(2);
        let mut parse_count = 0usize;

        // 1. First attach (`turbo=true`): cache miss -> parses FunAccPddOverlay once.
        let hit1 = cache
            .swap_on_pipeline(&mut pipeline, &mut active_key, &turbo_key, || {
                parse_count += 1;
                let overlay = FunAccPddOverlay::synthetic(&dit_cfg, 2, 2.0, 1.0, 101)
                    .map_err(|e| Error::Weights(e.to_string()))?;
                Ok(Qwen2AdapterStack::empty().with_turbo(overlay))
            })
            .unwrap();
        assert!(!hit1);
        assert_eq!(parse_count, 1);
        assert!(pipeline.adapters().pdd_heads().is_some());

        // 2. Detach (`turbo=false`): stashes parsed overlay into cache in O(1), installs empty stack.
        let hit2 = cache
            .swap_on_pipeline(&mut pipeline, &mut active_key, &base_key, || {
                Ok(Qwen2AdapterStack::empty())
            })
            .unwrap();
        assert!(!hit2);
        assert!(pipeline.adapters().pdd_heads().is_none());
        assert_eq!(cache.len(), 1);

        // 3. Re-attach (`turbo=true`): cache HIT -> ZERO re-parse, sub-50 ms O(1) swap!
        let t0 = Instant::now();
        let hit3 = cache
            .swap_on_pipeline(&mut pipeline, &mut active_key, &turbo_key, || {
                parse_count += 1;
                unreachable!("re-attaching cached FunAccPddOverlay must NOT re-parse checkpoint")
            })
            .unwrap();
        let swap_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(hit3);
        assert_eq!(parse_count, 1);
        assert!(pipeline.adapters().pdd_heads().is_some());
        assert!(
            swap_ms < 50.0,
            "cached FunAccPddOverlay re-attach took {swap_ms:.2} ms (must be < 50 ms)"
        );

        // 4. LRU capacity bound check: stashing > capacity evicts oldest entry cleanly.
        let other_key_a = vec![WarmAdapterKey::new("lora_a", "sha-a", "standard_lora", 1.0)];
        let other_key_b = vec![WarmAdapterKey::new("lora_b", "sha-b", "standard_lora", 1.0)];
        let other_key_c = vec![WarmAdapterKey::new("lora_c", "sha-c", "standard_lora", 1.0)];
        for k in [other_key_a, other_key_b, other_key_c] {
            cache
                .swap_on_pipeline(&mut pipeline, &mut active_key, &k, || {
                    Ok(Qwen2AdapterStack::empty())
                })
                .unwrap();
        }
        assert!(cache.len() <= 2);
    }

    #[test]
    fn qwen_image_2_composed_lora_view_routes_pdd_overlay_and_resolves_base_layer_weights() {
        use strassen::weights::CheckpointSpec;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let d = 32usize;
        let out_c = 4usize;
        let r = 2usize;
        let steps = 4usize;

        let bf16_zeros = |count: usize| vec![0u8; count * 2];
        let bf16_val = |v: f32, count: usize| {
            let bits = f32_to_bf16_bits(v).to_le_bytes();
            let mut out = Vec::with_capacity(count * 2);
            for _ in 0..count {
                out.extend_from_slice(&bits);
            }
            out
        };

        let mut blob = Vec::new();
        let mut push_blob = |bytes: &[u8]| -> (u64, u64) {
            let rem = blob.len() % 4096;
            if rem != 0 {
                blob.resize(blob.len() + (4096 - rem), 0);
            }
            let off = blob.len() as u64;
            blob.extend_from_slice(bytes);
            (off, bytes.len() as u64)
        };
        let (img_in_off, img_in_len) = push_blob(&bf16_zeros(d * out_c));
        let (a_off, a_len) = push_blob(&bf16_val(0.25, r * out_c));
        let (b_off, b_len) = push_blob(&bf16_val(0.5, d * r));
        let (h_off, h_len) = push_blob(&bf16_val(0.125, steps * out_c * d));
        let obj = store.put_bytes(&blob).unwrap();

        let pdd_json = br#"{"pdd_num_steps":4,"pdd_block_size":1,"pdd_sigmas":[1.0,0.8,0.6,0.3,0.0]}"#;
        let pdd_asset = store.put_bytes(pdd_json).unwrap();
        let graph_json = serde_json::to_vec(&serde_json::json!({
            "format": "cozy.model.lora/1",
            "layers": [{
                "component": "transformer",
                "target": "img_in",
                "adapter": "adapter_0",
                "rank": r,
                "alpha": r as f64,
                "strength": 1.0,
                "dtype": "bf16"
            }],
            "adapters": [{
                "ref": "alibaba-pai/qwen-image-2.1-fun-acc@0.1.1",
                "scale": 1.0,
                "kind": "lora",
                "component": "transformer",
                "source_component": "transformer",
                "family": "",
                "pdd": true
            }]
        }))
        .unwrap();
        let graph_asset = store.put_bytes(&graph_json).unwrap();

        let mut assets = BTreeMap::new();
        assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(), graph_asset);
        assets.insert("pdd_config.json".to_owned(), pdd_asset);

        // Simulate the composed virtual view produced by `engine::adapter::compose` when the user
        // runs `cozy run qwen-image-2/generate --lora alibaba-pai/qwen-image-2.1-fun-acc@0.1.1,1.0`:
        // `img_in.weight` was renamed to `img_in.base_layer.weight`, while LoRA A/B + PDD heads +
        // `pdd_config.json` + `model_adapters.json` are grafted onto `transformer`.
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::default(),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "img_in.base_layer.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![d as u64, out_c as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: img_in_off,
                        length: img_in_len,
                    }),
                },
                TfTensor {
                    key: "img_in.lora_A.adapter_0.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, out_c as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                TfTensor {
                    key: "img_in.lora_B.adapter_0.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![d as u64, r as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: b_len,
                    }),
                },
                TfTensor {
                    key: "proj_out.heads".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![steps as u64, out_c as u64, d as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: h_off,
                        length: h_len,
                    }),
                },
            ],
            assets,
            ..Component::default()
        };
        let hdr = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let composed_ck = Arc::new(store.checkpoint(&hdr_ref).unwrap());

        // 1. CheckpointSpec must resolve `img_in.weight` via `img_in.base_layer.weight` (fixing
        //    `checkpoint component "transformer" is missing required weight "img_in.weight"`).
        let spec = CheckpointSpec::from_header(composed_ck.header(), "transformer").unwrap();
        assert!(
            spec.contains_key("img_in.weight"),
            "CheckpointSpec must alias img_in.base_layer.weight -> img_in.weight"
        );

        // 2. `extract_qwen_image_2_adapter_slots` detects the composed view on `primary_checkpoint`.
        let slots = extract_qwen_image_2_adapter_slots(&composed_ck, [("model", &composed_ck)]);
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].kind, QwenImage2AdapterKind::ComposedView);

        // 3. Even with `turbo == false` (`qwen-image-2/generate --lora ...`), the PDD overlay is
        //    detected and routed into `turbo_lora` (with PDD plan sigmas + per-step heads + LoRA).
        let keys = qwen_image_2_adapter_keys(&slots, false);
        assert_eq!(keys.len(), 1);
        let stack = load_qwen_image_2_adapter_stack(&slots, false).unwrap();
        assert_eq!(
            stack.pdd_plan().expect("PDD plan must activate").sigmas,
            vec![1.0, 0.8, 0.6, 0.3, 0.0]
        );
        let heads = stack.pdd_heads().expect("PDD heads must activate");
        assert_eq!(heads.steps, steps);
        assert_eq!(heads.out_channels, out_c);
        assert_eq!(heads.hidden_dim, d);
        assert_eq!(stack.compose_lora_set().len(), 1);
        assert!(stack.turbo_lora.as_ref().unwrap().lora.get("img_in").is_some());
    }

    #[test]
    fn qwen_image_2_preserves_reference_keys_single_and_multi() {
        let mut inputs = StagedInputs::empty();
        inputs.insert("in0", PathBuf::from("/tmp/kyogre.png"));
        inputs.insert("in1", PathBuf::from("/tmp/beach.png"));

        let single_img = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({
                "instructions": {
                    "text": "make <image1> wear sunglasses",
                    "references": [
                        {"key": "image_1", "type": "image", "file": "in0"}
                    ]
                }
            }),
            &inputs,
        )
        .unwrap();
        assert_eq!(single_img.reference_keys, vec!["image_1"]);

        let multi_named = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": {
                    "text": "composite <image1> into <image2>",
                    "references": [
                        {"key": "hero", "type": "image", "file": "in0"},
                        {"key": "bg", "type": "image", "file": "in1"}
                    ]
                }
            }),
            &inputs,
        )
        .unwrap();
        assert_eq!(multi_named.reference_keys, vec!["hero", "bg"]);
    }

    #[test]
    fn qwen_image_2_upscale_routes_image_to_references_and_allows_10_references() {
        let mut inputs = StagedInputs::empty();
        inputs.insert("in0", PathBuf::from("/tmp/src.png"));
        inputs.insert("in1", PathBuf::from("/tmp/detail.png"));

        // 1. `upscale` routes `image` to `reference_images[0]` and keeps prompt references right
        //    after it; 10 extra prompt references + `image` (= 11) is rejected early (`QP-10`).
        let up = QwenImage2RequestExtras::from_payload_with_entrypoint(
            &serde_json::json!({
                "image": {"file": "in0"},
                "prompt": {
                    "text": "sharpen eyes from <ref1>",
                    "references": [{"key": "ref1", "type": "image", "file": "in1"}]
                }
            }),
            "upscale",
            &inputs,
        )
        .unwrap();
        assert_eq!(up.reference_images.len(), 2);
        assert!(!up.has_edit_target);

        let mut inputs_11 = inputs.clone();
        for i in 0..10 {
            inputs_11.insert(format!("r{i}.png"), PathBuf::from(format!("/tmp/r{i}.png")));
        }
        let ten_extra: Vec<Value> = (0..10)
            .map(|i| serde_json::json!({"key": format!("r{i}"), "type": "image", "file": format!("r{i}.png")}))
            .collect();
        let err_upscale_11 = QwenImage2RequestExtras::from_payload_with_entrypoint(
            &serde_json::json!({
                "image": {"file": "in0"},
                "prompt": { "text": "restore", "references": ten_extra }
            }),
            "upscale",
            &inputs_11,
        )
        .unwrap_err();
        assert!(err_upscale_11.contains("at most 9"), "{err_upscale_11}");

        // 2. Up to 10 reference images are accepted (matching `packages/qwen-image-2/__init__.py:56`);
        //    11 are rejected loudly.
        let ten: Vec<Value> = (0..10).map(|i| serde_json::json!(format!("img-{i}.png"))).collect();
        let ok_ten = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({"reference_images": ten}),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(ok_ten.reference_images.len(), 10);

        let eleven: Vec<Value> = (0..11).map(|i| serde_json::json!(format!("img-{i}.png"))).collect();
        assert!(
            QwenImage2RequestExtras::from_payload(
                &serde_json::json!({"reference_images": eleven}),
                &StagedInputs::empty(),
            )
            .is_err()
        );

        // 3. Megapixel sizing snaps to 32 px grid cleanly (1/2/4/16 MP) and preserves non-square
        //    input aspect ratio on `upscale` (16:9 and 3:4) when dimensions are omitted.
        assert_eq!(resolve_qwen_image_2_size(1, 1, 1.0).unwrap(), (1024, 1024));
        assert_eq!(resolve_qwen_image_2_size(1, 1, 2.0).unwrap(), (1440, 1440));
        assert_eq!(resolve_qwen_image_2_size(1, 1, 4.0).unwrap(), (2048, 2048));
        assert_eq!(resolve_qwen_image_2_size(2, 3, 4.0).unwrap(), (1664, 2496));
        assert_eq!(resolve_qwen_image_2_size(3, 4, 4.0).unwrap(), (1760, 2368));
        assert_eq!(resolve_qwen_image_2_size(1, 1, 16.0).unwrap(), (4096, 4096));
        assert_eq!(resolve_qwen_image_2_size(16, 9, 16.0).unwrap(), (5440, 3072));
        // Overflow trim at the 16 MiP ceiling minimizes aspect error rather than trimming only the
        // longer side: ratio 1.04 at 16 MP initially snaps to 4192x4032 (>16 MiP); optimal pair
        // is 4160x4000 (exact 1.04) rather than 4160x4032.
        assert_eq!(
            resolve_qwen_image_2_size(104, 100, 16.0).unwrap(),
            (4160, 4000)
        );

        let (up_w16, up_h16) =
            resolve_qwen_image_2_upscale_dimensions(2048, 2048, &up, Some((1280, 720))).unwrap();
        assert!(up_w16 > up_h16, "16:9 upscale must stay landscape, got {up_w16}x{up_h16}");
        assert_eq!(up_w16 % QWEN2_SIZE_MULTIPLE, 0);
        assert_eq!(up_h16 % QWEN2_SIZE_MULTIPLE, 0);
        assert!(u64::from(up_w16) * u64::from(up_h16) >= 3_800_000);

        let (up_w34, up_h34) =
            resolve_qwen_image_2_upscale_dimensions(2048, 2048, &up, Some((600, 800))).unwrap();
        assert!(up_h34 > up_w34, "3:4 upscale must stay portrait, got {up_w34}x{up_h34}");
        assert_eq!(up_w34 % QWEN2_SIZE_MULTIPLE, 0);
        assert_eq!(up_h34 % QWEN2_SIZE_MULTIPLE, 0);

        let up_explicit = QwenImage2RequestExtras::from_payload_with_entrypoint(
            &serde_json::json!({"image": {"file": "in0"}, "aspect_ratio": "1:1"}),
            "upscale",
            &inputs,
        )
        .unwrap();
        assert_eq!(
            resolve_qwen_image_2_upscale_dimensions(2048, 2048, &up_explicit, Some((1280, 720)))
                .unwrap(),
            (2048, 2048)
        );

        // 4. `edit_frame` parses cleanly, rejects invalid rectangles, and drives unstretched
        //    output dimensions when `width`/`height`/`aspect_ratio` are omitted.
        let framed = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": {
                    "text": "extend background of <hero>",
                    "references": [{"key": "hero", "type": "image", "file": "in0", "role": "edit"}]
                },
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
            }),
            &inputs,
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
        // 3:4 portrait source (768x1024) widened 2x -> 1536x1024 (3:2 landscape).
        let (fw, fh) =
            resolve_qwen_image_2_upscale_dimensions(1024, 1024, &framed, Some((768, 1024)))
                .unwrap();
        assert!(fw > fh, "2x horizontal outpaint of 3:4 must be landscape, got {fw}x{fh}");
        assert_eq!(fw % QWEN2_SIZE_MULTIPLE, 0);
        assert_eq!(fh % QWEN2_SIZE_MULTIPLE, 0);

        assert!(
            QwenImage2RequestExtras::from_payload(
                &serde_json::json!({"edit_frame": {"x": 2.0, "y": 0.0, "w": 1.0, "h": 1.0}}),
                &inputs,
            )
            .is_err()
        );
    }

    #[test]
    fn qwen2_vae_decode_vram_guard_and_row_strip_oom_retry() {
        let gib = 1024u64 * 1024 * 1024;
        let est_1mp = QwenImage21Vae::estimate_untiled_decode_vram_bytes(1024, 1024);
        let est_4mp = QwenImage21Vae::estimate_untiled_decode_vram_bytes(2048, 2048);
        assert!(est_1mp >= gib && est_1mp < 2 * gib);
        assert!(est_4mp >= 3 * gib + 512 * 1024 * 1024 && est_4mp <= 5 * gib);

        let mut reclaims = Vec::new();
        let mut retry_strip_configs = Vec::new();
        let out = decode_with_vram_guard_and_retry(
            "qwen-image-2",
            est_4mp,
            || Some(est_4mp / 2),
            |force| reclaims.push(force),
            |is_retry| {
                let strip = is_retry.then(RowStripConfig::default);
                retry_strip_configs.push(strip.is_some());
                if !is_retry {
                    Err(map_qwen2_vae_err(
                        "decode",
                        QwenImage2Error::Executor(Error::OutOfMemory(
                            "cuMemAlloc_v2 failed: out of memory".into(),
                        )),
                    ))
                } else {
                    Ok("decoded-row-strip")
                }
            },
        )
        .unwrap();
        assert_eq!(out, "decoded-row-strip");
        assert_eq!(reclaims, vec![false, true]);
        assert_eq!(retry_strip_configs, vec![false, true]);
    }

    #[test]
    fn qwen2_attention_mask_normalization_strips_all_valid_masks() {
        assert_eq!(normalize_qwen2_attention_mask(None), None);
        assert_eq!(normalize_qwen2_attention_mask(Some(&[])), None);
        assert_eq!(normalize_qwen2_attention_mask(Some(&[1, 1, 1, 1])), None);
        assert_eq!(
            normalize_qwen2_attention_mask(Some(&[1, 1, 0, 1])),
            Some(vec![true, true, false, true])
        );
    }

    #[test]
    fn qwen2_transparent_flag_applies_official_wrapper_without_prompt_sniffing() {
        let empty = StagedInputs::empty();
        let off = QwenImage2RequestExtras::from_payload(&serde_json::json!({}), &empty).unwrap();
        assert!(!off.transparent);
        // Even if prompt mentions "transparent", flag=false does NOT sniff or rewrite it.
        assert_eq!(
            format_qwen_image_2_effective_prompt("A transparent glass vase", &off),
            "A transparent glass vase"
        );

        let on = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({ "transparent": true }),
            &empty,
        )
        .unwrap();
        assert!(on.transparent);
        assert_eq!(
            format_qwen_image_2_effective_prompt("A cute cartoon dragon sticker", &on),
            "This is an RGBA image with transparency. A cute cartoon dragon sticker. The image has alpha channel and the background is transparent."
        );
        // Does not double-dot when prompt already ends with punctuation.
        let wrapped = format_qwen_image_2_effective_prompt("A cute cartoon dragon sticker.", &on);
        assert_eq!(
            wrapped,
            "This is an RGBA image with transparency. A cute cartoon dragon sticker. The image has alpha channel and the background is transparent."
        );
        // Idempotent when already wrapped.
        assert_eq!(wrap_qwen_image_2_transparent_prompt(&wrapped, true), wrapped);
        assert_eq!(
            wrap_qwen_image_2_transparent_prompt(
                &wrap_qwen_image_2_transparent_prompt("", true),
                true
            ),
            "This is an RGBA image with transparency. The image has alpha channel and the background is transparent."
        );
        // Non-boolean rejected loudly.
        assert!(
            QwenImage2RequestExtras::from_payload(
                &serde_json::json!({ "transparent": "yes" }),
                &empty,
            )
            .is_err()
        );
    }

    #[test]
    fn qwen2_edit_slot0_aligns_reference_encode_and_denoise_geometry_with_canvas() {
        let empty = StagedInputs::empty();

        // 1. `<edit:>` slot 0 aligns 1:1 with the edit canvas (`1792×2336` at 4 MP, `896×1184` at
        //    1 MP), while secondary references (`idx > 0`) stay at 1 MP (`cm-013` QS-1/QP-3).
        let edit_extras = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": {
                    "text": "make <image1> realistic with hat from <image2>",
                    "references": [
                        { "key": "a1", "type": "image", "file": "a1.webp", "role": "edit" },
                        { "key": "hat", "type": "image", "file": "hat.png", "role": "reference" }
                    ]
                }
            }),
            &empty,
        )
        .unwrap();
        let (canvas_4mp_w, canvas_4mp_h) =
            resolve_qwen_image_2_upscale_dimensions(2048, 2048, &edit_extras, Some((1344, 1760)))
                .unwrap();
        assert_eq!((canvas_4mp_w, canvas_4mp_h), (1792, 2336));
        assert_eq!(
            resolve_qwen2_reference_encode_dimensions(
                0,
                1344,
                1760,
                canvas_4mp_w,
                canvas_4mp_h,
                &edit_extras,
            )
            .unwrap(),
            (1792, 2336)
        );
        assert_eq!(
            resolve_qwen2_reference_encode_dimensions(
                1,
                1344,
                1760,
                canvas_4mp_w,
                canvas_4mp_h,
                &edit_extras,
            )
            .unwrap(),
            (896, 1184)
        );
        assert_eq!(
            resolve_qwen2_reference_encode_dimensions(0, 1344, 1760, 896, 1184, &edit_extras)
                .unwrap(),
            (896, 1184)
        );

        // Explicit mismatched canvas aspect ratio without `edit_frame` preserves the edit source's
        // aspect ratio at the canvas's pixel area rather than cover-cropping the subject.
        assert_eq!(
            resolve_qwen2_reference_encode_dimensions(0, 768, 1024, 2720, 1536, &edit_extras)
                .unwrap(),
            (1760, 2368)
        );

        // 2. Plain references (Owner decision 2026-12-17 / 2026-12-18) keep the neutral canvas AND
        //    encode at 1 MP (`896×1184`), never inheriting the canvas size.
        let plain_ref_extras = QwenImage2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": {
                    "text": "place <image1> in a cafe",
                    "references": [
                        { "key": "a1", "type": "image", "file": "a1.webp", "role": "reference" }
                    ]
                }
            }),
            &empty,
        )
        .unwrap();
        assert_eq!(
            resolve_qwen_image_2_upscale_dimensions(
                2048,
                2048,
                &plain_ref_extras,
                Some((1344, 1760)),
            )
            .unwrap(),
            (2048, 2048)
        );
        assert_eq!(
            resolve_qwen2_reference_encode_dimensions(0, 1344, 1760, 2048, 2048, &plain_ref_extras)
                .unwrap(),
            (896, 1184)
        );

        // 3. `denoise_geometry` plans canvas-sized reference tokens for `<edit:>` slot 0 (16,384
        //    at 4 MP + 4,096 for secondary ref = 20,480) vs 4,096 for a plain 1 MP reference.
        let edit_params = parse_generation_params(
            &serde_json::json!({
                "prompt": "make <image1> realistic with <image2>",
                "width": 2048,
                "height": 2048
            }),
            "image",
            ModelFamily::QwenImage2,
            "qwen-image-2.1",
        )
        .unwrap();
        let edit_req = QwenImage2AppRequest {
            params: edit_params,
            extras: edit_extras,
        };
        let edit_geom = QwenImage2App::denoise_geometry(&edit_req).unwrap();
        assert_eq!(edit_geom.reference_tokens, 16_384 + 4_096);

        let plain_params = parse_generation_params(
            &serde_json::json!({
                "prompt": "place <image1> in a cafe",
                "width": 2048,
                "height": 2048
            }),
            "image",
            ModelFamily::QwenImage2,
            "qwen-image-2.1",
        )
        .unwrap();
        let plain_req = QwenImage2AppRequest {
            params: plain_params,
            extras: plain_ref_extras,
        };
        let plain_geom = QwenImage2App::denoise_geometry(&plain_req).unwrap();
        assert_eq!(plain_geom.reference_tokens, 4_096);
    }
}
