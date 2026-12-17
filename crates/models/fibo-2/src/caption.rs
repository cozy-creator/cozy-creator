//! Bria Fibo 2.0 structured JSON caption parsing, prompt-upsampler cleaning, `<image_N>` edit
//! formatting, `BriaFibo2ImageProcessor` (aspect sizing, Lanczos-3 cover crop, binary grey-out
//! mask, 768px/1024px thumbnails), and pure-Rust 20px `text_render` glyph strip rasterizer.

use serde_json::{Map, Value};
use strassen::{Error, Result};
use strassen_media::image::RgbImage;
use strassen_media::resize::{RoundingMode, center_crop_rgb_u8, resize_lanczos3_rgb8};

use crate::config::{FIBO2_MAX_EDIT_PICTURES, FIBO2_PIXEL_STRIDE, FIBO2_TEXT_ENCODER_IMAGE_SIZE};

/// Diffusers `DEFAULT_NEGATIVE_PROMPT` (null structured caption used for CFG on edits / fallback).
pub const FIBO2_DEFAULT_NEGATIVE_PROMPT: &str = concat!(
    r#"{"short_description":"","objects":[],"background_setting":"","lighting":{},"#,
    r#""aesthetics":{},"photographic_characteristics":{},"style_medium":"","#,
    r#""context":"","artistic_style":""}"#
);

/// Model card text-to-image negative prompt (`packages/fibo-2/fibo_2/__init__.py`).
pub const FIBO2_T2I_NEGATIVE_PROMPT: &str = concat!(
    r#"{"short_description":"","objects":[{"description":"the main subject","texture":"smooth, featureless, "#,
    r#"plastic-like, airbrushed, no fine surface detail","appearance_details":"soft blurred edges, simplified "#,
    r#"shapes, no fine detail","skin_tone_and_texture":"waxy airbrushed skin, poreless, plastic smooth"}],"#,
    r#""background_setting":"a plain seamless studio backdrop, perfectly smooth gradient, blurred and "#,
    r#"featureless, no visible texture","lighting":{},"aesthetics":{"artifacts":["oversaturated colours","#,
    r#""neon colour cast","overexposed highlights","lens flare","slight blur","motion blur","haze"]},"#,
    r#""photographic_characteristics":{"depth_of_field":"shallow, heavy bokeh obscuring most of the frame","#,
    r#""focus":"soft, slightly out of focus, lacking fine texture"},"style_medium":"","context":"","#,
    r#""artistic_style":""}"#
);

/// Diffusers Qwen3-VL vision marker.
pub const FIBO2_VISION_MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// `cozy-llama` / `libmtmd` inline media placeholder marker.
pub const FIBO2_MTMD_MEDIA_MARKER: &str = "<__media__>";

/// Qwen3-VL chat template prefix (`<|im_start|>user\n`).
pub const FIBO2_CHAT_PREFIX: &str = "<|im_start|>user\n";

/// Qwen3-VL chat template suffix (`<|im_end|>\n<|im_start|>assistant\n`).
pub const FIBO2_CHAT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// Bria `FIBO-vlm` kept caption fields in canonical order.
pub const FIBO2_UPSAMPLER_FIELDS: &[&str] = &[
    "short_description",
    "objects",
    "background_setting",
    "lighting",
    "aesthetics",
    "photographic_characteristics",
    "style_medium",
    "text_render",
    "context",
    "artistic_style",
];

/// Bria `FIBO-edit-vlm` kept caption fields in canonical order.
pub const FIBO2_EDIT_UPSAMPLER_FIELDS: &[&str] = &[
    "short_description",
    "objects",
    "background_setting",
    "lighting",
    "aesthetics",
    "photographic_characteristics",
    "style_medium",
    "text_render",
    "context",
    "artistic_style",
    "edit_instruction",
];

/// Upsampler sampling defaults matching official Bria `FIBO-VLM-prompt-to-JSON@986ca8c4` and
/// `FIBO-edit-prompt-to-JSON@6d815165` (`packages` `rc/0.29.0` `fibo-2/fibo_2/upsampler.py`,
/// `xs-222`): temperature `0.2` (T2I) / `0.4` (edit), `top_p = 0.9`, `top_k = 20`, seeded from the
/// render's seed.
pub const FIBO2_UPSAMPLER_MAX_TOKENS: u32 = 4096;
pub const FIBO2_UPSAMPLER_TEMPERATURE: f32 = 0.2;
pub const FIBO2_EDIT_UPSAMPLER_TEMPERATURE: f32 = 0.4;
pub const FIBO2_UPSAMPLER_TOP_P: f32 = 0.9;
pub const FIBO2_UPSAMPLER_TOP_K: i32 = 20;
pub const FIBO2_UPSAMPLER_STOP_TOKENS: &[&str] = &["<|im_end|>", "<|endoftext|>"];

/// Wrap a raw payload string in Qwen3-VL's chat turn template.
pub fn wrap_qwen3_vl_chat_turn(payload: &str) -> String {
    format!("{FIBO2_CHAT_PREFIX}{payload}{FIBO2_CHAT_SUFFIX}")
}

/// Format a prompt for Bria `FIBO-vlm` (`<generate>\n{prompt}`) or `FIBO-edit-vlm`
/// (`<__media__><edit>\nEditing instructions:\n{prompt}`) wrapped in Qwen3-VL's chat turn.
pub fn format_upsampler_prompt(prompt: &str, has_image: bool) -> String {
    let trimmed = prompt.trim();
    let body = if has_image {
        format!("{FIBO2_MTMD_MEDIA_MARKER}<edit>\nEditing instructions:\n{trimmed}")
    } else {
        format!("<generate>\n{trimmed}")
    };
    wrap_qwen3_vl_chat_turn(&body)
}

/// Parsed Fibo 2.0 prompt caption and optional edit instruction (`BriaFibo2Pipeline._parse_prompt`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedPrompt {
    /// Cleaned caption (`Value::Object` or `Value::String`), or `None` if empty.
    pub caption: Option<Value>,
    /// Extracted `"edit_instruction"` string if present in a JSON object prompt.
    pub instruction: Option<String>,
}

fn is_empty_value(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(m) => m.is_empty(),
        Value::Number(n) => n.as_f64().is_some_and(f64::is_nan),
        Value::Bool(_) => false,
    }
}

fn prune_empty_recursive(v: Value) -> Option<Value> {
    let cleaned = match v {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, inner) in map {
                if let Some(kept) = prune_empty_recursive(inner) {
                    out.insert(k, kept);
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for inner in arr {
                if let Some(kept) = prune_empty_recursive(inner) {
                    out.push(kept);
                }
            }
            Value::Array(out)
        }
        other => other,
    };
    if is_empty_value(&cleaned) {
        None
    } else {
        Some(cleaned)
    }
}

/// Exact Rust port of Diffusers `BriaFibo2Pipeline._parse_prompt`.
pub fn parse_prompt(prompt: &str) -> ParsedPrompt {
    let Ok(parsed) = serde_json::from_str::<Value>(prompt) else {
        return ParsedPrompt {
            caption: Some(Value::String(prompt.to_owned())),
            instruction: None,
        };
    };
    let Value::Object(mut obj) = parsed else {
        return ParsedPrompt {
            caption: Some(Value::String(prompt.to_owned())),
            instruction: None,
        };
    };

    let instruction = obj
        .remove("edit_instruction")
        .and_then(|v| v.as_str().map(str::to_owned));

    if let Some(sc) = obj.remove("structured_caption") {
        match sc {
            Value::Object(inner) => obj = inner,
            Value::String(s) => {
                return ParsedPrompt {
                    caption: (!s.is_empty()).then_some(Value::String(s)),
                    instruction,
                };
            }
            Value::Null => {
                return ParsedPrompt {
                    caption: None,
                    instruction,
                };
            }
            other => {
                return ParsedPrompt {
                    caption: Some(other),
                    instruction,
                };
            }
        }
    }

    let is_short_and_text_render_only =
        obj.len() == 2 && obj.contains_key("short_description") && obj.contains_key("text_render");

    let cleaned = match prune_empty_recursive(Value::Object(obj)) {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    };

    let mut filtered = Map::with_capacity(cleaned.len());
    for (key, value) in cleaned {
        if key == "aesthetic_score" || key == "preference_score" {
            continue;
        }
        let value = match value {
            Value::Object(inner) => {
                let mut sub = Map::with_capacity(inner.len());
                for (sk, sv) in inner {
                    if sk != "aesthetic_score" && sk != "preference_score" {
                        sub.insert(sk, sv);
                    }
                }
                if sub.is_empty() {
                    continue;
                }
                Value::Object(sub)
            }
            other => other,
        };
        filtered.insert(key, value);
    }

    if is_short_and_text_render_only {
        let mut exact = Map::with_capacity(2);
        let desc = filtered
            .remove("short_description")
            .unwrap_or_else(|| Value::String(String::new()));
        let tr = filtered
            .remove("text_render")
            .unwrap_or_else(|| Value::Array(Vec::new()));
        exact.insert("short_description".into(), desc);
        exact.insert("text_render".into(), tr);
        filtered = exact;
    }

    ParsedPrompt {
        caption: (!filtered.is_empty()).then_some(Value::Object(filtered)),
        instruction,
    }
}

fn score_bucket(value: f64, bounds: [f64; 4]) -> &'static str {
    const WORDS: [&str; 4] = ["very low", "low", "medium", "high"];
    for (word, bound) in WORDS.into_iter().zip(bounds) {
        if value < bound {
            return word;
        }
    }
    "very high"
}

/// Serialize `(key, value)` pairs into a compact JSON object preserving exact insertion key order
/// (without requiring `serde_json`'s `preserve_order` feature).
fn serialize_ordered_json_object(pairs: &[(&str, &Value)]) -> Result<String> {
    let mut out = String::from("{");
    for (idx, (k, v)) in pairs.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let k_json = serde_json::to_string(k)
            .map_err(|e| Error::Config(format!("serialize JSON key {k:?}: {e}")))?;
        let v_json = serde_json::to_string(v)
            .map_err(|e| Error::Config(format!("serialize JSON value for {k:?}: {e}")))?;
        out.push_str(&k_json);
        out.push(':');
        out.push_str(&v_json);
    }
    out.push('}');
    Ok(out)
}

/// Exact Rust port of Bria `upsampler.py::clean` (`prepare_clean_caption`).
///
/// Keeps `FIBO2_UPSAMPLER_FIELDS` (or `FIBO2_EDIT_UPSAMPLER_FIELDS` when `is_edit`) in canonical
/// order, parses stringified JSON field values when `is_edit == true`, strips empty entries
/// recursively, maps `pickascore` / `aesthetic_score` into `aesthetics`, preserves
/// `"reworded_prompt"` as `"edit_instruction"` on edits (falling back to `edit_instruction` or
/// `original_prompt`), and returns compact ordered JSON.
pub fn clean_upsampler_caption_with_fallback(
    raw_text: &str,
    is_edit: bool,
    original_prompt: Option<&str>,
) -> Result<String> {
    let stripped = raw_text.trim().replace(" End of texture answer.", "");
    let answer: Value = serde_json::from_str(&stripped).map_err(|e| {
        Error::Config(format!(
            "the prompt upsampler wrote no valid JSON caption ({e})"
        ))
    })?;
    let Value::Object(obj) = answer else {
        return Err(Error::Config(
            "the prompt upsampler wrote no JSON object".into(),
        ));
    };

    // Preserve Bria `FIBO-edit-vlm`'s `"reworded_prompt"` before field filtering so edit captions
    // always carry `"edit_instruction"` for `prepare_edit_prompt` (`packages/fibo-2/__init__.py`).
    let resolved_edit_instruction: Option<String> = if is_edit {
        let reworded = obj
            .get("reworded_prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let existing = obj
            .get("edit_instruction")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let fallback = original_prompt.map(str::trim).filter(|s| !s.is_empty());
        reworded.or(existing).or(fallback).map(str::to_owned)
    } else {
        None
    };

    let mut scores = Map::new();
    if let Some(pick) = obj.get("pickascore").and_then(Value::as_f64) {
        scores.insert(
            "preference_score".into(),
            Value::String(score_bucket(pick, [0.78, 0.82, 0.87, 0.91]).to_owned()),
        );
    }
    if let Some(aes) = obj.get("aesthetic_score").and_then(Value::as_f64) {
        scores.insert(
            "aesthetic_score".into(),
            Value::String(score_bucket(aes, [5.5, 6.0, 7.0, 7.6]).to_owned()),
        );
    }

    let fields = if is_edit {
        FIBO2_EDIT_UPSAMPLER_FIELDS
    } else {
        FIBO2_UPSAMPLER_FIELDS
    };

    let mut caption = Map::new();
    for &field in fields {
        let Some(val) = obj.get(field) else {
            continue;
        };
        let mut v = val.clone();
        if is_edit
            && let Value::String(ref s) = v
            && let Ok(parsed_inner) = serde_json::from_str::<Value>(s)
        {
            v = parsed_inner;
        }
        caption.insert(field.to_owned(), v);
    }

    if let Some(inst) = resolved_edit_instruction {
        caption.insert("edit_instruction".into(), Value::String(inst));
    }

    let mut kept = match prune_empty_recursive(Value::Object(caption)) {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    };

    if !scores.is_empty() {
        match kept.get_mut("aesthetics") {
            Some(Value::Object(aes_map)) => {
                for (k, v) in scores {
                    aes_map.insert(k, v);
                }
            }
            None => {
                kept.insert("aesthetics".into(), Value::Object(scores));
            }
            Some(_) => {}
        }
    }

    let ordered: Vec<(&str, &Value)> = fields
        .iter()
        .filter_map(|&f| kept.get(f).map(|v| (f, v)))
        .collect();
    serialize_ordered_json_object(&ordered)
}

/// Convenience wrapper for [`clean_upsampler_caption_with_fallback`] without an original-prompt
/// fallback.
pub fn clean_upsampler_caption(raw_text: &str, is_edit: bool) -> Result<String> {
    clean_upsampler_caption_with_fallback(raw_text, is_edit, None)
}

/// Rewrite `<key>` prompt references into Fibo 2.0's `<image_1>..<image_4>` form (multi-image)
/// or plain `key.replace('.', " ")` (single image) in one pass (`packages/fibo-2/fibo_2/__init__.py::_said`).
///
/// Returns `(rewritten_prompt, kept_keys, optional_warning)`.
pub fn format_prompt_references(
    text: &str,
    ref_keys: &[String],
) -> (String, Vec<String>, Option<String>) {
    if ref_keys.is_empty() {
        return (text.to_owned(), Vec::new(), None);
    }
    let warning = if ref_keys.len() > FIBO2_MAX_EDIT_PICTURES {
        let dropped: Vec<String> = ref_keys[FIBO2_MAX_EDIT_PICTURES..]
            .iter()
            .map(|k| format!("<{k}>"))
            .collect();
        Some(format!(
            "Fibo 2.0 edits {FIBO2_MAX_EDIT_PICTURES} pictures, so it goes without {}",
            dropped.join(", ")
        ))
    } else {
        None
    };
    let kept: Vec<String> = ref_keys
        .iter()
        .take(FIBO2_MAX_EDIT_PICTURES)
        .cloned()
        .collect();

    let replacements: Vec<(String, String)> = kept
        .iter()
        .enumerate()
        // Never reinterpret a native position as a same-named project box.
        .filter(|(_, key)| !key.strip_prefix("image_").is_some_and(|n| {
            !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
        }))
        .map(|(idx, key)| {
            let token = format!("<{key}>");
            let repl = if kept.len() > 1 {
                format!("<image_{}>", idx + 1)
            } else {
                key.replace('.', " ")
            };
            (token, repl)
        })
        .collect();

    // Single-pass left-to-right scan so an inserted `<image_1>` is never re-matched.
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    while pos < text.len() {
        let rest = &text[pos..];
        let matched = replacements
            .iter()
            .find(|(needle, _)| rest.starts_with(needle.as_str()));
        if let Some((needle, repl)) = matched {
            out.push_str(repl);
            pos += needle.len();
        } else {
            let ch = rest.chars().next().expect("non-empty slice");
            out.push(ch);
            pos += ch.len_utf8();
        }
    }

    (out, kept, warning)
}

/// Mark every non-empty `text_render[i].text` entry with `"image_tokens": marker` in-place.
pub fn mark_text_images_in_caption(caption: &mut Value, marker: &str) -> usize {
    let Some(obj) = caption.as_object_mut() else {
        return 0;
    };
    let Some(Value::Array(entries)) = obj.get_mut("text_render") else {
        return 0;
    };
    let mut count = 0usize;
    for entry in entries {
        if let Some(map) = entry.as_object_mut()
            && let Some(text) = map.get("text").and_then(Value::as_str)
            && !text.is_empty()
        {
            map.insert("image_tokens".into(), Value::String(marker.to_owned()));
            count += 1;
        }
    }
    count
}

/// Extract non-empty `text_render[i].text` strings in caption order.
pub fn extract_text_render_strings(prompt: &str) -> Vec<String> {
    let parsed = parse_prompt(prompt);
    let Some(Value::Object(obj)) = parsed.caption else {
        return Vec::new();
    };
    let Some(Value::Array(entries)) = obj.get("text_render") else {
        return Vec::new();
    };
    entries
        .iter()
        .filter_map(|e| {
            e.as_object()?
                .get("text")?
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .collect()
}

/// Prepare a T2I prompt in Fibo 2.0's compact cleaned JSON form (or pass plain text unchanged),
/// optionally marking `text_render` entries with `text_marker` (`Some(marker)` or `Some("")`).
pub fn prepare_t2i_prompt(prompt: &str, text_marker: Option<&str>) -> String {
    let parsed = parse_prompt(prompt);
    match parsed.caption {
        Some(Value::String(_)) => prompt.to_owned(),
        Some(mut obj @ Value::Object(_)) => {
            if let Some(marker) = text_marker {
                mark_text_images_in_caption(&mut obj, marker);
            }
            serde_json::to_string(&obj).unwrap_or_else(|_| "{}".to_owned())
        }
        Some(other) => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_owned()),
        None => "{}".to_owned(),
    }
}

/// Format an edit prompt JSON object (`BriaFibo2Pipeline._get_edit_prompt`) with inline vision
/// markers (`marker`, e.g. `FIBO2_MTMD_MEDIA_MARKER` for `cozy-llama`), preserving exact canonical
/// key order: `image`/`image_1..N` -> `structured_caption` -> `edit_instruction`.
pub fn prepare_edit_prompt(
    prompt: &str,
    num_images: usize,
    with_text_images: bool,
    marker: &str,
) -> String {
    let parsed = parse_prompt(prompt);
    let (mut caption, instruction) = match parsed.instruction {
        Some(inst) => (parsed.caption, inst),
        None => (None, prompt.to_owned()),
    };
    if with_text_images && let Some(ref mut cap) = caption {
        mark_text_images_in_caption(cap, marker);
    }

    let marker_val = Value::String(marker.to_owned());
    let mut owned_keys: Vec<String> = Vec::with_capacity(num_images + 2);
    let mut vals: Vec<Value> = Vec::with_capacity(num_images + 2);
    if num_images == 1 {
        owned_keys.push("image".to_owned());
        vals.push(marker_val);
    } else {
        for k in 1..=num_images {
            owned_keys.push(format!("image_{k}"));
            vals.push(marker_val.clone());
        }
    }
    if let Some(cap) = caption
        && !is_empty_value(&cap)
    {
        owned_keys.push("structured_caption".to_owned());
        vals.push(cap);
    }
    owned_keys.push("edit_instruction".to_owned());
    vals.push(Value::String(instruction));

    let pairs: Vec<(&str, &Value)> = owned_keys
        .iter()
        .map(String::as_str)
        .zip(vals.iter())
        .collect();
    serialize_ordered_json_object(&pairs).unwrap_or_else(|_| "{}".to_owned())
}

// --------------------------------------------------------------------------- BriaFibo2ImageProcessor

/// Exact Rust port of Diffusers `BriaFibo2ImageProcessor` built on `strassen-media`.
#[derive(Debug, Clone, Copy)]
pub struct BriaFibo2ImageProcessor {
    pub vae_scale_factor: u32,
    pub default_area: u32,
    pub text_encoder_image_size: u32,
}

impl Default for BriaFibo2ImageProcessor {
    fn default() -> Self {
        Self {
            vae_scale_factor: FIBO2_PIXEL_STRIDE,
            default_area: 1024 * 1024,
            text_encoder_image_size: FIBO2_TEXT_ENCODER_IMAGE_SIZE,
        }
    }
}

impl BriaFibo2ImageProcessor {
    /// Exact port of `BriaFibo2ImageProcessor.get_image_size`: picks `(width, height)` divisible
    /// by `vae_scale_factor` (`16`), at least `4 * 16 = 64` per side, within `0.9..=1.1 * area`,
    /// minimizing `(round(crop_fraction, 9), |w*h - area|, -width)`.
    pub fn get_image_size(&self, aspect_ratio: f64, area: u32) -> (u32, u32) {
        let multiple = self.vae_scale_factor.max(1);
        let min_side = 4 * multiple;
        let area_u64 = u64::from(area.max(min_side * min_side));
        let area_f64 = area_u64 as f64;
        let ar = if aspect_ratio.is_finite() && aspect_ratio > 0.0 {
            aspect_ratio
        } else {
            1.0
        };

        type SizeCandidate = ((i64, u64, i64), (u32, u32));
        let mut best: Option<SizeCandidate> = None;
        let max_w = ((2 * area_u64) / u64::from(min_side)) as u32;
        let mut w = min_side;
        while w < max_w {
            let max_h = ((2 * area_u64) / u64::from(w)) as u32;
            let mut h = min_side;
            while h < max_h {
                let prod = u64::from(w) * u64::from(h);
                let prod_f = prod as f64;
                if prod_f >= 0.9 * area_f64 && prod_f <= 1.1 * area_f64 {
                    let ratio = f64::from(w) / f64::from(h);
                    let crop = 1.0 - (ratio / ar).min(ar / ratio);
                    let crop_key = (crop * 1e9).round() as i64;
                    let area_diff = prod.abs_diff(area_u64);
                    let key = (crop_key, area_diff, -i64::from(w));
                    if best.is_none_or(|(bk, _)| key < bk) {
                        best = Some((key, (w, h)));
                    }
                }
                h += multiple;
            }
            w += multiple;
        }
        best.map(|(_, sz)| sz).unwrap_or((1024, 1024))
    }

    /// Binary grey-out mask (`BriaFibo2ImageProcessor.grey_out`): pixels where mask luminance
    /// `>= 128` become flat `(128, 128, 128)` grey.
    pub fn grey_out(image: &RgbImage, mask: &RgbImage) -> Result<RgbImage> {
        if image.width != mask.width || image.height != mask.height {
            return Err(Error::Config(format!(
                "mask size ({}x{}) != image size ({}x{})",
                mask.width, mask.height, image.width, image.height
            )));
        }
        let mut out = image.data.clone();
        for (px_out, px_mask) in out
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(mask.data.as_chunks::<3>().0)
        {
            // PIL RGB->L luma: round(0.299*R + 0.587*G + 0.114*B)
            let luma = (299_u32 * u32::from(px_mask[0])
                + 587_u32 * u32::from(px_mask[1])
                + 114_u32 * u32::from(px_mask[2])
                + 500)
                / 1000;
            if luma >= 128 {
                px_out[0] = 128;
                px_out[1] = 128;
                px_out[2] = 128;
            }
        }
        RgbImage::new(image.width, image.height, out)
            .map_err(|e| Error::Config(format!("grey_out: {e}")))
    }

    /// Scale to cover `width x height` with Lanczos-3 (`ceil`), then center-crop
    /// (`BriaFibo2ImageProcessor._resize_and_crop`).
    pub fn resize_and_crop(image: &RgbImage, width: u32, height: u32) -> Result<RgbImage> {
        let w = width as usize;
        let h = height as usize;
        if image.width == w && image.height == h {
            return Ok(image.clone());
        }
        let scale = (h as f64 / image.height as f64).max(w as f64 / image.width as f64);
        let rw = ((image.width as f64 * scale).ceil() as usize).max(w);
        let rh = ((image.height as f64 * scale).ceil() as usize).max(h);
        let resized = resize_lanczos3_rgb8(
            &image.data,
            image.width,
            image.height,
            rw,
            rh,
            RoundingMode::TiesToEven,
        )
        .map_err(|e| Error::Config(format!("Lanczos-3 resize failed: {e}")))?;
        let cropped = center_crop_rgb_u8(&resized, rw as u32, rh as u32, width, height)
            .map_err(|e| Error::Config(format!("center crop failed: {e}")))?;
        RgbImage::new(w, h, cropped)
            .map_err(|e| Error::Config(format!("resize_and_crop RgbImage: {e}")))
    }

    /// Aspect-preserving Lanczos-3 thumbnail fitting inside `max_side x max_side` (PIL `thumbnail`).
    pub fn thumbnail_max_side(image: &RgbImage, max_side: u32) -> Result<RgbImage> {
        let max_s = max_side as usize;
        if image.width <= max_s && image.height <= max_s {
            return Ok(image.clone());
        }
        let scale = (max_s as f64 / image.width as f64).min(max_s as f64 / image.height as f64);
        let tw = ((image.width as f64 * scale).round() as usize)
            .max(1)
            .min(max_s);
        let th = ((image.height as f64 * scale).round() as usize)
            .max(1)
            .min(max_s);
        let resized = resize_lanczos3_rgb8(
            &image.data,
            image.width,
            image.height,
            tw,
            th,
            RoundingMode::TiesToEven,
        )
        .map_err(|e| Error::Config(format!("thumbnail resize failed: {e}")))?;
        RgbImage::new(tw, th, resized)
            .map_err(|e| Error::Config(format!("thumbnail RgbImage: {e}")))
    }

    /// Preprocess 1..=5 edit images into `(vae_crops, text_encoder_768_images)`.
    pub fn preprocess(
        &self,
        images: &[RgbImage],
        width: Option<u32>,
        height: Option<u32>,
        mask: Option<&RgbImage>,
    ) -> Result<(Vec<RgbImage>, Vec<RgbImage>)> {
        if images.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut working: Vec<RgbImage> = images.to_vec();
        if let Some(m) = mask {
            if working.len() != 1 {
                return Err(Error::Config(
                    "`mask` requires exactly one edit image".into(),
                ));
            }
            working[0] = Self::grey_out(&working[0], m)?;
        }

        let sizes: Vec<(u32, u32)> = if working.len() == 1 {
            let (w, h) = match (width, height) {
                (Some(w), Some(h)) => (w, h),
                _ => self.get_image_size(
                    working[0].width as f64 / working[0].height as f64,
                    self.default_area,
                ),
            };
            vec![(w, h)]
        } else {
            working
                .iter()
                .map(|img| {
                    self.get_image_size(img.width as f64 / img.height as f64, self.default_area)
                })
                .collect()
        };

        let mut crops = Vec::with_capacity(working.len());
        let mut te_images = Vec::with_capacity(working.len());
        for (img, (w, h)) in working.iter().zip(sizes) {
            let crop = Self::resize_and_crop(img, w, h)?;
            let te_img = Self::thumbnail_max_side(&crop, self.text_encoder_image_size)?;
            crops.push(crop);
            te_images.push(te_img);
        }
        Ok((crops, te_images))
    }
}

// --------------------------------------------------------------------------- Pure-Rust 20px text_render rasterizer

const MAX_LINE_CHARS: usize = 256;
const TEXT_PADDING: u32 = 2;
const TEXT_LINE_SPACING: u32 = 4;
const GLYPH_SRC_W: usize = 5;
const GLYPH_SRC_H: usize = 7;
const GLYPH_SCALE: u32 = 2;
const GLYPH_ADVANCE_X: u32 = (GLYPH_SRC_W as u32 + 1) * GLYPH_SCALE; // 12 px
const GLYPH_LINE_H: u32 = 20; // Matches Diffusers FONT_SIZE = 20

/// Minimal pure-Rust 5×7 printable ASCII bitmap font (`0x20..=0x7E`, 95 glyphs × 7 rows, MSB in bit 4).
/// Scaled 2× onto a 20px line box for Qwen3-VL `text_render` glyph strips with zero external crates.
const FONT_5X7: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // '!'
    [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A], // '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // '%'
    [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D], // '&'
    [0x06, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // ')'
    [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00], // '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08], // ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06], // '.'
    [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00], // '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // '1'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F], // '2'
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // '5'
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // '9'
    [0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00], // ':'
    [0x00, 0x06, 0x06, 0x00, 0x06, 0x04, 0x08], // ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // '>'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // '?'
    [0x0E, 0x11, 0x01, 0x0D, 0x15, 0x15, 0x0E], // '@'
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 'C'
    [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C], // 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'I'
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 'M'
    [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11], // 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A], // 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 'X'
    [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04], // 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // '['
    [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00], // '\\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // '_'
    [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 'a'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E], // 'b'
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E], // 'c'
    [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F], // 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 'e'
    [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08], // 'f'
    [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'g'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11], // 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11], // 'm'
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11], // 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 'o'
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // 'p'
    [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01], // 'q'
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // 'r'
    [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E], // 's'
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'v'
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 'x'
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 'z'
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // '{'
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // '|'
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // '}'
    [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00], // '~'
];

const NOTDEF_GLYPH: [u8; 7] = [0x1F, 0x11, 0x15, 0x11, 0x15, 0x11, 0x1F];

/// Draw a 20px black-on-white RGB8 glyph strip for one `text_render` entry, matching Diffusers
/// `text_images.py::draw_text_image` layout (whitespace collapsed, 256-char line wrap, 2px
/// padding, 4px line spacing). Non-ASCII characters fall back to a box glyph with a warning log.
pub fn draw_text_image(text: &str) -> Result<RgbImage> {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = collapsed.chars().collect();
    let lines: Vec<&[char]> = if chars.is_empty() {
        vec![&[] as &[char]]
    } else {
        chars.chunks(MAX_LINE_CHARS).collect()
    };

    let has_non_ascii = chars.iter().any(|&c| (c as u32) < 0x20 || (c as u32) > 0x7E);
    if has_non_ascii {
        tracing::warn!(
            "fibo-2 text_render entry contains non-ASCII glyphs not in built-in rasterizer; rendering fallback boxes"
        );
    }

    let max_cols = lines.iter().map(|l| l.len()).max().unwrap_or(1).max(1) as u32;
    let width = max_cols * GLYPH_ADVANCE_X + TEXT_PADDING * 2;
    let height = (lines.len() as u32) * GLYPH_LINE_H
        + (lines.len().saturating_sub(1) as u32) * TEXT_LINE_SPACING
        + TEXT_PADDING * 2;

    let mut rgb = vec![255u8; (width as usize) * (height as usize) * 3];
    let y_glyph_offset = (GLYPH_LINE_H - (GLYPH_SRC_H as u32) * GLYPH_SCALE) / 2;

    for (line_idx, line) in lines.iter().enumerate() {
        let base_y = TEXT_PADDING + (line_idx as u32) * (GLYPH_LINE_H + TEXT_LINE_SPACING) + y_glyph_offset;
        for (col_idx, &ch) in line.iter().enumerate() {
            let glyph = if (0x20..=0x7E).contains(&(ch as u32)) {
                &FONT_5X7[(ch as usize) - 0x20]
            } else {
                &NOTDEF_GLYPH
            };
            let base_x = TEXT_PADDING + (col_idx as u32) * GLYPH_ADVANCE_X;
            for (row, &bits) in glyph.iter().enumerate() {
                for bit_col in 0..GLYPH_SRC_W {
                    if (bits & (1u8 << (GLYPH_SRC_W - 1 - bit_col))) != 0 {
                        for sy in 0..GLYPH_SCALE {
                            let py = base_y + (row as u32) * GLYPH_SCALE + sy;
                            for sx in 0..GLYPH_SCALE {
                                let px = base_x + (bit_col as u32) * GLYPH_SCALE + sx;
                                if px < width && py < height {
                                    let idx = ((py as usize) * (width as usize) + (px as usize)) * 3;
                                    rgb[idx] = 0;
                                    rgb[idx + 1] = 0;
                                    rgb[idx + 2] = 0;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    RgbImage::new(width as usize, height as usize, rgb)
        .map_err(|e| Error::Config(format!("draw_text_image: {e}")))
}
