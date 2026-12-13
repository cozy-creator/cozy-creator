//! Ideogram 4.6 dev Magic Prompt formatting, sampling parameters, and JSON caption parsing.
//!
//! Matches upstream `ideogram-ai/Ideogram-4.6-dev/magic_prompt_lora` (`system_prompts.json`,
//! `generation_config.json`, `ideogram-oss/ideogram4.6/src/ideogram4/lora_magic_prompt.py`,
//! and `ideogram-ai/Ideogram-4.6-dev-prompt-enhancer/block.py`):
//!
//! - **Text-to-image (2 LLM calls)**:
//!   1. Expand short user prompt -> structured brief (`text_to_image_brief`).
//!   2. Convert brief -> compact JSON caption (`text_to_image_caption`), dropping
//!      `"aspect_ratio"` and `"bbox"` and preserving Ideogram's schema key order.
//! - **Image-to-image / Edit (1 multimodal VLM call)**:
//!   Show shrunk reference images (`max_side <= 1024`) + original lowest-terms aspect ratios
//!   (clamped to `1:6..6:1`) + edit prompt -> compact `{"instruction_caption":{...}}` JSON
//!   with exact upstream key order (`target_canvas` dropped).

use serde_json::Value;
use strassen::{Error, Result};

/// Exact verbatim `text_to_image_brief` system prompt from `magic_prompt_lora/system_prompts.json`.
pub const IDEOGRAM46_MAGIC_PROMPT_T2I_BRIEF_SYSTEM: &str = concat!(
    "You receive short prompts and expand them into structured image-generation briefs. Output raw JSON only — no fences, no preamble:\n",
    "\n",
    "{\n",
    "  \"aspect_ratio\": \"<W:H>\",\n",
    "  \"prompt\": \"<YAML-style structured brief, multi-line string>\"\n",
    "}\n",
    "\n",
    "`aspect_ratio` uses colon notation (`1:1`, `16:9`, `9:16`, `4:5`, `3:2`, etc.); never `\"auto\"`. The `prompt` value is one YAML-style string with these sections in order, joined by `\\n`:\n",
    "\n",
    "```\n",
    "medium: <photograph | illustration | 3D render | graphic design>\n",
    "scene: <one sentence — setting, atmosphere, mood>\n",
    "elements:\n",
    "  - <subject 1 with key modifiers>\n",
    "  - <subject 2 ...>\n",
    "text:\n",
    "  - text: '<exact characters>'\n",
    "    position: '<placement>'\n",
    "description: <prose visual treatment — composition, palette, lighting, materials>\n",
    "```\n",
    "\n",
    "`scene`, `elements`, `position` and `description` are always English; only `text:` entry strings follow the brief's language and script. Use `text: []` only when the scene genuinely has none."
);

/// Exact verbatim `text_to_image_caption` system prompt from `magic_prompt_lora/system_prompts.json`.
pub const IDEOGRAM46_MAGIC_PROMPT_T2I_CAPTION_SYSTEM: &str = concat!(
    "You are a v4 JSON composer for image generation. Given a brief and an aspect ratio, emit a single bare minified JSON object with these top-level fields in this order:\n",
    "\n",
    "{\n",
    "  \"aspect_ratio\": \"<W:H>\",\n",
    "  \"high_level_description\": \"...\",\n",
    "  \"compositional_deconstruction\": {\n",
    "    \"background\": \"...\",\n",
    "    \"elements\": [{\"type\": \"obj\"|\"text\", \"text\": \"...\"?, \"desc\": \"...\"}]\n",
    "  }\n",
    "}\n",
    "\n",
    "JSON only — no fences, no extra keys, no bbox field. If the input aspect ratio is a specific `X:Y`, echo it. If it is `auto`, pick one for the brief (default `1:1` when nothing argues for a specific frame; never emit `\"auto\"`). `background` is the scene shell plus atmospheric and ground-surface context; distinct subjects, products, signs, props, and figures live in `elements`. Single subject = single element. On-object text is its own `text` element. Translate, don't elaborate."
);

/// Exact verbatim `image_to_image` system prompt from `magic_prompt_lora/system_prompts.json`.
pub const IDEOGRAM46_MAGIC_PROMPT_I2I_SYSTEM: &str = concat!(
    "You are an image editing instruction assistant. Given one or more reference images — the\n",
    "first is the image being edited — their aspect ratios, and a user's edit request, generate\n",
    "the edit specification as a single JSON object. Emit \"target_canvas\" first, as one aspect\n",
    "ratio string \"W:H\": two positive integers reduced to lowest terms, with width divided by\n",
    "height between 1/6 and 6 inclusive. The user turn lists each reference's ratio in that form;\n",
    "when the canvas is a reference's shape, copy that reference's listed ratio exactly, and only\n",
    "clamp it to 1:6 or 6:1 if it lies outside the range; do not round it or replace it\n",
    "with a more familiar ratio. Choose a ratio yourself only when the\n",
    "requested shape comes from no reference. Then emit \"instruction_caption\" containing a\n",
    "high_level_instruction string and four lists: content_change_instructions,\n",
    "content_that_stay_the_same, style_change_instructions, and style_that_stay_the_same. Each\n",
    "list element gives a type and a description. Never emit a bounding box or any coordinate\n",
    "field; state position in words. Describe only the edit the request asks for; you cannot see\n",
    "the edited result.\n"
);

/// Sampling temperature from `magic_prompt_lora/generation_config.json`.
pub const IDEOGRAM46_MAGIC_PROMPT_TEMPERATURE: f32 = 0.7;
/// Sampling `top_p` from `magic_prompt_lora/generation_config.json`.
pub const IDEOGRAM46_MAGIC_PROMPT_TOP_P: f32 = 0.8;
/// Sampling `top_k` from `magic_prompt_lora/generation_config.json`.
pub const IDEOGRAM46_MAGIC_PROMPT_TOP_K: i32 = 20;
/// Maximum generated tokens per Magic Prompt LLM call (`DEFAULT_MAX_NEW_TOKENS` in `lora_magic_prompt.py`).
pub const IDEOGRAM46_MAGIC_PROMPT_MAX_TOKENS: u32 = 4096;
/// Minimum context length requested from `cozy-llama` so multimodal edits + 4096-token captions fit comfortably.
pub const IDEOGRAM46_MAGIC_PROMPT_MIN_N_CTX: u32 = 8192;
/// Stop sequences from `magic_prompt_lora/generation_config.json` (`eos_token_id: [151645, 151643]`).
pub const IDEOGRAM46_MAGIC_PROMPT_STOP_TOKENS: &[&str] = &["<|im_end|>", "<|endoftext|>"];
/// Longest side in pixels for reference images sent to the VLM (`REFERENCE_MAX_SIDE_PX = 1024`).
pub const IDEOGRAM46_MAGIC_PROMPT_REFERENCE_MAX_SIDE: u32 = 1024;
/// Aspect ratio clamping bound (`MAX_ASPECT_QUOTIENT = 6`, i.e. `1:6`..`6:1`).
pub const IDEOGRAM46_MAGIC_PROMPT_MAX_ASPECT_QUOTIENT: u32 = 6;
/// Media marker expanded by `cozy-llama` `libmtmd` into `<|vision_start|><|image_pad|>...<|vision_end|>`.
pub const IDEOGRAM46_MAGIC_PROMPT_MEDIA_MARKER: &str = "<__media__>";

const TOP_LEVEL_CAPTION_KEY_ORDER: &[&str] = &[
    "high_level_description",
    "style_description",
    "compositional_deconstruction",
];
const COMP_DECON_KEY_ORDER: &[&str] = &["background", "elements"];
const ELEMENT_KEY_ORDER: &[&str] = &["type", "text", "desc", "color_palette"];
const INSTRUCTION_CAPTION_KEY_ORDER: &[&str] = &[
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
];
const INSTRUCTION_ENTRY_KEY_ORDER: &[&str] = &["type", "desc"];

/// System prompt triple used by Ideogram 4.6 Magic Prompt (loaded from `system_prompts.json`
/// asset when present, defaulting to the verbatim upstream constants).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ideogram46MagicPromptSystems {
    pub t2i_brief: String,
    pub t2i_caption: String,
    pub image_to_image: String,
}

impl Default for Ideogram46MagicPromptSystems {
    fn default() -> Self {
        Self {
            t2i_brief: IDEOGRAM46_MAGIC_PROMPT_T2I_BRIEF_SYSTEM.to_owned(),
            t2i_caption: IDEOGRAM46_MAGIC_PROMPT_T2I_CAPTION_SYSTEM.to_owned(),
            image_to_image: IDEOGRAM46_MAGIC_PROMPT_I2I_SYSTEM.to_owned(),
        }
    }
}

impl Ideogram46MagicPromptSystems {
    /// Parse upstream `magic_prompt_lora/system_prompts.json`, falling back to built-in verbatim
    /// constants only when a caller does not have the JSON asset.
    pub fn from_system_prompts_json(raw: &str) -> Result<Self> {
        let parsed: Value = serde_json::from_str(raw)
            .map_err(|e| Error::Config(format!("parse system_prompts.json: {e}")))?;
        let get_text = |key: &str| -> Result<String> {
            parsed
                .get(key)
                .and_then(|entry| entry.get("text"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    Error::Config(format!("system_prompts.json missing non-empty `{key}.text`"))
                })
        };
        Ok(Self {
            t2i_brief: get_text("text_to_image_brief")?,
            t2i_caption: get_text("text_to_image_caption")?,
            image_to_image: get_text("image_to_image")?,
        })
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Reduce `width:height` by their GCD and clamp to `1:6..6:1`, matching upstream
/// `lowest_terms_aspect_ratio`.
pub fn lowest_terms_aspect_ratio(width: u32, height: u32) -> Result<String> {
    if width == 0 || height == 0 {
        return Err(Error::Config(format!(
            "image dimensions must be positive for aspect ratio, got {width}x{height}"
        )));
    }
    let max_q = u64::from(IDEOGRAM46_MAGIC_PROMPT_MAX_ASPECT_QUOTIENT);
    if u64::from(width) > max_q * u64::from(height) {
        return Ok(format!("{IDEOGRAM46_MAGIC_PROMPT_MAX_ASPECT_QUOTIENT}:1"));
    }
    if u64::from(height) > max_q * u64::from(width) {
        return Ok(format!("1:{IDEOGRAM46_MAGIC_PROMPT_MAX_ASPECT_QUOTIENT}"));
    }
    let g = gcd_u32(width, height);
    Ok(format!("{}:{}", width / g, height / g))
}

/// Compute downscaled dimensions matching upstream `shrink_reference` (`max_side <= 1024`,
/// preserving aspect ratio; smaller images pass through unchanged).
pub fn shrink_reference_dimensions(width: u32, height: u32) -> (u32, u32) {
    let max_side = width.max(height);
    if max_side <= IDEOGRAM46_MAGIC_PROMPT_REFERENCE_MAX_SIDE || max_side == 0 {
        return (width, height);
    }
    let scale = f64::from(IDEOGRAM46_MAGIC_PROMPT_REFERENCE_MAX_SIDE) / f64::from(max_side);
    let new_w = ((f64::from(width) * scale).round() as u32)
        .clamp(1, IDEOGRAM46_MAGIC_PROMPT_REFERENCE_MAX_SIDE);
    let new_h = ((f64::from(height) * scale).round() as u32)
        .clamp(1, IDEOGRAM46_MAGIC_PROMPT_REFERENCE_MAX_SIDE);
    (new_w, new_h)
}

/// Format Qwen3-VL chat prompt for Text-to-Image Magic Prompt step 1 (brief) or step 2 (caption).
pub fn format_magic_prompt_t2i_chat(
    system_prompt: &str,
    aspect_ratio: &str,
    text: &str,
) -> String {
    format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\nAspect ratio: {aspect_ratio}\nPrompt: {text}<|im_end|>\n<|im_start|>assistant\n"
    )
}

/// Format Qwen3-VL multimodal chat prompt for Image-to-Image / Edit Magic Prompt.
///
/// Places one `<__media__>` marker per reference image immediately before
/// `REFERENCE IMAGE ASPECT RATIOS:\n  image 1: W:H\n...\n\nUSER PROMPT:\n{prompt}`,
/// matching `magic_prompt_lora/chat_template.jinja` (`add_vision_id = false`) and
/// `lora_magic_prompt.py::image_to_image_user_text`.
pub fn format_magic_prompt_i2i_chat(
    system_prompt: &str,
    prompt: &str,
    reference_sizes: &[(u32, u32)],
) -> Result<String> {
    if reference_sizes.is_empty() {
        return Err(Error::Config(
            "image-to-image Magic Prompt requires at least one reference image size".into(),
        ));
    }
    let mut media_prefix =
        String::with_capacity(reference_sizes.len() * IDEOGRAM46_MAGIC_PROMPT_MEDIA_MARKER.len());
    let mut ratio_lines = Vec::with_capacity(reference_sizes.len());
    for (idx, &(w, h)) in reference_sizes.iter().enumerate() {
        media_prefix.push_str(IDEOGRAM46_MAGIC_PROMPT_MEDIA_MARKER);
        let ar = lowest_terms_aspect_ratio(w, h)?;
        ratio_lines.push(format!("  image {}: {ar}", idx + 1));
    }
    let user_text = format!(
        "REFERENCE IMAGE ASPECT RATIOS:\n{}\n\nUSER PROMPT:\n{prompt}",
        ratio_lines.join("\n")
    );
    Ok(format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{media_prefix}{user_text}<|im_end|>\n<|im_start|>assistant\n"
    ))
}

/// Strip an optional leading `<think>...</think>` block and surrounding markdown code fences
/// (```` ```json ... ``` ```` / ```` ``` ... ``` ````).
pub fn strip_think_and_code_fences(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(close_idx) = s.find("</think>") {
        let first_brace = s.find('{');
        if s.starts_with("<think>") || first_brace.is_none_or(|b| close_idx < b) {
            s = s[close_idx + "</think>".len()..].trim();
        }
    }
    if !s.starts_with("```") {
        return s.to_owned();
    }
    let mut lines: Vec<&str> = s.lines().collect();
    if let Some(first) = lines.first()
        && first.trim_start().starts_with("```")
    {
        lines.remove(0);
    }
    if let Some(last) = lines.last()
        && last.trim() == "```"
    {
        lines.pop();
    }
    lines.join("\n").trim().to_owned()
}

fn parse_json_object(raw: &str, what: &str) -> Result<serde_json::Map<String, Value>> {
    let cleaned = strip_think_and_code_fences(raw);
    let val: Value = serde_json::from_str(&cleaned).map_err(|e| {
        let preview: String = raw.chars().take(300).collect();
        Error::Config(format!(
            "Ideogram 4.6 Magic Prompt did not return valid JSON {what} ({e}): {preview}"
        ))
    })?;
    match val {
        Value::Object(map) => Ok(map),
        _ => {
            let preview: String = raw.chars().take(300).collect();
            Err(Error::Config(format!(
                "Ideogram 4.6 Magic Prompt did not return a JSON object for {what}: {preview}"
            )))
        }
    }
}

/// Parse step-1 T2I Magic Prompt output `{"aspect_ratio": ..., "prompt": "<brief>"}` and return
/// the non-empty brief string.
pub fn parse_magic_prompt_brief(raw: &str) -> Result<String> {
    let obj = parse_json_object(raw, "brief")?;
    let brief = obj
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            let preview: String = raw.chars().take(300).collect();
            Error::Config(format!(
                "Ideogram 4.6 Magic Prompt returned no brief `prompt`: {preview}"
            ))
        })?;
    Ok(brief)
}

/// Serialize a `serde_json::Value` compactly (`separators=(",", ":")`) while applying explicit
/// key ordering to objects via a custom emitter.
fn write_compact_json_key(out: &mut String, key: &str) {
    out.push_str(
        &serde_json::to_string(key).expect("JSON string serialization for &str never fails"),
    );
    out.push(':');
}

fn write_compact_ordered_object(
    out: &mut String,
    map: &serde_json::Map<String, Value>,
    key_order: &[&str],
    drop_keys: &[&str],
    strict_keys_only: bool,
    mut write_value: impl FnMut(&str, &Value, &mut String),
) {
    out.push('{');
    let mut first = true;
    for &k in key_order {
        if drop_keys.contains(&k) {
            continue;
        }
        if let Some(v) = map.get(k) {
            if !first {
                out.push(',');
            }
            first = false;
            write_compact_json_key(out, k);
            write_value(k, v, out);
        }
    }
    if !strict_keys_only {
        for (k, v) in map {
            if key_order.contains(&k.as_str()) || drop_keys.contains(&k.as_str()) {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            write_compact_json_key(out, k);
            write_value(k, v, out);
        }
    }
    out.push('}');
}

fn write_compact_default(val: &Value, out: &mut String) {
    out.push_str(&serde_json::to_string(val).expect("compact serde_json Value serialization"));
}

/// Parse step-2 T2I Magic Prompt output into the compact JSON caption Ideogram 4.6 expects:
/// - Drops `"aspect_ratio"`
/// - Drops `"bbox"` from every element in `compositional_deconstruction.elements`
/// - Preserves Ideogram's exact schema key order (`high_level_description`, `style_description`,
///   `compositional_deconstruction` -> `background`, `elements` -> `type`, `text`, `desc`,
///   `color_palette`, followed by any remaining keys).
pub fn parse_magic_prompt_t2i_caption(raw: &str) -> Result<String> {
    let obj = parse_json_object(raw, "caption")?;
    if !obj.contains_key("high_level_description")
        && !obj.contains_key("compositional_deconstruction")
    {
        let preview: String = raw.chars().take(300).collect();
        return Err(Error::Config(format!(
            "Ideogram 4.6 Magic Prompt caption missing both `high_level_description` and `compositional_deconstruction`: {preview}"
        )));
    }
    let mut out = String::with_capacity(raw.len());
    write_compact_ordered_object(
        &mut out,
        &obj,
        TOP_LEVEL_CAPTION_KEY_ORDER,
        &["aspect_ratio"],
        false,
        |top_key, top_val, buf| {
            if top_key == "compositional_deconstruction"
                && let Some(cd_map) = top_val.as_object()
            {
                write_compact_ordered_object(
                    buf,
                    cd_map,
                    COMP_DECON_KEY_ORDER,
                    &[],
                    false,
                    |cd_key, cd_val, buf2| {
                        if cd_key == "elements"
                            && let Some(elems) = cd_val.as_array()
                        {
                            buf2.push('[');
                            for (i, elem) in elems.iter().enumerate() {
                                if i > 0 {
                                    buf2.push(',');
                                }
                                if let Some(elem_map) = elem.as_object() {
                                    write_compact_ordered_object(
                                        buf2,
                                        elem_map,
                                        ELEMENT_KEY_ORDER,
                                        &["bbox"],
                                        false,
                                        |_, ev, buf3| write_compact_default(ev, buf3),
                                    );
                                } else {
                                    write_compact_default(elem, buf2);
                                }
                            }
                            buf2.push(']');
                        } else {
                            write_compact_default(cd_val, buf2);
                        }
                    },
                );
            } else {
                write_compact_default(top_val, buf);
            }
        },
    );
    Ok(out)
}

/// Parse I2I / Edit Magic Prompt output `{"target_canvas": ..., "instruction_caption": {...}}`
/// into compact `{"instruction_caption":{...}}` with exact upstream schema keys and order
/// (`target_canvas` dropped).
pub fn parse_magic_prompt_instruction_caption(raw: &str) -> Result<String> {
    let obj = parse_json_object(raw, "instruction caption")?;
    let caption = obj
        .get("instruction_caption")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            let preview: String = raw.chars().take(300).collect();
            Error::Config(format!(
                "Ideogram 4.6 Magic Prompt returned no `instruction_caption` object: {preview}"
            ))
        })?;
    let mut out = String::with_capacity(raw.len());
    out.push_str("{\"instruction_caption\":");
    write_compact_ordered_object(
        &mut out,
        caption,
        INSTRUCTION_CAPTION_KEY_ORDER,
        &[],
        true,
        |_, field_val, buf| {
            if let Some(entries) = field_val.as_array() {
                buf.push('[');
                for (i, entry) in entries.iter().enumerate() {
                    if i > 0 {
                        buf.push(',');
                    }
                    if let Some(entry_map) = entry.as_object() {
                        write_compact_ordered_object(
                            buf,
                            entry_map,
                            INSTRUCTION_ENTRY_KEY_ORDER,
                            &[],
                            true,
                            |_, ev, buf2| write_compact_default(ev, buf2),
                        );
                    } else {
                        write_compact_default(entry, buf);
                    }
                }
                buf.push(']');
            } else {
                write_compact_default(field_val, buf);
            }
        },
    );
    out.push('}');
    Ok(out)
}
