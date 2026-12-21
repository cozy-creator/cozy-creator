//! Generic, spec-driven prompt compiler, native rewriter plan builder, output unwrapper,
//! canonical JSON post-processor, and streaming section splitter (`cr-405` Wave 3).
//!
//! Single shared implementation consumed by:
//! - Calcifer `/v1/projects/{id}/rewrite`, `enhance_prep`, `cozy/auto` post-route enhancement, and
//!   headless `cozy run` (`crates/calcifer/src/rewrite.rs`), and
//! - Engine sandboxed `.wasm` workflow host (`EngineRunsDispatcher::rewrite` in
//!   `crates/engine/src/workflows.rs`).
//!
//! Zero hardcoded per-model `match` arms: every native rewriter and dialect behavior is read
//! declaratively from [`cozy_plugin_spec::ModelSpec`] and `cozy.package/1` [`PromptDialectProfile`].

use serde::Serialize;
use serde_json::Value;

use crate::{
    calcifer::tool::{Tool, ToolRewriter},
    error::{Error, Kind},
    guides,
    interface::Interface,
    model_ref,
    package_manifest::{
        JsonPromptSchema, NativeOutputUnwrapConfig, NativeRewriterConfig, NativeUserFormatConfig,
        PromptDialectProfile, PromptOutput,
    },
    registry::Registry,
};

/// Default JSON envelope keys inspected by generic custom/WASM native prompt expanders.
pub const GENERIC_JSON_PROMPT_KEYS: &[&str] = &[
    "expanded_caption",
    "rewritten_prompt",
    "rewrited_prompt",
    "caption",
    "prompt",
];

/// JSON envelope keys carrying an optional recommended `"W:H"` aspect ratio emitted by prompt expanders.
pub const JSON_ASPECT_RATIO_KEYS: &[&str] = &[
    "aspect_ratio",
    "target_aspect_ratio",
    "wh_ratio",
    "target_canvas",
];

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const CHANNEL_OPEN: &str = "<|channel>";
const CHANNEL_CLOSE: &str = "<channel|>";

const POSITIVE_HEADERS: &[&str] = &[
    "positive prompt",
    "rewritten prompt",
    "enhanced prompt",
    "positive",
    "prompt",
];

const NEGATIVE_HEADERS: &[&str] = &["negative prompt", "negative"];

const ASPECT_RATIO_HEADERS: &[&str] = &["aspect_ratio", "aspect ratio"];

/// Strips `<think>...</think>` and Gemma-4 `<|channel>...<channel|>` reasoning blocks (including
/// unmatched closing tags from pre-opened thinking templates and unclosed opening blocks) so
/// reasoning never leaks into final prompts or parsed VLM outputs.
pub fn strip_think_blocks(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    loop {
        let open_match = find_first_tag(rest, &[THINK_OPEN, CHANNEL_OPEN]);
        let close_match = find_first_tag(rest, &[THINK_CLOSE, CHANNEL_CLOSE]);
        if let Some((close_idx, close_len)) = close_match
            && open_match.is_none_or(|(open_idx, _)| close_idx < open_idx)
        {
            out.clear();
            rest = rest[close_idx + close_len..].trim_start();
            continue;
        }
        let Some((open_idx, open_len)) = open_match else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + open_len..];
        let close_tag = if rest[open_idx..open_idx + open_len].eq_ignore_ascii_case(THINK_OPEN) {
            THINK_CLOSE
        } else {
            CHANNEL_CLOSE
        };
        if let Some((close_idx, close_len)) = find_first_tag(after_open, &[close_tag]) {
            let after_close = &after_open[close_idx + close_len..];
            rest = if out.is_empty() {
                after_close.trim_start()
            } else {
                after_close
            };
        } else {
            // Unclosed reasoning block: drop everything from the opener to EOF.
            break;
        }
    }
    out
}

fn find_first_tag(haystack: &str, tags: &[&str]) -> Option<(usize, usize)> {
    tags.iter()
        .filter_map(|tag| find_ascii_ci(haystack, tag).map(|idx| (idx, tag.len())))
        .min_by_key(|&(idx, _)| idx)
}

fn find_ascii_ci(haystack: &str, needle: &str) -> Option<usize> {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || nb.len() > hb.len() {
        return None;
    }
    hb.windows(nb.len())
        .position(|w| w.eq_ignore_ascii_case(nb))
}

/// Validates and normalizes an optional `"W:H"` aspect ratio suggested by a prompt enhancer.
/// Rejects `"auto"`, non-numeric strings, zero/negative values, and extreme ratios outside `[1:6, 6:1]`.
pub fn normalize_recommended_aspect_ratio(raw: &str) -> Option<String> {
    let trimmed = raw
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'))
        .trim_end_matches(|c: char| matches!(c, '.' | ',' | ';'));
    let (w_str, h_str) = trimmed.split_once(':')?;
    let w_trim = w_str.trim();
    let h_trim = h_str.trim();
    if w_trim.is_empty() || h_trim.is_empty() {
        return None;
    }
    let w: f64 = w_trim.parse().ok()?;
    let h: f64 = h_trim.parse().ok()?;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return None;
    }
    let ratio = w / h;
    if !(1.0 / 6.0 - 1e-6..=6.0 + 1e-6).contains(&ratio) {
        return None;
    }
    Some(format!("{w_trim}:{h_trim}"))
}

/// Reduce `width:height` by GCD and clamp to `[1:6, 6:1]`.
pub fn lowest_terms_aspect_ratio(width: u32, height: u32) -> Option<String> {
    if width == 0 || height == 0 {
        return None;
    }
    const MAX_Q: u64 = 6;
    if u64::from(width) > MAX_Q * u64::from(height) {
        return Some("6:1".to_owned());
    }
    if u64::from(height) > MAX_Q * u64::from(width) {
        return Some("1:6".to_owned());
    }
    let (mut a, mut b) = (width, height);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    Some(format!("{}:{}", width / a, height / a))
}

/// Result of unwrapping a native prompt expander's output: clean text plus optional `"W:H"` ratio.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnwrappedNativeOutput {
    pub text: String,
    pub aspect_ratio: Option<String>,
}

fn parse_json_envelope(raw: &str) -> Option<serde_json::Map<String, Value>> {
    let no_think = strip_think_blocks(raw);
    let trimmed = no_think.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|rest| rest.trim().trim_end_matches("```").trim())
        .unwrap_or(trimmed);
    match serde_json::from_str::<Value>(stripped) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn balanced_json_spans(answer: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for (i, ch) in answer.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '"' if depth > 0 => quoted = true,
            '{' => {
                if depth == 0 {
                    start = i;
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    spans.push(&answer[start..=i]);
                }
            }
            _ => {}
        }
    }
    spans
}

fn parse_json_object_lenient(candidate: &str) -> Option<serde_json::Map<String, Value>> {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(candidate) {
        return Some(map);
    }
    let trimmed = candidate.trim();
    if let Some(body) = trimmed.strip_suffix('}')
        && let Some(without_comma) = body.trim_end().strip_suffix(',')
        && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&format!("{without_comma}}}"))
    {
        return Some(map);
    }
    None
}

fn parse_angle_image_index(raw: &str, num_pictures: usize) -> Option<usize> {
    let trimmed = raw.trim();
    let inner = trimmed.strip_prefix("<image")?.strip_suffix('>')?;
    if inner.is_empty() || !inner.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = inner.parse().ok()?;
    (1..=num_pictures).contains(&idx).then_some(idx)
}

fn extract_aspect_ratio_from_map(map: &serde_json::Map<String, Value>) -> Option<String> {
    for &key in JSON_ASPECT_RATIO_KEYS {
        if let Some(val) = map.get(key).and_then(Value::as_str)
            && let Some(ratio) = normalize_recommended_aspect_ratio(val)
        {
            return Some(ratio);
        }
    }
    None
}

/// Unwraps native prompt expander envelope formats declaratively per [`NativeOutputUnwrapConfig`]
/// while preserving any optional recommended `"W:H"` aspect ratio (including `ratio_follow`).
pub fn unwrap_native_output_with_aspect(
    raw: &str,
    kind: &NativeOutputUnwrapConfig,
    image_sizes: &[Option<(u32, u32)>],
) -> UnwrappedNativeOutput {
    match kind {
        NativeOutputUnwrapConfig::None => {
            let aspect_ratio = parse_json_envelope(raw)
                .as_ref()
                .and_then(extract_aspect_ratio_from_map);
            UnwrappedNativeOutput {
                text: raw.to_owned(),
                aspect_ratio,
            }
        }
        NativeOutputUnwrapConfig::JsonField { keys } => {
            let parsed_map = parse_json_envelope(raw).or_else(|| {
                let no_think = strip_think_blocks(raw);
                balanced_json_spans(no_think.trim())
                    .into_iter()
                    .rev()
                    .find_map(parse_json_object_lenient)
            });
            if let Some(map) = parsed_map {
                let aspect_ratio = extract_aspect_ratio_from_map(&map);
                for key in keys {
                    if let Some(val) = map
                        .get(key.as_str())
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        return UnwrappedNativeOutput {
                            text: val.to_owned(),
                            aspect_ratio,
                        };
                    }
                }
                return UnwrappedNativeOutput {
                    text: raw.trim().to_owned(),
                    aspect_ratio,
                };
            }
            UnwrappedNativeOutput {
                text: raw.trim().to_owned(),
                aspect_ratio: None,
            }
        }
        NativeOutputUnwrapConfig::StripTagPairs { open, close } => {
            let mut stripped = String::with_capacity(raw.len());
            for part in raw.split(close.as_str()) {
                if let Some((before, _)) = part.split_once(open.as_str()) {
                    stripped.push_str(before);
                } else {
                    stripped.push_str(part);
                }
            }
            UnwrappedNativeOutput {
                text: stripped.trim().to_owned(),
                aspect_ratio: None,
            }
        }
        NativeOutputUnwrapConfig::LastJsonObject {
            prompt_keys,
            aspect_key,
            ratio_follow_key,
        } => {
            let no_think = strip_think_blocks(raw);
            let answer = no_think.trim();
            if answer.is_empty() {
                return UnwrappedNativeOutput {
                    text: String::new(),
                    aspect_ratio: None,
                };
            }
            for span in balanced_json_spans(answer).into_iter().rev() {
                let Some(map) = parse_json_object_lenient(span) else {
                    continue;
                };
                let prompt = prompt_keys.iter().find_map(|key| {
                    map.get(key.as_str())
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                });
                let Some(prompt) = prompt else {
                    continue;
                };
                let direct_ratio = aspect_key
                    .as_deref()
                    .and_then(|k| map.get(k))
                    .and_then(Value::as_str)
                    .and_then(normalize_recommended_aspect_ratio);
                let aspect_ratio = direct_ratio.or_else(|| {
                    let fk = ratio_follow_key.as_deref()?;
                    let idx = map
                        .get(fk)
                        .and_then(Value::as_str)
                        .and_then(|s| parse_angle_image_index(s, image_sizes.len()))?;
                    let (w, h) = image_sizes.get(idx - 1).copied().flatten()?;
                    lowest_terms_aspect_ratio(w, h)
                });
                return UnwrappedNativeOutput {
                    text: prompt.to_owned(),
                    aspect_ratio,
                };
            }
            UnwrappedNativeOutput {
                text: answer.to_owned(),
                aspect_ratio: None,
            }
        }
    }
}

/// Optional stage-1 T2I brief-expansion specification (e.g. Ideogram 4.6 Magic Prompt's
/// `text_to_image_brief` -> `text_to_image_caption` two-call pipeline).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeBriefStage {
    pub system: String,
    pub user_format: NativeUserFormatConfig,
    pub aspect_ratio: Option<String>,
}

/// Parses stage-1 JSON brief (`{"aspect_ratio","prompt"}`) and formats stage-2 caption user input.
pub fn format_brief_stage_followup(stage: &NativeBriefStage, raw: &str) -> Result<String, Error> {
    let map = parse_json_envelope(raw).ok_or_else(|| {
        Error::new(Kind::Unavailable, "native_rewriter_brief_invalid", "Native prompt enhancer stage 1 did not return a valid JSON brief object.")
    })?;
    let brief = map.get("prompt").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| {
        Error::new(Kind::Unavailable, "native_rewriter_brief_missing_prompt", "Native prompt enhancer stage 1 JSON brief is missing `prompt`.")
    })?;
    let effective_ar = stage.aspect_ratio.clone().or_else(|| extract_aspect_ratio_from_map(&map));
    Ok(format_native_user_prompt(&stage.user_format, brief, brief, effective_ar.as_deref(), 0, &[]))
}

/// Resolved execution plan for a native or explicit prompt rewriter call.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeRewriterPlan {
    pub rewriter_id: String,
    pub rewriter_label: String,
    pub target: String,
    pub checkpoint: String,
    pub loras: Vec<String>,
    pub t2i_brief: Option<NativeBriefStage>,
    pub system: String,
    pub user: String,
    pub thinking: bool,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub presence_penalty: Option<f32>,
    pub max_tokens: u32,
    pub stop: Vec<String>,
    pub supports_negative: bool,
    pub unwrap_kind: NativeOutputUnwrapConfig,
}

/// Resolve a declarative [`NativeRewriterConfig`] for `entrypoint` from its package's
/// `cozy.package/1` [`Interface`], wherever the package came from (cr-426).
pub fn resolve_native_rewriter_config(
    iface: Option<&Interface>,
    entrypoint: &str,
) -> Option<NativeRewriterConfig> {
    let iface = iface?;
    let set_name = (!entrypoint.is_empty())
        .then(|| {
            iface
                .callables
                .iter()
                .find(|c| c.name.eq_ignore_ascii_case(entrypoint))
                .and_then(|c| c.prompting.as_deref())
        })
        .flatten()
        .or_else(|| iface.callables.iter().find_map(|c| c.prompting.as_deref()))
        .or_else(|| iface.prompting.keys().next().map(String::as_str));
    let cfg = set_name
        .and_then(|s| iface.prompting.get(s))?
        .get("default")?
        .native_rewriter
        .as_ref()?;
    cfg.applies_to_entrypoint(entrypoint).then(|| cfg.clone())
}

/// Format a native rewriter's user prompt declaratively according to [`NativeUserFormatConfig`].
pub fn format_native_user_prompt(
    fmt: &NativeUserFormatConfig,
    draft: &str,
    default_user: &str,
    aspect_ratio: Option<&str>,
    image_count: usize,
    image_sizes: &[Option<(u32, u32)>],
) -> String {
    let ratio = aspect_ratio.map(str::trim).filter(|s| !s.is_empty());
    match fmt {
        NativeUserFormatConfig::Default => default_user.to_owned(),
        NativeUserFormatConfig::PlainDraft => draft.to_owned(),
        NativeUserFormatConfig::Template {
            template,
            default_aspect_ratio,
        } => {
            let ar = ratio
                .or(default_aspect_ratio.as_deref())
                .unwrap_or_default();
            template
                .replace("{aspect_ratio}", ar)
                .replace("{draft}", draft)
        }
        NativeUserFormatConfig::OptionalAspectPrefix { prefix, sep } => match ratio {
            Some(ar) => format!("{prefix}{ar}{sep}{draft}"),
            None => draft.to_owned(),
        },
        NativeUserFormatConfig::MediaHeaderPrefix { item_template } => {
            let mut out = String::new();
            for idx in 0..image_count {
                out.push_str(&item_template.replace("{n}", &(idx + 1).to_string()));
            }
            out.push_str(draft);
            out
        }
        NativeUserFormatConfig::ReferenceAspectRatiosPrefix {
            header,
            item_template,
            separator,
            body_template,
        } => {
            let mut ratio_lines = Vec::new();
            for (idx, dims) in image_sizes.iter().take(image_count).enumerate() {
                if let Some((w, h)) = *dims
                    && let Some(ar) = lowest_terms_aspect_ratio(w, h)
                {
                    ratio_lines.push(
                        item_template
                            .replace("{n}", &(idx + 1).to_string())
                            .replace("{ratio}", &ar),
                    );
                }
            }
            let body = body_template.replace("{draft}", draft);
            if ratio_lines.is_empty() {
                body
            } else {
                format!("{header}{}{separator}{body}", ratio_lines.join("\n"))
            }
        }
    }
}

fn model_ref_from_entry(entry: &Value) -> Option<String> {
    if let Some(s) = entry.as_str() {
        let trimmed = s.trim();
        return (!trimmed.is_empty()).then(|| trimmed.to_owned());
    }
    entry
        .as_object()
        .and_then(|obj| obj.get("ref"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn resolve_slot_components(interface: Option<&Interface>, slot_leaf_name: &str) -> Vec<String> {
    let Some(iface) = interface else {
        return Vec::new();
    };
    for call in &iface.callables {
        if let Some(slot) = call
            .models
            .iter()
            .find(|m| model_ref::slot_leaf(&m.path).eq_ignore_ascii_case(slot_leaf_name))
            && !slot.components.is_empty()
        {
            return slot.components.clone();
        }
    }
    Vec::new()
}

fn append_slot_components(
    interface: Option<&Interface>,
    slot_leaf_name: &str,
    checkpoint: String,
) -> String {
    if !model_ref::components(&checkpoint).1.is_empty() {
        return checkpoint;
    }
    let components: Vec<String> = resolve_slot_components(interface, slot_leaf_name)
        .into_iter()
        .map(|c| c.trim().to_owned())
        .filter(|c| !c.is_empty())
        .collect();
    if components.is_empty() || (components.len() == 1 && components[0] == "model") {
        return checkpoint;
    }
    format!("{checkpoint}:{}", components.join(","))
}

fn resolve_slot_checkpoint(
    interface: Option<&Interface>,
    slot_leaf_name: &str,
    asset_models: Option<&Value>,
    resolved_tool: Option<&Tool>,
    builtin_tool: Option<&Tool>,
) -> Option<String> {
    if let Some(map) = asset_models.and_then(Value::as_object)
        && let Some(found) = map
            .iter()
            .find(|(k, _)| model_ref::slot_leaf(k).eq_ignore_ascii_case(slot_leaf_name))
            .and_then(|(_, v)| model_ref_from_entry(v))
    {
        return Some(append_slot_components(interface, slot_leaf_name, found));
    }
    for tool_opt in [resolved_tool, builtin_tool] {
        if let Some(tool) = tool_opt
            && let Some(default_ref) = tool
                .models
                .iter()
                .find(|m| model_ref::slot_leaf(&m.slot).eq_ignore_ascii_case(slot_leaf_name))
                .and_then(|m| m.default.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            return Some(append_slot_components(
                interface,
                slot_leaf_name,
                default_ref.to_owned(),
            ));
        }
    }
    // Also inspect the package's other callables when the tool card belongs to a non-UI callable (e.g. `generate`).
    if let Some(iface) = interface {
        for call in &iface.callables {
            if let Some(default_ref) = call
                .models
                .iter()
                .find(|m| model_ref::slot_leaf(&m.path).eq_ignore_ascii_case(slot_leaf_name))
                .and_then(|m| m.default.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(append_slot_components(
                    interface,
                    slot_leaf_name,
                    default_ref.to_owned(),
                ));
            }
        }
    }
    None
}

/// Parameters required to compile a declarative [`NativeRewriterPlan`] for a tool.
pub struct NativePlanInputs<'a> {
    pub tool: &'a str,
    pub entrypoint: &'a str,
    pub native_meta: &'a ToolRewriter,
    pub resolved_tool: Option<&'a Tool>,
    pub builtin_tool: Option<&'a Tool>,
    /// The target package's `cozy.package/1` interface, for its slots' defaults and components.
    pub interface: Option<&'a Interface>,
    pub asset_models: Option<&'a Value>,
    pub uniform_draft: &'a str,
    pub angle_tag_draft: &'a str,
    pub image_count: usize,
    pub image_sizes: &'a [Option<(u32, u32)>],
    pub aspect_ratio: Option<&'a str>,
    pub default_system: &'a str,
    pub default_user: &'a str,
    pub default_temperature: f32,
    pub default_max_tokens: u32,
    pub default_supports_negative: bool,
}

/// Compiles a [`NativeRewriterPlan`] declaratively from [`NativeRewriterConfig`] (or generic
/// custom/WASM expander slot metadata) with zero hardcoded model-name switches.
pub fn compile_native_plan(
    config: Option<&NativeRewriterConfig>,
    inputs: &NativePlanInputs<'_>,
) -> Result<NativeRewriterPlan, Error> {
    let missing_checkpoint = |slot: &str| {
        Error::new(
            Kind::Validation,
            "rewriter_checkpoint_missing",
            format!(
                "Native prompt enhancer for `{}` has no default checkpoint configured for slot `{slot}`.",
                inputs.tool
            ),
        )
    };

    let Some(cfg) = config else {
        // Generic declarative fallback for custom/WASM tools that declare an expander slot.
        let slot = inputs
            .native_meta
            .slots
            .first()
            .map(String::as_str)
            .unwrap_or("expander");
        let checkpoint = resolve_slot_checkpoint(
            inputs.interface,
            slot,
            inputs.asset_models,
            inputs.resolved_tool,
            inputs.builtin_tool,
        )
        .ok_or_else(|| missing_checkpoint(slot))?;
        return Ok(NativeRewriterPlan {
            rewriter_id: inputs.native_meta.id.clone(),
            rewriter_label: inputs.native_meta.label.clone(),
            target: "qwen3.5/ask".to_owned(),
            checkpoint,
            loras: Vec::new(),
            t2i_brief: None,
            system: inputs.default_system.to_owned(),
            user: inputs.default_user.to_owned(),
            thinking: false,
            temperature: inputs.default_temperature,
            top_p: None,
            top_k: None,
            presence_penalty: None,
            max_tokens: inputs.default_max_tokens,
            stop: Vec::new(),
            supports_negative: inputs.default_supports_negative,
            unwrap_kind: NativeOutputUnwrapConfig::JsonField {
                keys: GENERIC_JSON_PROMPT_KEYS
                    .iter()
                    .map(|s| (*s).to_owned())
                    .collect(),
            },
        });
    };

    let has_images = inputs.image_count > 0;
    let slot_candidates = cfg.slots_for(has_images);
    let first_slot = slot_candidates
        .first()
        .map(String::as_str)
        .unwrap_or("expander");
    let checkpoint = slot_candidates
        .iter()
        .find_map(|slot| {
            resolve_slot_checkpoint(
                inputs.interface,
                slot,
                inputs.asset_models,
                inputs.resolved_tool,
                inputs.builtin_tool,
            )
        })
        .ok_or_else(|| missing_checkpoint(first_slot))?;

    let mut loras = Vec::new();
    if let Some(lora_slot) = cfg.lora_slot.as_deref() {
        let lora = resolve_slot_checkpoint(
            inputs.interface,
            lora_slot,
            inputs.asset_models,
            inputs.resolved_tool,
            inputs.builtin_tool,
        )
        .ok_or_else(|| missing_checkpoint(lora_slot))?;
        loras.push(format!("model={lora}"));
    }

    let draft = match cfg.mention_style {
        cozy_plugin_spec::NativeMentionStyle::Uniform => inputs.uniform_draft,
        cozy_plugin_spec::NativeMentionStyle::AngleImageTag => inputs.angle_tag_draft,
    };

    let system = if has_images {
        cfg.system_i2i
            .clone()
            .unwrap_or_else(|| inputs.default_system.to_owned())
    } else {
        cfg.system_t2i
            .clone()
            .unwrap_or_else(|| inputs.default_system.to_owned())
    };
    let user_fmt = if has_images {
        &cfg.user_i2i
    } else {
        &cfg.user_t2i
    };
    let user = format_native_user_prompt(
        user_fmt,
        draft,
        inputs.default_user,
        inputs.aspect_ratio,
        inputs.image_count,
        inputs.image_sizes,
    );

    let temperature = if has_images {
        cfg.edit_temperature.unwrap_or(cfg.temperature)
    } else {
        cfg.temperature
    };
    let max_tokens = if has_images {
        cfg.edit_max_tokens.unwrap_or(cfg.max_tokens)
    } else {
        cfg.max_tokens
    };
    let presence_penalty = if has_images {
        cfg.edit_presence_penalty.or(cfg.presence_penalty)
    } else {
        cfg.presence_penalty
    };
    let top_k = cfg.top_k.and_then(|k| i32::try_from(k).ok());

    let t2i_brief = (!has_images)
        .then(|| {
            cfg.t2i_brief_system.as_ref().map(|sys| NativeBriefStage {
                system: sys.clone(),
                user_format: cfg.user_t2i.clone(),
                aspect_ratio: inputs
                    .aspect_ratio
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
            })
        })
        .flatten();

    Ok(NativeRewriterPlan {
        rewriter_id: inputs.native_meta.id.clone(),
        rewriter_label: inputs.native_meta.label.clone(),
        target: cfg.target.clone(),
        checkpoint,
        loras,
        t2i_brief,
        system,
        user,
        thinking: cfg.thinking.unwrap_or(false),
        temperature,
        top_p: cfg.top_p,
        top_k,
        presence_penalty,
        max_tokens,
        stop: cfg.stop.clone(),
        supports_negative: cfg.supports_negative,
        unwrap_kind: cfg.unwrap.clone(),
    })
}

/// Extracts an optional leading `ASPECT_RATIO: W:H` metadata line emitted by Qwen-4 when
/// `aspect_ratio` is unset, returning `(normalized_ratio, remaining_text)`.
pub fn strip_leading_aspect_ratio(raw: &str) -> (Option<String>, String) {
    let no_think = strip_think_blocks(raw);
    let trimmed = no_think.trim();
    let body = strip_surrounding_fences(trimmed);
    let (first_line, rest) = match body.find('\n') {
        Some(nl) => (body[..nl].trim_end_matches('\r'), &body[nl + 1..]),
        None => (body.trim_end_matches('\r'), ""),
    };
    if let Some(rem) = match_header_prefix(first_line, ASPECT_RATIO_HEADERS) {
        let token = rem.split_whitespace().next().unwrap_or("");
        let ratio = normalize_recommended_aspect_ratio(token);
        return (ratio, rest.trim_start_matches(['\r', '\n']).to_owned());
    }
    (None, raw.to_owned())
}

fn match_header_prefix<'a>(line: &'a str, headers: &[&str]) -> Option<&'a str> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return None;
    }

    if trimmed.starts_with('#') {
        let after_hashes = trimmed.trim_start_matches('#');
        if after_hashes.starts_with(char::is_whitespace) {
            let title = after_hashes.trim();
            let title_no_bold = title
                .strip_prefix("**")
                .and_then(|s| s.strip_suffix("**"))
                .unwrap_or(title)
                .trim();
            let title_clean = title_no_bold.trim_end_matches(':').trim();
            if headers.iter().any(|h| title_clean.eq_ignore_ascii_case(h)) {
                return Some("");
            }
        }
        return None;
    }

    if let Some(after_open) = trimmed.strip_prefix("**") {
        let lower_open = after_open.to_ascii_lowercase();
        for header in headers {
            if lower_open.starts_with(header) {
                let after_word = &after_open[header.len()..];
                if let Some(after_colon) = after_word.strip_prefix(':') {
                    let after_colon = after_colon.trim_start();
                    if let Some(after_close) = after_colon.strip_prefix("**") {
                        return Some(after_close.trim_start());
                    }
                }
                if let Some(after_close) = after_word.strip_prefix("**") {
                    if let Some(after_colon) = after_close.strip_prefix(':') {
                        return Some(after_colon.trim_start());
                    }
                    if after_close.trim().is_empty() {
                        return Some("");
                    }
                }
            }
        }
        return None;
    }

    let lower = trimmed.to_ascii_lowercase();
    for header in headers {
        if lower.starts_with(header) {
            let after_word = &trimmed[header.len()..];
            if let Some(after_colon) = after_word.strip_prefix(':') {
                return Some(after_colon.trim_start());
            }
        }
    }

    None
}

fn could_be_header_prefix(s: &str, headers: &[&str], allow_fence: bool) -> bool {
    let trimmed = s.trim_start();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.len() > 36 {
        return false;
    }
    if allow_fence && trimmed.starts_with('`') {
        return trimmed.len() <= 16;
    }
    if trimmed.starts_with('#') {
        return trimmed.len() <= 32;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "*" || lower == "**" {
        return true;
    }
    if let Some(after_stars) = lower.strip_prefix("**") {
        return headers.iter().any(|h| {
            let colon_inside = format!("{h}:**");
            let colon_outside = format!("{h}**:");
            colon_inside.starts_with(after_stars) || colon_outside.starts_with(after_stars)
        });
    }
    headers
        .iter()
        .any(|h| format!("{h}:").starts_with(&lower))
}

fn strip_surrounding_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    let Some(after_open) = trimmed.strip_prefix("```") else {
        return trimmed;
    };
    let body = match after_open.find('\n') {
        Some(nl) => &after_open[nl + 1..],
        None => {
            let trimmed_open = after_open.trim_start();
            trimmed_open
                .split_once(char::is_whitespace)
                .and_then(|(tag, rest)| {
                    matches!(
                        tag.to_ascii_lowercase().as_str(),
                        "json" | "text" | "txt" | "markdown" | "md" | "yaml" | "yml"
                    )
                    .then_some(rest)
                })
                .unwrap_or(trimmed_open)
        }
    };
    let body = body.trim();
    body.strip_suffix("```").map_or(body, str::trim)
}

struct OrderedJson<'a>(&'a Value, &'a JsonPromptSchema);

impl Serialize for OrderedJson<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self.0 {
            Value::Object(map) => {
                let mut m = serializer.serialize_map(None)?;
                let mut emit = |k: &str, val: &Value| -> Result<(), S::Error> {
                    if self.1.drop_keys.iter().any(|d| d == k) {
                        return Ok(());
                    }
                    match self.1.children.get(k) {
                        Some(child) => m.serialize_entry(k, &OrderedJson(val, child)),
                        None => m.serialize_entry(k, val),
                    }
                };
                for k in &self.1.key_order {
                    if let Some(val) = map.get(k.as_str()) {
                        emit(k.as_str(), val)?;
                    }
                }
                for (k, val) in map {
                    if !self.1.key_order.iter().any(|o| o == k) {
                        emit(k.as_str(), val)?;
                    }
                }
                m.end()
            }
            Value::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    if item.is_object() {
                        seq.serialize_element(&OrderedJson(item, self.1))?;
                    } else {
                        seq.serialize_element(item)?;
                    }
                }
                seq.end()
            }
            other => other.serialize(serializer),
        }
    }
}

fn non_empty_str(val: Option<&Value>) -> Option<String> {
    val.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Emits a validated JSON object compactly using a declarative [`JsonPromptSchema`]
/// (canonical key ordering, dropped keys, optional envelope wrapping, and optional required-field fallback).
fn compact_canonical_json_object(
    mut map: serde_json::Map<String, Value>,
    schema: Option<&JsonPromptSchema>,
) -> String {
    let Some(schema) = schema else {
        return serde_json::to_string(&map).unwrap_or_default();
    };
    if let Some(wrap_key) = schema.wrap_key.as_deref() {
        if let Some(inner_val) = map.get(wrap_key).filter(|v| v.is_object()) {
            let inner = serde_json::to_string(&OrderedJson(inner_val, schema)).unwrap_or_default();
            return format!("{{\"{wrap_key}\":{inner}}}");
        }
        if let Some(trigger) = schema.wrap_trigger_key.as_deref()
            && map.contains_key(trigger)
        {
            let wrapped = Value::Object(map);
            let inner = serde_json::to_string(&OrderedJson(&wrapped, schema)).unwrap_or_default();
            return format!("{{\"{wrap_key}\":{inner}}}");
        }
    }
    if let Some(req) = schema.required_field.as_ref()
        && non_empty_str(map.get(req.field.as_str())).is_none()
    {
        let mut fallback = req
            .remove_alias
            .as_deref()
            .and_then(|alias| non_empty_str(map.remove(alias).as_ref()));
        for key in &req.fallback_keys {
            if fallback.is_some() {
                break;
            }
            fallback = non_empty_str(map.get(key.as_str()));
        }
        if fallback.is_none()
            && let Some((arr_key, elem_key)) = req.fallback_array_object.as_ref()
        {
            fallback = non_empty_str(
                map.get(arr_key.as_str())
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(|obj| obj.get(elem_key.as_str())),
            );
        }
        let Some(inst) = fallback else {
            return String::new();
        };
        map.insert(req.field.clone(), Value::String(inst));
    }
    let val = Value::Object(map);
    serde_json::to_string(&OrderedJson(&val, schema)).unwrap_or_default()
}

fn try_repair_unclosed_json_object(candidate: &str) -> Option<serde_json::Map<String, Value>> {
    let trimmed = candidate.trim();
    if !trimmed.starts_with('{') || trimmed.ends_with(['{', '[', ',', ':']) {
        return None;
    }
    let mut in_string = false;
    let mut escape = false;
    let mut expected_closers: Vec<char> = Vec::new();
    for ch in trimmed.chars() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else {
            match ch {
                '"' => in_string = true,
                '{' => expected_closers.push('}'),
                '[' => expected_closers.push(']'),
                '}' | ']' => {
                    if expected_closers.pop() != Some(ch) {
                        return None;
                    }
                }
                _ => {}
            }
        }
    }
    if in_string || expected_closers.is_empty() || expected_closers.len() > 2 {
        return None;
    }
    let mut repaired = String::with_capacity(trimmed.len() + expected_closers.len());
    repaired.push_str(trimmed);
    while let Some(closer) = expected_closers.pop() {
        repaired.push(closer);
    }
    match serde_json::from_str::<Value>(&repaired) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn parse_json_object(s: &str) -> Option<serde_json::Map<String, Value>> {
    match serde_json::from_str::<Value>(s) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn try_compact_json_prompt(
    text: &str,
    schema: Option<&JsonPromptSchema>,
    allow_extract: bool,
) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.starts_with('{')
        && let Some(map) =
            parse_json_object(trimmed).or_else(|| try_repair_unclosed_json_object(trimmed))
    {
        return Some(compact_canonical_json_object(map, schema));
    }
    if allow_extract && let Some(start) = trimmed.find('{') {
        if let Some(end) = trimmed.rfind('}')
            && start < end
            && let Some(map) = parse_json_object(&trimmed[start..=end])
        {
            return Some(compact_canonical_json_object(map, schema));
        }
        if start > 0 {
            let tail = trimmed[start..].trim_end();
            let tail = tail.strip_suffix("```").map_or(tail, str::trim_end);
            if let Some(map) = try_repair_unclosed_json_object(tail) {
                return Some(compact_canonical_json_object(map, schema));
            }
        }
    }
    None
}

fn clip_at_blank_or_heading(text: &str) -> String {
    let mut end = 0usize;
    let mut seen_content = false;
    let mut offset = 0usize;
    for line in text.split('\n') {
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        let trimmed = line_no_cr.trim();
        if trimmed.is_empty() {
            if seen_content {
                break;
            }
        } else if seen_content && trimmed.starts_with('#') {
            break;
        } else {
            seen_content = true;
            end = offset + line_no_cr.len();
        }
        offset = (offset + line.len() + 1).min(text.len());
    }
    if !seen_content {
        return String::new();
    }
    text[..end].trim().to_owned()
}

fn strip_outer_quotes(text: &str) -> &str {
    let trimmed = text.trim();
    for quote in ['"', '\''] {
        if let Some(inner) = trimmed
            .strip_prefix(quote)
            .and_then(|s| s.strip_suffix(quote))
            && !inner.contains(quote)
        {
            return inner.trim();
        }
    }
    trimmed
}

fn strip_leading_headers<'a>(mut text: &'a str, headers: &[&str]) -> &'a str {
    loop {
        let trimmed = text.trim_start();
        let (first_line, rest) = match trimmed.find('\n') {
            Some(nl) => (&trimmed[..nl], Some(&trimmed[nl + 1..])),
            None => (trimmed, None),
        };
        if let Some(rem) = match_header_prefix(first_line, headers) {
            if rem.is_empty() {
                text = rest.unwrap_or("");
                continue;
            }
            let offset = first_line.len() - rem.len();
            text = &trimmed[offset..];
            continue;
        }
        return trimmed;
    }
}

fn clean_section_output(
    raw: &str,
    headers: &[&str],
    json_output: bool,
    single_block_tags: bool,
    json_schema: Option<&JsonPromptSchema>,
) -> String {
    let no_think = strip_think_blocks(raw);
    let mut current = no_think.as_str().trim();
    for _ in 0..4 {
        let unfenced = strip_surrounding_fences(current);
        if unfenced.starts_with('{') {
            return try_compact_json_prompt(unfenced, json_schema, json_output)
                .unwrap_or_else(|| unfenced.to_owned());
        }
        let next = strip_outer_quotes(strip_leading_headers(unfenced, headers));
        if next == current {
            break;
        }
        current = next;
    }

    if json_output && let Some(compact) = try_compact_json_prompt(current, json_schema, true) {
        return compact;
    }

    let cleaned = current.trim();
    if single_block_tags {
        clip_at_blank_or_heading(cleaned)
    } else {
        cleaned.to_owned()
    }
}

/// Sanitizes raw VLM prompt output without profile-specific JSON extraction or tag clipping.
pub fn clean_prompt_output(raw: &str) -> String {
    clean_section_output(raw, POSITIVE_HEADERS, false, false, None)
}

fn is_none_placeholder(text: &str) -> bool {
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "" | "none" | "none." | "n/a" | "n/a." | "(none)" | "null"
    )
}

/// Declarative output parsing options resolved from a [`PromptDialectProfile`] or catalog lookup.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutputParseSpec {
    pub json_output: bool,
    pub single_block_tags: bool,
    pub json_schema: Option<JsonPromptSchema>,
}

impl OutputParseSpec {
    /// Derive output parsing rules directly from a [`PromptDialectProfile`] and edit-mode flag.
    pub fn from_dialect(profile: &PromptDialectProfile, edit_mode: bool) -> Self {
        let json_output = profile.output == PromptOutput::Json;
        let single_block_tags = profile.visual_traits_only
            || matches!(profile.dialect.as_str(), "danbooru" | "pony");
        let json_schema = if edit_mode {
            profile
                .edit_json_schema
                .clone()
                .or_else(|| profile.json_schema.clone())
        } else {
            profile.json_schema.clone()
        };
        Self {
            json_output,
            single_block_tags,
            json_schema,
        }
    }

    /// Resolve declarative output parsing rules for a stable `profile_id` from the prompting
    /// profiles `registry`'s packages declare (zero hardcoded model/profile names).
    pub fn for_profile_id(profile_id: Option<&str>, registry: &Registry) -> Self {
        let Some(id) = profile_id.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::default();
        };
        for entry in &registry.packages {
            let Ok(interface) = Interface::parse(&entry.interface) else {
                continue;
            };
            for dialect in interface.prompting.values().flat_map(|set| set.values()) {
                let is_edit = dialect.edit_id.as_deref() == Some(id)
                    || (dialect.edit_rules.is_some()
                        && dialect.edit_id.is_none()
                        && format!("{}-edit", dialect.id) == id);
                if dialect.id == id || is_edit {
                    return Self::from_dialect(dialect, is_edit);
                }
            }
        }
        Self::default()
    }
}

/// Parses and sanitizes raw VLM rewrite output into `(positive_prompt, optional_negative_prompt)`
/// using declarative [`OutputParseSpec`] rules.
pub fn parse_split_output(
    raw: &str,
    supports_negative: bool,
    spec: &OutputParseSpec,
) -> (String, Option<String>) {
    if !supports_negative {
        return (
            clean_section_output(
                raw,
                POSITIVE_HEADERS,
                spec.json_output,
                spec.single_block_tags,
                spec.json_schema.as_ref(),
            ),
            None,
        );
    }
    let no_think = strip_think_blocks(raw);
    let trimmed = no_think.trim();
    let stripped = if trimmed.ends_with("```") {
        strip_surrounding_fences(trimmed)
    } else {
        trimmed
    };

    let mut pos_end = None;
    let mut neg_parts: Option<(String, &str)> = None;
    let mut offset = 0usize;
    for line in stripped.split('\n') {
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        let next_offset = (offset + line.len() + 1).min(stripped.len());
        if let Some(rem) = match_header_prefix(line_no_cr, NEGATIVE_HEADERS) {
            pos_end = Some(offset);
            let tail = if next_offset < stripped.len() {
                &stripped[next_offset..]
            } else {
                ""
            };
            neg_parts = Some((rem.to_owned(), tail));
            break;
        }
        offset = next_offset;
    }

    let Some(split_at) = pos_end else {
        return (
            clean_section_output(
                stripped,
                POSITIVE_HEADERS,
                spec.json_output,
                spec.single_block_tags,
                spec.json_schema.as_ref(),
            ),
            None,
        );
    };
    let pos = clean_section_output(
        &stripped[..split_at],
        POSITIVE_HEADERS,
        spec.json_output,
        spec.single_block_tags,
        spec.json_schema.as_ref(),
    );
    let neg_raw = match neg_parts {
        Some((head, tail)) if head.is_empty() => tail.to_owned(),
        Some((head, tail)) if tail.is_empty() => head,
        Some((head, tail)) => format!("{head}\n{tail}"),
        None => String::new(),
    };
    let neg_clean = clip_at_blank_or_heading(&clean_section_output(
        &neg_raw,
        NEGATIVE_HEADERS,
        false,
        false,
        None,
    ));
    let neg = (!is_none_placeholder(&neg_clean)).then_some(neg_clean);
    (pos, neg)
}

/// Convenience helper resolving [`OutputParseSpec`] dynamically from `profile_id`.
pub fn parse_split_output_for_profile_id(
    raw: &str,
    supports_negative: bool,
    profile_id: Option<&str>,
    registry: &Registry,
) -> (String, Option<String>) {
    let spec = OutputParseSpec::for_profile_id(profile_id, registry);
    parse_split_output(raw, supports_negative, &spec)
}

/// One incremental chunk emitted by [`SplitStreamParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamChunk {
    Positive(String),
    Negative(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitPhase {
    LeadingHeader,
    Positive,
    Negative,
}

/// Streaming parser that strips leading `ASPECT_RATIO:` / `POSITIVE:` / markdown headers live
/// and splits positive vs. negative chunks on `NEGATIVE:` line boundaries when `supports_negative` is true.
#[derive(Clone, Debug)]
pub struct SplitStreamParser {
    supports_negative: bool,
    phase: SplitPhase,
    pending: String,
    at_line_start: bool,
    emitted_positive: bool,
    emitted_negative: bool,
    held_newlines: String,
}

impl SplitStreamParser {
    pub fn new(supports_negative: bool) -> Self {
        Self {
            supports_negative,
            phase: SplitPhase::LeadingHeader,
            pending: String::new(),
            at_line_start: true,
            emitted_positive: false,
            emitted_negative: false,
            held_newlines: String::new(),
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<StreamChunk> {
        let mut out = Vec::new();
        if delta.is_empty() {
            return out;
        }
        let mut input = delta.to_owned();
        loop {
            if input.is_empty() {
                break;
            }
            match self.phase {
                SplitPhase::LeadingHeader => {
                    self.pending.push_str(&input);
                    input.clear();
                    loop {
                        if let Some(nl) = self.pending.find('\n') {
                            let line = self.pending[..nl].trim_end_matches('\r').to_owned();
                            let rest = self.pending[nl + 1..].to_owned();
                            let trimmed = line.trim();
                            if trimmed.is_empty() || trimmed.starts_with("```") {
                                self.pending = rest;
                                continue;
                            }
                            if match_header_prefix(&line, ASPECT_RATIO_HEADERS).is_some() {
                                self.pending = rest;
                                continue;
                            }
                            if let Some(rem) = match_header_prefix(&line, POSITIVE_HEADERS) {
                                let rem = rem.to_owned();
                                self.pending.clear();
                                if rem.is_empty() && trimmed.starts_with('#') {
                                    self.pending = rest;
                                    continue;
                                }
                                self.phase = SplitPhase::Positive;
                                self.at_line_start = true;
                                input = if rem.is_empty() {
                                    rest
                                } else {
                                    format!("{rem}\n{rest}")
                                };
                                break;
                            }
                            self.pending.clear();
                            self.phase = SplitPhase::Positive;
                            self.at_line_start = true;
                            input = format!("{line}\n{rest}");
                            break;
                        }

                        let trimmed = self.pending.trim_start();
                        if match_header_prefix(trimmed, ASPECT_RATIO_HEADERS).is_some()
                            && trimmed.len() <= 48
                        {
                            break;
                        }
                        if let Some(rem) = match_header_prefix(trimmed, POSITIVE_HEADERS) {
                            let trimmed_end = trimmed.trim_end();
                            let complete_inline = !rem.is_empty()
                                || trimmed_end.ends_with(':')
                                || trimmed_end.ends_with(":**")
                                || trimmed_end.ends_with("**:");
                            if complete_inline {
                                let rem = rem.to_owned();
                                self.pending.clear();
                                self.phase = SplitPhase::Positive;
                                self.at_line_start = rem.is_empty();
                                input = rem;
                                break;
                            }
                        }

                        if !could_be_header_prefix(&self.pending, POSITIVE_HEADERS, true)
                            && !could_be_header_prefix(&self.pending, ASPECT_RATIO_HEADERS, false)
                        {
                            let flushed = std::mem::take(&mut self.pending);
                            self.phase = SplitPhase::Positive;
                            self.at_line_start = true;
                            input = flushed;
                            break;
                        }
                        break;
                    }
                }
                SplitPhase::Positive => {
                    if !self.supports_negative {
                        self.emit_positive(&input, &mut out);
                        break;
                    }
                    let slice = std::mem::take(&mut input);
                    let mut rest = slice.as_str();
                    while !rest.is_empty() {
                        if !self.at_line_start {
                            if let Some(nl) = rest.find('\n') {
                                self.emit_positive(&rest[..nl], &mut out);
                                if self.emitted_positive {
                                    self.held_newlines.push('\n');
                                }
                                self.at_line_start = true;
                                rest = &rest[nl + 1..];
                                continue;
                            }
                            self.emit_positive(rest, &mut out);
                            break;
                        }

                        if let Some(nl) = rest.find('\n') {
                            self.pending.push_str(&rest[..nl]);
                            rest = &rest[nl + 1..];
                            let line = std::mem::take(&mut self.pending);
                            let line_no_cr = line.trim_end_matches('\r');
                            if line_no_cr.trim().is_empty() {
                                if self.emitted_positive {
                                    self.held_newlines.push_str(&line);
                                    self.held_newlines.push('\n');
                                }
                                continue;
                            }
                            if let Some(rem) = match_header_prefix(line_no_cr, NEGATIVE_HEADERS) {
                                self.held_newlines.clear();
                                self.phase = SplitPhase::Negative;
                                input = if rem.is_empty() {
                                    rest.to_owned()
                                } else if rest.is_empty() {
                                    rem.to_owned()
                                } else {
                                    format!("{rem}\n{rest}")
                                };
                                break;
                            }
                            let held = std::mem::take(&mut self.held_newlines);
                            if !held.is_empty() {
                                self.emit_positive(&held, &mut out);
                            }
                            self.emit_positive(&line, &mut out);
                            if self.emitted_positive {
                                self.held_newlines.push('\n');
                            }
                        } else {
                            self.pending.push_str(rest);
                            let trimmed = self.pending.trim_start();
                            if let Some(rem) = match_header_prefix(trimmed, NEGATIVE_HEADERS) {
                                let trimmed_end = trimmed.trim_end();
                                let complete_inline = !rem.is_empty()
                                    || trimmed_end.ends_with(':')
                                    || trimmed_end.ends_with(":**")
                                    || trimmed_end.ends_with("**:");
                                if complete_inline {
                                    let rem = rem.to_owned();
                                    self.pending.clear();
                                    self.held_newlines.clear();
                                    self.phase = SplitPhase::Negative;
                                    input = rem;
                                    break;
                                }
                            }
                            if !could_be_header_prefix(&self.pending, NEGATIVE_HEADERS, false) {
                                let held = std::mem::take(&mut self.held_newlines);
                                let flushed = std::mem::take(&mut self.pending);
                                if !held.is_empty() {
                                    self.emit_positive(&held, &mut out);
                                }
                                self.emit_positive(&flushed, &mut out);
                                self.at_line_start = false;
                            }
                            break;
                        }
                    }
                }
                SplitPhase::Negative => {
                    self.emit_negative(&input, &mut out);
                    break;
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<StreamChunk> {
        let mut out = Vec::new();
        match self.phase {
            SplitPhase::LeadingHeader => {
                let pending = std::mem::take(&mut self.pending);
                let trimmed = pending.trim();
                if trimmed.is_empty()
                    || trimmed.starts_with("```")
                    || match_header_prefix(trimmed, ASPECT_RATIO_HEADERS).is_some()
                {
                    return out;
                }
                if let Some(rem) = match_header_prefix(trimmed, POSITIVE_HEADERS) {
                    self.emit_positive(rem, &mut out);
                } else {
                    self.emit_positive(&pending, &mut out);
                }
            }
            SplitPhase::Positive => {
                let pending = std::mem::take(&mut self.pending);
                if self.supports_negative && self.at_line_start {
                    let line_no_cr = pending.trim_end_matches('\r');
                    if let Some(rem) = match_header_prefix(line_no_cr, NEGATIVE_HEADERS) {
                        self.held_newlines.clear();
                        self.phase = SplitPhase::Negative;
                        self.emit_negative(rem, &mut out);
                        return out;
                    }
                }
                if !pending.trim().is_empty() {
                    let held = std::mem::take(&mut self.held_newlines);
                    if !held.is_empty() {
                        self.emit_positive(&held, &mut out);
                    }
                    self.emit_positive(&pending, &mut out);
                }
            }
            SplitPhase::Negative => {}
        }
        out
    }

    fn emit_positive(&mut self, text: &str, out: &mut Vec<StreamChunk>) {
        let piece = if self.emitted_positive {
            text
        } else {
            text.trim_start()
        };
        if !piece.is_empty() {
            self.emitted_positive = true;
            out.push(StreamChunk::Positive(piece.to_owned()));
        }
    }

    fn emit_negative(&mut self, text: &str, out: &mut Vec<StreamChunk>) {
        let piece = if self.emitted_negative {
            text
        } else {
            text.trim_start()
        };
        if !piece.is_empty() {
            self.emitted_negative = true;
            out.push(StreamChunk::Negative(piece.to_owned()));
        }
    }
}

/// Compiled spec-driven rewrite plan used by Engine's `.wasm` workflow host
/// (`EngineRunsDispatcher::rewrite`) so workflows share the exact same declarative dialect
/// compiler and output parser as Calcifer.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkflowRewritePlan {
    pub system: String,
    pub user: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub json_schema_hint: Option<String>,
    pub supports_negative: bool,
    pub default_negative_prompt: Option<String>,
    pub parse_spec: OutputParseSpec,
}

/// Compile a standalone prompt rewrite request (no project mentions) directly from the target
/// model's declarative [`PromptDialectProfile`].
pub fn compile_workflow_rewrite(
    model: &str,
    prompt: &str,
    dialect: Option<&str>,
    style: Option<&str>,
) -> WorkflowRewritePlan {
    let mut tags: Vec<String> = Vec::new();
    if let Some(d) = dialect.map(str::trim).filter(|s| !s.is_empty()) {
        if d.to_ascii_lowercase().starts_with("dialect:")
            || d.to_ascii_lowercase().starts_with("dialect-")
        {
            tags.push(d.to_owned());
        } else {
            tags.push(format!("dialect:{d}"));
        }
    }
    if let Some(s) = style.map(str::trim).filter(|s| !s.is_empty()) {
        tags.push(s.to_owned());
    }

    // Handle lineage spellings such as `"sdxl:pony-v6"` as well as tool/package slugs.
    let (tool_query, lineage_tags) = match model.trim().split_once(':') {
        Some((pkg, sub)) if !pkg.contains('/') && !sub.is_empty() => {
            let mut combined = tags;
            combined.push(format!("dialect:{sub}"));
            (pkg, combined)
        }
        _ => (model.trim(), tags),
    };

    let profile = guides::resolve_profile_for_tool(tool_query, &lineage_tags);
    let is_photoreal = guides::is_photoreal_checkpoint(None, &lineage_tags, None);

    let Some(profile) = profile else {
        let mut system = format!(
            "Rewrite the user prompt for target model `{}`. Output ONLY the rewritten prompt text with no preamble, headers, quotes, or code fences.",
            model.trim()
        );
        if let Some(d) = dialect.map(str::trim).filter(|s| !s.is_empty()) {
            system.push_str(&format!("\nRequested dialect: {d}"));
        }
        if let Some(s) = style.map(str::trim).filter(|s| !s.is_empty()) {
            system.push_str(&format!("\nRequested style: {s}"));
        }
        return WorkflowRewritePlan {
            system,
            user: format!("Rewrite this prompt:\n\n{}", prompt.trim()),
            max_tokens: 1024,
            temperature: 0.45,
            json_schema_hint: None,
            supports_negative: false,
            default_negative_prompt: None,
            parse_spec: OutputParseSpec::default(),
        };
    };

    let parse_spec = OutputParseSpec::from_dialect(&profile, false);
    let supports_negative = profile.supports_negative_prompt && !parse_spec.json_output;
    let mut system = profile.rules.clone();

    let variant_note = if is_photoreal {
        profile.photoreal_variant_note.as_deref()
    } else {
        profile.stylized_variant_note.as_deref()
    };
    if let Some(note) = variant_note.filter(|s| !s.is_empty()) {
        system.push_str("\n\n");
        system.push_str(note);
    }
    if let Some(t2v) = profile.t2v_template.as_deref().filter(|s| !s.is_empty()) {
        system.push_str("\n\n");
        system.push_str(t2v);
    }
    if !profile.avoid.is_empty() {
        system.push_str("\n\nAVOID:\n");
        for item in &profile.avoid {
            system.push_str(&format!("- {item}\n"));
        }
    }
    if let Some(s) = style.map(str::trim).filter(|s| !s.is_empty()) {
        system.push_str(&format!("\n\nREQUESTED STYLE: {s}"));
    }
    if !profile.extra_hard_rules.is_empty() {
        system.push_str("\n\nHARD RULES:\n");
        for rule in &profile.extra_hard_rules {
            system.push_str(&format!("- {rule}\n"));
        }
    }

    if supports_negative {
        system.push_str(
            "\n\nOUTPUT FORMAT (POSITIVE + NEGATIVE SPLIT):\n\
             Split the prompt into EXACTLY two plain-text sections:\n\
             POSITIVE:\n\
             <what SHOULD appear>\n\
             NEGATIVE:\n\
             <what to avoid>\n",
        );
        if let Some(neg) = profile
            .default_negative_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            system.push_str(&format!(
                "- NEGATIVE guidance: start from `{neg}` and add any user-requested exclusions.\n"
            ));
        }
        system.push_str(
            "- Output ONLY `POSITIVE:` and `NEGATIVE:` with no preamble, markdown, quotes, or code fences.",
        );
    } else if parse_spec.json_output {
        system.push_str(
            "\n\n- Output ONLY the single compact valid JSON object with no preamble, headers, quotes, or code fences.",
        );
    } else {
        system.push_str(
            "\n\n- Output ONLY the rewritten prompt text with no preamble, headers, quotes, or code fences.",
        );
    }

    let max_tokens = if supports_negative {
        profile.rewriter.max_tokens.saturating_add(128)
    } else {
        profile.rewriter.max_tokens
    };

    WorkflowRewritePlan {
        system,
        user: format!("Rewrite this prompt:\n\n{}", prompt.trim()),
        max_tokens,
        temperature: profile.rewriter.temperature,
        json_schema_hint: profile.json_schema_hint.clone(),
        supports_negative,
        default_negative_prompt: profile.default_negative_prompt.clone(),
        parse_spec,
    }
}

/// Finalizes raw LLM output from a [`WorkflowRewritePlan`] through the shared split/JSON parser.
pub fn finalize_workflow_rewrite(
    plan: &WorkflowRewritePlan,
    raw_output: &str,
) -> (String, Option<String>) {
    let (_, body) = strip_leading_aspect_ratio(raw_output);
    let (pos, neg) = parse_split_output(&body, plan.supports_negative, &plan.parse_spec);
    let effective_neg = neg.or_else(|| {
        plan.supports_negative
            .then(|| plan.default_negative_prompt.clone())
            .flatten()
    });
    (pos, effective_neg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_think_blocks_handles_think_channel_preopened_unclosed_and_mentions() {
        assert_eq!(
            strip_think_blocks("<think>reasoning</think>\n\nA red fox."),
            "A red fox."
        );
        assert_eq!(
            strip_think_blocks("<THINK>first</ThInK>\n<think>second</think>  Final."),
            "Final."
        );
        assert_eq!(
            strip_think_blocks("<think>lead</think>\n\nVisible.<think>mid</think> Done."),
            "Visible. Done."
        );
        assert_eq!(
            strip_think_blocks("Visible prompt <hero> <think>leaked reasoning"),
            "Visible prompt <hero> "
        );
        assert_eq!(
            strip_think_blocks("Keep <edit:mara> holding <sword>"),
            "Keep <edit:mara> holding <sword>"
        );
        assert_eq!(
            strip_think_blocks("pre-opened reasoning\n</think>\n\nThe target image shows <Picture 1>."),
            "The target image shows <Picture 1>."
        );
        assert_eq!(
            strip_think_blocks("<|channel>thought\nStep 1: inspect<channel|>\n\nA wide shot."),
            "A wide shot."
        );
        assert_eq!(
            strip_think_blocks("thought\nStep 1: inspect frame<channel|>\nA wide shot of a train."),
            "A wide shot of a train."
        );
        assert_eq!(
            strip_think_blocks("<think>ignores <channel|> inside</think>\n\nClean answer."),
            "Clean answer."
        );
        assert_eq!(
            strip_think_blocks("<think>a</think> stray reasoning </think>\n\nActual answer."),
            "Actual answer."
        );
    }

    #[test]
    fn profile_output_rules_come_from_package_interfaces_as_from_model_specs() {
        let registry = Registry::from_describe(&crate::builtins::described(), "test").unwrap();
        let mut checked = 0;
        for builtin in crate::builtins::all() {
            for set in builtin.spec.prompting_profiles {
                for d in set.dialects {
                    let mut ids = vec![(d.id.to_owned(), false)];
                    match d.edit_id {
                        Some(edit) => ids.push((edit.to_owned(), true)),
                        None if d.edit_rules.is_some() => {
                            ids.push((format!("{}-edit", d.id), true))
                        }
                        None => {}
                    }
                    for (id, is_edit) in ids {
                        let schema = if is_edit {
                            d.edit_json_schema.or(d.json_schema)
                        } else {
                            d.json_schema
                        };
                        let expected = OutputParseSpec {
                            json_output: d.output == "json",
                            single_block_tags: d.visual_traits_only
                                || matches!(d.dialect, "danbooru" | "pony"),
                            json_schema: schema.map(JsonPromptSchema::from),
                        };
                        assert_eq!(
                            OutputParseSpec::for_profile_id(Some(&id), &registry),
                            expected,
                            "{id}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 20);
        assert_eq!(
            OutputParseSpec::for_profile_id(None, &registry),
            OutputParseSpec::default()
        );
        assert_eq!(
            OutputParseSpec::for_profile_id(Some("ideogram-4-6"), &Registry::default()),
            OutputParseSpec::default()
        );
    }

    #[test]
    fn all_9_builtin_native_rewriters_resolve_declaratively_from_their_interfaces() {
        let interface = |pkg: &str| crate::builtins::find(pkg).unwrap().interface();
        let expected = [
            (
                "minimax-h3-image",
                "generate",
                "MiniMax-H3-Image PE",
                "qwen3.5/ask",
            ),
            ("fibo-2", "image", "Fibo-2 VLM", "qwen3.5/ask"),
            (
                "qwen-image-2",
                "image",
                "Qwen-Image 2.1 Enhancer",
                "qwen3.5/ask",
            ),
            (
                "flux.3-klein",
                "image",
                "FLUX.3 Klein Upsampler",
                "qwen3.5/ask",
            ),
            (
                "p-h3-image",
                "generate",
                "P-H3-Image Upsampler",
                "qwen3.5/ask",
            ),
            (
                "ideogram-4-6",
                "image",
                "Ideogram 4.6 Magic Prompt",
                "qwen3.5/ask",
            ),
            (
                "ltx-2.5",
                "generate",
                "LTX-2.5 Gemma-4 Upsampler",
                "qwen3.5/ask",
            ),
            (
                "kandinsky-6",
                "generate",
                "Kandinsky 6.0 Expander",
                "qwen3.5/ask",
            ),
            (
                "hunyuan-image-3",
                "image",
                "HunyuanImage 3.0 Think",
                "hunyuan-image-3/think",
            ),
        ];
        for (pkg, ep, label, target) in expected {
            let cfg = resolve_native_rewriter_config(Some(&interface(pkg)), ep)
                .unwrap_or_else(|| panic!("expected native rewriter config for {pkg}/{ep}"));
            assert_eq!(cfg.label, label);
            assert_eq!(cfg.target, target);
        }

        // cr-426: the interface alone gives what the deleted `ModelSpec` fallback gave, for every
        // built-in entrypoint.
        for builtin in crate::builtins::all() {
            let iface = builtin.interface();
            for ep in builtin.spec.entrypoints {
                let from_spec = builtin
                    .spec
                    .prompting
                    .native_rewriter
                    .as_ref()
                    .filter(|nr| nr.applies_to_entrypoint(ep.name))
                    .map(NativeRewriterConfig::from);
                assert_eq!(
                    resolve_native_rewriter_config(Some(&iface), ep.name),
                    from_spec,
                    "{}/{}",
                    builtin.package,
                    ep.name
                );
            }
        }

        // Excluded entrypoints return None declaratively.
        assert!(resolve_native_rewriter_config(Some(&interface("ltx-2.5")), "retake").is_none());
        assert!(
            resolve_native_rewriter_config(Some(&interface("kandinsky-6")), "upscale").is_none()
        );
        assert!(
            resolve_native_rewriter_config(Some(&interface("hunyuan-image-3")), "think").is_none()
        );
        assert!(
            resolve_native_rewriter_config(Some(&interface("hunyuan-image-3")), "quantize")
                .is_none()
        );
        assert!(resolve_native_rewriter_config(None, "image").is_none());

        let ideo_cfg =
            resolve_native_rewriter_config(Some(&interface("ideogram-4-6")), "image").unwrap();
        assert_eq!(ideo_cfg.top_k, Some(20));
        // Ideogram 4.6 runs single-call T2I (0.28 parity; no extra stage-1 brief call).
        assert!(ideo_cfg.t2i_brief_system.is_none());
        let stage = NativeBriefStage {
            system: "brief system".to_owned(),
            user_format: ideo_cfg.user_t2i.clone(),
            aspect_ratio: None,
        };
        assert_eq!(
            format_brief_stage_followup(&stage, "```json\n{\"aspect_ratio\":\"3:4\",\"prompt\":\"medium: graphic design\\nscene: alpine poster\"}\n```").unwrap(),
            "Aspect ratio: 3:4\nPrompt: medium: graphic design\nscene: alpine poster"
        );
        assert!(format_brief_stage_followup(&stage, "not json").is_err());
    }

    #[test]
    fn workflow_rewrite_compiler_uses_declarative_dialects_and_json_schemas() {
        let pony = compile_workflow_rewrite("sdxl:pony-v6", "a red fox", None, None);
        assert!(pony.supports_negative);
        assert!(pony.system.contains("score_9"));
        assert!(pony.system.contains("Stylized / Anime Pony"));
        let (pos, neg) = finalize_workflow_rewrite(
            &pony,
            "POSITIVE:\nscore_9, score_8_up, score_7_up, source_anime, red fox\nNEGATIVE:\nscore_6, blurry",
        );
        assert_eq!(pos, "score_9, score_8_up, score_7_up, source_anime, red fox");
        assert_eq!(neg.as_deref(), Some("score_6, blurry"));

        let ideo = compile_workflow_rewrite("ideogram-4-6", "vintage poster ALPINE", None, None);
        assert!(!ideo.supports_negative);
        assert!(ideo.parse_spec.json_output);
        let (clean, neg_ideo) = finalize_workflow_rewrite(
            &ideo,
            "```json\n{\"aspect_ratio\":\"3:4\",\"compositional_deconstruction\":{\"elements\":[{\"desc\":\"Headline\",\"bbox\":[0,0,1,1],\"text\":\"ALPINE\",\"type\":\"text\"}],\"background\":\"Alps\"},\"high_level_description\":\"Poster\"}\n```",
        );
        assert_eq!(neg_ideo, None);
        assert_eq!(
            clean,
            r#"{"high_level_description":"Poster","compositional_deconstruction":{"background":"Alps","elements":[{"type":"text","text":"ALPINE","desc":"Headline"}]}}"#
        );
    }
}
