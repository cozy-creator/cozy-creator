//! Target-model `PROMPT_GUIDE.md` resolution and official native rewriter planning/unwrapping
//! (`cl-1454`, moved out of `crates/calcifer/src/enhance.rs` in `cl-1496`).

use api::canonical_prompt::CanonicalPrompt;
use cozy_plugin_spec::{
    ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat,
    SlotSpec, ph3_upsampler::edits_picture_1,
};
use serde_json::{Map, Value};

/// Fallback Markdown prompting guide used when neither the caller nor the target model supplies one.
pub const DEFAULT_FALLBACK_GUIDE: &str = "\
You write and format prompts for generative image and video models.\n\
Given a JSON request with `prompt` and optional ordered `media` slots (plus attached images in slot order 1..N):\n\
- When `media` is empty (text-to-image / text-to-video): if the user's draft is brief, expand concrete, visually helpful details (framing, lighting, atmosphere, textures, and natural environment) that fulfill the user's premise, while strictly preserving any explicit medium/style, restraint words (`minimalist`, `empty`, `clean`), and exact quoted text (never drifting stylized art into photorealism or adding clutter to minimalist scenes).\n\
- When `media` is non-empty (image editing / multi-reference): stay strictly grounded in what is visible in the attached media plus only the changes the user requested, preserving every `media[].label` verbatim without dropping any attached media or inventing unrequested props, outfits, or text.\n\
Output ONLY the final prompt text with no headings, markdown fences, or commentary.";

/// Default Qwen-4 checkpoint derived from `cozy_model_catalog::models::qwen4::SPEC`.
pub fn default_qwen4_checkpoint() -> &'static str {
    cozy_model_catalog::models::qwen4::SPEC
        .slots
        .iter()
        .find(|s| s.name == "model")
        .and_then(|s| s.default_ref)
        .expect("qwen4 catalog spec must declare a default model slot")
}

/// Split a target model identifier (`"_/minimax-h3-image/generate"`, `"flux.3-klein/image@0.13.2"`,
/// `"minimax-h3-image/generate#ckpt"`, or bare `"flux.3-klein"`) into `(package, entrypoint)`.
pub fn split_target_model(target: &str) -> (String, Option<String>) {
    let trimmed = target.trim();
    let without_hash = trimmed.split('#').next().unwrap_or(trimmed).trim();
    let without_ver = without_hash.split('@').next().unwrap_or(without_hash).trim();
    let without_root = without_ver.strip_prefix("_/").unwrap_or(without_ver);
    match without_root.split_once('/') {
        Some((pkg, ep)) if !pkg.is_empty() && !ep.is_empty() => {
            (pkg.to_owned(), Some(ep.to_owned()))
        }
        _ => (without_root.to_owned(), None),
    }
}

/// Resolve the effective Markdown prompting guide:
/// 1. Caller-supplied `guide` (when non-empty),
/// 2. Built-in `ModelSpec.prompt_guide` (`PROMPT_GUIDE.md`) for `target_model`,
/// 3. [`DEFAULT_FALLBACK_GUIDE`].
pub fn resolve_guide(caller_guide: Option<&str>, target_model: Option<&str>) -> String {
    if let Some(guide) = caller_guide.map(str::trim).filter(|s| !s.is_empty()) {
        return guide.to_owned();
    }
    if let Some(target) = target_model.map(str::trim).filter(|s| !s.is_empty()) {
        let (pkg, _) = split_target_model(target);
        if let Some(spec) = cozy_model_catalog::find_spec(&pkg) {
            if let Some(guide) = spec.prompt_guide.map(str::trim).filter(|s| !s.is_empty()) {
                return guide.to_owned();
            }
        }
    }
    DEFAULT_FALLBACK_GUIDE.to_owned()
}

/// Whether `target_model` declares a JSON prompting dialect (`prompting.dialect == "json"`),
/// such as Ideogram 4.6.
pub fn target_uses_json_dialect(target_model: Option<&str>) -> bool {
    let Some(target) = target_model.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let (pkg, _) = split_target_model(target);
    cozy_model_catalog::find_spec(&pkg)
        .is_some_and(|spec| spec.prompting.dialect.eq_ignore_ascii_case("json"))
}

/// Fully resolved official native prompt-rewriter execution plan.
#[derive(Clone, Debug, PartialEq)]
pub struct OfficialPlan {
    pub target: &'static str,
    pub label: String,
    pub checkpoint: String,
    pub loras: Vec<String>,
    pub system: String,
    pub user: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub presence_penalty: Option<f32>,
    pub thinking: bool,
    pub stop: Vec<String>,
    pub unwrap: NativeOutputUnwrapSpec,
}

fn find_slot<'a>(spec: &'a ModelSpec, entrypoint: Option<&str>, leaf: &str) -> Option<&'a SlotSpec> {
    if let Some(ep_name) = entrypoint
        && let Some(ep) = spec.entrypoint(ep_name)
    {
        let slots = ep.slots.unwrap_or(spec.slots);
        return slots.iter().find(|s| s.name.eq_ignore_ascii_case(leaf));
    }
    for ep in spec.entrypoints {
        let slots = ep.slots.unwrap_or(spec.slots);
        if let Some(found) = slots.iter().find(|s| s.name.eq_ignore_ascii_case(leaf)) {
            return Some(found);
        }
    }
    spec.slots.iter().find(|s| s.name.eq_ignore_ascii_case(leaf))
}

/// Resolve the official native prompt rewriter plan for `target_model` from `cozy-model-catalog`.
pub fn resolve_official_plan(
    target_model: Option<&str>,
    canonical: &CanonicalPrompt,
    has_images: bool,
    checkpoint_override: Option<&str>,
    loras_override: &[String],
) -> Result<OfficialPlan, String> {
    let target = target_model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "mode=\"official\" requires `target_model`".to_owned())?;
    let (pkg, entrypoint) = split_target_model(target);
    let spec = cozy_model_catalog::find_spec(&pkg)
        .ok_or_else(|| format!("unknown target_model {target:?} for official prompt enhancer"))?;
    let nr = spec
        .prompting
        .native_rewriter
        .ok_or_else(|| format!("no official prompt enhancer is declared for {target}"))?;
    if let Some(ep) = entrypoint.as_deref() {
        if !nr.applies_to_entrypoint(ep) {
            return Err(format!(
                "official prompt enhancer does not apply to {pkg}/{ep}"
            ));
        }
        if let Some(ep_spec) = spec.entrypoint(ep) {
            let ep_slots = ep_spec.slots.unwrap_or(spec.slots);
            if !nr.matches_slots(|want| {
                ep_slots
                    .iter()
                    .any(|s| s.name.eq_ignore_ascii_case(want))
            }) {
                return Err(format!(
                    "official prompt enhancer does not apply to {pkg}/{ep}"
                ));
            }
        }
    }

    let checkpoint = if let Some(ov) = checkpoint_override.map(str::trim).filter(|s| !s.is_empty())
    {
        let matched_slot = nr
            .slots_for(has_images)
            .iter()
            .find_map(|want| find_slot(spec, entrypoint.as_deref(), want));
        api::model_ref::with_components(ov, matched_slot.map_or(&[], |slot| slot.components))
    } else {
        nr.slots_for(has_images)
            .iter()
            .find_map(|want| {
                let slot = find_slot(spec, entrypoint.as_deref(), want)?;
                let default_ref = slot.default_ref?.trim();
                (!default_ref.is_empty())
                    .then(|| api::model_ref::with_components(default_ref, slot.components))
            })
            .ok_or_else(|| format!("official prompt enhancer slot is unavailable for {target}"))?
    };

    let loras = loras_override.to_vec();

    let (system, user) = format_official_prompts(&nr, canonical, has_images);
    let label = if nr.label.trim().is_empty() {
        "Official".to_owned()
    } else {
        nr.label.trim().to_owned()
    };

    Ok(OfficialPlan {
        target: nr.target,
        label,
        checkpoint,
        loras,
        system,
        user,
        max_tokens: if has_images {
            nr.edit_max_tokens.unwrap_or(nr.max_tokens)
        } else {
            nr.max_tokens
        },
        temperature: if has_images {
            nr.edit_temperature.unwrap_or(nr.temperature)
        } else {
            nr.temperature
        },
        top_p: nr.top_p,
        top_k: nr.top_k.map(i64::from),
        presence_penalty: if has_images {
            nr.edit_presence_penalty.or(nr.presence_penalty)
        } else {
            nr.presence_penalty
        },
        thinking: nr.thinking.unwrap_or(false),
        stop: nr.stop.iter().map(|s| (*s).to_owned()).collect(),
        unwrap: nr.unwrap,
    })
}

/// Format `(system, user)` turns according to a [`NativeRewriterSpec`]. No maker gives its rewriter the negative prompt (cr-725).
pub fn format_official_prompts(
    cfg: &NativeRewriterSpec,
    canonical: &CanonicalPrompt,
    has_images: bool,
) -> (String, String) {
    let sys_spec = if has_images {
        cfg.system_i2i
    } else {
        cfg.system_t2i
    };
    let system = match sys_spec {
        NativeSystemPrompt::Default => String::new(),
        NativeSystemPrompt::Static(text) => text.to_owned(),
    };
    let fmt = if has_images {
        cfg.user_i2i
    } else {
        cfg.user_t2i
    };
    let draft = canonical.prompt.as_str();
    let user = match fmt {
        NativeUserFormat::Default | NativeUserFormat::PlainDraft => draft.to_owned(),
        NativeUserFormat::Template {
            template,
            default_aspect_ratio,
        } => {
            let ar = canonical
                .aspect_ratio
                .as_deref()
                .or(default_aspect_ratio)
                .unwrap_or("1:1");
            template
                .replace("{draft}", draft)
                .replace("{aspect_ratio}", ar)
        }
        NativeUserFormat::OptionalAspectPrefix { prefix, sep } => match &canonical.aspect_ratio {
            Some(ar) => format!("{prefix}{ar}{sep}{draft}"),
            None => draft.to_owned(),
        },
        NativeUserFormat::MediaHeaderPrefix {
            item_template,
            draft_prefix,
        } => {
            let mut out = String::new();
            for m in canonical
                .media
                .iter()
                .filter(|m| m.kind.eq_ignore_ascii_case("image"))
            {
                out.push_str(&item_template.replace("{n}", &m.slot.to_string()));
            }
            let trimmed = draft.trim();
            if let Some(prefix) = draft_prefix
                && edits_picture_1(canonical.is_edit(), canonical.media.len())
            {
                let lead = prefix.trim_end();
                if !trimmed.starts_with(lead) && !trimmed.starts_with("subject_definitions:") {
                    out.push_str(prefix);
                }
            }
            out.push_str(trimmed);
            out
        }
    };
    (system, user)
}

/// Structured result of unwrapping a native prompt rewriter's output envelope (`xs-291`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeUnwrapResult {
    pub prompt: String,
    pub aspect_ratio: Option<String>,
}

/// Whether `text` holds a JSON envelope or fragment (for any of `keys` or any quoted JSON key
/// opening after `{`), so callers never leak raw malformed JSON into diffusion text encoders.
pub(crate) fn holds_json_envelope(text: &str, keys: &[&str]) -> bool {
    let has_json_open = text.match_indices('{').any(|(at, _)| {
        let rest = text[at + 1..].trim_start();
        rest.starts_with('"') || rest.starts_with('\'')
    });
    if has_json_open {
        return true;
    }
    keys.iter().any(|&key| {
        for quote in ['"', '\''] {
            let needle = format!("{quote}{key}{quote}");
            if text
                .match_indices(&needle)
                .any(|(at, _)| text[at + needle.len()..].trim_start().starts_with(':'))
            {
                return true;
            }
        }
        false
    })
}

/// Unwraps structured output envelopes emitted by official native prompt enhancers, preserving
/// prompt text AND any declared aspect-ratio parameter (`aspect_key` taking precedence over
/// `ratio_follow_key`).
///
/// When `cfg` expects a JSON envelope (`JsonField` / `LastJsonObject`), tries strict JSON parsing
/// first, then loose field recovery for unescaped typography quotes inside otherwise well-formed
/// envelopes. If both fail and `raw` still contains a JSON envelope fragment, returns an empty
/// prompt so downstream validation rejects it rather than leaking raw JSON into diffusion models.
pub fn unwrap_native_output_structured(
    cfg: NativeOutputUnwrapSpec,
    raw: &str,
) -> NativeUnwrapResult {
    let cleaned = api::think::strip_think_blocks(raw);
    let trimmed = cleaned.trim();
    let unfenced = api::param_inference::strip_markdown_fence(trimmed);
    match cfg {
        NativeOutputUnwrapSpec::None => NativeUnwrapResult {
            prompt: trimmed.to_owned(),
            aspect_ratio: None,
        },
        NativeOutputUnwrapSpec::Ph3Upsampler => NativeUnwrapResult {
            prompt: cozy_plugin_spec::ph3_upsampler::validate_ph3_upsampler_output(raw, false)
                .unwrap_or_else(|| trimmed.to_owned()),
            aspect_ratio: None,
        },
        NativeOutputUnwrapSpec::JsonField(keys) => {
            if let Some(prompt) = extract_json_string_field(unfenced, keys) {
                return NativeUnwrapResult {
                    prompt,
                    aspect_ratio: None,
                };
            }
            if let Some(loose) = extract_loose_json_fields(unfenced, keys, None, None) {
                return NativeUnwrapResult {
                    prompt: loose.prompt,
                    aspect_ratio: None,
                };
            }
            let prompt = if holds_json_envelope(unfenced, keys) {
                String::new()
            } else {
                trimmed.to_owned()
            };
            NativeUnwrapResult {
                prompt,
                aspect_ratio: None,
            }
        }
        NativeOutputUnwrapSpec::LastJsonObject {
            prompt_keys,
            aspect_key,
            ratio_follow_key,
        } => {
            if let Some(map) =
                api::param_inference::extract_last_json_object_with_any_key(unfenced, prompt_keys)
                && let Some(prompt) = first_non_empty_string(&map, prompt_keys)
            {
                let extract_aspect = |key: Option<&str>| -> Option<String> {
                    let k = key?;
                    let raw_val = map.get(k)?.as_str()?.trim();
                    api::param_inference::is_valid_aspect_ratio(raw_val)
                        .then(|| raw_val.to_owned())
                };
                let aspect_ratio =
                    extract_aspect(aspect_key).or_else(|| extract_aspect(ratio_follow_key));
                return NativeUnwrapResult {
                    prompt,
                    aspect_ratio,
                };
            }
            if let Some(loose) =
                extract_loose_json_fields(unfenced, prompt_keys, aspect_key, ratio_follow_key)
            {
                return loose;
            }
            let mut expected_keys: Vec<&str> = Vec::with_capacity(prompt_keys.len() + 2);
            expected_keys.extend_from_slice(prompt_keys);
            if let Some(k) = aspect_key {
                expected_keys.push(k);
            }
            if let Some(k) = ratio_follow_key {
                expected_keys.push(k);
            }
            let prompt = if holds_json_envelope(unfenced, &expected_keys) {
                String::new()
            } else {
                trimmed.to_owned()
            };
            NativeUnwrapResult {
                prompt,
                aspect_ratio: None,
            }
        }
    }
}

/// Unwraps structured output envelopes emitted by official native prompt enhancers.
pub fn unwrap_native_output(cfg: NativeOutputUnwrapSpec, raw: &str) -> String {
    unwrap_native_output_structured(cfg, raw).prompt
}

fn extract_json_string_field(text: &str, keys: &[&str]) -> Option<String> {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(text) {
        return first_non_empty_string(&map, keys);
    }
    api::param_inference::extract_last_json_object_with_any_key(text, keys)
        .and_then(|map| first_non_empty_string(&map, keys))
}

/// Strip a trailing unescaped `"` from `s` (rejecting `\"` where an odd number of backslashes
/// immediately precede the quote, while accepting `\\"` where the backslash itself is escaped).
fn strip_unescaped_closing_quote(s: &str) -> Option<&str> {
    let before = s.strip_suffix('"')?;
    let trailing_backslashes = before.bytes().rev().take_while(|&b| b == b'\\').count();
    (trailing_backslashes % 2 == 0).then_some(before)
}

/// Locate the highest-priority key in `keys` appearing as a genuine JSON object key (immediately
/// preceded by `{` or `,` after optional whitespace) whose value begins with `"`.
/// Returns `(matched_key, key_pos, body_start)` where `body_start` is right after the opening `"`.
fn find_json_string_field_start<'a>(obj: &str, keys: &[&'a str]) -> Option<(&'a str, usize, usize)> {
    for &key in keys {
        let needle = format!("\"{key}\"");
        for (pos, _) in obj.match_indices(&needle) {
            let before = obj[..pos].trim_end();
            if !(before.ends_with('{') || before.ends_with(',')) {
                continue;
            }
            let after_key = &obj[pos + needle.len()..];
            let Some(after_colon) = after_key.trim_start().strip_prefix(':') else {
                continue;
            };
            let Some(after_quote) = after_colon.trim_start().strip_prefix('"') else {
                continue;
            };
            let body_start = obj.len() - after_quote.len();
            return Some((key, pos, body_start));
        }
    }
    None
}

fn is_loose_json_key_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn looks_like_trailing_json_field(s: &str) -> bool {
    for (pos, _) in s.match_indices('"') {
        if strip_unescaped_closing_quote(&s[..=pos]).is_none() {
            continue;
        }
        let after = &s[pos + 1..];
        let trimmed = after.trim_start();
        let rest_after_sep = if let Some(after_comma) = trimmed.strip_prefix(',') {
            after_comma.trim_start()
        } else if trimmed.len() < after.len() {
            // Missing-comma sibling key boundary (`"value" "next_key": ...`).
            trimmed
        } else {
            continue;
        };
        let Some(after_open) = rest_after_sep.strip_prefix('"') else {
            continue;
        };
        let Some((key, rest)) = after_open.split_once('"') else {
            continue;
        };
        if !key.is_empty()
            && key.bytes().all(is_loose_json_key_byte)
            && rest.trim_start().starts_with(':')
        {
            return true;
        }
    }
    false
}

/// Defense-in-depth check ensuring a loosely extracted prompt never retains a JSON object boundary
/// or envelope fragment (`{"...`, `{'...`, `"} {`, or an expected key at a JSON key boundary).
fn raw_prompt_leaks_json(raw_prompt: &str, expected_keys: &[&str]) -> bool {
    if raw_prompt.match_indices('{').any(|(at, _)| {
        let rest = raw_prompt[at + 1..].trim_start();
        rest.starts_with('"') || rest.starts_with('\'')
    }) {
        return true;
    }
    if raw_prompt.match_indices('}').any(|(at, _)| {
        strip_unescaped_closing_quote(raw_prompt[..at].trim_end()).is_some()
            && raw_prompt[at + 1..].trim_start().starts_with('{')
    }) {
        return true;
    }
    expected_keys.iter().any(|&key| {
        for quote in ['"', '\''] {
            let needle = format!("{quote}{key}{quote}");
            if raw_prompt.match_indices(&needle).any(|(at, _)| {
                let before = raw_prompt[..at].trim_end();
                let at_key_pos =
                    before.is_empty() || before.ends_with('{') || before.ends_with(',');
                at_key_pos && raw_prompt[at + needle.len()..].trim_start().starts_with(':')
            }) {
                return true;
            }
        }
        false
    })
}

fn parse_hex4(s: &str) -> Option<u16> {
    let bytes = s.as_bytes();
    if bytes.len() < 4 || !bytes[..4].iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    u16::from_str_radix(&s[..4], 16).ok()
}

fn unescape_loose_json_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(ch) = rest.chars().next() {
        rest = &rest[ch.len_utf8()..];
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        let Some(esc) = rest.chars().next() else {
            out.push('\\');
            break;
        };
        rest = &rest[esc.len_utf8()..];
        match esc {
            '"' => out.push('"'),
            '\\' => out.push('\\'),
            '/' => out.push('/'),
            'b' => out.push('\u{0008}'),
            'f' => out.push('\u{000C}'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'u' => {
                if let Some(code) = parse_hex4(rest) {
                    if (0xD800..=0xDBFF).contains(&code) {
                        if let Some(after_low) = rest[4..].strip_prefix("\\u")
                            && let Some(low) = parse_hex4(after_low)
                            && (0xDC00..=0xDFFF).contains(&low)
                        {
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10)
                                    | (u32::from(low) - 0xDC00));
                            if let Some(decoded) = char::from_u32(cp) {
                                out.push(decoded);
                                rest = &after_low[4..];
                                continue;
                            }
                        }
                        out.push_str("\\u");
                        out.push_str(&rest[..4]);
                        rest = &rest[4..];
                    } else if let Some(decoded) = char::from_u32(u32::from(code)) {
                        out.push(decoded);
                        rest = &rest[4..];
                    } else {
                        out.push_str("\\u");
                        out.push_str(&rest[..4]);
                        rest = &rest[4..];
                    }
                } else {
                    out.push_str("\\u");
                }
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    out
}

fn extract_loose_aspect_in_slice(slice: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    for (pos, _) in slice.rmatch_indices(&needle) {
        let before = slice[..pos].trim_end();
        if !(before.ends_with('{') || before.ends_with(',')) {
            continue;
        }
        let after_key = slice[pos + needle.len()..].trim_start();
        let Some(after_colon) = after_key.strip_prefix(':') else {
            continue;
        };
        let Some(after_quote) = after_colon.trim_start().strip_prefix('"') else {
            continue;
        };
        if let Some((val, _)) = after_quote.split_once('"') {
            let val = val.trim();
            if api::param_inference::is_valid_aspect_ratio(val) {
                return Some(val.to_owned());
            }
        }
    }
    None
}

fn extract_loose_from_single_object(
    obj: &str,
    prompt_keys: &[&str],
    aspect_key: Option<&str>,
    ratio_follow_key: Option<&str>,
) -> Option<NativeUnwrapResult> {
    let (matched_key, key_pos, body_start) = find_json_string_field_start(obj, prompt_keys)?;
    let inner_after_open = &obj[body_start..obj.len() - 1];

    let mut sibling_keys: Vec<&str> = Vec::with_capacity(prompt_keys.len() + 2);
    sibling_keys.extend(aspect_key);
    sibling_keys.extend(ratio_follow_key);
    for &k in prompt_keys {
        if k != matched_key {
            sibling_keys.push(k);
        }
    }

    let mut end_in_body: Option<usize> = None;
    for &sib in &sibling_keys {
        let needle = format!("\"{sib}\"");
        for (pos, _) in inner_after_open.match_indices(&needle) {
            let after_key = inner_after_open[pos + needle.len()..].trim_start();
            if !after_key.starts_with(':') {
                continue;
            }
            let before = inner_after_open[..pos].trim_end();
            let Some(before_comma) = before.strip_suffix(',') else {
                continue;
            };
            if let Some(stripped) = strip_unescaped_closing_quote(before_comma.trim_end()) {
                let candidate_end = stripped.len();
                if end_in_body.is_none_or(|cur| candidate_end < cur) {
                    end_in_body = Some(candidate_end);
                }
            }
        }
    }

    let raw_prompt = if let Some(end) = end_in_body {
        &inner_after_open[..end]
    } else {
        let before_close = inner_after_open.trim_end();
        let before_close = before_close.strip_suffix(',').unwrap_or(before_close).trim_end();
        strip_unescaped_closing_quote(before_close)?
    };

    if looks_like_trailing_json_field(raw_prompt) {
        return None;
    }

    let mut expected_keys: Vec<&str> = Vec::with_capacity(prompt_keys.len() + 2);
    expected_keys.extend_from_slice(prompt_keys);
    expected_keys.extend(aspect_key);
    expected_keys.extend(ratio_follow_key);
    if raw_prompt_leaks_json(raw_prompt, &expected_keys) {
        return None;
    }

    let unescaped = unescape_loose_json_string(raw_prompt);
    let prompt = unescaped.trim();
    if prompt.is_empty() {
        return None;
    }

    // Only scan outside the extracted prompt value `[key_pos..=raw_prompt_end]` so quoted text
    // like `"aspect_ratio": "1:1"` inside a caption can never hijack the returned aspect ratio.
    let prefix_outside = &obj[..key_pos];
    let after_prompt = (body_start + raw_prompt.len() + 1).min(obj.len());
    let suffix_outside = &obj[after_prompt..];
    let extract_loose_aspect = |key: Option<&str>| -> Option<String> {
        let k = key?;
        extract_loose_aspect_in_slice(suffix_outside, k)
            .or_else(|| extract_loose_aspect_in_slice(prefix_outside, k))
    };

    let aspect_ratio =
        extract_loose_aspect(aspect_key).or_else(|| extract_loose_aspect(ratio_follow_key));
    Some(NativeUnwrapResult {
        prompt: prompt.to_owned(),
        aspect_ratio,
    })
}

/// Loose fallback parser for slightly malformed JSON envelopes (mirroring
/// `minimax_h3::image_h3::parse_loose_pe_fields`), recovering unescaped inner double quotes in
/// typography captions while still rejecting truncated or structurally broken envelopes.
fn extract_loose_json_fields(
    text: &str,
    prompt_keys: &[&str],
    aspect_key: Option<&str>,
    ratio_follow_key: Option<&str>,
) -> Option<NativeUnwrapResult> {
    // Scan `}` positions in reverse and match each with its balanced opening `{` so we pick the
    // last valid candidate object without ever spanning across an interior `}` closing an earlier
    // object.
    for (close, ch) in text.char_indices().rev() {
        if ch != '}' {
            continue;
        }
        let mut depth = 1usize;
        let mut matched_open = None;
        for (idx, c) in text[..close].char_indices().rev() {
            match c {
                '}' => depth += 1,
                '{' => {
                    depth -= 1;
                    if depth == 0 {
                        matched_open = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(open) = matched_open else {
            continue;
        };
        let obj = &text[open..=close];
        if let Some(found) =
            extract_loose_from_single_object(obj, prompt_keys, aspect_key, ratio_follow_key)
        {
            return Some(found);
        }
    }
    None
}

fn first_non_empty_string(map: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    for &key in keys {
        if let Some(s) = map.get(key).and_then(Value::as_str).map(str::trim)
            && !s.is_empty()
        {
            return Some(s.to_owned());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_t2i() -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: "a red panda riding a skateboard".into(),
            media: Vec::new(),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: Some("16:9".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        }
    }

    #[test]
    fn resolve_guide_prefers_explicit_then_builtin_then_fallback() {
        assert_eq!(
            resolve_guide(Some("# Custom Guide"), Some("minimax-h3-image/generate")),
            "# Custom Guide"
        );
        let mm_guide = resolve_guide(None, Some("minimax-h3-image/generate"));
        assert!(mm_guide.contains("<Picture 1>"));
        assert_eq!(resolve_guide(None, None), DEFAULT_FALLBACK_GUIDE);
        assert_eq!(
            resolve_guide(None, Some("acme/unknown-model/generate")),
            DEFAULT_FALLBACK_GUIDE
        );
    }

    #[test]
    fn resolve_official_plan_appends_ph3_prompt_upsampler_component_and_handles_overrides() {
        let t2i = sample_t2i();
        let ph3 = resolve_official_plan(Some("p-h3-image/generate"), &t2i, false, None, &[])
            .expect("p-h3-image official plan");
        assert_eq!(ph3.target, "qwen3.5/ask");
        assert_eq!(ph3.checkpoint, "prunaai/p-h3-image@0.2.1:prompt_upsampler");

        let ph3_unqual = resolve_official_plan(
            Some("p-h3-image/generate"),
            &t2i,
            false,
            Some("prunaai/p-h3-image@0.2.2"),
            &[],
        )
        .expect("unqualified override inherits :prompt_upsampler");
        assert_eq!(
            ph3_unqual.checkpoint,
            "prunaai/p-h3-image@0.2.2:prompt_upsampler"
        );

        let klein = resolve_official_plan(Some("flux.3-klein/image"), &t2i, false, None, &[])
            .expect("flux.3-klein official plan");
        assert_eq!(
            klein.checkpoint,
            "black-forest-labs/flux-3-klein-upsampler@0.2.0"
        );

        let qwen_t2i = resolve_official_plan(Some("qwen-image-2/image"), &t2i, false, None, &[])
            .expect("qwen-image-2 T2I official plan");
        assert_eq!(qwen_t2i.target, "qwen3.5/ask");
        assert_eq!(
            qwen_t2i.checkpoint,
            "pottokao/qwen-image-2.1-pe-t2i-abliterated@0.1.0"
        );

        let qwen_i2i = resolve_official_plan(Some("qwen-image-2/image"), &t2i, true, None, &[])
            .expect("qwen-image-2 I2I official plan");
        assert_eq!(
            qwen_i2i.checkpoint,
            "darrellbest/qwen-image-2.1-pe-i2i-abliterated@0.1.0"
        );

        let mm = resolve_official_plan(Some("minimax-h3-image/generate"), &t2i, false, None, &[])
            .expect("minimax-h3-image official plan");
        assert_eq!(mm.checkpoint, "minimaxai/minimax-h3-image-pe@0.1.0");
        // Calcifer sends that checkpoint by its name, so that a quote reads it: the same plan.
        for (target, has_images, plan) in [("p-h3-image/generate", false, &ph3), ("flux.3-klein/image", false, &klein), ("qwen-image-2/image", false, &qwen_t2i), ("qwen-image-2/image", true, &qwen_i2i), ("minimax-h3-image/generate", false, &mm)] {
            assert_eq!(&resolve_official_plan(Some(target), &t2i, has_images, Some(&plan.checkpoint), &[]).unwrap(), plan);
        }

        assert!(
            resolve_official_plan(Some("flux.3-klein/upscale"), &t2i, false, None, &[]).is_err(),
            "flux.3-klein/upscale is excluded from official rewriter"
        );
        assert!(
            resolve_official_plan(Some("orbit/orbit"), &t2i, false, None, &[]).is_err(),
            "orbit/orbit declares no official rewriter"
        );
    }

    #[test]
    fn unwrap_native_output_handles_json_and_tags() {
        assert_eq!(
            unwrap_native_output(
                NativeOutputUnwrapSpec::JsonField(&["expanded_caption", "prompt"]),
                "<think>plan</think>{\"expanded_caption\":\"Crisp scene.\"}"
            ),
            "Crisp scene."
        );
        assert_eq!(
            unwrap_native_output(
                NativeOutputUnwrapSpec::LastJsonObject {
                    prompt_keys: &["rewritten_prompt"],
                    aspect_key: Some("wh_ratio"),
                    ratio_follow_key: None,
                },
                "draft {\"rewritten_prompt\":\"old\"}\n{\"rewritten_prompt\":\"final\"}"
            ),
            "final"
        );
    }

    #[test]
    fn unwrap_native_output_structured_extracts_wh_ratio_and_ratio_follow() {
        let spec = NativeOutputUnwrapSpec::LastJsonObject {
            prompt_keys: &["rewritten_prompt", "rewrited_prompt", "prompt"],
            aspect_key: Some("wh_ratio"),
            ratio_follow_key: Some("ratio_follow"),
        };

        // 1. `wh_ratio` extracted and takes precedence over `ratio_follow`.
        let r1 = unwrap_native_output_structured(
            spec,
            r#"{"rewritten_prompt":"A wide panoramic sunset.","wh_ratio":"16:9","ratio_follow":"1:1"}"#,
        );
        assert_eq!(r1.prompt, "A wide panoramic sunset.");
        assert_eq!(r1.aspect_ratio.as_deref(), Some("16:9"));

        // 2. Falls back to `ratio_follow` when `wh_ratio` is absent or non-ratio.
        let r2 = unwrap_native_output_structured(
            spec,
            r#"{"rewritten_prompt":"A tall portrait.","wh_ratio":"auto","ratio_follow":"9:16"}"#,
        );
        assert_eq!(r2.prompt, "A tall portrait.");
        assert_eq!(r2.aspect_ratio.as_deref(), Some("9:16"));

        // 3. Non-ratio `ratio_follow` sentinel (e.g. `"follow"` or boolean) yields `None`.
        let r3 = unwrap_native_output_structured(
            spec,
            r#"{"rewritten_prompt":"Keep composition.","ratio_follow":"follow"}"#,
        );
        assert_eq!(r3.prompt, "Keep composition.");
        assert_eq!(r3.aspect_ratio, None);
    }

    #[test]
    fn ph3_official_plan_formats_inline_i2i_media_headers_without_stray_newlines() {
        let mk = |prompt: &str, count: usize| CanonicalPrompt {
            prompt: prompt.into(),
            media: (1..=count)
                .map(|slot| api::canonical_prompt::CanonicalMedia {
                    slot,
                    role: if slot == 1 { "edit".into() } else { "reference".into() },
                    kind: "image".into(),
                    label: format!("<Picture {slot}>"),
                    asset: format!("sha256:{slot:04}"),
                    description: None,
                })
                .collect(),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        };

        let single = resolve_official_plan(
            Some("p-h3-image/generate"),
            &mk("turn the sky into golden sunset", 1),
            true,
            None,
            &[],
        )
        .expect("p-h3-image i2i plan");
        assert_eq!(
            single.user,
            "<Picture 1>: <__media__>Edit <Picture 1>. turn the sky into golden sunset"
        );
        assert_eq!(single.unwrap, NativeOutputUnwrapSpec::Ph3Upsampler);

        let multi = resolve_official_plan(
            Some("p-h3-image/generate"),
            &mk("put the red scarf from <Picture 2> onto <Picture 1>", 2),
            true,
            None,
            &[],
        )
        .expect("p-h3-image multi-picture i2i plan");
        assert_eq!(
            multi.user,
            "<Picture 1>: <__media__><Picture 2>: <__media__>Edit <Picture 1>. put the red scarf from <Picture 2> onto <Picture 1>"
        );

        let already_prefixed = resolve_official_plan(
            Some("p-h3-image/generate"),
            &mk("Edit <Picture 1>. add falling snow", 1),
            true,
            None,
            &[],
        )
        .expect("no double Edit prefix");
        assert_eq!(
            already_prefixed.user,
            "<Picture 1>: <__media__>Edit <Picture 1>. add falling snow"
        );

        // `<name>` only uses a picture (#4806).
        let mut plain = mk("<Picture 1> reads in a cafe", 1);
        plain.media[0].role = "reference".into();
        let plain = resolve_official_plan(Some("p-h3-image/generate"), &plain, true, None, &[]).unwrap();
        assert_eq!(plain.user, "<Picture 1>: <__media__><Picture 1> reads in a cafe");
    }

    #[test]
    fn ph3_official_plan_uses_4096_max_tokens_and_minimax_h3_image_uses_last_json_object() {
        let t2i = sample_t2i();
        let ph3_t2i = resolve_official_plan(Some("p-h3-image/generate"), &t2i, false, None, &[])
            .expect("p-h3-image t2i plan");
        let ph3_i2i = resolve_official_plan(Some("p-h3-image/generate"), &t2i, true, None, &[])
            .expect("p-h3-image i2i plan");
        assert_eq!(ph3_t2i.max_tokens, 4096);
        assert_eq!(ph3_i2i.max_tokens, 4096);

        let mm = resolve_official_plan(Some("minimax-h3-image/generate"), &t2i, false, None, &[])
            .expect("minimax-h3-image plan");
        assert_eq!(
            mm.unwrap,
            NativeOutputUnwrapSpec::LastJsonObject {
                prompt_keys: &["expanded_caption", "caption", "prompt"],
                aspect_key: Some("target_aspect_ratio"),
                ratio_follow_key: Some("aspect_ratio"),
            }
        );

        let parsed_edit = unwrap_native_output_structured(
            mm.unwrap,
            r#"{"expanded_caption":"A sunlit botanical conservatory.","target_aspect_ratio":"3:4","aspect_ratio":"1:1"}"#,
        );
        assert_eq!(parsed_edit.prompt, "A sunlit botanical conservatory.");
        assert_eq!(parsed_edit.aspect_ratio.as_deref(), Some("3:4"));

        let parsed_t2i = unwrap_native_output_structured(
            mm.unwrap,
            r#"{"expanded_caption":"A glass fox at dusk.","aspect_ratio":"16:9"}"#,
        );
        assert_eq!(parsed_t2i.prompt, "A glass fox at dusk.");
        assert_eq!(parsed_t2i.aspect_ratio.as_deref(), Some("16:9"));
    }

    #[test]
    fn unwrap_native_output_recovers_loose_unescaped_quotes_and_rejects_broken_json_envelopes() {
        let mm_spec = NativeOutputUnwrapSpec::LastJsonObject {
            prompt_keys: &["expanded_caption", "caption", "prompt"],
            aspect_key: Some("target_aspect_ratio"),
            ratio_follow_key: Some("aspect_ratio"),
        };

        // 1. Unescaped inner double quotes inside typography caption + sibling ratio recover cleanly.
        let loose_edit = unwrap_native_output_structured(
            mm_spec,
            r#"<think>typography</think>{"expanded_caption": "A weathered neon sign reading "OPEN 24H" glows above the doorway.", "target_aspect_ratio": "16:9"}"#,
        );
        assert_eq!(
            loose_edit.prompt,
            r#"A weathered neon sign reading "OPEN 24H" glows above the doorway."#
        );
        assert_eq!(loose_edit.aspect_ratio.as_deref(), Some("16:9"));

        // 2. Sibling ratio appearing before the caption with unescaped quotes also recovers cleanly.
        let loose_reordered = unwrap_native_output_structured(
            mm_spec,
            r#"{"aspect_ratio": "4:3", "expanded_caption": "A cafe chalkboard reading "Fresh Espresso" on a sidewalk."}"#,
        );
        assert_eq!(
            loose_reordered.prompt,
            r#"A cafe chalkboard reading "Fresh Espresso" on a sidewalk."#
        );
        assert_eq!(loose_reordered.aspect_ratio.as_deref(), Some("4:3"));

        // 3. Qwen-Image-2 with two sibling keys (`wh_ratio` + `ratio_follow`) stops at the earliest sibling.
        let qwen_spec = NativeOutputUnwrapSpec::LastJsonObject {
            prompt_keys: &["rewritten_prompt", "rewrited_prompt", "prompt"],
            aspect_key: Some("wh_ratio"),
            ratio_follow_key: Some("ratio_follow"),
        };
        let loose_qwen = unwrap_native_output_structured(
            qwen_spec,
            r#"{"rewritten_prompt": "A brass plaque reading "EST. 1924" on oak.", "wh_ratio": "3:2", "ratio_follow": "1:1"}"#,
        );
        assert_eq!(
            loose_qwen.prompt,
            r#"A brass plaque reading "EST. 1924" on oak."#
        );
        assert_eq!(loose_qwen.aspect_ratio.as_deref(), Some("3:2"));

        // 4. Truncated / missing-prompt / wrong-type / missing-comma / hyphenated-sibling /
        //    escaped-closing-quote JSON envelopes are NEVER leaked raw.
        for broken in [
            r#"{"expanded_caption": "Truncated caption without closing brace", "target_aspect_ratio": "16:9""#,
            r#"{"target_aspect_ratio": "16:9"}"#,
            r#"{"expanded_caption": {"nested": "bad"}, "target_aspect_ratio": "16:9"}"#,
            "{\n  \"expanded_caption\": \"\" \n}",
            r#""expanded_caption": "No braces at all""#,
            r#"{"expanded_caption": "Broken sibling", "other": bad}"#,
            r#"{"expanded_caption": "A sunset" "target_aspect_ratio": "16:9"}"#,
            r#"{"expanded_caption": "A sign reading "OPEN"", "extra-field": "bad"}"#,
            r#"{"expanded_caption": "Escaped end quote \"}"#,
        ] {
            let res = unwrap_native_output_structured(mm_spec, broken);
            assert!(
                res.prompt.is_empty(),
                "malformed JSON envelope must return empty prompt instead of leaking raw JSON: {broken:?} -> {res:?}"
            );
        }

        // 4b. Adjacent `{...} {...}` objects never bleed across object boundaries.
        let adjacent = unwrap_native_output_structured(
            mm_spec,
            r#"{"expanded_caption": "A sign reading "OPEN""} {"target_aspect_ratio": "16:9"}"#,
        );
        assert_eq!(adjacent.prompt, r#"A sign reading "OPEN""#);
        assert_eq!(adjacent.aspect_ratio, None);

        // 4c. `prompt_keys` priority order: `expanded_caption` beats trailing `prompt`, and
        //     in-value `"prompt": "hello"` / `"aspect_ratio": "1:1"` inside a caption are never
        //     hijacked as envelope keys.
        let priority = unwrap_native_output_structured(
            mm_spec,
            r#"{"expanded_caption": "A sign reading "OPEN" at dusk.", "prompt": "short draft", "target_aspect_ratio": "16:9"}"#,
        );
        assert_eq!(priority.prompt, r#"A sign reading "OPEN" at dusk."#);
        assert_eq!(priority.aspect_ratio.as_deref(), Some("16:9"));

        let in_value_prompt = unwrap_native_output_structured(
            mm_spec,
            r#"{"expanded_caption": "A monitor displaying "prompt": "hello" and "aspect_ratio": "1:1" in green.", "target_aspect_ratio": "16:9"}"#,
        );
        assert_eq!(
            in_value_prompt.prompt,
            r#"A monitor displaying "prompt": "hello" and "aspect_ratio": "1:1" in green."#
        );
        assert_eq!(in_value_prompt.aspect_ratio.as_deref(), Some("16:9"));

        let in_value_aspect_only = unwrap_native_output_structured(
            mm_spec,
            r#"{"expanded_caption": "A diagram labeled "aspect_ratio": "1:1" on a chalkboard."}"#,
        );
        assert_eq!(
            in_value_aspect_only.prompt,
            r#"A diagram labeled "aspect_ratio": "1:1" on a chalkboard."#
        );
        assert_eq!(in_value_aspect_only.aspect_ratio, None);

        // 5. Plain text without any JSON envelope still passes through cleanly.
        let plain = unwrap_native_output_structured(
            mm_spec,
            "A red panda riding a skateboard through autumn leaves.",
        );
        assert_eq!(
            plain.prompt,
            "A red panda riding a skateboard through autumn leaves."
        );
        assert_eq!(plain.aspect_ratio, None);

        // 6. Loose JSON recovery decodes `\uXXXX` BMP escapes and UTF-16 surrogate pairs
        //    while leaving malformed or unpaired surrogate escapes intact without panicking.
        let loose_unicode = unwrap_native_output_structured(
            mm_spec,
            r#"{"expanded_caption": "Caf\u00e9 sign reading "OPEN" \u2014 \u4e2d\u6587 \uD83D\uDE00", "aspect_ratio": "16:9"}"#,
        );
        assert_eq!(loose_unicode.prompt, r#"Café sign reading "OPEN" — 中文 😀"#);
        assert_eq!(loose_unicode.aspect_ratio.as_deref(), Some("16:9"));
        assert_eq!(
            unescape_loose_json_string(r"\uD83Dabc\uDE00\u12\u中文"),
            r"\uD83Dabc\uDE00\u12\u中文"
        );
    }
}
