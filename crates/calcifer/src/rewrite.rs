//! Declarative per-tool & per-checkpoint Prompt Profiles and Universal Live Prompt Rewriter
//! (`#4406` Phase 1) plus shared asset auto-captioning prompts (`#4408` Phase 3).
use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::project::graph;

/// How aggressively the Live Rewriter transforms the user's draft prompt.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RewriteMode {
    /// Automatically chooses edit-preservation vs full generation expansion based on `<edit:...>`.
    #[default]
    Auto,
    /// Expands a brief draft into a richly detailed production prompt.
    Expand,
    /// Refines clarity, composition, lighting, and specificity while keeping similar length.
    Polish,
    /// Tightens into a concise, high-impact prompt while preserving all visual essentials.
    Shorten,
}

/// Metadata for a `<name>` or `<edit:name>` mention resolved from the project.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct RewriteMention {
    /// Canonical key spelled as the box spells it (e.g. `"hero"`, `"hero.2"`, `"walk:48-120"`).
    pub(crate) key: String,
    /// `"edit"` when written as `<edit:name>`, otherwise `"reference"`.
    pub(crate) role: String,
    /// Media kind (`"image"`, `"video"`, `"audio"`, `"text"`, or `"unknown"`).
    pub(crate) kind: String,
    /// Optional asset semantic role (`"character"`, `"prop"`, `"environment"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) asset_type: Option<String>,
    /// Cached visual description of the asset (from VLM auto-captioning or manual edit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) description: Option<String>,
}

/// Input to the declarative prompt rewriter.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct RewriteRequest {
    /// Tool target (e.g. `"minimax-h3/generate"`, `"qwen-image-2/image"`, `"sdxl/image"`).
    pub(crate) tool: String,
    /// Optional checkpoint or model name (e.g. `"pony-diffusion-v6-xl"`).
    #[serde(default, alias = "checkpoint", skip_serializing_if = "Option::is_none")]
    pub(crate) model: Option<String>,
    /// Optional model / checkpoint discovery tags (e.g. `["dialect-pony"]`).
    #[serde(default)]
    pub(crate) model_tags: Vec<String>,
    /// Optional TensorHub structured expert metadata for the active checkpoint/model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) expert: Option<::api::hub::ModelExpert>,
    /// Target prompt field (e.g. `"instructions"`, `"summary"`, `"beats.0.description"`).
    #[serde(default)]
    pub(crate) field: String,
    /// User's raw draft prompt.
    pub(crate) prompt: String,
    /// Mentions resolved from `prompt` (with cached descriptions & roles).
    #[serde(default)]
    pub(crate) mentions: Vec<RewriteMention>,
    /// Final 0-based `image_targets` slot index per canonical positional image mention key (after
    /// SHA deduplication and `<edit:...>` promotion). Empty when image resolution was skipped.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) image_slots: BTreeMap<String, usize>,
    /// Desired rewrite mode.
    #[serde(default)]
    pub(crate) mode: RewriteMode,
    /// Optional framing aspect ratio hint (e.g. `"16:9"`, `"3:4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) aspect_ratio: Option<String>,
    /// Whether the target tool declares a separate `negative_prompt` input (CFG models).
    #[serde(default)]
    pub(crate) supports_negative: bool,
    /// Whether the enhancer may suggest an optional `"W:H"` aspect ratio (true only when
    /// `aspect_ratio` is unset, the box is not editing, and the tool accepts an aspect ratio).
    #[serde(default)]
    pub(crate) suggest_aspect_ratio: bool,
}

/// A declarative tool/checkpoint prompt engineering profile loaded directly from a package's
/// `cozy.package/1` manifest (`xs-251`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PromptProfile {
    /// Stable profile identifier returned to callers in the `done` SSE event.
    pub(crate) id: String,
    /// Human-readable label shown in UI badges.
    pub(crate) label: String,
    /// Whether this profile is tailored for in-place editing (`<edit:name>`).
    pub(crate) edit_mode: bool,
    /// Whether this profile emits structured JSON directly (`ideogram-4-6`, `fibo-2`).
    pub(crate) json_output: bool,
    /// Whether references are expanded into visual traits/Danbooru tags with no `<...>` tokens (SDXL, Anima).
    pub(crate) visual_traits_only: bool,
    /// Verbatim prompting rules loaded from the package manifest.
    pub(crate) rules: String,
    /// Optional reference-mode template (e.g. MiniMax-H3 6-section Ref2VA).
    pub(crate) ref_template: Option<String>,
    /// Optional pure T2V template (e.g. MiniMax-H3 T2VA).
    pub(crate) t2v_template: Option<String>,
    /// Recommended baseline negative prompt from the manifest.
    pub(crate) default_negative_prompt: Option<String>,
    /// Recommended sampling temperature for this profile.
    pub(crate) temperature: f32,
    /// Recommended maximum output tokens for this profile.
    pub(crate) max_tokens: u32,
    /// Optional nucleus sampling `top_p` preserved from the manifest (`xs-251`).
    pub(crate) top_p: Option<f32>,
    /// Optional top-k sampling `top_k` preserved from the manifest (`xs-251`).
    pub(crate) top_k: Option<u32>,
    /// Optional thinking-mode toggle preserved from the manifest (`xs-251`).
    pub(crate) thinking: Option<bool>,
}

impl PromptProfile {
    /// Build a [`PromptProfile`] directly from a manifest's [`::api::package_manifest::PromptDialectProfile`].
    pub(crate) fn from_manifest(
        src: &::api::package_manifest::PromptDialectProfile,
        has_edit: bool,
    ) -> Self {
        let use_edit = has_edit && src.edit_rules.is_some();
        let id = if use_edit {
            src.edit_id
                .clone()
                .unwrap_or_else(|| format!("{}-edit", src.id))
        } else {
            src.id.clone()
        };
        let label = if use_edit {
            src.edit_label
                .clone()
                .unwrap_or_else(|| format!("{} (Edit)", src.label))
        } else {
            src.label.clone()
        };
        let rules = if use_edit {
            src.edit_rules.clone().unwrap_or_else(|| src.rules.clone())
        } else {
            src.rules.clone()
        };
        let temperature = if use_edit {
            src.rewriter.edit_temperature.unwrap_or(src.rewriter.temperature)
        } else {
            src.rewriter.temperature
        };
        let max_tokens = if use_edit {
            src.rewriter.edit_max_tokens.unwrap_or(src.rewriter.max_tokens)
        } else {
            src.rewriter.max_tokens
        };
        let visual_traits_only = matches!(
            src.dialect.as_str(),
            "danbooru" | "pony"
        ) || matches!(
            src.id.as_str(),
            "sdxl" | "anima" | "dialect-pony" | "dialect-illustrious" | "dialect-noobai"
        );
        Self {
            id,
            label,
            edit_mode: use_edit,
            json_output: src.output == ::api::package_manifest::PromptOutput::Json,
            visual_traits_only,
            rules,
            ref_template: src.ref_template.clone(),
            t2v_template: src.t2v_template.clone(),
            default_negative_prompt: src.default_negative_prompt.clone(),
            temperature,
            max_tokens,
            top_p: src.rewriter.top_p,
            top_k: src.rewriter.top_k,
            thinking: src.rewriter.thinking,
        }
    }

}

fn fallback_manifest_profile(has_edit: bool) -> PromptProfile {
    let flux2 = ::api::guides::resolve_profile_for_tool("flux-2/image", &[])
        .expect("embedded flux-2 cozy.package/1 manifest defines prompting");
    PromptProfile::from_manifest(&flux2, has_edit)
}

fn model_ref_of(entry: &serde_json::Value) -> Option<String> {
    match entry {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        serde_json::Value::Object(obj) => obj
            .get("ref")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        _ => None,
    }
}

/// Extracts the explicit primary checkpoint/model reference from a box's `models` field,
/// ignoring auxiliary slots (`vae`, `lora`, `controlnet`, `text_encoder`, `clip`, `mmproj`, etc.).
pub(crate) fn primary_model_ref(models_field: Option<&serde_json::Value>) -> Option<String> {
    let models = models_field?;
    if let Some(direct) = model_ref_of(models) {
        return Some(direct);
    }
    let serde_json::Value::Object(map) = models else {
        return None;
    };
    let mut entries: Vec<(&str, String)> = map
        .iter()
        .filter_map(|(slot, entry)| Some((slot.as_str(), model_ref_of(entry)?)))
        .collect();
    entries.sort_by(|(a, _), (b, _)| a.cmp(b));
    ::api::model_ref::find_primary_slot(&entries, |(slot, _)| *slot).map(|(_, model)| model.clone())
}

/// Strips `@release` and leading `_/` or `local/` from a Cozy tool target string.
fn plain_tool_id(tool: &str) -> &str {
    let trimmed = tool.trim();
    let without_release = trimmed.split('@').next().unwrap_or(trimmed).trim();
    without_release
        .strip_prefix("_/")
        .or_else(|| without_release.strip_prefix("local/"))
        .unwrap_or(without_release)
        .trim()
}

/// Strips `@release` from a checkpoint/model reference slug.
fn strip_model_release(model: &str) -> &str {
    let trimmed = model.trim();
    trimmed.split('@').next().unwrap_or(trimmed).trim()
}

/// Deterministic per-model key used to scope `enhanced[model_key]` in Automerge CRDT.
///
/// 1. Strips `@release` and leading `_/` or `local/` from `tool` → `plain_tool`.
/// 2. Inspects explicit primary checkpoint override in `models_field` (ignoring auxiliary slots)
///    and strips `@release` from the checkpoint slug.
/// 3. Returns `"{plain_tool}@{checkpoint_slug}"` if overridden, else `"{plain_tool}"`.
pub(crate) fn model_key(tool: &str, models_field: Option<&serde_json::Value>) -> String {
    let plain_tool = plain_tool_id(tool);
    if plain_tool.is_empty() {
        return String::new();
    }
    if let Some(raw_model) = primary_model_ref(models_field) {
        let slug = strip_model_release(&raw_model);
        if !slug.is_empty() {
            return format!("{plain_tool}@{slug}");
        }
    }
    plain_tool.to_owned()
}

/// Best-effort fallback for whether `tool` declares a plain-text `negative_prompt` field when its
/// package interface metadata is unavailable.
pub(crate) fn supports_negative_fallback(tool: &str) -> bool {
    let (pkg, func) = parse_tool_parts(tool);
    match pkg.as_str() {
        "sdxl" | "anima" | "moss-image" => !matches!(func.as_str(), "quantize" | "upscale"),
        "kandinsky-6" => func.is_empty() || func == "generate",
        "hidream-o1" | "flux.3-klein" | "flux-3-klein" | "krea-2" => func == "generate",
        _ => false,
    }
}

/// Generous runaway-safety token ceiling used when Qwen-4 thinking is enabled so `<think>`
/// reasoning plus full prose or structured JSON output is never truncated mid-thought or mid-JSON
/// while stopping naturally on `<|im_end|>`.
pub(crate) const THINKING_MAX_TOKENS_FLOOR: u32 = 4096;

/// Whether Qwen-4 thinking should be enabled for `profile`.
///
/// Owner decision (2026-12-18): Keep `thinking=false` (`max_tokens=1024`) as the default for
/// Qwen-4 prompt enhancement (~2.6s vs 6.0–8.8s with equal-or-better rendered visual quality).
/// Manifests may still opt in explicitly with `"thinking": true`.
pub(crate) fn thinking_enabled_for(profile: &PromptProfile) -> bool {
    profile.thinking.unwrap_or(false)
}

/// Recommended maximum output tokens for a rewrite call (adds headroom for the negative prompt
/// section when splitting plain-text positive + negative, and enforces a generous runaway-safety
/// ceiling when thinking is enabled so `<think>` reasoning or JSON is never truncated).
pub(crate) fn max_tokens_for(profile: &PromptProfile, supports_negative: bool) -> u32 {
    let base = if supports_negative && !profile.json_output {
        profile.max_tokens.saturating_add(128)
    } else {
        profile.max_tokens
    };
    if thinking_enabled_for(profile) {
        base.max(THINKING_MAX_TOKENS_FLOOR)
    } else {
        base
    }
}

/// Splits a Cozy tool target (`[org/]package[/function][@release]`) into lowercase `(package, function)`.
fn parse_tool_parts(tool: &str) -> (String, String) {
    let trimmed = tool.trim();
    let without_release = trimmed.split('@').next().unwrap_or(trimmed).trim();
    let segments: Vec<&str> = without_release
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    match segments.as_slice() {
        [] => (String::new(), String::new()),
        [pkg] => (pkg.to_ascii_lowercase(), String::new()),
        [first, second] => {
            if matches!(*first, "_" | "local" | "cozy" | "cozy-creator") {
                (second.to_ascii_lowercase(), String::new())
            } else {
                (first.to_ascii_lowercase(), second.to_ascii_lowercase())
            }
        }
        [.., pkg, func] => (pkg.to_ascii_lowercase(), func.to_ascii_lowercase()),
    }
}

/// Prepends any `expert.prompting.dialect` as a `dialect-<name>` tag so lineage and profile
/// selection honor cached TensorHub metadata identically across live rewrites and `/context`.
pub(crate) fn effective_model_tags(
    model_tags: &[String],
    expert: Option<&::api::hub::ModelExpert>,
) -> Vec<String> {
    let dialect = expert
        .and_then(|e| e.prompting.as_ref())
        .and_then(|p| p.dialect.as_deref())
        .map(str::trim)
        .filter(|d| !d.is_empty());
    let mut tags = Vec::with_capacity(model_tags.len() + usize::from(dialect.is_some()));
    if let Some(dialect) = dialect {
        let tag = if dialect.to_ascii_lowercase().starts_with("dialect-") {
            dialect.to_owned()
        } else {
            format!("dialect-{dialect}")
        };
        tags.push(tag);
    }
    tags.extend(model_tags.iter().cloned());
    tags
}

/// Resolves the canonical official lineage ID for `(tool, model, model_tags)`.
pub(crate) fn lineage_for(
    tool: &str,
    model: Option<&str>,
    model_tags: &[String],
) -> Option<&'static str> {
    let (pkg, _) = parse_tool_parts(tool);
    let family = (!pkg.is_empty()).then_some(pkg.as_str());
    ::api::guides::infer_lineage(family, model, model_tags)
}

/// Selects the declarative [`PromptProfile`] directly from a package's `cozy.package/1` manifest
/// (`iface` when a release card is loaded, else Cozy's embedded manifest registry, `xs-251`).
pub(crate) fn profile_for_manifest(
    iface: Option<&::api::interface::Interface>,
    tool: &str,
    model_tags: &[String],
    has_edit: bool,
) -> PromptProfile {
    let (_, func) = parse_tool_parts(tool);
    let effective_edit = has_edit || matches!(func.as_str(), "edit" | "retake");
    if let Some(iface) = iface {
        let fn_opt = (!func.is_empty()).then_some(func.as_str());
        if let Some(dialect) = ::api::guides::resolve_profile_from_interface(iface, fn_opt, model_tags) {
            return PromptProfile::from_manifest(&dialect, effective_edit);
        }
    }
    if let Some(dialect) = ::api::guides::resolve_profile_for_tool(tool, model_tags) {
        return PromptProfile::from_manifest(&dialect, effective_edit);
    }
    fallback_manifest_profile(effective_edit)
}

/// Selects the declarative [`PromptProfile`] for `(tool, _model, model_tags, has_edit)` from the
/// single manifest source (`xs-251`).
pub(crate) fn profile_for(
    tool: &str,
    _model: Option<&str>,
    model_tags: &[String],
    has_edit: bool,
) -> PromptProfile {
    profile_for_manifest(None, tool, model_tags, has_edit)
}

/// Extracts all unique `<name>` / `<edit:name>` mention tokens from `text` in order of first appearance.
pub(crate) fn extract_mention_tokens(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for inner in graph::mentions(text) {
        let canonical = canonical_mention_token(inner);
        if seen.insert(canonical) {
            out.push(format!("<{inner}>"));
        }
    }
    out
}

/// Canonical comparison key for a mention's inner text (preserving role/slot prefix distinction while
/// folding case and `_`/`-` in the box name and slot prefix as Cozy's mention parser does).
fn canonical_mention_token(inner: &str) -> String {
    match graph::mention(inner) {
        Some(m) => format!(
            "{}{}",
            m.canonical_prefix(),
            m.spelled(&graph::name_key(m.name)).to_ascii_lowercase()
        ),
        None => inner.trim().to_ascii_lowercase(),
    }
}

/// The reference labels a rewrite of `req` is given in its draft (`<Picture 1>`, `<image2>`, `image 3`), in order: each must survive.
pub(crate) fn reference_labels(iface: Option<&::api::interface::Interface>, req: &RewriteRequest) -> Vec<String> {
    let (images, _) = ordered_image_refs_for(req);
    image_labels(iface, req, &images)
}

/// Extracts positive integer image indices listed in plural natural-positional phrases such as
/// `"images 1 and 2"`, `"images 1, 2, and 3"`, or `"images 1, 2 & 3"` (lowercase `text`).
fn natural_image_list_numbers(text: &str) -> HashSet<u64> {
    let mut found = HashSet::new();
    let bytes = text.as_bytes();
    for prefix in ["images ", "pictures "] {
        for (at, _) in text.match_indices(prefix) {
            if at > 0 && bytes[at - 1].is_ascii_alphanumeric() {
                continue;
            }
            let mut rest = &text[at + prefix.len()..];
        let mut saw_any = false;
        loop {
            rest = rest.trim_start();
            let digits = rest
                .bytes()
                .take_while(u8::is_ascii_digit)
                .count();
            if digits == 0 {
                break;
            }
            if let Ok(n) = rest[..digits].parse::<u64>() {
                found.insert(n);
                saw_any = true;
            }
            rest = &rest[digits..];
            let trimmed = rest.trim_start();
            if let Some(after) = trimmed.strip_prefix(',') {
                let after_ws = after.trim_start();
                if let Some(after_and) = after_ws
                    .strip_prefix("and")
                    .filter(|s| s.starts_with(char::is_whitespace))
                {
                    rest = after_and;
                } else if let Some(after_amp) = after_ws.strip_prefix('&') {
                    rest = after_amp;
                } else {
                    rest = after_ws;
                }
            } else if let Some(after_and) = trimmed
                .strip_prefix("and")
                .filter(|s| s.starts_with(char::is_whitespace))
            {
                rest = after_and;
            } else if let Some(after_amp) = trimmed.strip_prefix('&') {
                rest = after_amp;
            } else {
                break;
            }
        }
            if !saw_any {
                continue;
            }
        }
    }
    found
}

/// Numbered slot references written in any model-native image reference format (e.g.
/// `<Picture 1>`, `Picture 1`, `image_1`, `image-1`, `img1`, `@image1`, `pic 1`) when
/// Layer-1 `replace_cozy_mentions` sent uniform `Image 1`, `Image 2`, ... into a native PE.
fn equivalent_image_slot_numbers(text: &str) -> HashSet<u64> {
    let mut found = HashSet::new();
    let bytes = text.as_bytes();
    for prefix in [
        "<picture ",
        "picture ",
        "<image",
        "image ",
        "image_",
        "image-",
        "@image",
        "img ",
        "img",
        "pic ",
        "pic_",
    ] {
        for (at, _) in text.match_indices(prefix) {
            if !prefix.starts_with('<')
                && !prefix.starts_with('@')
                && at > 0
                && (bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == b'_')
            {
                continue;
            }
            let after = &text[at + prefix.len()..];
            let digits = after.bytes().take_while(u8::is_ascii_digit).count();
            if digits == 0 {
                continue;
            }
            let tail = &after[digits..];
            if prefix.starts_with('<') {
                if !tail.starts_with('>') {
                    continue;
                }
            } else if tail.starts_with(|c: char| c.is_ascii_alphanumeric()) {
                continue;
            }
            if let Ok(n) = after[..digits].parse::<u64>() {
                found.insert(n);
            }
        }
    }
    found
}

/// The labels of `labels` that `rewritten` drops, then any label of theirs it numbers past them (`<Picture 6>` of five): a rewrite
/// with either cites the wrong pictures. Case is ignored; `image 1` doesn't match inside `image 10`.
/// Plural natural-positional groups (`images 1, 2, and 3`) satisfy `image 1`, `image 2`, `image 3`
/// while still rejecting missing numbers (e.g. `images 2 and 3` drops `image 1`) and out-of-range
/// numbers (e.g. `images 1, 2, and 9` when only 2 images exist).
/// Extracts the 1-based slot number from canonical positional image labels (`image N`, `<imageN>`,
/// `<picture N>`, `picture N`) so native enhancers emitting equivalent slot syntax (e.g.,
/// MiniMax-H3-Image PE writing `Picture 1`, `Picture 2` when the expected label shape is
/// `<Picture 1>`, `<Picture 2>`) are accepted while missing or out-of-range numbers are still caught.
fn canonical_image_slot_number(lower_label: &str) -> Option<u64> {
    let digits = lower_label
        .strip_prefix("image ")
        .or_else(|| lower_label.strip_prefix("picture "))
        .or_else(|| {
            lower_label
                .strip_prefix("<picture ")
                .and_then(|s| s.strip_suffix('>'))
        })
        .or_else(|| {
            lower_label
                .strip_prefix("<image")
                .and_then(|s| s.strip_suffix('>'))
        })?;
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        digits.parse::<u64>().ok()
    } else {
        None
    }
}

/// Official Qwen-Image 2.1 single-image edit rules (`qwen-image-2.json`) explicitly instruct:
/// "for a single attached image (N = 1), use NO tags and refer to it naturally as `the image` or
/// `the input image`". Accept those natural singular references when `<image1>` is the sole label.
fn has_singular_image_reference(lower_text: &str) -> bool {
    const PHRASES: &[&str] = &[
        "the image",
        "the input",
        "the photo",
        "the picture",
        "the illustration",
        "the drawing",
        "the portrait",
        "the original",
        "the scene",
        "this image",
        "this input",
        "this photo",
        "this picture",
        "this illustration",
        "this drawing",
        "this portrait",
    ];
    PHRASES.iter().any(|p| lower_text.contains(p))
}

pub(crate) fn lost_labels(labels: &[String], rewritten: &str) -> Vec<String> {
    let text = rewritten.to_lowercase();
    let at_label_end = |end: usize| !text[end..].starts_with(|c: char| c.is_ascii_digit());
    let plural_image_nums = natural_image_list_numbers(&text);
    let equiv_image_nums = equivalent_image_slot_numbers(&text);
    let sole_qwen_single_image = labels.len() == 1 && labels[0].eq_ignore_ascii_case("<image1>");
    let mut lost: Vec<String> = labels
        .iter()
        .filter(|label| {
            let want = label.to_lowercase();
            if want.is_empty() {
                return false;
            }
            if text
                .match_indices(&want)
                .any(|(at, _)| at_label_end(at + want.len()))
            {
                return false;
            }
            if sole_qwen_single_image && has_singular_image_reference(&text) {
                return false;
            }
            if let Some(n) = canonical_image_slot_number(&want)
                && (plural_image_nums.contains(&n) || equiv_image_nums.contains(&n))
            {
                return false;
            }
            true
        })
        .cloned()
        .collect();
    // Each numbered label's shape (text around its last run of digits) and the numbers it was given.
    let mut shapes: Vec<(String, String, Vec<u64>)> = Vec::new();
    for label in labels {
        let lower = label.to_lowercase();
        let Some(end) = lower.rfind(|c: char| c.is_ascii_digit()).map(|at| at + 1) else { continue };
        let start = lower[..end].rfind(|c: char| !c.is_ascii_digit()).map_or(0, |at| at + lower[at..].chars().next().map_or(1, char::len_utf8));
        let Ok(number) = lower[start..end].parse::<u64>() else { continue };
        let (head, tail) = (lower[..start].to_owned(), lower[end..].to_owned());
        match shapes.iter_mut().find(|(h, t, _)| *h == head && *t == tail) {
            Some((_, _, numbers)) => numbers.push(number),
            None => shapes.push((head, tail, vec![number])),
        }
    }
    for (head, tail, numbers) in &shapes {
        if head.trim().is_empty() {
            continue;
        }
        for (at, _) in text.match_indices(head.as_str()) {
            let after = &text[at + head.len()..];
            let digits = after.len() - after.trim_start_matches(|c: char| c.is_ascii_digit()).len();
            if digits == 0 || !after[digits..].starts_with(tail.as_str()) {
                continue;
            }
            if let Ok(number) = after[..digits].parse::<u64>()
                && !numbers.contains(&number)
            {
                let stray = format!("{head}{number}{tail}");
                if !lost.contains(&stray) {
                    lost.push(stray);
                }
            }
        }
        let is_canonical_image_shape = (head == "image " && tail.is_empty())
            || (head == "picture " && tail.is_empty())
            || (head == "<picture " && tail == ">")
            || (head == "<image" && tail == ">");
        if is_canonical_image_shape {
            for &number in plural_image_nums.iter().chain(equiv_image_nums.iter()) {
                if !numbers.contains(&number) {
                    let stray = format!("{head}{number}{tail}");
                    if !lost.contains(&stray) {
                        lost.push(stray);
                    }
                }
            }
        }
    }
    lost
}

fn format_mention_token(m: &RewriteMention) -> String {
    if m.role.eq_ignore_ascii_case("edit") {
        format!("<edit:{}>", m.key)
    } else if m.role.eq_ignore_ascii_case("reference") || m.role.trim().is_empty() {
        format!("<{}>", m.key)
    } else {
        format!("<{}:{}>", m.role.replace('_', "-"), m.key)
    }
}

/// Native positions in Enhanced are never project lookups.
pub(crate) fn native_image_label(inner: &str) -> bool {
    let lower = inner.to_ascii_lowercase();
    let Some(n) = lower.strip_prefix("image") else { return false; };
    let n = n.strip_prefix('_').unwrap_or(n);
    !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
}

/// Apply the package's ordered label rules to a reference after edit promotion.
/// A label is model text. It does not establish a dependency on a project asset.
pub(crate) fn render_label(
    spec: &::api::interface::PromptSpec,
    request: &::api::interface::Struct,
    request_ctx: &serde_json::Value,
    references: &[serde_json::Value],
    idx: usize,
    display_name: &str,
    enhanced: bool,
) -> String {
    use serde_json::{Value, json};
    let r = &references[idx];
    let key = r.get("key").and_then(Value::as_str).unwrap_or_default();
    let role = r.get("role").and_then(Value::as_str).unwrap_or("reference");
    let kind = r.get("type").and_then(Value::as_str).unwrap_or("image");
    let desc = r.get("description").and_then(Value::as_str).unwrap_or_default();
    let current_ref = json!({
        "n": idx + 1,
        "i": idx,
        "role": role,
        "kind": kind,
        "type": kind,
        "name": display_name,
        "key": key,
        "description": desc,
    });
    if spec.labels.is_empty() {
        format!("<{key}>")
    } else {
        let matched = spec.labels.iter().find(|rule| match rule.when.as_deref() {
            None => true,
            Some(when_expr) => needs::eval_label_when(
                when_expr,
                request,
                request_ctx,
                references,
                &current_ref,
            )
            .unwrap_or(false),
        });
        match matched {
            Some(rule) => {
                // Avoid SDXL `{description}` double-description when the prompt rewriter
                // (`enhanced`) already expanded reference descriptions into `text`
                // (`xs-253`).
                let effective_desc = if enhanced && spec.renders_description() {
                    ""
                } else {
                    desc
                };
                spec.render_rule(rule, idx, display_name, effective_desc)
            }
            None => format!("<{key}>"),
        }
    }
}

/// Render the VLM's ordered image list from the same package labels used by
/// the image request. Native expanders have their own input dialect.
fn image_labels(
    iface: Option<&::api::interface::Interface>,
    req: &RewriteRequest,
    images: &[&RewriteMention],
) -> Vec<String> {
    use ::api::interface::Type;
    use serde_json::json;
    if images.is_empty() {
        return Vec::new();
    }
    let (package, function) = parse_tool_parts(&req.tool);
    let builtin = match iface {
        Some(_) => None,
        None => ::api::builtins::find(&package).map(|p| p.interface()),
    };
    let field = iface.or(builtin.as_ref()).and_then(|card| {
        let call = card.callables.iter().find(|f| f.name == function)?;
        let spec = call.request.fields.iter().find_map(|f| {
            if !req.field.is_empty() && f.name != req.field { return None; }
            match f.ty.plain() {
                Type::Prompt(spec) => Some(spec),
                _ => None,
            }
        })?;
        Some((spec, &call.request))
    });
    let references: Vec<_> = images.iter().map(|m| json!({
        "key": m.key, "role": m.role, "type": m.kind, "description": m.description,
    })).collect();
    let context = json!({"aspect_ratio": req.aspect_ratio});
    images.iter().enumerate().map(|(idx, m)| {
        if let Some((spec, request)) = field {
            if !spec.labels.is_empty() && !spec.renders_description() {
                let label = render_label(spec, request, &context, &references, idx, &m.key, false);
                if !label.trim().is_empty() { return label; }
            }
        }
        format!("image {}", idx + 1)
    }).collect()
}

pub(crate) fn canonical_media_key(key: &str) -> String {
    match graph::mention(key) {
        Some(m) => m.spelled(&graph::name_key(m.name)).to_ascii_lowercase(),
        None => graph::name_key(key),
    }
}

pub(crate) fn is_positional_image_mention(m: &RewriteMention) -> bool {
    (m.role.eq_ignore_ascii_case("reference")
        || m.role.eq_ignore_ascii_case("edit")
        || m.role.trim().is_empty())
        && m.kind.eq_ignore_ascii_case("image")
}

pub(crate) fn push_mention_line(out: &mut String, head: &str, m: &RewriteMention) {
    push_mention_line_with_slot(out, head, None, m);
}

fn push_mention_line_with_slot(
    out: &mut String,
    head: &str,
    input_slot_one_based: Option<usize>,
    m: &RewriteMention,
) {
    out.push_str("- ");
    out.push_str(head);
    out.push_str(" (");
    out.push_str(&format!("kind={}, role={}", m.kind, m.role));
    if let Some(n) = input_slot_one_based {
        let uniform = format!("Image {n}");
        if !head.eq_ignore_ascii_case(&uniform) {
            out.push_str(&format!(", input={uniform}"));
        }
    }
    if m.role.eq_ignore_ascii_case("edit") {
        out.push_str(", BASE IMAGE BEING EDITED IN PLACE");
    }
    if let Some(asset_type) = m.asset_type.as_deref().filter(|s| !s.is_empty()) {
        out.push_str(&format!(", asset_type={asset_type}"));
    }
    out.push(')');
    if let Some(desc) = m
        .description
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push_str(": ");
        out.push_str(desc);
    }
    out.push('\n');
}

/// Deduplicates positional image mentions by canonical key (upgrading reference -> edit) and
/// promotes the first `<edit:...>` image to slot 1 to match `cozy-runtime`'s `promote_edit_to_front()`.
pub(crate) fn ordered_image_refs(mentions: &[RewriteMention]) -> Vec<&RewriteMention> {
    let mut refs: Vec<&RewriteMention> = Vec::new();
    let mut by_key: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for m in mentions.iter().filter(|m| is_positional_image_mention(m)) {
        let key = canonical_media_key(&m.key);
        if let Some(&idx) = by_key.get(&key) {
            if m.role.eq_ignore_ascii_case("edit") && !refs[idx].role.eq_ignore_ascii_case("edit") {
                refs[idx] = m;
            }
        } else {
            by_key.insert(key, refs.len());
            refs.push(m);
        }
    }
    if let Some(pos) = refs
        .iter()
        .position(|m| m.role.eq_ignore_ascii_case("edit"))
        && pos > 0
    {
        let edit_ref = refs.remove(pos);
        refs.insert(0, edit_ref);
    }
    refs
}

/// Orders positional image mentions aligned 1-to-1 with `image_slots` when present (keyed by
/// logical mention identity after edit promotion, matching `binder.rs` and `image_targets`),
/// returning `(ordered_refs, canonical_key_to_label_idx)`.
pub(crate) fn ordered_image_refs_with_slots<'a>(
    mentions: &'a [RewriteMention],
    image_slots: &BTreeMap<String, usize>,
) -> (Vec<&'a RewriteMention>, BTreeMap<String, usize>) {
    if image_slots.is_empty() {
        let refs = ordered_image_refs(mentions);
        let key_to_idx = refs
            .iter()
            .enumerate()
            .map(|(i, m)| (canonical_media_key(&m.key), i))
            .collect();
        return (refs, key_to_idx);
    }

    let mut by_slot: BTreeMap<usize, &'a RewriteMention> = BTreeMap::new();
    for m in mentions.iter().filter(|m| is_positional_image_mention(m)) {
        let key = canonical_media_key(&m.key);
        let Some(&slot) = image_slots.get(&key) else {
            continue;
        };
        match by_slot.get_mut(&slot) {
            Some(existing) => {
                if m.role.eq_ignore_ascii_case("edit")
                    && !existing.role.eq_ignore_ascii_case("edit")
                {
                    *existing = m;
                }
            }
            None => {
                by_slot.insert(slot, m);
            }
        }
    }

    let mut refs: Vec<&'a RewriteMention> = Vec::with_capacity(by_slot.len());
    let mut slot_to_label_idx: BTreeMap<usize, usize> = BTreeMap::new();
    for (slot, m) in by_slot {
        slot_to_label_idx.insert(slot, refs.len());
        refs.push(m);
    }
    let mut key_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    for (key, &slot) in image_slots {
        if let Some(&label_idx) = slot_to_label_idx.get(&slot) {
            key_to_idx.insert(key.clone(), label_idx);
        }
    }
    (refs, key_to_idx)
}

fn ordered_image_refs_for(req: &RewriteRequest) -> (Vec<&RewriteMention>, BTreeMap<String, usize>) {
    ordered_image_refs_with_slots(&req.mentions, &req.image_slots)
}

/// Uniform, model-agnostic Layer-1 translation of Cozy mention syntax (`<edit:name>`, `<name>`)
/// into language-neutral positional references (`Image 1`, `Image 2`, ...) before handing a draft
/// to any prompt enhancer (Qwen-4, official native expanders, or Auto router).
///
/// Owner decision (2026-12-18, cl-1409):
/// - Orders referenced image assets uniformly (promoting `<edit:name>` to slot 1 and honoring
///   `image_slots` when present).
/// - Replaces positional image mentions uniformly with `Image 1`, `Image 2`, ... without any
///   per-model `ReferenceStyle` branching.
/// - Preserves `<edit:...>` edit intent explicitly (`Edit Image 1: ...`) while avoiding
///   `"Edit Image 1: Image 1 ..."` doubling when `<edit:...>` appears as a bare leading tag.
pub(crate) fn replace_cozy_mentions(
    prompt: &str,
    mentions: &[RewriteMention],
    image_slots: &BTreeMap<String, usize>,
) -> String {
    if mentions.is_empty() {
        return prompt.trim().to_owned();
    }
    let (images, key_to_idx) = ordered_image_refs_with_slots(mentions, image_slots);
    let has_edit = images
        .first()
        .is_some_and(|m| m.role.eq_ignore_ascii_case("edit"));

    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::with_capacity(prompt.len());
    let mut has_strip = false;
    let mut rest = prompt;
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        let inner = after
            .find(['<', '>', '\n'])
            .filter(|&end| after.as_bytes()[end] == b'>')
            .map(|end| &after[..end]);
        current.push_str(&rest[..open]);
        match inner.and_then(|inner| {
            let key = match graph::mention(inner) {
                Some(parsed) => parsed
                    .spelled(&graph::name_key(parsed.name))
                    .to_ascii_lowercase(),
                None => {
                    let (_, stripped) = graph::strip_role(inner);
                    let normalized = graph::name_key(stripped).to_ascii_lowercase();
                    if key_to_idx.contains_key(&normalized) {
                        normalized
                    } else {
                        return None;
                    }
                }
            };
            if let Some(&i) = key_to_idx.get(&key) {
                return Some((inner, Some(format!("Image {}", i + 1))));
            }
            let m = mentions.iter().find(|m| canonical_media_key(&m.key) == key)?;
            if m.kind.eq_ignore_ascii_case("unknown") {
                return Some((inner, None));
            }
            Some((inner, Some(m.key.clone())))
        }) {
            Some((inner, Some(replacement))) => {
                current.push_str(&replacement);
                rest = &after[inner.len() + 1..];
            }
            Some((inner, None)) => {
                has_strip = true;
                chunks.push(std::mem::take(&mut current));
                rest = &after[inner.len() + 1..];
            }
            None => {
                current.push('<');
                rest = after;
            }
        }
    }
    current.push_str(rest);
    let replaced = if has_strip {
        chunks.push(current);
        crate::project::binder::join_stripped_chunks(&chunks)
    } else {
        current
    };
    let trimmed = replaced.trim();
    if !has_edit {
        return trimmed.to_owned();
    }

    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("edit image 1") {
        let after = &trimmed["edit image 1".len()..];
        if after.is_empty() || !after.as_bytes()[0].is_ascii_digit() {
            return trimmed.to_owned();
        }
    }
    if let Some(after) = trimmed.strip_prefix("Image 1") {
        let is_bare_prefix = after.is_empty()
            || matches!(
                after.as_bytes()[0],
                b' ' | b'\t' | b'\n' | b'\r' | b',' | b':' | b'-'
            );
        if is_bare_prefix {
            let rest = after
                .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, ',' | ':' | '-'))
                .trim_start();
            return if rest.is_empty() {
                "Edit Image 1".to_owned()
            } else {
                format!("Edit Image 1: {rest}")
            };
        }
    }
    format!("Edit Image 1: {trimmed}")
}

/// Extracts the canonical base box name from a mention key (stripping `.version`, `.part`, and
/// `:span` suffixes, folding case and `_`/`-`). Positional image mentions sharing a base name
/// (e.g. `hero.1`, `hero.2`, `hero.3`, or `hero` + `hero.2`) originate from the same project asset.
fn mention_base_name(key: &str) -> String {
    match graph::mention(key) {
        Some(m) => graph::name_key(m.name),
        None => graph::name_key(key.split('.').next().unwrap_or(key)),
    }
}

fn join_natural_list(items: &[&str]) -> String {
    match items {
        [] => String::new(),
        [only] => (*only).to_owned(),
        [a, b] => format!("{a} and {b}"),
        [head @ .., last] => format!("{}, and {last}", head.join(", ")),
    }
}

/// Groups positional image labels that share the same base node/asset name (e.g. `hero.1`,
/// `hero.2`, `hero.3`) in order of first appearance, returning `(labels, is_character)` for each
/// group with 2+ views so `ATTACHED MEDIA` preserves same-subject identity without leaking raw
/// project names.
fn shared_subject_groups<'a>(
    labels: &'a [String],
    images: &[&RewriteMention],
) -> Vec<(Vec<&'a str>, bool)> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: std::collections::HashMap<String, (Vec<&'a str>, bool)> =
        std::collections::HashMap::new();
    for (label, m) in labels.iter().zip(images) {
        let base = mention_base_name(&m.key);
        if base.is_empty() {
            continue;
        }
        let is_char = m
            .asset_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("character"));
        if let Some(entry) = groups.get_mut(&base) {
            entry.0.push(label.as_str());
            entry.1 |= is_char;
        } else {
            order.push(base.clone());
            groups.insert(base, (vec![label.as_str()], is_char));
        }
    }
    order
        .into_iter()
        .filter_map(|base| groups.remove(&base))
        .filter(|(group_labels, _)| group_labels.len() >= 2)
        .collect()
}

/// Shared faithfulness rule injected whenever image references are attached so VLMs never
/// fabricate unrequested clothing/outfits, props, or unsolicited text labels/captions on grounded
/// prompts while still filling in creative details when the draft explicitly invites design.
const REFERENCE_FAITHFULNESS_RULE: &str = "- Reference faithfulness (mandatory): NEVER fabricate unrequested additions or substitutions — do NOT invent new clothing/outfits, accessories, props, or unsolicited text labels/captions (e.g., do NOT invent a garment or add `labeled as \"Angry\"`) when the draft is specific or grounded in reference image(s) (where references already supply appearance/clothing or the user asked for a clean/empty background). Keep appearance and clothing faithful to the attached reference image(s) unless the draft explicitly requests a change, and ONLY invent creative visual details when the draft is deliberately open-ended or explicitly invites original design (e.g., \"give them each a unique design\").\n";

/// Shared style/medium-conversion rule injected whenever image references are attached (`cl-1422`):
/// ensures Enhance writes explicit target-medium descriptions without contradicting the request by
/// preserving the source reference's drawing/anime/CGI/photographic style.
const STYLE_CONVERSION_RULE: &str = "- Medium / style conversion (mandatory): when the draft asks to change the visual medium or rendering style (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse such as converting a photograph into anime, illustration, or painting), describe the finished result explicitly in the requested target medium (for realistic/photo requests: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting, explicitly stating it is NOT anime, an illustration, a 3D render, or CGI), list every concrete element to preserve (subject identity, pose, expression, clothing, framing, and setting), and NEVER tell the model to keep the original image's drawing/anime/illustration/CGI/photographic medium.\n";

/// Shared pose/composition-only reference rule injected whenever image references are attached
/// (`cl-1422`): prevents models from copying the face, clothing, or drawing style of a pose guide.
const POSE_ONLY_REFERENCE_RULE: &str = "- Pose / composition-only references (mandatory): when an attached picture is used solely as a pose, action, or composition guide (e.g., \"in the pose of ...\", \"matching the framing/layout of ...\"), explicitly state in the rewritten prompt that that picture is used ONLY as a pose/composition guide and explicitly forbid copying its drawing/rendering style, clothing, background, or face/identity.\n";

/// Shared faithfulness rule injected for pure T2I / no-image-ref prompts so VLMs respect specific
/// drafts without adding unrequested clutter while still filling in individualized creative details
/// when the draft is deliberately open-ended or invites original design.
const T2I_FAITHFULNESS_RULE: &str = "- Creative faithfulness: do NOT invent unrequested extra props, subjects, clutter, or unsolicited text labels/captions on specific drafts; DO fill in concrete, individualized visual details when the draft is deliberately open-ended or invites creative design (e.g., \"give them each a unique design\" or a fantastical world).\n";

/// Shared multi-photo same-subject grounding rule injected whenever 2+ reference images are
/// attached so VLMs never drop attached images or split multiple photos of the same person/object
/// into distinct subjects or bogus attribute transfers.
fn same_subject_multi_ref_rule(image_ref_count: usize, edit_label: Option<&str>) -> String {
    if let Some(base_label) = edit_label {
        format!(
            "- Multi-reference subject identity (mandatory): `{base_label}` IS the base image being edited in place; the other attached photograph(s) are secondary references. Compare all {image_ref_count} attached photographs carefully: preserve `{base_label}` as the base composition/scene being modified, and when multiple secondary reference photos show the SAME person or object (e.g. \"she\", \"her\", \"this woman\", \"he\", \"the character\"), DEFAULT to treating those views as ONE single reference subject rather than splitting them into separate people. NEVER drop `{base_label}`, NEVER collapse the edit into recreating a secondary reference photo, and never transfer attributes between different people unless explicitly requested by the edit.\n"
        )
    } else {
        format!(
            "- Multi-reference subject identity (mandatory): Compare all {image_ref_count} attached photographs carefully. When the user's draft refers to a single person or subject (e.g. \"she\", \"her\", \"this woman\", \"he\", \"the character\"), DEFAULT to treating multiple photos of that person as views of ONE single subject — NEVER split out a photo of the same person into a second subject just because it has a wider framing, different lighting/pose, lower facial detail (such as small piercings or makeup being less visible at a distance), or shows the requested outfit/clothing. Only introduce a second distinct subject when the draft explicitly calls for a second person/entity, a standalone garment/object photo (with no person), or a clearly different individual. Preserve each subject's identity, describe requested clothing/pose consistently, and never transfer attributes between different people.\n"
        )
    }
}

/// Returns `true` when the request edits an existing target (`<edit:name>` mention or token, or an
/// edit/retake/upscale tool entrypoint).
fn unknown_mention_keys(mentions: &[RewriteMention]) -> HashSet<String> {
    mentions
        .iter()
        .filter(|m| m.kind.eq_ignore_ascii_case("unknown"))
        .map(|m| canonical_media_key(&m.key))
        .collect()
}

fn is_unknown_mention_inner(inner: &str, unknown_keys: &HashSet<String>) -> bool {
    if unknown_keys.is_empty() {
        return false;
    }
    graph::mention(inner).is_some_and(|parsed| {
        let key = parsed
            .spelled(&graph::name_key(parsed.name))
            .to_ascii_lowercase();
        unknown_keys.contains(&key)
    })
}

pub(crate) fn request_has_edit(req: &RewriteRequest, enhanced: bool) -> bool {
    let (_, func) = parse_tool_parts(&req.tool);
    if matches!(func.as_str(), "edit" | "retake" | "upscale") {
        return true;
    }
    if req
        .mentions
        .iter()
        .any(|m| m.role.eq_ignore_ascii_case("edit") && !m.kind.eq_ignore_ascii_case("unknown"))
    {
        return true;
    }
    if !enhanced {
        let unknown_keys = unknown_mention_keys(&req.mentions);
        return extract_mention_tokens(&req.prompt).iter().any(|tok| {
            let inner = tok.trim_start_matches('<').trim_end_matches('>');
            tok.as_bytes()
                .get(1..6)
                .is_some_and(|head| head.eq_ignore_ascii_case(b"edit:"))
                && !is_unknown_mention_inner(inner, &unknown_keys)
        });
    }
    false
}

/// Assembles the `(system_prompt, user_prompt, profile)` tuple for a [`RewriteRequest`].
pub(crate) fn build_messages(req: &RewriteRequest) -> (String, String, PromptProfile) {
    build_messages_for_manifest(None, req)
}

/// Assembles `(system_prompt, user_prompt, profile)` reading prompting rules directly from `iface`
/// (a release card's `cozy.package/1` manifest) when provided, else from embedded manifests (`xs-251`).
pub(crate) fn build_messages_for_manifest(
    iface: Option<&::api::interface::Interface>,
    req: &RewriteRequest,
) -> (String, String, PromptProfile) {
    build_messages_for_source(iface, req, false)
}

pub(crate) fn build_messages_for_source(
    iface: Option<&::api::interface::Interface>,
    req: &RewriteRequest,
    enhanced: bool,
) -> (String, String, PromptProfile) {
    let original_tokens = if enhanced { vec![] } else { extract_mention_tokens(&req.prompt) };
    let unknown_keys = unknown_mention_keys(&req.mentions);
    let is_ref_or_edit =
        |role: &str| role.eq_ignore_ascii_case("reference") || role.eq_ignore_ascii_case("edit");
    let has_edit = req
        .mentions
        .iter()
        .any(|m| m.role.eq_ignore_ascii_case("edit") && !m.kind.eq_ignore_ascii_case("unknown"))
        || original_tokens.iter().any(|tok| {
            let inner = tok.trim_start_matches('<').trim_end_matches('>');
            tok.as_bytes()
                .get(1..6)
                .is_some_and(|head| head.eq_ignore_ascii_case(b"edit:"))
                && !is_unknown_mention_inner(inner, &unknown_keys)
        });
    let has_refs = req
        .mentions
        .iter()
        .any(|m| is_ref_or_edit(&m.role) && !m.kind.eq_ignore_ascii_case("unknown"))
        || original_tokens.iter().any(|tok| {
            let inner = tok.trim_start_matches('<').trim_end_matches('>');
            !is_unknown_mention_inner(inner, &unknown_keys)
                && graph::mention(inner).is_none_or(|m| m.role.is_reference() || m.is_edit())
        });

    let non_image_keys: HashSet<String> = req
        .mentions
        .iter()
        .filter(|m| {
            m.kind.eq_ignore_ascii_case("text")
                || m.kind.eq_ignore_ascii_case("audio")
                || m.kind.eq_ignore_ascii_case("unknown")
        })
        .map(|m| {
            let tok = format_mention_token(m);
            canonical_mention_token(tok.trim_start_matches('<').trim_end_matches('>'))
        })
        .collect();
    let token_image_ref_count = original_tokens
        .iter()
        .filter(|tok| {
            let inner = tok.trim_start_matches('<').trim_end_matches('>');
            !non_image_keys.contains(&canonical_mention_token(inner))
                && !is_unknown_mention_inner(inner, &unknown_keys)
                && graph::mention(inner).is_none_or(|m| m.role.is_reference() || m.is_edit())
        })
        .count();
    let has_image_refs = token_image_ref_count > 0
        || req.mentions.iter().any(|m| {
            is_ref_or_edit(&m.role)
                && !m.kind.eq_ignore_ascii_case("text")
                && !m.kind.eq_ignore_ascii_case("audio")
                && !m.kind.eq_ignore_ascii_case("unknown")
        });

    let expert_prompting = req.expert.as_ref().and_then(|e| e.prompting.as_ref());
    let expert_dialect = expert_prompting
        .and_then(|p| p.dialect.as_deref())
        .map(str::trim)
        .filter(|d| !d.is_empty());
    let effective_tags = effective_model_tags(&req.model_tags, req.expert.as_ref());

    let (pkg, _) = parse_tool_parts(&req.tool);
    // Fibo 2.0, Ideogram 4.6, Qwen-Image 2.1, and MiniMax-H3-Image switch from T2I to their
    // edit/reference profiles whenever image references are attached (`fibo-2-edit` adds
    // `edit_instruction`; `ideogram-4-6-edit` emits `instruction_caption`; `qwen-image-2-edit`
    // and `minimax-h3-image-edit` follow their official I2I/edit guides). Keep text/audio-only
    // mentions on T2I.
    let effective_edit = has_edit
        || (matches!(
            pkg.as_str(),
            "fibo-2" | "ideogram-4-6" | "qwen-image-2" | "minimax-h3-image"
        ) && has_image_refs);
    let profile = profile_for_manifest(
        iface,
        &req.tool,
        &effective_tags,
        effective_edit,
    );
    let is_photoreal = ::api::guides::is_photoreal_checkpoint(
        req.model.as_deref(),
        &effective_tags,
        req.expert.as_ref(),
    );

    // 1. Authoritative mode-specific model guide from package manifest, followed by optional TensorHub notes.
    let mut system = profile.rules.clone();
    if let Some(rules) = expert_prompting
        .and_then(|p| p.rules.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        system.push_str(
            "\n\nCHECKPOINT NOTES (from TensorHub — do not override the model's required template or reference syntax above):\n",
        );
        if let Some(dialect) = expert_dialect {
            system.push_str(&format!("Dialect: {dialect}\n"));
        }
        system.push_str(rules);
    } else if let Some(dialect) = expert_dialect {
        system.push_str(&format!("\n\nPROMPTING DIALECT: {dialect}"));
    }
    if let Some(avoid) = expert_prompting
        .map(|p| {
            p.avoid
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|items| !items.is_empty())
    {
        system.push_str("\n\nAVOID (anti-patterns for this model):\n");
        for item in avoid {
            system.push_str(&format!("- {item}\n"));
        }
    }

    match (profile.id.as_str(), is_photoreal) {
        ("dialect-pony", true) => system.push_str(
            "\n\nCHECKPOINT VARIANT (Photoreal Pony):\n\
             Begin with `score_9, score_8_up, score_7_up`, OMIT `source_anime`, `source_cartoon`, and `source_pony`, and pair concise tags with concrete photographic lighting, natural skin texture, and camera lens cues within ~55-65 CLIP tokens.",
        ),
        ("dialect-pony", false) => system.push_str(
            "\n\nCHECKPOINT VARIANT (Stylized / Anime Pony):\n\
             Begin with `score_9, score_8_up, score_7_up` plus a stylized source tag (`source_anime`, `source_cartoon`, or `source_pony`), followed by concise high-signal Danbooru tags within ~55-65 CLIP tokens.",
        ),
        ("dialect-illustrious", true) => system.push_str(
            "\n\nCHECKPOINT VARIANT (Photoreal Illustrious):\n\
             Lead with `masterpiece, best quality, newest` (omit `very aesthetic` or flat anime tags unless requested) and pair concise Danbooru tags with concrete photographic lighting, natural skin texture, and lens cues within ~55-65 CLIP tokens.",
        ),
        _ => {}
    }

    if has_refs {
        if let Some(ref_tpl) = profile.ref_template.as_deref() {
            system.push_str("\n\n");
            system.push_str(ref_tpl);
        }
    } else if !profile.edit_mode
        && let Some(t2v_tpl) = profile.t2v_template.as_deref()
    {
        system.push_str("\n\n");
        system.push_str(t2v_tpl);
    }

    let (images, _key_to_label_idx) = ordered_image_refs_for(req);
    let image_ref_count = if images.is_empty() { token_image_ref_count } else { images.len() };
    let labels = image_labels(iface, req, &images);
    let edit_target_label = (has_edit && !profile.visual_traits_only)
        .then(|| labels.first().map(String::as_str))
        .flatten();

    // 2. Mode, target field, and aspect ratio.
    let mode_line = match req.mode {
        RewriteMode::Auto if has_edit => match edit_target_label {
            Some(base_label) => format!(
                "Edit mode: `{base_label}` (input Image 1) is the BASE IMAGE BEING EDITED IN PLACE. Anchor the rewritten prompt on `{base_label}`, describe the requested edits to `{base_label}` clearly, and preserve all untouched parts of `{base_label}` (except the medium/style itself when the user requests a medium or style conversion; never discard `{base_label}` or replace it with a secondary reference image)."
            ),
            None => "Edit mode: describe the requested edits clearly while preserving all untouched parts (except the medium/style itself when a medium or style conversion is requested).".to_owned(),
        },
        RewriteMode::Auto | RewriteMode::Expand => {
            "Expand the user's draft into a concrete, production-ready prompt faithful to their intent.".to_owned()
        }
        RewriteMode::Polish => {
            "Polish phrasing, visual clarity, and camera/lighting specificity while keeping roughly the same length.".to_owned()
        }
        RewriteMode::Shorten => {
            "Shorten and tighten into a crisp, high-impact prompt preserving every essential visual detail.".to_owned()
        }
    };
    system.push_str("\n\nREWRITE MODE:\n");
    system.push_str(&mode_line);
    if !req.field.trim().is_empty() {
        system.push_str(&format!("\nTARGET FIELD: `{}`", req.field.trim()));
    }
    if let Some(ratio) = req
        .aspect_ratio
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        system.push_str(&format!("\nASPECT RATIO: {ratio}."));
    } else if req.suggest_aspect_ratio && !request_has_edit(req, enhanced) {
        if profile.json_output
            && matches!(profile.id.as_str(), "ideogram-4-6" | "ideogram-4-6-edit")
        {
            system.push_str(
                "\nASPECT RATIO: auto (unset). Include a top-level \"aspect_ratio\": \"W:H\" field in your JSON choosing the best frame for this scene (e.g. 16:9, 3:2, 4:3, 1:1, 3:4, 2:3, 9:16; default 1:1 when nothing argues for a specific frame).",
            );
        } else if !profile.json_output {
            system.push_str(
                "\nASPECT RATIO: auto (unset). If the scene clearly calls for a specific framing (e.g. 16:9 for widescreen/landscape, 3:4 or 2:3 for portrait, 9:16 for vertical poster/phone, 1:1 for square), you MAY start your response with a single first line `ASPECT_RATIO: W:H` before the prompt (omit it if neutral 1:1 is fine).",
            );
        }
    }

    // Owner decision (2026-12-18, cl-1409): uniform, model-agnostic Layer-1 mention translation
    // (`Image 1`, `Image 2`, ... with explicit `Edit Image 1: ...` framing) shared across Qwen-4
    // and all official native enhancers.
    let draft = if enhanced {
        req.prompt.clone()
    } else {
        replace_cozy_mentions(&req.prompt, &req.mentions, &req.image_slots)
    };
    let other_mentions: Vec<&RewriteMention> = req
        .mentions
        .iter()
        .filter(|m| !is_positional_image_mention(m) && !m.kind.eq_ignore_ascii_case("unknown"))
        .collect();
    if !images.is_empty() || !other_mentions.is_empty() {
        system.push_str("\n\nATTACHED MEDIA IN REQUEST ORDER:\n");
        for (idx, (label, m)) in labels.iter().zip(&images).enumerate() {
            push_mention_line_with_slot(&mut system, label, Some(idx + 1), m);
        }
        for (group_labels, is_character) in shared_subject_groups(&labels, &images) {
            let joined = join_natural_list(&group_labels);
            let noun = if is_character {
                "character/subject"
            } else {
                "subject"
            };
            system.push_str(&format!(
                "- Same-subject group: {joined} are views of the SAME {noun} — keep them bound together as one subject and do NOT split them into separate subjects.\n"
            ));
        }
        for m in other_mentions {
            push_mention_line(&mut system, &m.kind, m);
        }
    }
    system.push_str("\nHARD RULES:\n");
    if profile.visual_traits_only {
        system.push_str("- Describe visual traits directly. Omit reference labels.\n");
    } else if has_image_refs {
        system.push_str("- Use only the target model's native reference notation where useful. Do not add project names or role prefixes.\n");
    }
    if profile.id == "kandinsky-6" {
        system.push_str("- Use only official `<S>spoken words<E>` tags for spoken dialogue.\n");
    }
    if matches!(
        profile.id.as_str(),
        "sdxl" | "dialect-pony" | "dialect-illustrious" | "dialect-noobai"
    ) {
        system.push_str(
            "- SDXL prompt fidelity (mandatory): preserve every concrete foreground subject, held object/prop, action, and trigger token from the user's draft — never drop a requested prop or action (e.g. \"holding a glowing parcel\") in favor of generic camera/lighting filler. If the draft uses explicit SDXL emphasis weights such as `(phrase:1.2)` or `(tag:0.8)`, keep those exact parenthesized weighted expressions verbatim in the positive prompt.\n",
        );
    }
    if let Some(base_label) = edit_target_label {
        system.push_str(&format!(
            "- Edit target preservation (mandatory): `{base_label}` (input Image 1) IS the base image being edited in place; any other attached image is a secondary reference donor. You MUST explicitly name and anchor `{base_label}` as the base image/scene being modified, specify what changes on `{base_label}` and what stays preserved from `{base_label}` (without contradicting a requested medium/style conversion by locking the original drawing or rendering medium), and NEVER omit `{base_label}` or replace/collapse it with a secondary reference image.\n"
        ));
    } else if has_edit && !profile.edit_mode {
        system.push_str(
            "- Specify what changes and what stays preserved on the edit target.\n",
        );
    }
    if image_ref_count >= 2 {
        system.push_str(&same_subject_multi_ref_rule(image_ref_count, edit_target_label));
    }
    if has_image_refs {
        system.push_str(REFERENCE_FAITHFULNESS_RULE);
        system.push_str(STYLE_CONVERSION_RULE);
        system.push_str(POSE_ONLY_REFERENCE_RULE);
    } else {
        system.push_str(T2I_FAITHFULNESS_RULE);
    }
    system.push_str(
        "- Strictly preserve the user's explicit time-of-day, weather, and core lighting mood without drifting (e.g., never turn \"at night\" into dusk or daytime).\n",
    );
    if thinking_enabled_for(&profile) {
        system.push_str(
            "- Keep your internal thinking brief and focused (a few short lines to verify subject identity across photos and key constraints) before outputting the final prompt.\n",
        );
    }

    if req.supports_negative && !profile.json_output {
        if has_refs {
            system.push_str("- Keep reference labels out of the negative prompt.\n");
        }
        system.push_str(
            "\nOUTPUT FORMAT (POSITIVE + NEGATIVE SPLIT):\n\
             Split the prompt into EXACTLY two plain-text sections:\n\
             POSITIVE:\n\
             <what SHOULD appear>\n\
             NEGATIVE:\n\
             <what to avoid>\n",
        );
        system.push_str(
            "- Move any draft exclusions (\"no X\", \"without Y\", \"avoid Z\") into `NEGATIVE:`.\n",
        );
        let default_neg = expert_prompting
            .and_then(|p| p.default_negative_prompt.as_deref())
            .or(profile.default_negative_prompt.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(neg) = default_neg {
            system.push_str(&format!(
                "- NEGATIVE guidance: start from `{neg}` and add any user-requested exclusions.\n"
            ));
        } else {
            system.push_str(&format!(
                "- NEGATIVE guidance: {}\n",
                negative_prompt_guidance(&profile.id, &pkg, is_photoreal)
            ));
        }
        system.push_str(
            "- Output ONLY `POSITIVE:` and `NEGATIVE:` with no preamble, markdown, quotes, or code fences.",
        );
    } else if profile.json_output {
        system.push_str(
            "- Emit pure structured JSON only (no `POSITIVE:` / `NEGATIVE:` split): express exclusions positively inside the JSON fields.\n\
             - Output ONLY the single compact valid JSON object with no preamble, headers, quotes, or code fences.",
        );
    } else {
        system.push_str(
            "- This model has NO separate negative prompt: rephrase exclusions positively inside the prompt.\n\
             - Output ONLY the rewritten prompt text with no preamble, headers, quotes, or code fences.",
        );
    }

    let user = format!("Rewrite this prompt:\n\n{}", draft.trim());
    (system, user, profile)
}

fn negative_prompt_guidance(profile_id: &str, pkg: &str, is_photoreal: bool) -> String {
    let lineage = match profile_id {
        "dialect-pony" => "sdxl:pony-v6",
        "dialect-illustrious" => "sdxl:illustrious",
        "dialect-noobai" => "sdxl:noobai",
        "sdxl" => "sdxl:photoreal",
        "anima" => "anima",
        "moss-image" | "moss-image-edit" => "moss-image",
        "fibo-2" | "fibo-2-edit" => "fibo-2",
        _ => pkg,
    };
    let base = ::api::guides::find(lineage)
        .and_then(|g| g.prompting.default_negative_prompt.as_deref())
        .unwrap_or(
            "blurry, low quality, deformed, distorted anatomy, bad hands, extra fingers, plastic skin, watermark, unsolicited text, artifacts",
        );
    match (profile_id, is_photoreal) {
        ("dialect-pony", true) => format!(
            "Put Pony V6 photoreal negative tags (`{base}, anime, cartoon, 3d render, plastic skin`) plus any user-requested exclusions converted to concise tags."
        ),
        ("dialect-pony", false) => format!(
            "Put Pony V6 negative tags (`{base}, 3d, photo, realistic`) plus any user-requested exclusions converted to concise Danbooru negative tags."
        ),
        ("dialect-illustrious", true) => format!(
            "Put Illustrious photoreal negative tags (`{base}, anime, cartoon, 3d render, plastic skin`; do NOT use Pony `score_6`/`score_9` tags) plus any user-requested exclusions."
        ),
        ("dialect-illustrious" | "dialect-noobai", _) => format!(
            "Put Illustrious/NoobAI Danbooru negative tags (`{base}`; do NOT use Pony `score_6`/`score_9` tags) plus any user-requested exclusions converted to concise Danbooru negative tags."
        ),
        ("moss-image" | "moss-image-edit", _) => format!(
            "Put concise MOSS-Image negative exclusions (`{base}`) plus any user-requested exclusions from the draft."
        ),
        _ => format!(
            "Start from this model's recommended negative exclusions (`{base}`) plus any user-requested exclusions from the draft."
        ),
    }
}

const POSITIVE_HEADERS: &[&str] = &[
    "positive prompt",
    "rewritten prompt",
    "enhanced prompt",
    "positive",
    "prompt",
];

const NEGATIVE_HEADERS: &[&str] = &["negative prompt", "negative"];

const ASPECT_RATIO_HEADERS: &[&str] = &["aspect_ratio", "aspect ratio"];

/// Extracts an optional leading `ASPECT_RATIO: W:H` metadata line emitted by Qwen-4 when
/// `aspect_ratio` is unset, returning `(normalized_ratio, remaining_text)`.
/// Even when the value is invalid (e.g. `"auto"`), the header line itself is stripped so it never
/// pollutes the rewritten prompt.
pub(crate) fn strip_leading_aspect_ratio(raw: &str) -> (Option<String>, String) {
    let no_think = crate::vlm::strip_think_blocks(raw);
    let trimmed = no_think.trim();
    let body = strip_surrounding_fences(trimmed);
    let (first_line, rest) = match body.find('\n') {
        Some(nl) => (body[..nl].trim_end_matches('\r'), &body[nl + 1..]),
        None => (body.trim_end_matches('\r'), ""),
    };
    if let Some(rem) = match_header_prefix(first_line, ASPECT_RATIO_HEADERS) {
        let token = rem.split_whitespace().next().unwrap_or("");
        let ratio = crate::rewrite_native::normalize_recommended_aspect_ratio(token);
        return (ratio, rest.trim_start_matches(['\r', '\n']).to_owned());
    }
    (None, raw.to_owned())
}

/// Matches an accidental or protocol section header at the start of `line` (case-insensitive),
/// returning the remaining text after the header on the same line.
fn match_header_prefix<'a>(line: &'a str, headers: &[&str]) -> Option<&'a str> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Markdown heading (`#`, `##`, `###`, ...)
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

    // 2. Bold prefix (`**Prompt:** ...`, `**Prompt**: ...`, or standalone `**Prompt**`)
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

    // 3. Plain label (`POSITIVE:`, `Prompt:`, `Negative prompt: ...`) — requires `:`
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

const FIBO_TOP_KEYS: &[&str] = &[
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

struct JsonKeySpec {
    order: &'static [&'static str],
    drop: &'static [&'static str],
    children: &'static [(&'static str, &'static JsonKeySpec)],
}

const IDEOGRAM_ELEM_SPEC: JsonKeySpec = JsonKeySpec {
    order: &["type", "text", "desc", "color_palette"],
    drop: &["bbox"],
    children: &[],
};
const IDEOGRAM_COMP_SPEC: JsonKeySpec = JsonKeySpec {
    order: &["background", "elements"],
    drop: &[],
    children: &[("elements", &IDEOGRAM_ELEM_SPEC)],
};
const IDEOGRAM_T2I_SPEC: JsonKeySpec = JsonKeySpec {
    order: &[
        "high_level_description",
        "style_description",
        "compositional_deconstruction",
    ],
    drop: &["aspect_ratio"],
    children: &[("compositional_deconstruction", &IDEOGRAM_COMP_SPEC)],
};
const IDEOGRAM_EDIT_ENTRY_SPEC: JsonKeySpec = JsonKeySpec {
    order: &["type", "desc"],
    drop: &["bbox"],
    children: &[],
};
const IDEOGRAM_EDIT_SPEC: JsonKeySpec = JsonKeySpec {
    order: &[
        "high_level_instruction",
        "content_change_instructions",
        "content_that_stay_the_same",
        "style_change_instructions",
        "style_that_stay_the_same",
    ],
    drop: &["target_canvas", "aspect_ratio"],
    children: &[
        ("content_change_instructions", &IDEOGRAM_EDIT_ENTRY_SPEC),
        ("content_that_stay_the_same", &IDEOGRAM_EDIT_ENTRY_SPEC),
        ("style_change_instructions", &IDEOGRAM_EDIT_ENTRY_SPEC),
        ("style_that_stay_the_same", &IDEOGRAM_EDIT_ENTRY_SPEC),
    ],
};
const FIBO_T2I_SPEC: JsonKeySpec = JsonKeySpec {
    order: FIBO_TOP_KEYS,
    drop: &["edit_instruction"],
    children: &[],
};
const FIBO_EDIT_SPEC: JsonKeySpec = JsonKeySpec {
    order: FIBO_TOP_KEYS,
    drop: &[],
    children: &[],
};

struct OrderedJson<'a>(&'a serde_json::Value, &'static JsonKeySpec);

impl Serialize for OrderedJson<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self.0 {
            serde_json::Value::Object(map) => {
                let mut m = serializer.serialize_map(None)?;
                let mut emit = |k: &str, val: &serde_json::Value| -> Result<(), S::Error> {
                    if self.1.drop.iter().any(|&d| d == k) {
                        return Ok(());
                    }
                    match self.1.children.iter().find(|&&(ck, _)| ck == k) {
                        Some(&(_, child)) => m.serialize_entry(k, &OrderedJson(val, child)),
                        None => m.serialize_entry(k, val),
                    }
                };
                for &k in self.1.order {
                    if let Some(val) = map.get(k) {
                        emit(k, val)?;
                    }
                }
                for (k, val) in map {
                    if !self.1.order.iter().any(|&o| o == k.as_str()) {
                        emit(k, val)?;
                    }
                }
                m.end()
            }
            serde_json::Value::Array(items) => {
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

fn non_empty_str(val: Option<&serde_json::Value>) -> Option<String> {
    val.and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Emits a validated JSON object compactly, preserving Ideogram 4.6 (T2I or `instruction_caption`
/// edit) or Fibo 2.0 (T2I or `edit_instruction` edit) canonical key order while dropping
/// Ideogram-forbidden `aspect_ratio`, `target_canvas`, and element `bbox` fields.
fn compact_canonical_json_object(
    mut map: serde_json::Map<String, serde_json::Value>,
    profile_id: Option<&str>,
) -> String {
    if let Some(ic_val) = map.get("instruction_caption").filter(|v| v.is_object()) {
        let inner =
            serde_json::to_string(&OrderedJson(ic_val, &IDEOGRAM_EDIT_SPEC)).unwrap_or_default();
        return format!("{{\"instruction_caption\":{inner}}}");
    }
    if profile_id == Some("ideogram-4-6-edit") && map.contains_key("high_level_instruction") {
        let wrapped = serde_json::Value::Object(map);
        let inner =
            serde_json::to_string(&OrderedJson(&wrapped, &IDEOGRAM_EDIT_SPEC)).unwrap_or_default();
        return format!("{{\"instruction_caption\":{inner}}}");
    }

    if profile_id == Some("ideogram-4-6")
        || map.contains_key("high_level_description")
        || map.contains_key("compositional_deconstruction")
    {
        let val = serde_json::Value::Object(map);
        return serde_json::to_string(&OrderedJson(&val, &IDEOGRAM_T2I_SPEC)).unwrap_or_default();
    }

    if matches!(profile_id, Some("fibo-2" | "fibo-2-edit")) || map.contains_key("short_description")
    {
        if profile_id == Some("fibo-2-edit") && non_empty_str(map.get("edit_instruction")).is_none()
        {
            let fallback = non_empty_str(map.remove("reworded_prompt").as_ref())
                .or_else(|| non_empty_str(map.get("short_description")))
                .or_else(|| non_empty_str(map.get("background_setting")))
                .or_else(|| {
                    non_empty_str(
                        map.get("objects")
                            .and_then(serde_json::Value::as_array)
                            .and_then(|arr| arr.first())
                            .and_then(|obj| obj.get("description")),
                    )
                });
            let Some(inst) = fallback else {
                // Never emit a valid JSON object lacking `edit_instruction` on `fibo-2-edit`,
                // which `fibo2_app.rs` would reject as a config error.
                return String::new();
            };
            map.insert("edit_instruction".into(), serde_json::Value::String(inst));
        }
        let spec = if profile_id == Some("fibo-2") {
            &FIBO_T2I_SPEC
        } else {
            &FIBO_EDIT_SPEC
        };
        let val = serde_json::Value::Object(map);
        return serde_json::to_string(&OrderedJson(&val, spec)).unwrap_or_default();
    }

    serde_json::to_string(&map).unwrap_or_default()
}

/// Repairs a JSON object candidate that failed `serde_json::from_str` solely because 1-2
/// closing delimiters (`]` / `}`) were omitted at EOF after a clean token (e.g. an Ideogram 4.6
/// response ending `"}]}` instead of `"}]}}`). Returns `None` on mid-string truncation,
/// mismatched delimiters, incomplete trailing opener/separator, depth > 2, or anything that still
/// fails strict `serde_json::Value::Object` parsing.
fn try_repair_unclosed_json_object(
    candidate: &str,
) -> Option<serde_json::Map<String, serde_json::Value>> {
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
    match serde_json::from_str::<serde_json::Value>(&repaired) {
        Ok(serde_json::Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn parse_json_object(s: &str) -> Option<serde_json::Map<String, serde_json::Value>> {
    match serde_json::from_str::<serde_json::Value>(s) {
        Ok(serde_json::Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn try_compact_json_prompt(
    text: &str,
    profile_id: Option<&str>,
    allow_extract: bool,
) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.starts_with('{')
        && let Some(map) =
            parse_json_object(trimmed).or_else(|| try_repair_unclosed_json_object(trimmed))
    {
        return Some(compact_canonical_json_object(map, profile_id));
    }
    if allow_extract && let Some(start) = trimmed.find('{') {
        if let Some(end) = trimmed.rfind('}')
            && start < end
            && let Some(map) = parse_json_object(&trimmed[start..=end])
        {
            return Some(compact_canonical_json_object(map, profile_id));
        }
        if start > 0 {
            let tail = trimmed[start..].trim_end();
            let tail = tail.strip_suffix("```").map_or(tail, str::trim_end);
            if let Some(map) = try_repair_unclosed_json_object(tail) {
                return Some(compact_canonical_json_object(map, profile_id));
            }
        }
    }
    None
}

fn profile_expects_json(profile_id: Option<&str>) -> bool {
    matches!(
        profile_id,
        Some("ideogram-4-6" | "ideogram-4-6-edit" | "fibo-2" | "fibo-2-edit")
    )
}

fn profile_is_single_block_tags(profile_id: Option<&str>) -> bool {
    matches!(
        profile_id,
        Some("dialect-pony" | "dialect-illustrious" | "dialect-noobai" | "sdxl" | "anima")
    )
}

/// Clips a single-block prompt (`NEGATIVE:` exclusions or tag-dialect / compact SDXL positive
/// lines) at the first blank line or markdown heading (`# ...`) after non-empty content,
/// stripping post-EOS chat or markdown drift while keeping the clean tag line intact.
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

/// Strips outer matching `"` or `'` quotes only when they wrap the entire text cleanly
/// (preserving internal quoted typography such as `"OPEN" ... "CLOSED"`).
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
            // Strip only the matched header prefix from the first line while keeping the rest.
            let offset = first_line.len() - rem.len();
            text = &trimmed[offset..];
            continue;
        }
        return trimmed;
    }
}

fn clean_section_output_with_profile(
    raw: &str,
    headers: &[&str],
    profile_id: Option<&str>,
) -> String {
    let no_think = crate::vlm::strip_think_blocks(raw);
    let allow_extract = profile_expects_json(profile_id);
    let mut current = no_think.as_str().trim();
    for _ in 0..4 {
        let unfenced = strip_surrounding_fences(current);
        if unfenced.starts_with('{') {
            return try_compact_json_prompt(unfenced, profile_id, allow_extract)
                .unwrap_or_else(|| unfenced.to_owned());
        }
        let next = strip_outer_quotes(strip_leading_headers(unfenced, headers));
        if next == current {
            break;
        }
        current = next;
    }

    if allow_extract && let Some(compact) = try_compact_json_prompt(current, profile_id, true) {
        return compact;
    }

    let cleaned = current.trim();
    if profile_is_single_block_tags(profile_id) {
        clip_at_blank_or_heading(cleaned)
    } else {
        cleaned.to_owned()
    }
}

/// Sanitizes raw VLM prompt output: strips `<think>...</think>`, surrounding code fences, outer
/// quotes, and accidental markdown/label headers (`**Prompt:**`, `**Positive Prompt:**`,
/// `**Rewritten Prompt:**`, `### Prompt`, `Prompt:`, `Positive:`), while validating and
/// canonically compacting structured JSON outputs without running prose strippers on them.
pub(crate) fn clean_prompt_output(raw: &str) -> String {
    clean_section_output_with_profile(raw, POSITIVE_HEADERS, None)
}

fn is_none_placeholder(text: &str) -> bool {
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "" | "none" | "none." | "n/a" | "n/a." | "(none)" | "null"
    )
}

/// Convenience test wrapper over [`parse_split_output_for_profile`] with `profile_id = None`.
#[cfg(test)]
pub(crate) fn parse_split_output(raw: &str, supports_negative: bool) -> (String, Option<String>) {
    parse_split_output_for_profile(raw, supports_negative, None)
}

/// Parses and sanitizes raw VLM rewrite output into `(positive_prompt, optional_negative_prompt)`.
///
/// When `supports_negative == true`, splits cleanly on `NEGATIVE:` (and resilient variants such as
/// `**Negative Prompt:**`, `Negative prompt:`, `### Negative`). When `profile_id` expects
/// structured JSON (`ideogram-4-6`, `ideogram-4-6-edit`, `fibo-2`, `fibo-2-edit`), also rescues
/// JSON payloads wrapped in accidental conversational preambles or trailing commentary.
pub(crate) fn parse_split_output_for_profile(
    raw: &str,
    supports_negative: bool,
    profile_id: Option<&str>,
) -> (String, Option<String>) {
    if !supports_negative {
        return (
            clean_section_output_with_profile(raw, POSITIVE_HEADERS, profile_id),
            None,
        );
    }
    let no_think = crate::vlm::strip_think_blocks(raw);
    let trimmed = no_think.trim();
    // Only strip an outer fence around the whole response when the whole response ends with ```,
    // so a fence wrapping only the positive section stays balanced for section cleaning.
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
            clean_section_output_with_profile(stripped, POSITIVE_HEADERS, profile_id),
            None,
        );
    };
    let pos =
        clean_section_output_with_profile(&stripped[..split_at], POSITIVE_HEADERS, profile_id);
    let neg_raw = match neg_parts {
        Some((head, tail)) if head.is_empty() => tail.to_owned(),
        Some((head, tail)) if tail.is_empty() => head,
        Some((head, tail)) => format!("{head}\n{tail}"),
        None => String::new(),
    };
    let neg_clean = clip_at_blank_or_heading(&clean_section_output_with_profile(
        &neg_raw,
        NEGATIVE_HEADERS,
        None,
    ));
    let neg = (!is_none_placeholder(&neg_clean)).then_some(neg_clean);
    (pos, neg)
}

/// One incremental chunk emitted by [`SplitStreamParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StreamChunk {
    Positive(String),
    Negative(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitPhase {
    LeadingHeader,
    Positive,
    Negative,
}

/// Streaming parser for `POST /v1/projects/{id}/rewrite` that strips leading `POSITIVE:` /
/// `**Prompt:**` / `### Prompt` headers live and splits positive vs. negative chunks on
/// `NEGATIVE:` / `**Negative Prompt:**` line boundaries when `supports_negative` is true.
#[derive(Clone, Debug)]
pub(crate) struct SplitStreamParser {
    supports_negative: bool,
    phase: SplitPhase,
    pending: String,
    at_line_start: bool,
    emitted_positive: bool,
    emitted_negative: bool,
    held_newlines: String,
}

impl SplitStreamParser {
    pub(crate) fn new(supports_negative: bool) -> Self {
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

    pub(crate) fn push(&mut self, delta: &str) -> Vec<StreamChunk> {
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

                        // No newline yet: hold an in-progress `ASPECT_RATIO: ...` line until `\n`
                        // so the ratio token never flickers into the prompt textarea while streaming.
                        let trimmed = self.pending.trim_start();
                        if match_header_prefix(trimmed, ASPECT_RATIO_HEADERS).is_some()
                            && trimmed.len() <= 48
                        {
                            break;
                        }
                        // Check for complete inline header (e.g. `POSITIVE:` or `**Prompt:** `)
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

                        // At the start of a line: buffer until newline or header resolution.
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
                            // Stay at_line_start for next line.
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

    pub(crate) fn finish(&mut self) -> Vec<StreamChunk> {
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

/// Builds `(system_prompt, user_prompt)` for per-asset VLM auto-captioning (`#4408` Phase 3, `se-066` style).
pub(crate) fn caption_prompts(name: &str, asset_type: Option<&str>) -> (String, String) {
    let focus = match asset_type
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("character") => {
            "Focus on the character's physical appearance, hair, face, build, clothing, colors, accessories, and distinctive visual traits. Ignore any plain or studio background."
        }
        Some("prop") => {
            "Focus on the object's shape, materials, colors, surface wear/finish, markings, and distinctive physical details. Ignore any plain or studio background."
        }
        Some("environment") => {
            "Focus on the setting, architecture or landscape, lighting, atmosphere, color palette, and key spatial landmarks."
        }
        _ => {
            "Focus on the main visual subject's appearance, clothing or materials, colors, and distinctive visual traits."
        }
    };
    let system = format!(
        "You write concise, factual visual reference descriptions for generative AI asset libraries.\n\
         Write 1 to 2 concise sentences (under 45 words) describing the visual subject clearly and objectively.\n\
         {focus}\n\
         Do not start with 'This image shows' or 'The image depicts'. Output ONLY the plain description text with no quotes, no bullet points, and no markdown."
    );
    let user = format!("Describe the visual asset `{name}` concisely in 1-2 sentences.");
    (system, user)
}

/// Cleans a raw VLM caption into a single tidy description string suitable for asset storage.
pub(crate) fn clean_caption(raw: &str) -> String {
    let stripped = crate::vlm::strip_think_blocks(raw);
    let trimmed = stripped
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim();
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_selection_covers_all_sdxl_dialects_via_explicit_tags() {
        // Explicit `dialect:*` / `dialect-*` tags select SDXL dialects without slug heuristics (xs-251).
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect-pony".into()], false).id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect:pony".into()], false).id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect-illustrious".into()], false).id,
            "dialect-illustrious"
        );
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect:noobai".into()], false).id,
            "dialect-noobai"
        );
        // Untagged checkpoints resolve to base SDXL (no fragile slug guessing).
        assert_eq!(
            profile_for("sdxl/image", Some("juggernaut-xl-v9"), &[], false).id,
            "sdxl"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("pony-diffusion-v6-xl"), &[], false).id,
            "sdxl"
        );
    }

    #[test]
    fn profile_selection_reads_updated_manifest_prompting_with_sampling_settings() {
        let doc = serde_json::json!({
            "format": "cozy.package/1",
            "package": "_/custom-model",
            "release": "0.1.0",
            "family": "flux2",
            "functions": [{
                "name": "generate",
                "fields": [],
                "prompting": "image"
            }],
            "prompting": {
                "image": {
                    "default": {
                        "id": "custom-model",
                        "label": "Custom Model",
                        "dialect": "natural",
                        "rules": "PATCHED MANIFEST RULE v2",
                        "edit_rules": "PATCHED EDIT RULE v2",
                        "output": "text",
                        "rewriter": {
                            "temperature": 0.42,
                            "max_tokens": 900,
                            "top_p": 0.85,
                            "top_k": 32,
                            "thinking": true
                        }
                    }
                }
            }
        });
        let iface = ::api::interface::Interface::parse(&doc).unwrap();
        let prof = profile_for_manifest(Some(&iface), "_/custom-model/generate", &[], false);
        assert_eq!(prof.id, "custom-model");
        assert_eq!(prof.rules, "PATCHED MANIFEST RULE v2");
        assert_eq!(prof.top_p, Some(0.85));
        assert_eq!(prof.top_k, Some(32));
        assert_eq!(prof.thinking, Some(true));
        assert_eq!(prof.max_tokens, 900);

        let edit_prof = profile_for_manifest(Some(&iface), "_/custom-model/generate", &[], true);
        assert_eq!(edit_prof.rules, "PATCHED EDIT RULE v2");
        assert!(edit_prof.edit_mode);
    }

    #[test]
    fn profile_selection_covers_all_11_production_tensorhub_sdxl_checkpoints() {
        let cases: &[(&str, &[&str], &str)] = &[
            // Pony dialect (2)
            (
                "purplesmartai/pony-diffusion-v6-xl",
                &[
                    "anime",
                    "base-model",
                    "dialect-pony",
                    "my-little-pony",
                    "nsfw",
                    "pony",
                    "sdxl",
                    "western-art",
                ],
                "dialect-pony",
            ),
            (
                "cyberdelia/cyberrealistic-pony",
                &[
                    "base-model",
                    "cute",
                    "dialect-pony",
                    "man",
                    "nsfw",
                    "photoreal",
                    "pony",
                    "pony-xl",
                    "realism",
                    "realistic",
                    "sdxl",
                    "women",
                ],
                "dialect-pony",
            ),
            // Illustrious dialect (4)
            (
                "wai0731/wai-illustrious-sdxl",
                &[
                    "anime",
                    "base-model",
                    "dialect-illustrious",
                    "illustrious",
                    "nsfw",
                    "sdxl",
                ],
                "dialect-illustrious",
            ),
            (
                "ikena/hassaku-xl-illustrious",
                &[
                    "anime",
                    "base-model",
                    "characters",
                    "dialect-illustrious",
                    "illustrious",
                    "nsfw",
                    "sdxl",
                ],
                "dialect-illustrious",
            ),
            (
                "stable-yogi/realism-illustrious",
                &[
                    "anime",
                    "base-model",
                    "girls",
                    "illustrious",
                    "illustriousxl",
                    "male",
                    "nsfw",
                    "photoreal",
                    "photorealistic",
                    "realism",
                    "realistic",
                    "sdxl",
                    "woman",
                ],
                "dialect-illustrious",
            ),
            (
                "crody/nova-anime-xl",
                &[
                    "2d",
                    "anime",
                    "base-model",
                    "colorful",
                    "dialect-illustrious",
                    "digital-art",
                    "fantasy",
                    "illustration",
                    "illustrious",
                    "landscape",
                    "model",
                    "nsfw",
                    "sdxl",
                ],
                "dialect-illustrious",
            ),
            // NoobAI dialect (1)
            (
                "l-a-x/noobai-xl",
                &[
                    "anime",
                    "base-model",
                    "based",
                    "noobai",
                    "nsfw",
                    "sdxl",
                    "styles",
                ],
                "dialect-noobai",
            ),
            // Photoreal / general SDXL (4)
            (
                "kandooai/juggernaut-xl",
                &[
                    "base-model",
                    "characters",
                    "cinematic",
                    "nsfw",
                    "photo",
                    "photoreal",
                    "photorealistic",
                    "sdxl",
                ],
                "sdxl",
            ),
            (
                "sg-161222/realvisxl",
                &[
                    "base-model",
                    "man",
                    "nsfw",
                    "photoreal",
                    "photorealistic",
                    "realism",
                    "realistic",
                    "sdxl",
                    "semi-realistic",
                    "sfw",
                    "woman",
                ],
                "sdxl",
            ),
            (
                "epinikion/epicrealism-xl",
                &[
                    "base-model",
                    "nsfw",
                    "photo",
                    "photography",
                    "photoreal",
                    "photorealism",
                    "realism",
                    "realistic",
                    "sdxl",
                    "woman",
                ],
                "sdxl",
            ),
            (
                "cyberdelia/cyberrealistic-xl",
                &[
                    "base-model",
                    "girls",
                    "lora",
                    "man",
                    "nsfw",
                    "photoreal",
                    "photorealisic",
                    "photorealistic",
                    "realism",
                    "realistic",
                    "sdxl",
                    "woman",
                ],
                "sdxl",
            ),
        ];

        assert_eq!(cases.len(), 11);
        for &(slug, raw_tags, expected) in cases {
            let tags: Vec<String> = raw_tags.iter().map(|t| (*t).to_owned()).collect();
            let pinned = format!("{slug}@0.1.0");

            // Explicit `dialect-*` / TensorHub tags drive dialect selection (xs-251).
            assert_eq!(
                profile_for("sdxl/image", None, &tags, false).id,
                expected,
                "TensorHub tags mismatch for {slug}"
            );
            assert_eq!(
                profile_for("sdxl/image", Some(&pinned), &tags, false).id,
                expected,
                "combined slug+tags mismatch for {slug}"
            );
        }
    }

    #[test]
    fn profile_selection_respects_explicit_dialect_tag_precedence_and_avoids_false_positives() {
        // Explicit `dialect-*` tags drive SDXL dialect selection with zero slug heuristics.
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("studio/pony-merge-v2"),
                &["dialect-illustrious".into()],
                false
            )
            .id,
            "dialect-illustrious"
        );
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("crody/nova-anime-xl"),
                &["dialect-pony".into()],
                false
            )
            .id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("stable-yogi/realism-illustrious"),
                &["illustrious".into(), "dialect-noobai".into()],
                false
            )
            .id,
            "dialect-noobai"
        );
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("studio/ponytail-portrait-xl"),
                &["ponytail".into(), "sdxl".into()],
                false
            )
            .id,
            "sdxl"
        );
    }

    #[test]
    fn profile_selection_covers_qwen_minimax_ideogram_moss_fibo_video_and_fallback() {
        // Qwen-Image 2.1 Reference vs Edit
        let qwen_ref = profile_for("qwen-image-2/image", None, &[], false);
        assert_eq!(qwen_ref.id, "qwen-image-2");
        assert!(!qwen_ref.edit_mode);
        let qwen_edit = profile_for("qwen-image-2/image", None, &[], true);
        assert_eq!(qwen_edit.id, "qwen-image-2-edit");
        assert!(qwen_edit.edit_mode);

        // MiniMax-H3 Video Generate vs Edit/Retake
        assert_eq!(
            profile_for("minimax-h3/generate", None, &[], false).id,
            "minimax-h3"
        );
        assert_eq!(
            profile_for("minimax-h3/edit", None, &[], false).id,
            "minimax-h3-edit"
        );
        assert_eq!(
            profile_for("minimax-h3/retake", None, &[], false).id,
            "minimax-h3-edit"
        );
        assert_eq!(
            profile_for("minimax-h3/generate", None, &[], true).id,
            "minimax-h3-edit"
        );

        // MiniMax-H3-Image T2I vs Edit
        assert_eq!(
            profile_for("minimax-h3-image/generate", None, &[], false).id,
            "minimax-h3-image"
        );
        assert_eq!(
            profile_for("minimax-h3-image/generate", None, &[], true).id,
            "minimax-h3-image-edit"
        );

        // P-H3-Image (P-Image-OSS) T2I vs Edit
        let ph3_t2i = profile_for("p-h3-image/generate", None, &[], false);
        assert_eq!(ph3_t2i.id, "p-h3-image");
        assert!(!ph3_t2i.edit_mode);
        assert!(ph3_t2i.rules.contains("Say what the image is"));
        assert!(ph3_t2i.rules.contains("no other text"));
        assert!(ph3_t2i.rules.contains("Leave out hype words"));
        let ph3_edit = profile_for("p-h3-image/generate", None, &[], true);
        assert_eq!(ph3_edit.id, "p-h3-image-edit");
        assert!(ph3_edit.edit_mode);
        assert!(ph3_edit.rules.contains("Edit <Picture 1>."));
        assert!(ph3_edit.rules.contains("exactly as it is."));

        // Other tool profiles
        assert_eq!(
            profile_for("_/ideogram-4-6/image@0.1.0", None, &[], false).id,
            "ideogram-4-6"
        );
        assert_eq!(
            profile_for("moss-image/image", None, &[], false).id,
            "moss-image"
        );
        assert_eq!(profile_for("fibo-2/image", None, &[], false).id, "fibo-2");
        assert_eq!(
            profile_for("hy-nomas/generate", None, &[], false).id,
            "hy-nomas"
        );
        assert_eq!(
            profile_for("ltx-2.5/generate", None, &[], false).id,
            "ltx-2.5"
        );
        assert_eq!(
            profile_for("kandinsky-6/generate", None, &[], false).id,
            "kandinsky-6"
        );
        assert_eq!(profile_for("flux-2/image", None, &[], false).id, "flux-2");
        assert_eq!(
            profile_for("unknown-tool/run", None, &[], false).id,
            "flux-2"
        );
        assert_eq!(
            profile_for("unknown-tool/run", None, &[], true).id,
            "flux-2-edit"
        );
    }

    #[test]
    fn caption_helpers_tailor_by_asset_type_and_strip_think_and_quotes() {
        let (char_sys, char_user) = caption_prompts("mara", Some("character"));
        assert!(char_sys.contains("clothing"));
        assert!(char_user.contains("mara"));

        let (env_sys, _) = caption_prompts("harbor", Some("environment"));
        assert!(env_sys.contains("architecture or landscape"));

        assert_eq!(
            clean_caption(
                "<think>inspecting</think>\n\"  A weathered brass compass\nwith a cracked glass face. \""
            ),
            "A weathered brass compass with a cracked glass face."
        );
    }

    #[test]
    fn model_key_strips_scopes_releases_and_ignores_auxiliary_slots() {
        assert_eq!(model_key("sdxl/image", None), "sdxl/image");
        assert_eq!(model_key("_/sdxl/image@0.2.0", None), "sdxl/image");
        assert_eq!(
            model_key("local/flux.3-klein/image@1.0.0", None),
            "flux.3-klein/image"
        );
        assert_eq!(model_key("qwen-image-2/image@0.17.0", None), "qwen-image-2/image");

        let pony = serde_json::json!({
            "lora": { "ref": "author/style-lora@0.1.0" },
            "vae": { "ref": "author/sdxl-vae@0.1.0" },
            "mmproj": { "ref": "author/mmproj@0.1.0" },
            "model": { "ref": "purplesmartai/pony-diffusion-v6-xl@0.1.0" }
        });
        assert_eq!(
            model_key("_/sdxl/image@0.4.0", Some(&pony)),
            "sdxl/image@purplesmartai/pony-diffusion-v6-xl"
        );

        let child_slot = serde_json::json!({
            "generate.models.checkpoint": { "ref": "crody/nova-anime-xl@0.2.0" }
        });
        assert_eq!(
            model_key("sdxl/image", Some(&child_slot)),
            "sdxl/image@crody/nova-anime-xl"
        );

        let aux_only = serde_json::json!({
            "vae": { "ref": "author/vae@0.1.0" },
            "lora": { "ref": "author/lora@0.1.0" },
            "controlnet": { "ref": "author/cn@0.1.0" },
            "text_encoder": { "ref": "author/te@0.1.0" },
            "clip": { "ref": "author/clip@0.1.0" },
            "mmproj": { "ref": "author/mmproj@0.1.0" }
        });
        assert_eq!(model_key("sdxl/image", Some(&aux_only)), "sdxl/image");
        assert_eq!(model_key("", Some(&pony)), "");

        // Single-slot object with extra metadata keys always prefers `ref` directly.
        let single_slot_with_extras = serde_json::json!({
            "label": "Wrong Label",
            "ref": "cyberdelia/cyberrealistic-pony@0.1.0"
        });
        assert_eq!(
            primary_model_ref(Some(&single_slot_with_extras)).as_deref(),
            Some("cyberdelia/cyberrealistic-pony@0.1.0")
        );
    }

    #[test]
    fn supports_negative_fallback_and_max_tokens_match_cfg_models() {
        assert!(supports_negative_fallback("sdxl/image"));
        assert!(supports_negative_fallback("_/sdxl/generate@0.2.0"));
        assert!(supports_negative_fallback("anima/image"));
        assert!(supports_negative_fallback("moss-image/image"));
        assert!(!supports_negative_fallback("fibo-2/generate"));
        assert!(supports_negative_fallback("flux.3-klein/generate"));
        assert!(supports_negative_fallback("flux-3-klein/generate"));
        assert!(!supports_negative_fallback("fibo-2/image"));
        assert!(!supports_negative_fallback("flux.3-klein/image"));
        assert!(!supports_negative_fallback("flux-3-klein/image"));
        assert!(!supports_negative_fallback("flux-2/image"));
        assert!(!supports_negative_fallback("qwen-image-2/image"));
        assert!(!supports_negative_fallback("ideogram-4-6/image"));
        assert!(!supports_negative_fallback("minimax-h3/generate"));

        let sdxl = profile_for("sdxl/image", None, &[], false);
        assert!(!thinking_enabled_for(&sdxl));
        assert_eq!(max_tokens_for(&sdxl, false), sdxl.max_tokens);
        assert_eq!(max_tokens_for(&sdxl, true), sdxl.max_tokens + 128);

        // Owner decision (2026-12-18): Qwen-4 prompt enhancement defaults to `thinking=false`
        // (`max_tokens=1024`) for ~2.6s latency without quality loss. Explicit opt-in
        // (`thinking: Some(true)`) still engages the 4096 runaway-safety ceiling.
        let h3_img = profile_for("minimax-h3-image/generate", None, &[], true);
        assert!(!thinking_enabled_for(&h3_img));
        assert_eq!(max_tokens_for(&h3_img, false), h3_img.max_tokens);

        let mut unset_thinking = sdxl.clone();
        unset_thinking.thinking = None;
        assert!(!thinking_enabled_for(&unset_thinking));
        assert_eq!(max_tokens_for(&unset_thinking, false), unset_thinking.max_tokens);

        let mut explicit_thinking = h3_img.clone();
        explicit_thinking.thinking = Some(true);
        assert!(thinking_enabled_for(&explicit_thinking));
        assert_eq!(
            max_tokens_for(&explicit_thinking, false),
            THINKING_MAX_TOKENS_FLOOR
        );
    }

    #[test]
    fn multi_ref_same_subject_grouping_and_thinking_guidance_avoid_subject_splitting() {
        let same_person_mentions: Vec<RewriteMention> = (1..=5)
            .map(|n| RewriteMention {
                key: format!("hero.{n}"),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: None,
            })
            .collect();
        let req = RewriteRequest {
            tool: "minimax-h3-image/generate".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "Show <hero.1> <hero.2> <hero.3> <hero.4> <hero.5> on a beach wearing the patterned bikini top from <hero.5>.".into(),
            mentions: same_person_mentions,
            image_slots: BTreeMap::new(),
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
            suggest_aspect_ratio: false,
        };
        let (sys, user, prof) = build_messages(&req);
        assert_eq!(prof.id, "minimax-h3-image-edit");
        // Owner decision (2026-12-18): Qwen-4 prompt enhancement defaults to `thinking=false`.
        assert!(!thinking_enabled_for(&prof));
        assert!(
            !sys.contains("The images are attached independently"),
            "must not bias VLM to split one subject across independent images: {sys}"
        );
        assert!(
            !sys.contains("or an explicitly requested outfit/style from a different source picture"),
            "minimax-h3-image edit rules must not trap same-person outfit photos into <Subject 2>: {sys}"
        );
        assert!(
            sys.contains(
                "- Same-subject group: <Picture 1>, <Picture 2>, <Picture 3>, <Picture 4>, and <Picture 5> are views of the SAME character/subject"
            ),
            "expected shared base-name same-subject annotation: {sys}"
        );
        assert!(
            !sys.contains("hero"),
            "raw project asset names must not leak into system prompt: {sys}"
        );
        assert!(
            sys.contains("DEFAULT to treating multiple photos of that person as views of ONE single subject"),
            "expected strengthened multi-ref same-subject rule: {sys}"
        );
        assert!(
            !sys.contains("Keep your internal thinking brief and focused"),
            "non-thinking default must omit internal thinking guidance: {sys}"
        );
        // Owner decision (2026-12-18, cl-1409): Layer-1 user draft translates mentions uniformly
        // to `Image 1..N`, while the system prompt maps them to the target model's `<Picture N>`.
        assert!(user.contains("Image 5"));
        assert!(sys.contains("- <Picture 5> (kind=image, role=reference, input=Image 5"));

        // Distinct character boxes must NOT be merged into a Same-subject group.
        let distinct_req = RewriteRequest {
            prompt: "<alice> and <bob> talking at a cafe.".into(),
            mentions: vec![
                RewriteMention {
                    key: "alice".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: None,
                },
                RewriteMention {
                    key: "bob".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: None,
                },
            ],
            ..req
        };
        let (sys_distinct, _, _) = build_messages(&distinct_req);
        assert!(!sys_distinct.contains("Same-subject group:"));

        // Non-thinking booru profiles omit the internal thinking guidance.
        let sdxl_req = RewriteRequest {
            tool: "sdxl/image".into(),
            model: None,
            model_tags: vec!["dialect-pony".into()],
            expert: None,
            field: "instructions".into(),
            prompt: "A red fox in winter snow.".into(),
            mentions: vec![],
            image_slots: BTreeMap::new(),
            mode: RewriteMode::Auto,
            aspect_ratio: None,
            supports_negative: true,
            suggest_aspect_ratio: false,
        };
        let (sys_sdxl, _, prof_sdxl) = build_messages(&sdxl_req);
        assert!(!thinking_enabled_for(&prof_sdxl));
        assert!(!sys_sdxl.contains("Keep your internal thinking brief and focused"));
    }

    #[test]
    fn clean_prompt_output_strips_think_fences_quotes_and_markdown_headers() {
        assert_eq!(
            clean_prompt_output("<think>reasoning</think>\n**Prompt:** A red fox in snow."),
            "A red fox in snow."
        );
        assert_eq!(
            clean_prompt_output("**Positive Prompt:**\nA sunlit harbor at dawn."),
            "A sunlit harbor at dawn."
        );
        assert_eq!(
            clean_prompt_output("**Rewritten Prompt**: \"A calm coastal village\""),
            "A calm coastal village"
        );
        assert_eq!(
            clean_prompt_output("### Prompt\n```text\nPrompt: Golden hour cliffs\n```"),
            "Golden hour cliffs"
        );
        assert_eq!(
            clean_prompt_output("Positive: score_9, 1girl, night sky"),
            "score_9, 1girl, night sky"
        );
        // Normal prose starting with "Positive" or containing multiple quoted signs stays intact.
        assert_eq!(
            clean_prompt_output("Positive energy radiates across the stage."),
            "Positive energy radiates across the stage."
        );
        assert_eq!(
            clean_prompt_output("\"OPEN\" on the left neon sign and \"CAFE\" on the right"),
            "\"OPEN\" on the left neon sign and \"CAFE\" on the right"
        );
    }

    #[test]
    fn parse_split_output_handles_strict_and_resilient_headers_and_checks_positive_mentions() {
        let strict = "POSITIVE:\nscore_9, <hero>, neon alley, sharp focus\nNEGATIVE:\nscore_4, blurry, rain, watermark";
        let (pos, neg) = parse_split_output(strict, true);
        assert_eq!(pos, "score_9, <hero>, neon alley, sharp focus");
        assert_eq!(neg.as_deref(), Some("score_4, blurry, rain, watermark"));
        assert!(lost_labels(&["<hero>".to_owned()], &pos).is_empty());

        let resilient = "<think>ok</think>\n```markdown\n**Positive Prompt:**\n<edit:hero> wearing crimson coat\n\n**Negative Prompt:** blurry, deformed hands\n```";
        let (pos2, neg2) = parse_split_output(resilient, true);
        assert_eq!(pos2, "<edit:hero> wearing crimson coat");
        assert_eq!(neg2.as_deref(), Some("blurry, deformed hands"));

        // Mention placed only in NEGATIVE must be flagged missing when verifying positive only.
        let bad_split = "POSITIVE:\nA portrait in moonlight\nNEGATIVE:\n<hero>, blurry";
        let (pos3, neg3) = parse_split_output(bad_split, true);
        assert_eq!(pos3, "A portrait in moonlight");
        assert_eq!(neg3.as_deref(), Some("<hero>, blurry"));
        assert_eq!(lost_labels(&["<hero>".to_owned()], &pos3), vec!["<hero>".to_owned()]);

        // When supports_negative is false, never split on a negative header.
        let (pos_single, neg_single) = parse_split_output("**Prompt:** A lone lighthouse", false);
        assert_eq!(pos_single, "A lone lighthouse");
        assert_eq!(neg_single, None);

        // "None" negative placeholder collapses to None.
        let (pos_none, neg_none) = parse_split_output("POSITIVE:\nA crisp mountain\nNEGATIVE:\nNone", true);
        assert_eq!(pos_none, "A crisp mountain");
        assert_eq!(neg_none, None);
    }

    #[test]
    fn split_stream_parser_streams_positive_then_negative_across_arbitrary_chunk_boundaries() {
        let samples: &[(&str, bool, &str, &str)] = &[
            (
                "POSITIVE:\nscore_9, <hero>, moonlit forest\nNEGATIVE:\nscore_4, blurry, watermark",
                true,
                "score_9, <hero>, moonlit forest",
                "score_4, blurry, watermark",
            ),
            (
                "```text\n**Positive Prompt:**\nA red fox\nNight falls\n**Negative Prompt:** blurry, lowres",
                true,
                "A red fox\nNight falls",
                "blurry, lowres",
            ),
            (
                "### Prompt\n**Prompt:** Golden cliffs at dawn",
                false,
                "Golden cliffs at dawn",
                "",
            ),
            (
                "A red fox on the ridge",
                true,
                "A red fox on the ridge",
                "",
            ),
        ];

        for &(raw, supports_neg, want_pos, want_neg) in samples {
            // 1. Whole-chunk feed
            let mut whole = SplitStreamParser::new(supports_neg);
            let mut chunks = whole.push(raw);
            chunks.extend(whole.finish());
            let (mut got_pos, mut got_neg) = (String::new(), String::new());
            for chunk in chunks {
                match chunk {
                    StreamChunk::Positive(s) => got_pos.push_str(&s),
                    StreamChunk::Negative(s) => got_neg.push_str(&s),
                }
            }
            assert_eq!(got_pos, want_pos, "whole pos mismatch for {raw:?}");
            assert_eq!(got_neg, want_neg, "whole neg mismatch for {raw:?}");

            // 2. Single-character streaming feed (adversarial token boundaries)
            let mut single = SplitStreamParser::new(supports_neg);
            let (mut got_pos_c, mut got_neg_c) = (String::new(), String::new());
            for ch in raw.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                for chunk in single.push(s) {
                    match chunk {
                        StreamChunk::Positive(p) => got_pos_c.push_str(&p),
                        StreamChunk::Negative(n) => got_neg_c.push_str(&n),
                    }
                }
            }
            for chunk in single.finish() {
                match chunk {
                    StreamChunk::Positive(p) => got_pos_c.push_str(&p),
                    StreamChunk::Negative(n) => got_neg_c.push_str(&n),
                }
            }
            assert_eq!(got_pos_c, want_pos, "char-by-char pos mismatch for {raw:?}");
            assert_eq!(got_neg_c, want_neg, "char-by-char neg mismatch for {raw:?}");
        }
    }

    #[test]
    fn reference_conventions_preserve_brackets_only_for_native_models_and_promote_edit_image_first() {
        let base_mentions = vec![
            RewriteMention {
                key: "alice".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: Some("Woman with auburn hair.".into()),
            },
            RewriteMention {
                key: "cafe".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: Some("environment".into()),
                description: Some("Warm Parisian sidewalk cafe.".into()),
            },
        ];

        // H3 retains native named labels without the project edit prefix.
        let h3_req = RewriteRequest {
            tool: "minimax-h3/generate".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "summary".into(),
            prompt: "Place <alice> inside <edit:cafe>".into(),
            mentions: base_mentions.clone(),
            image_slots: BTreeMap::new(),
            mode: RewriteMode::Auto,
            aspect_ratio: Some("16:9".into()),
            supports_negative: false,
            suggest_aspect_ratio: false,
        };
        let (sys_h3, h3_draft, _) = build_messages(&h3_req);
        // Owner decision (2026-12-18, cl-1409): uniform Layer-1 `Edit Image 1: Place Image 2 inside Image 1`.
        assert!(h3_draft.contains("Edit Image 1: Place Image 2 inside Image 1"));
        assert!(sys_h3.contains("- <cafe> (kind=image, role=edit"));
        assert!(sys_h3.contains("- <alice> (kind=image, role=reference"));

        let qwen_req = RewriteRequest {
            tool: "qwen-image-2/image".into(),
            field: "instructions".into(),
            ..h3_req.clone()
        };
        let (sys_qwen, draft, prof_qwen) = build_messages(&qwen_req);
        assert_eq!(prof_qwen.id, "qwen-image-2-edit");
        assert!(draft.contains("Edit Image 1: Place Image 2 inside Image 1"));
        assert!(!sys_qwen.contains("<edit:cafe>"));
        let edit_pos = sys_qwen.find("- <image1> (kind=image, role=edit").unwrap();
        let ref_pos = sys_qwen.find("- <image2> (kind=image, role=reference").unwrap();
        assert!(edit_pos < ref_pos);

        let h3_img_req = RewriteRequest {
            tool: "minimax-h3-image/generate".into(),
            field: "instructions".into(),
            ..h3_req.clone()
        };
        let (sys_h3_img, _, prof_h3_img) = build_messages(&h3_img_req);
        assert_eq!(prof_h3_img.id, "minimax-h3-image-edit");
        assert!(sys_h3_img.contains("- <Picture 1>"));
        assert!(sys_h3_img.contains("- <Picture 2>"));
        assert!(sys_h3_img.contains("<Subject 1>"));
        assert!(sys_h3_img.contains("The target image shows"));

        // 4. SDXL / Pony / Illustrious / Anima: visual traits directly, zero `<...>` brackets.
        let sdxl_req = RewriteRequest {
            tool: "sdxl/image".into(),
            supports_negative: true,
            ..h3_req
        };
        let (sys_sdxl, _, prof_sdxl) = build_messages(&sdxl_req);
        assert!(prof_sdxl.visual_traits_only);
        assert!(sys_sdxl.contains("Describe visual traits directly"));
        assert!(sys_sdxl.contains("Keep reference labels out of the negative prompt"));

        // Polish starts with already compiled labels. It must not number those labels again.
        let polished = RewriteRequest { prompt: "Place <image2> inside <image1>".into(), ..qwen_req };
        let (_, user, _) = build_messages_for_source(None, &polished, true);
        assert!(user.ends_with(&polished.prompt));

        let mixed_kinds_req = RewriteRequest {
            tool: "ideogram-4-6/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "Use <clip>, <uncreated>, <coast>, <alice>, and change <edit:alice>".into(),
            mentions: vec![
                RewriteMention {
                    key: "clip".into(),
                    role: "reference".into(),
                    kind: "video".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "uncreated".into(),
                    role: "reference".into(),
                    kind: "unknown".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "coast".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("environment".into()),
                    description: Some("Basalt cliffs.".into()),
                },
                RewriteMention {
                    key: "alice".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: Some("Woman with auburn hair.".into()),
                },
                RewriteMention {
                    key: "alice".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: Some("Woman with auburn hair.".into()),
                },
            ],
            image_slots: BTreeMap::new(),
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
            suggest_aspect_ratio: false,
        };
        let (sys_mixed_kinds, _, _) = build_messages(&mixed_kinds_req);
        let alice_pos = sys_mixed_kinds
            .find("- image 1 (kind=image, role=edit")
            .expect("edit alice promoted first");
        let coast_pos = sys_mixed_kinds
            .find("- image 2 (kind=image, role=reference")
            .expect("coast listed second");
        assert!(alice_pos < coast_pos);
        assert!(sys_mixed_kinds.contains("- video (kind=video, role=reference)"));
        assert!(!sys_mixed_kinds.contains("<uncreated>"));
    }

    #[test]
    fn json_post_processing_strips_fences_compacts_canonically_and_handles_truncation() {
        // 1. Ideogram 4.6 fenced pretty JSON: strips `<think>` + ```json fences, drops `aspect_ratio`
        //    and `bbox`, and restores canonical Ideogram key order.
        let fenced_ideogram = "<think>planning</think>\n```json\n{\n  \"aspect_ratio\": \"3:4\",\n  \"compositional_deconstruction\": {\n    \"elements\": [\n      {\"desc\": \"Bold serif headline\", \"bbox\": [0,0,1,1], \"text\": \"ALPINE\", \"type\": \"text\"},\n      {\"desc\": \"Red vintage train\", \"type\": \"obj\"}\n    ],\n    \"background\": \"Snowy alpine valley at golden sunset\"\n  },\n  \"high_level_description\": \"Vintage travel poster of a mountain train\"\n}\n```";
        let (clean_ideo, neg_ideo) =
            parse_split_output_for_profile(fenced_ideogram, false, Some("ideogram-4-6"));
        assert_eq!(neg_ideo, None);
        assert_eq!(
            clean_ideo,
            r#"{"high_level_description":"Vintage travel poster of a mountain train","compositional_deconstruction":{"background":"Snowy alpine valley at golden sunset","elements":[{"type":"text","text":"ALPINE","desc":"Bold serif headline"},{"type":"obj","desc":"Red vintage train"}]}}"#
        );

        // 2. Single-line fenced JSON & header-prefixed fenced JSON also clean and compact cleanly.
        let single_line = "```json {\"short_description\":\"A lantern\",\"text_render\":[],\"artistic_style\":\"editorial\"} ```";
        let (clean_fibo, _) = parse_split_output_for_profile(single_line, false, Some("fibo-2"));
        assert_eq!(
            clean_fibo,
            r#"{"short_description":"A lantern","text_render":[],"artistic_style":"editorial"}"#
        );

        // 3. Conversational preamble on a JSON profile is rescued into canonical compact JSON.
        let with_preamble = "Here is the Fibo JSON prompt:\n```json\n{\n  \"artistic_style\": \"cinematic\",\n  \"short_description\": \"Rainy alley at night\",\n  \"text_render\": []\n}\n```";
        let (rescued_fibo, _) =
            parse_split_output_for_profile(with_preamble, false, Some("fibo-2"));
        assert_eq!(
            rescued_fibo,
            r#"{"short_description":"Rainy alley at night","text_render":[],"artistic_style":"cinematic"}"#
        );

        // 4. `fibo-2/generate` split output compacts fenced JSON under `POSITIVE:` and preserves `NEGATIVE:`.
        let fibo_split = "POSITIVE:\n```json\n{\n  \"style_medium\": \"photograph\",\n  \"short_description\": \"Misty harbor at dawn\",\n  \"text_render\": []\n}\n```\nNEGATIVE:\nplastic skin, airbrushed, blurry";
        let (fibo_pos, fibo_neg) = parse_split_output_for_profile(fibo_split, true, Some("fibo-2"));
        assert_eq!(
            fibo_pos,
            r#"{"short_description":"Misty harbor at dawn","style_medium":"photograph","text_render":[]}"#
        );
        assert_eq!(
            fibo_neg.as_deref(),
            Some("plastic skin, airbrushed, blurry")
        );

        // 5. Fenced JSON followed directly by `NEGATIVE:` (no `POSITIVE:` header) stays balanced and clean.
        let fenced_no_pos_header = "```json\n{\n  \"style_medium\": \"photograph\",\n  \"short_description\": \"Harbor fog at dawn\",\n  \"text_render\": []\n}\n```\nNEGATIVE:\nplastic skin, blurry";
        let (fibo_pos2, fibo_neg2) =
            parse_split_output_for_profile(fenced_no_pos_header, true, Some("fibo-2"));
        assert_eq!(
            fibo_pos2,
            r#"{"short_description":"Harbor fog at dawn","style_medium":"photograph","text_render":[]}"#
        );
        assert_eq!(fibo_neg2.as_deref(), Some("plastic skin, blurry"));

        // 6. JSON object followed by trailing commentary on a JSON profile is cleanly extracted & compacted.
        let with_trailing = "{\"high_level_description\":\"A neon ramen bar\",\"compositional_deconstruction\":{\"background\":\"Rainy alley\",\"elements\":[]}}\nNote: preserved exact mood.";
        let (clean_trailing, _) =
            parse_split_output_for_profile(with_trailing, false, Some("ideogram-4-6"));
        assert_eq!(
            clean_trailing,
            r#"{"high_level_description":"A neon ramen bar","compositional_deconstruction":{"background":"Rainy alley","elements":[]}}"#
        );

        // 7. Truncated JSON falls back gracefully (fences stripped, content preserved intact).
        let truncated = "```json\n{\"high_level_description\":\"A neon ramen bar\",\"compositional_deconstruction\":{\"background\":\"Rainy";
        let (fallback, _) = parse_split_output_for_profile(truncated, false, Some("ideogram-4-6"));
        assert_eq!(
            fallback,
            "{\"high_level_description\":\"A neon ramen bar\",\"compositional_deconstruction\":{\"background\":\"Rainy"
        );
    }

    #[test]
    fn edit_json_profiles_compact_order_repair_and_fallback_cleanly() {
        // 1. `fibo-2-edit` compacts fenced JSON in canonical 11-key order with `edit_instruction` last.
        let fibo_edit_raw = "```json\n{\n  \"edit_instruction\": \"Change the coat to forest green while keeping face and pose unchanged.\",\n  \"artistic_style\": \"naturalistic\",\n  \"short_description\": \"Portrait of a woman in a forest green coat\",\n  \"text_render\": []\n}\n```";
        let (clean_fibo_edit, neg) =
            parse_split_output_for_profile(fibo_edit_raw, false, Some("fibo-2-edit"));
        assert_eq!(neg, None);
        assert_eq!(
            clean_fibo_edit,
            r#"{"short_description":"Portrait of a woman in a forest green coat","text_render":[],"artistic_style":"naturalistic","edit_instruction":"Change the coat to forest green while keeping face and pose unchanged."}"#
        );

        // 2. `fibo-2-edit` repairs EOF-missing `}` cleanly and preserves `edit_instruction`.
        let fibo_edit_unclosed = r#"{"short_description":"Snowy Kyoto street","text_render":[],"edit_instruction":"Replace rain with gentle snowfall""#;
        let (repaired_fibo_edit, _) =
            parse_split_output_for_profile(fibo_edit_unclosed, false, Some("fibo-2-edit"));
        assert_eq!(
            repaired_fibo_edit,
            r#"{"short_description":"Snowy Kyoto street","text_render":[],"edit_instruction":"Replace rain with gentle snowfall"}"#
        );

        // 3. `fibo-2-edit` missing `edit_instruction` synthesizes it from `short_description` so
        //    `fibo2_app.rs` never rejects a valid JSON edit prompt.
        let fibo_edit_missing_inst =
            r#"{"short_description":"Portrait in a crimson wool coat","text_render":[]}"#;
        let (safe_fibo_edit, _) =
            parse_split_output_for_profile(fibo_edit_missing_inst, false, Some("fibo-2-edit"));
        assert_eq!(
            safe_fibo_edit,
            r#"{"short_description":"Portrait in a crimson wool coat","text_render":[],"edit_instruction":"Portrait in a crimson wool coat"}"#
        );

        // 3b. `fibo-2-edit` valid JSON with no usable instruction text (`{"objects":[]}` / `{}`)
        //     never returns a JSON object lacking `edit_instruction` (which `fibo2_app.rs` rejects).
        for empty_json in [
            r#"{"objects":[]}"#,
            r#"{}"#,
            r#"{"edit_instruction":"   "}"#,
        ] {
            let (out, _) = parse_split_output_for_profile(empty_json, false, Some("fibo-2-edit"));
            assert!(
                serde_json::from_str::<serde_json::Value>(&out).is_err(),
                "fibo-2-edit must not emit JSON without edit_instruction for {empty_json}: {out}"
            );
        }

        // 4. `fibo-2` T2I drops accidental `edit_instruction`.
        let fibo_t2i_extra = r#"{"short_description":"A copper kettle","text_render":[],"edit_instruction":"should drop"}"#;
        let (clean_fibo_t2i, _) =
            parse_split_output_for_profile(fibo_t2i_extra, false, Some("fibo-2"));
        assert_eq!(
            clean_fibo_t2i,
            r#"{"short_description":"A copper kettle","text_render":[]}"#
        );

        // 5. `fibo-2-edit` truncated JSON falls back cleanly to non-JSON text (accepted by `fibo2_app.rs`).
        let fibo_edit_truncated = "```json\n{\"short_description\":\"Snowy Kyoto street\",\"edit_instruction\":\"Replace rain";
        let (fallback_fibo_edit, _) =
            parse_split_output_for_profile(fibo_edit_truncated, false, Some("fibo-2-edit"));
        assert!(serde_json::from_str::<serde_json::Value>(&fallback_fibo_edit).is_err());

        // 6. `ideogram-4-6-edit` drops `target_canvas` & `bbox`, orders `instruction_caption` canonically.
        let ideo_edit_raw = "```json\n{\n  \"target_canvas\": \"3:4\",\n  \"instruction_caption\": {\n    \"style_that_stay_the_same\": [{\"desc\": \"Editorial film look\", \"type\": \"style\"}],\n    \"content_change_instructions\": [{\"bbox\": [0,0,1,1], \"desc\": \"Change jacket in image 1 to forest green\", \"type\": \"clothing\"}],\n    \"high_level_instruction\": \"Recolor jacket to forest green\",\n    \"content_that_stay_the_same\": [{\"desc\": \"Subject face and background\", \"type\": \"subject\"}],\n    \"style_change_instructions\": []\n  }\n}\n```";
        let (clean_ideo_edit, neg_ideo_edit) =
            parse_split_output_for_profile(ideo_edit_raw, false, Some("ideogram-4-6-edit"));
        assert_eq!(neg_ideo_edit, None);
        assert_eq!(
            clean_ideo_edit,
            r#"{"instruction_caption":{"high_level_instruction":"Recolor jacket to forest green","content_change_instructions":[{"type":"clothing","desc":"Change jacket in image 1 to forest green"}],"content_that_stay_the_same":[{"type":"subject","desc":"Subject face and background"}],"style_change_instructions":[],"style_that_stay_the_same":[{"type":"style","desc":"Editorial film look"}]}}"#
        );

        // 7. `ideogram-4-6-edit` repairs EOF-missing `}` and wraps bare `high_level_instruction`.
        let ideo_edit_unclosed = r#"{"instruction_caption":{"high_level_instruction":"Add warm sunset light","content_change_instructions":[],"content_that_stay_the_same":[],"style_change_instructions":[{"type":"lighting","desc":"Golden sunset"}],"style_that_stay_the_same":[]}"#;
        let (repaired_ideo_edit, _) =
            parse_split_output_for_profile(ideo_edit_unclosed, false, Some("ideogram-4-6-edit"));
        assert_eq!(
            repaired_ideo_edit,
            r#"{"instruction_caption":{"high_level_instruction":"Add warm sunset light","content_change_instructions":[],"content_that_stay_the_same":[],"style_change_instructions":[{"type":"lighting","desc":"Golden sunset"}],"style_that_stay_the_same":[]}}"#
        );

        let ideo_edit_bare = r#"{"target_canvas":"3:4","aspect_ratio":"3:4","high_level_instruction":"Replace hat with beret","content_change_instructions":[{"type":"accessory","desc":"Navy beret"}]}"#;
        let (wrapped_ideo_edit, _) =
            parse_split_output_for_profile(ideo_edit_bare, false, Some("ideogram-4-6-edit"));
        assert_eq!(
            wrapped_ideo_edit,
            r#"{"instruction_caption":{"high_level_instruction":"Replace hat with beret","content_change_instructions":[{"type":"accessory","desc":"Navy beret"}]}}"#
        );
        assert!(!wrapped_ideo_edit.contains("target_canvas"));
        assert!(!wrapped_ideo_edit.contains("aspect_ratio"));
    }

    #[test]
    fn json_post_processing_repairs_eof_missing_closing_delimiters_without_corrupting_broken_json()
    {
        // Exact live H100 `ideogram-4-6::poster` output missing 1 trailing `}` (`"}]}` -> `"}]}}`).
        let live_ideogram_poster = r#"{"high_level_description":"A vintage travel poster featuring a steaming pour-over kettle, rendered in a warm, nostalgic color palette with rich earthy tones and soft golden light, evoking the artisanal ritual of morning coffee in a mid-century Japanese aesthetic.","compositional_deconstruction":{"background":"Full-bleed richly illustrated poster ground in a warm gradient of burnt sienna, muted gold, and deep forest green, evoking a soft dawn sky over the misty hills of Kyoto. Three depth layers: a concrete tactile foreground anchor of a weathered wooden café counter with visible grain and patina; an active midground featuring the pour-over kettle and brewing apparatus as the focal subject; atmospheric background storytelling with soft silhouettes of traditional Kyoto temple rooftops and bamboo groves shrouded in golden morning haze, all rendered in a flat lithographic print style with subtle halftone texture and slight paper grain.","elements":[{"type":"obj","desc":"An elegant vintage gooseneck pour-over kettle, rendered in warm copper and brass tones with a dark wooden handle, positioned slightly off-center in the midground. A graceful ribbon of steam rises from the spout in soft curling wisps, rendered in translucent white and pale gold, catching the warm directional light from the upper left. The kettle sits on a simple ceramic dripper atop a glass carafe, all resting on the textured wooden counter surface. The illustration style mimics 1960s Japanese travel poster lithography with clean linework, limited flat color fields, and subtle screen-print texture."},{"type":"text","text":"MORNING ROAST","desc":"Large bold serif lettering in a warm cream-white color with slight letterpress texture, placed prominently in the upper third of the poster. The font evokes mid-century typographic style with generous spacing and a subtle drop shadow in deep brown, creating a sense of depth against the warm background."},{"type":"text","text":"KYOTO 1968","desc":"Smaller complementary text in a clean geometric sans-serif typeface, rendered in muted gold, placed below the main title or in the lower portion of the poster as a secondary line. The text is well-spaced with a vintage travel-poster feel, maintaining visual harmony with the overall composition."}]}"#;
        let (repaired, neg) =
            parse_split_output_for_profile(live_ideogram_poster, false, Some("ideogram-4-6"));
        assert_eq!(neg, None);
        assert!(
            repaired.ends_with(r#""}]}}"#),
            "expected repaired JSON to close root object cleanly: {repaired}"
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&repaired).expect("repaired Ideogram JSON must parse validly");
        assert!(parsed.is_object());
        let elements = parsed["compositional_deconstruction"]["elements"]
            .as_array()
            .expect("elements array preserved");
        assert_eq!(elements.len(), 3);
        assert_eq!(elements[1]["text"], "MORNING ROAST");
        assert_eq!(elements[2]["text"], "KYOTO 1968");

        // Depth-2 LIFO closing (`]` then `}`) also repairs cleanly when ending on a clean token.
        let missing_two =
            r#"{"short_description":"Steaming kettle","objects":[{"description":"Copper kettle"}"#;
        let (repaired_two, _) = parse_split_output_for_profile(missing_two, false, Some("fibo-2"));
        assert_eq!(
            repaired_two,
            r#"{"short_description":"Steaming kettle","objects":[{"description":"Copper kettle"}]}"#
        );

        // Mid-string truncation, trailing `{`/`,`, depth > 2, and mismatched delimiters must NOT be
        // repaired — even when an earlier nested object (e.g. `lighting`) already closed cleanly.
        for (profile_id, broken) in [
            (
                "ideogram-4-6",
                r#"{"high_level_description":"Poster","compositional_deconstruction":{"background":"Rainy"#,
            ),
            (
                "ideogram-4-6",
                r#"{"high_level_description":"Poster","compositional_deconstruction":{"#,
            ),
            ("ideogram-4-6", r#"{"a":{"b":{"c":"x""#),
            ("ideogram-4-6", r#"{"a":[1,2}}"#),
            (
                "fibo-2",
                r#"{"short_description":"Ramen alley","lighting":{"conditions":"rainy night"},"aesthetics":{"color_scheme":"amber"#,
            ),
            (
                "fibo-2",
                r#"{"short_description":"Ramen alley","lighting":{"conditions":"rainy night"},"aesthetics":{"#,
            ),
            (
                "fibo-2",
                r#"{"short_description":"Ramen alley","lighting":{"conditions":"rainy night"},"#,
            ),
        ] {
            let (out, _) = parse_split_output_for_profile(broken, false, Some(profile_id));
            assert_eq!(
                out, broken,
                "broken JSON must pass through untouched without amputation: {broken}"
            );
        }

        // Preamble + fenced EOF-unclosed Fibo-2 JSON ending in string/array fields repairs the root
        // object without amputating trailing fields back to an earlier closed nested object.
        let preamble_unclosed_fibo = "Here is the Fibo JSON:\n```json\n{\"short_description\":\"Ramen alley\",\"lighting\":{\"conditions\":\"warm lanterns\"},\"style_medium\":\"photograph\",\"text_render\":[],\"context\":\"night street scene\",\"artistic_style\":\"cinematic\"\n```";
        let (repaired_preamble, _) =
            parse_split_output_for_profile(preamble_unclosed_fibo, false, Some("fibo-2"));
        let parsed_fibo: serde_json::Value = serde_json::from_str(&repaired_preamble)
            .expect("preamble EOF-unclosed Fibo JSON must parse validly");
        assert_eq!(parsed_fibo["lighting"]["conditions"], "warm lanterns");
        assert_eq!(parsed_fibo["style_medium"], "photograph");
        assert_eq!(parsed_fibo["text_render"], serde_json::json!([]));
        assert_eq!(parsed_fibo["context"], "night street scene");
        assert_eq!(parsed_fibo["artistic_style"], "cinematic");
    }

    #[test]
    fn parse_split_output_clips_negative_and_tag_dialect_post_eos_markdown_drift() {
        // Exact live H100 `sdxl-pony-v6::pinup_anime` negative-prompt runaway after `\n\n# Top 10...`.
        let want_pos = "score_9, score_8_up, score_7_up, source_anime, 1girl, tasteful anime swimsuit, sundress cover-up, sheer fabric, ocean breeze, coastal terrace, turquoise sea, ocean view, golden sunset light, warm lighting, clean cel shading, pin-up illustration, detailed background, upper body, looking at viewer, gentle smile, detailed eyes, beautiful detailed face, flowing hair, wind-blown hair, summer atmosphere, scenic vista, depth of field";
        let want_neg = "score_6, score_5, score_4, worst quality, low quality, bad anatomy, bad hands, extra digits, blurry, watermark, signature, jpeg artifacts, text, speech bubble, ugly face, deformed, mutation, missing fingers, extra fingers, fused fingers, poorly drawn face, poorly drawn hands, missing arms, missing legs, extra limbs, floating limbs, disconnected limbs, long neck, malformed limbs, heavy shading, airbrushed, gradient shading, 3d render, photorealistic";
        let live_pony_pinup = format!(
            "POSITIVE:\n{want_pos}\nNEGATIVE:\n{want_neg}\n\n# Top 10 Most Popular AI Anime Models (2025)\n\nThe anime AI art scene has exploded, and choosing the right model can make or break your results.\n\n## 1. Pony Diffusion V6 XL\n\nPony Diffusion V6 XL remains the undisputed king of anime AI generation."
        );
        let (pos, neg) =
            parse_split_output_for_profile(&live_pony_pinup, true, Some("dialect-pony"));
        assert_eq!(pos, want_pos);
        assert_eq!(neg.as_deref(), Some(want_neg));

        // Single-newline `\n#` heading commentary on both positive and negative tag lines is clipped.
        for profile_id in ["dialect-pony", "dialect-illustrious", "sdxl"] {
            let raw = "POSITIVE:\nmasterpiece, best quality, 1girl, rooftop sunset\n# Commentary\nKept within CLIP budget.\nNEGATIVE:\nworst quality, low quality, blurry\n# Model Notes\nAvoid flat shading.";
            let (p, n) = parse_split_output_for_profile(raw, true, Some(profile_id));
            assert_eq!(
                p, "masterpiece, best quality, 1girl, rooftop sunset",
                "positive heading drift not stripped for {profile_id}"
            );
            assert_eq!(
                n.as_deref(),
                Some("worst quality, low quality, blurry"),
                "negative heading drift not stripped for {profile_id}"
            );
        }

        // Multi-paragraph prose profiles (e.g. `qwen-image-2`) preserve paragraph breaks intact.
        let prose = "A neon-lit ramen alley in steady rain.\n\nIn the foreground, wet cobblestones mirror amber lantern glow.";
        let (clean_prose, neg_prose) =
            parse_split_output_for_profile(prose, false, Some("qwen-image-2"));
        assert_eq!(clean_prose, prose);
        assert_eq!(neg_prose, None);
    }

    #[test]
    fn leading_aspect_ratio_header_is_extracted_and_stripped_in_stream_and_final_parse() {
        // 1. Plain-text Qwen-4 output with optional `ASPECT_RATIO: 16:9` header.
        let raw = "ASPECT_RATIO: 16:9\nA sweeping alpine vista at sunrise.";
        let (ratio, body) = strip_leading_aspect_ratio(raw);
        assert_eq!(ratio.as_deref(), Some("16:9"));
        assert_eq!(body, "A sweeping alpine vista at sunrise.");

        // Streaming parser strips `ASPECT_RATIO: 16:9` across arbitrary chunk boundaries.
        let mut parser = SplitStreamParser::new(false);
        let mut streamed = String::new();
        for ch in raw.chars() {
            for chunk in parser.push(&ch.to_string()) {
                if let StreamChunk::Positive(t) = chunk {
                    streamed.push_str(&t);
                }
            }
        }
        for chunk in parser.finish() {
            if let StreamChunk::Positive(t) = chunk {
                streamed.push_str(&t);
            }
        }
        assert_eq!(streamed, "A sweeping alpine vista at sunrise.");

        // 2. Combined `ASPECT_RATIO:` + `POSITIVE:` + `NEGATIVE:` split output.
        let split_raw = "ASPECT_RATIO: 3:4\nPOSITIVE:\nscore_9, 1girl, portrait\nNEGATIVE:\nblurry";
        let (split_ratio, split_body) = strip_leading_aspect_ratio(split_raw);
        assert_eq!(split_ratio.as_deref(), Some("3:4"));
        let (pos, neg) = parse_split_output_for_profile(&split_body, true, Some("dialect-pony"));
        assert_eq!(pos, "score_9, 1girl, portrait");
        assert_eq!(neg.as_deref(), Some("blurry"));

        let mut split_parser = SplitStreamParser::new(true);
        let mut s_pos = String::new();
        let mut s_neg = String::new();
        for piece in ["ASP", "ECT_RATIO: ", "3:4\n", "POS", "ITIVE:\n", "score_9, 1girl\n", "NEGATIVE:\nblurry"] {
            for chunk in split_parser.push(piece) {
                match chunk {
                    StreamChunk::Positive(t) => s_pos.push_str(&t),
                    StreamChunk::Negative(t) => s_neg.push_str(&t),
                }
            }
        }
        for chunk in split_parser.finish() {
            match chunk {
                StreamChunk::Positive(t) => s_pos.push_str(&t),
                StreamChunk::Negative(t) => s_neg.push_str(&t),
            }
        }
        assert_eq!(s_pos, "score_9, 1girl");
        assert_eq!(s_neg, "blurry");

        // 3. `build_messages` invites an optional aspect ratio when unset & not editing,
        //    and omits it when editing `<edit:name>`.
        let ref_req = RewriteRequest {
            tool: "flux-2/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "Wide cinematic shot of <hero> walking across a desert".into(),
            mentions: vec![RewriteMention {
                key: "hero".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: None,
                description: None,
            }],
            image_slots: BTreeMap::new(),
            mode: RewriteMode::Auto,
            aspect_ratio: None,
            supports_negative: false,
            suggest_aspect_ratio: true,
        };
        let (sys_ref, _, _) = build_messages(&ref_req);
        assert!(sys_ref.contains("ASPECT_RATIO: W:H"));

        let edit_req = RewriteRequest {
            prompt: "Make <edit:hero>'s jacket crimson".into(),
            mentions: vec![RewriteMention {
                key: "hero".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: None,
                description: None,
            }],
            ..ref_req
        };
        let (sys_edit, _, _) = build_messages(&edit_req);
        assert!(!sys_edit.contains("ASPECT_RATIO: W:H"));
    }

    #[test]
    fn uniform_replace_cozy_mentions_preserves_edit_intent_and_anchors_ideogram_edit_mode() {
        let mentions = vec![
            RewriteMention {
                key: "self.52".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: Some("Woman standing in a sunlit studio.".into()),
            },
            RewriteMention {
                key: "ash3".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: Some("Portrait of Ash looking forward.".into()),
            },
            RewriteMention {
                key: "ash4".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: Some("Side profile of Ash.".into()),
            },
        ];

        // Bare leading `<edit:...>` becomes `Edit Image 1: ...` without doubling `Image 1`.
        assert_eq!(
            replace_cozy_mentions(
                "<edit:self.52> this woman, replace her face with <ash3> <ash4>",
                &mentions,
                &BTreeMap::new(),
            ),
            "Edit Image 1: this woman, replace her face with Image 2 Image 3"
        );
        // Existing `Edit <edit:...>` does not double `Edit Image 1`.
        assert_eq!(
            replace_cozy_mentions(
                "Edit <edit:self.52> to use the face from <ash3>",
                &mentions,
                &BTreeMap::new(),
            ),
            "Edit Image 1 to use the face from Image 2"
        );
        // Possessive `<edit:...>'s` keeps `Image 1's` intact under `Edit Image 1:`.
        assert_eq!(
            replace_cozy_mentions(
                "<edit:self.52>'s jacket should be forest green",
                &mentions[..1],
                &BTreeMap::new(),
            ),
            "Edit Image 1: Image 1's jacket should be forest green"
        );
        // Non-edit references never receive an `Edit ` prefix.
        assert_eq!(
            replace_cozy_mentions(
                "Show <ash3> and <ash4> walking on a beach",
                &mentions[1..],
                &BTreeMap::new(),
            ),
            "Show Image 1 and Image 2 walking on a beach"
        );

        // Ideogram 4.6 edit-mode prompt construction anchors `image 1` as BASE IMAGE BEING EDITED IN PLACE.
        let ideo_req = RewriteRequest {
            tool: "ideogram-4-6/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "<edit:self.52> this woman, replace her face with <ash3> <ash4>".into(),
            mentions,
            image_slots: BTreeMap::new(),
            mode: RewriteMode::Auto,
            aspect_ratio: None,
            supports_negative: false,
            suggest_aspect_ratio: false,
        };
        let (sys, user, prof) = build_messages(&ideo_req);
        assert_eq!(prof.id, "ideogram-4-6-edit");
        assert!(sys.contains("- image 1 (kind=image, role=edit, BASE IMAGE BEING EDITED IN PLACE"));
        assert!(sys.contains("Edit target preservation (mandatory): `image 1`"));
        assert!(user.contains("Edit Image 1: this woman, replace her face with Image 2 Image 3"));

        // `lost_labels` rejects Ideogram 4.6 JSON that dropped `image 1` and only cited `image 2`/`image 3`.
        let labels = reference_labels(None, &ideo_req);
        assert_eq!(labels, vec!["image 1", "image 2", "image 3"]);
        let dropped_target = r#"{"instruction_caption":{"high_level_instruction":"Portrait of the woman from image 2 and image 3","content_change_instructions":[],"content_that_stay_the_same":[],"style_change_instructions":[],"style_that_stay_the_same":[]}}"#;
        assert_eq!(lost_labels(&labels, dropped_target), vec!["image 1"]);

        // Plural `images 2 and 3` still flags `image 1` as missing.
        assert_eq!(
            lost_labels(&labels, "Portrait of the woman shown across images 2 and 3"),
            vec!["image 1"]
        );
        // Plural `images 1, 2, and 3` satisfies all three labels cleanly, and flags out-of-range `image 4`.
        assert!(
            lost_labels(&labels, "The woman shown across images 1, 2, and 3").is_empty()
        );
        assert_eq!(
            lost_labels(&labels, "The woman shown across images 1, 2, 3, and 4"),
            vec!["image 4"]
        );
        // Properly anchored Ideogram 4.6 edit JSON passes cleanly.
        let anchored = r#"{"instruction_caption":{"high_level_instruction":"Replace the face of the woman in image 1 with the face from images 2 and 3","content_change_instructions":[{"type":"character_reference:character_modify","desc":"Replace the face in image 1 with the facial features shown across images 2 and 3"}],"content_that_stay_the_same":[{"type":"background_reference","desc":"Keep the sunlit studio background and outfit from image 1 unchanged"}],"style_change_instructions":[],"style_that_stay_the_same":[]}}"#;
        assert!(lost_labels(&labels, anchored).is_empty());

        // Native MiniMax-H3-Image PE outputs `<Picture 1>`, `<Picture 2>`, `<Picture 3>` when given
        // uniform Layer-1 `Image 1`..`Image 3`; accept equivalent slot references while still
        // rejecting dropped `<Picture 1>` or out-of-range `<Picture 4>`.
        assert!(lost_labels(
            &labels,
            "The target image is an edited photograph of the woman in <Picture 1>, wearing a cloak inspired by <Picture 2> with twilight light from <Picture 3>."
        ).is_empty());
        assert_eq!(
            lost_labels(
                &labels,
                "Portrait of the woman from <Picture 2> and <Picture 3>."
            ),
            vec!["image 1"]
        );
        assert_eq!(
            lost_labels(
                &labels,
                "Edit <Picture 1> using <Picture 2>, <Picture 3>, and <Picture 4>."
            ),
            vec!["image 4"]
        );
    }

    #[test]
    fn cl1422_image_edit_profiles_include_style_conversion_and_pose_only_rules() {
        for tool in [
            "minimax-h3-image/generate",
            "p-h3-image/generate",
            "qwen-image-2/image",
            "ideogram-4-6/image",
            "fibo-2/image",
            "flux-2/image",
            "flux.3-klein/image",
            "krea-2/image",
            "hidream-o1/generate",
            "hunyuan-image-3/image",
            "moss-image/image",
        ] {
            let req = RewriteRequest {
                tool: tool.into(),
                model: None,
                model_tags: vec![],
                expert: None,
                field: "instructions".into(),
                prompt: "Put the woman from <edit:a1> in the pose of <p2>, realistic style.".into(),
                mentions: vec![
                    RewriteMention {
                        key: "a1".into(),
                        role: "edit".into(),
                        kind: "image".into(),
                        asset_type: Some("character".into()),
                        description: None,
                    },
                    RewriteMention {
                        key: "p2".into(),
                        role: "reference".into(),
                        kind: "image".into(),
                        asset_type: None,
                        description: None,
                    },
                ],
                image_slots: BTreeMap::new(),
                mode: RewriteMode::Auto,
                aspect_ratio: None,
                supports_negative: false,
                suggest_aspect_ratio: false,
            };
            let (system, _, profile) = build_messages(&req);
            assert!(profile.edit_mode, "{tool} must use edit profile");
            assert!(
                system.contains("Medium / style conversion")
                    && system.contains("NOT anime, an illustration, a 3D render, or CGI"),
                "{tool} system prompt must include style-conversion rule"
            );
            assert!(
                system.contains("Pose / composition-only references")
                    && system.contains("forbid copying its drawing/rendering style"),
                "{tool} system prompt must include pose-only reference rule"
            );
            assert!(
                profile.rules.contains("pose") && profile.rules.contains("medium"),
                "{tool} manifest edit_rules must explicitly cover medium conversion and pose-only references"
            );
        }
    }

    #[test]
    fn missing_unknown_mentions_stay_in_t2i_mode_and_strip_cleanly_from_draft() {
        // Owner decision (2026-12-18): a deleted `<style>` or `<edit:deleted>` mention (`kind == "unknown"`)
        // must not fail prompt enhancement, must not falsely activate edit/reference mode, and must
        // strip cleanly from the draft sent to the enhancer.
        let req = RewriteRequest {
            tool: "qwen-image-2/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "A cinematic portrait in <style> lighting".into(),
            mentions: vec![RewriteMention {
                key: "style".into(),
                role: "reference".into(),
                kind: "unknown".into(),
                asset_type: None,
                description: None,
            }],
            image_slots: BTreeMap::new(),
            mode: RewriteMode::Auto,
            aspect_ratio: None,
            supports_negative: false,
            suggest_aspect_ratio: true,
        };
        assert!(!request_has_edit(&req, false));
        let (system, user, profile) = build_messages(&req);
        assert!(!profile.edit_mode, "deleted <style> must not flip Qwen into edit mode");
        assert!(
            !system.contains("ATTACHED MEDIA IN REQUEST ORDER"),
            "must not emit empty attached media section for unknown mentions"
        );
        assert!(
            !user.contains("<style>"),
            "deleted <style> must be stripped from enhancer draft: {user}"
        );
        assert!(
            user.contains("A cinematic portrait in lighting"),
            "expected clean stripped draft, got: {user}"
        );

        let edit_req = RewriteRequest {
            prompt: "<edit:deleted> dramatic sunset over cliffs".into(),
            mentions: vec![RewriteMention {
                key: "deleted".into(),
                role: "edit".into(),
                kind: "unknown".into(),
                asset_type: None,
                description: None,
            }],
            ..req
        };
        assert!(!request_has_edit(&edit_req, false));
        let (_, edit_user, edit_profile) = build_messages(&edit_req);
        assert!(!edit_profile.edit_mode);
        assert!(!edit_user.contains("<edit:deleted>"));
        assert!(edit_user.contains("dramatic sunset over cliffs"));
    }

    #[test]
    fn lost_labels_accepts_bare_picture_for_angle_bracket_picture_and_catches_stray() {
        let labels = vec!["<Picture 1>".to_owned(), "<Picture 2>".to_owned()];
        // Exact MiniMax-H3-Image PE output shape observed on 2-image pose transfer (GEP-9):
        let ok = "In Picture 1, a real adult man is shown. In Picture 2, an illustrated fighter leaps. The man from Picture 1 is <Subject 1>, in the pose from Picture 2.";
        assert!(
            lost_labels(&labels, ok).is_empty(),
            "bare Picture 1/2 must satisfy <Picture 1>/<Picture 2>: {:?}",
            lost_labels(&labels, ok)
        );
        // Dropping Picture 2 is still caught:
        let dropped = "In Picture 1, a real adult man stands in a gym.";
        assert_eq!(lost_labels(&labels, dropped), vec!["<Picture 2>".to_owned()]);
        // Out-of-range Picture 3 is still caught:
        let stray = "The man from Picture 1 copies Picture 2 in the room from Picture 3.";
        assert_eq!(lost_labels(&labels, stray), vec!["<picture 3>".to_owned()]);
    }

    #[test]
    fn lost_labels_allows_qwen2_single_image_natural_ref_and_guards_multi_image() {
        let single = vec!["<image1>".to_owned()];
        // Exact Qwen-4 output observed on H100 GEP-40 following qwen-image-2.json N=1 edit rule:
        let natural = "Transform the illustration in the image into a candid real-world camera photograph.";
        assert!(
            lost_labels(&single, natural).is_empty(),
            "N=1 qwen-image-2 natural ref must pass: {:?}",
            lost_labels(&single, natural)
        );
        // Out-of-range <image2> on single-image edit is still rejected:
        assert_eq!(
            lost_labels(&single, "Transform the image using lighting from <image2>."),
            vec!["<image2>".to_owned()]
        );
        // Multi-image (N >= 2) still strictly requires every <imageN>:
        let multi = vec!["<image1>".to_owned(), "<image2>".to_owned()];
        assert_eq!(
            lost_labels(&multi, "Place the person from <image1> on a rooftop."),
            vec!["<image2>".to_owned()]
        );
        assert!(lost_labels(
            &multi,
            "Place the person from <image1> into the pose from <image2>."
        )
        .is_empty());
    }

    #[test]
    fn sdxl_build_messages_includes_weight_and_prop_fidelity_rule() {
        let req = RewriteRequest {
            tool: "sdxl/image".into(),
            model: Some("stabilityai/sdxl@1.0.0".into()),
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "(cyberpunk neon rain:1.2), lone courier holding a glowing parcel".into(),
            mentions: vec![],
            image_slots: BTreeMap::new(),
            mode: RewriteMode::Auto,
            aspect_ratio: Some("16:9".into()),
            supports_negative: true,
            suggest_aspect_ratio: false,
        };
        let (sys, _, _) = build_messages(&req);
        assert!(
            sys.contains("SDXL prompt fidelity (mandatory)")
                && sys.contains("(phrase:1.2)"),
            "expected SDXL weight & prop fidelity rule in system prompt: {sys}"
        );
    }
}
