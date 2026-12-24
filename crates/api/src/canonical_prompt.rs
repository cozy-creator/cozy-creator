//! Project-agnostic canonical prompt JSON, enhancer mode, guide resolution, cache keying,
//! and strict output sanity validation (`cl-1454`).
//!
//! Layer 1 (Calcifer) compiles Cozy canvas syntax (`<Edit:Photo> with <Ref1>`) into
//! [`CanonicalPrompt`]. Layer 2 (reusable by Calcifer and direct CLI/HTTP callers) enhances
//! [`CanonicalPrompt`] using either `_/qwen4/ask` + the target model's `PROMPT_GUIDE.md` or
//! the model's declared official upsampler slot, validates the output invariants, and caches
//! results by `(model_target, enhancer_mode, canonical_prompt, ordered_media_digests, guide_sha256)`.

use std::{collections::HashSet, fmt};

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest as _, Sha256};

use crate::{
    builtins,
    interface::Interface,
    think::{has_unclosed_think_block, strip_think_blocks},
};

/// Global prompt enhancement mode (`calcifer.prompt_enhancer`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EnhancerMode {
    /// Default: enhance with `_/qwen4/ask` guided by the target model's `PROMPT_GUIDE.md`.
    #[default]
    Qwen4,
    /// Use the target model's declared official upsampler slot when present.
    Official,
    /// Skip prompt enhancement and render the raw compiled prompt directly.
    Off,
}

impl EnhancerMode {
    /// Canonical config/API string representation (`"qwen4"`, `"official"`, or `"off"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::Official => "official",
            Self::Off => "off",
        }
    }

    /// Human-readable label shown in UI/notes.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Qwen4 => "Qwen-4",
            Self::Official => "Official",
            Self::Off => "Off",
        }
    }

    /// Strict parser for config / Settings values (`qwen4 | official | off`).
    pub fn parse_strict(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "qwen4" | "qwen-4" => Some(Self::Qwen4),
            "official" => Some(Self::Official),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    /// Permissive parser accepting legacy/CLI aliases (`auto`/`default` -> `Qwen4`, `native` -> `Official`, `raw`/`none` -> `Off`).
    pub fn parse_lenient(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "qwen4" | "qwen-4" | "auto" | "default" => Some(Self::Qwen4),
            "official" | "native" => Some(Self::Official),
            "off" | "raw" | "none" => Some(Self::Off),
            _ => None,
        }
    }
}

impl fmt::Display for EnhancerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One ordered, 1-indexed media attachment in a [`CanonicalPrompt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalMedia {
    /// 1-indexed media slot; when an edit target is present, it is promoted to `slot == 1`.
    pub slot: usize,
    /// `"edit"`, `"reference"`, `"first_frame"`, `"last_frame"`, `"audio"`, or `"video"`.
    pub role: String,
    /// `"image"`, `"video"`, or `"audio"`.
    pub kind: String,
    /// Target model's declared reference label (e.g. `"<Picture 1>"`, `"<image1>"`, `"image 1"`).
    pub label: String,
    /// Content-addressed digest (`sha256:<hex>`) or caller-supplied asset handle.
    pub asset: String,
    /// Optional cached visual description for richer grounding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Project-agnostic canonical prompt payload passed into Layer 2 enhancement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalPrompt {
    /// Prompt text with Cozy mentions compiled into the target model's native reference labels.
    pub prompt: String,
    /// Ordered 1-indexed media attachments (`slot == 1..=N`, edit promoted to slot 1).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<CanonicalMedia>,
    /// Optional negative prompt authored by the caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// Optional target aspect ratio (e.g. `"16:9"`, `"1:1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
}

impl CanonicalPrompt {
    /// Deterministic SHA-256 memoization key over `(model_target, mode, prompt, ordered media
    /// digests/roles/labels, negative_prompt, aspect_ratio, guide_sha256)`.
    pub fn cache_key(
        &self,
        model_target: &str,
        mode: EnhancerMode,
        guide_sha256: &str,
    ) -> String {
        let media_fingerprint: Vec<_> = self
            .media
            .iter()
            .map(|m| {
                json!({
                    "slot": m.slot,
                    "role": m.role,
                    "kind": m.kind,
                    "label": m.label,
                    "asset": m.asset,
                })
            })
            .collect();
        let envelope = json!({
            "v": 1,
            "model_target": model_target.trim(),
            "mode": mode.as_str(),
            "prompt": self.prompt,
            "media": media_fingerprint,
            "negative_prompt": self.negative_prompt,
            "aspect_ratio": self.aspect_ratio,
            "guide_sha256": guide_sha256,
        });
        sha256_hex(envelope.to_string().as_bytes())
    }

    /// Whether slot 1 is an in-place edit target (`role == "edit"`).
    pub fn is_edit(&self) -> bool {
        self.media.iter().any(|m| m.role.eq_ignore_ascii_case("edit"))
    }
}

/// SHA-256 lowercase hex digest of `guide` (used for memoization invalidation when a model guide
/// or TensorHub override changes).
pub fn guide_sha256(guide: &str) -> String {
    sha256_hex(guide.as_bytes())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Resolve the effective Markdown prompting style guide for `package`:
/// 1. TensorHub / loaded release `cozy.package/1` manifest `prompt_guide` override (if non-empty),
/// 2. Built-in `ModelSpec.prompt_guide` (`PROMPT_GUIDE.md`),
/// 3. Fallback synthesis from `interface.prompting` `rules` / `edit_rules` when no `PROMPT_GUIDE.md` exists.
pub fn resolve_prompt_guide(package: &str, interface: Option<&Interface>) -> Option<String> {
    if let Some(guide) = interface
        .and_then(|iface| iface.prompt_guide.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(guide.to_owned());
    }
    if let Some(builtin) = builtins::find(package)
        && let Some(guide) = builtin
            .spec
            .prompt_guide
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        return Some(guide.to_owned());
    }
    let iface = interface?;
    let profile = iface
        .prompting
        .values()
        .find_map(|dialects| dialects.get("default").or_else(|| dialects.values().next()))?;
    let mut parts = Vec::new();
    if !profile.rules.trim().is_empty() {
        parts.push(profile.rules.trim().to_owned());
    }
    if let Some(edit) = profile
        .edit_rules
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("## Editing & References\n{edit}"));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

/// Strict sanity failure returned by [`validate_enhanced_output`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidationError {
    Empty,
    UnclosedThink,
    LeakedReasoning(&'static str),
    ChatbotChatter(&'static str),
    MissingMediaLabel(String),
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("enhancer returned empty output"),
            Self::UnclosedThink => f.write_str("enhancer returned an unclosed <think> block"),
            Self::LeakedReasoning(marker) => {
                write!(f, "enhancer leaked chain-of-thought reasoning ({marker:?})")
            }
            Self::ChatbotChatter(phrase) => {
                write!(f, "enhancer returned chatbot/refusal chatter ({phrase:?})")
            }
            Self::MissingMediaLabel(label) => {
                write!(f, "enhancer dropped required media reference label {label:?}")
            }
        }
    }
}

impl std::error::Error for ValidationError {}

/// Leading conversational preambles that indicate meta-chatter rather than a visual prompt.
const CHATTER_PREFIXES: &[&str] = &[
    "yes, that's correct",
    "yes, that is correct",
    "sure, here",
    "sure! here",
    "certainly! here",
    "certainly, here",
    "of course! here",
    "of course, here",
    "here is the enhanced",
    "here's the enhanced",
    "here is the rewritten",
    "here's the rewritten",
    "here is your enhanced",
    "here's your enhanced",
    "here is your prompt",
    "here's your prompt",
    "i'm sorry, i cannot",
    "i'm sorry, i can't",
    "i am sorry, i cannot",
    "i am sorry, i can't",
    "i apologize, but i cannot",
    "i cannot fulfill",
    "i can't fulfill",
    "i cannot assist",
    "i can't assist",
    "i cannot generate",
    "i can't generate",
    "as an ai",
];

/// Anywhere-in-output chatbot sign-offs or refusal phrases that never belong in an image/video prompt.
const CHATTER_SUBSTRINGS: &[&str] = &[
    "let me know if you'd like",
    "let me know if you would like",
    "let me know if you want",
    "let me know if you need",
    "would you like me to",
    "feel free to ask",
    "hope this helps",
    "is there anything else i can help",
    "as an ai language model",
    "as an ai assistant",
    "i cannot fulfill this request",
    "i can't fulfill this request",
    "i cannot comply with",
    "i can't comply with",
];

/// Leading chain-of-thought / scratchpad meta-analysis preambles (caught on `qwen2_e5_outpaint`).
const COT_PREFIXES: &[&str] = &[
    "let me carefully", "let me analyze", "let me examine", "let me inspect",
    "let me break down", "let me think", "let's analyze", "let's carefully",
    "let's examine", "let's break down", "first, let's", "first, let me",
    "thinking process:", "thought process:", "edge scan:", "user instruction:",
    "now let me compose", "let me draft:",
];

/// Line-leading scratchpad section headers that never belong in a final generative prompt.
const COT_LINE_PREFIXES: &[&str] = &[
    "edge scan:", "user instruction:", "thinking process:", "thought process:",
    "now let me compose", "let me draft:",
];

/// Anywhere-in-output meta-analysis phrases or leaked tool-call blocks that indicate scratchpad
/// monologue rather than a clean visual prompt.
const COT_SUBSTRINGS: &[&str] = &[
    "let me carefully analyze",
    "now let me compose the rewritten",
    "<tool_call>",
    "</tool_call>",
    "<function=",
];

/// Strip closed `<think>...</think>` reasoning blocks, reject unclosed reasoning blocks, empty
/// output, leaked chain-of-thought scratchpads, and chatbot refusal/chatter, unwrap a benign
/// leading markdown heading/bold title line, deduplicate exact repeated paragraphs, and verify
/// every referenced media label from `canonical` survived cleanly.
pub fn validate_enhanced_output(
    canonical: &CanonicalPrompt,
    raw: &str,
) -> Result<String, ValidationError> {
    if has_unclosed_think_block(raw) {
        return Err(ValidationError::UnclosedThink);
    }
    let stripped = strip_think_blocks(raw);
    let unwrapped = unwrap_single_fence(stripped.trim()).trim();
    let untitled = strip_leading_markdown_title(unwrapped).trim();
    if untitled.is_empty() {
        return Err(ValidationError::Empty);
    }

    let deduped = deduplicate_paragraphs(untitled);
    let cleaned = strip_inline_exact_duplicate(&deduped).trim();
    if cleaned.is_empty() {
        return Err(ValidationError::Empty);
    }

    let lower = cleaned.to_ascii_lowercase();
    for &prefix in CHATTER_PREFIXES {
        if lower.starts_with(prefix) {
            return Err(ValidationError::ChatbotChatter(prefix));
        }
    }
    for &phrase in CHATTER_SUBSTRINGS {
        if lower.contains(phrase) {
            return Err(ValidationError::ChatbotChatter(phrase));
        }
    }
    for &prefix in COT_PREFIXES {
        if lower.starts_with(prefix) {
            return Err(ValidationError::LeakedReasoning(prefix));
        }
    }
    for &phrase in COT_SUBSTRINGS {
        if lower.contains(phrase) {
            return Err(ValidationError::LeakedReasoning(phrase));
        }
    }
    for line in lower.lines() {
        let trimmed_line = line.trim();
        for &marker in COT_LINE_PREFIXES {
            if trimmed_line.starts_with(marker) {
                return Err(ValidationError::LeakedReasoning(marker));
            }
        }
    }

    for media in &canonical.media {
        let label = media.label.trim();
        if label.is_empty() {
            continue;
        }
        // Only require labels that were actually emitted into the compiled prompt.
        if !contains_label(&canonical.prompt, label) {
            continue;
        }
        if !contains_label(cleaned, label) {
            return Err(ValidationError::MissingMediaLabel(label.to_owned()));
        }
    }

    Ok(cleaned.to_owned())
}

fn normalize_paragraph_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Drops verbatim duplicated paragraphs or substantial lines (`>= 24` normalized bytes) whether
/// separated by blank lines (`\n\n`) or a single newline (`\n`, caught live on `klein_e5_outpaint`).
fn deduplicate_paragraphs(text: &str) -> String {
    const MIN_DUP_LEN: usize = 24;
    let mut seen: HashSet<String> = HashSet::new();
    let mut out_blocks: Vec<String> = Vec::new();
    let mut current_block: Vec<&str> = Vec::new();
    let mut dropped_any = false;

    let flush_block = |block: &mut Vec<&str>,
                       seen: &mut HashSet<String>,
                       out_blocks: &mut Vec<String>,
                       dropped_any: &mut bool| {
        if block.is_empty() {
            return;
        }
        let mut kept_lines: Vec<&str> = Vec::with_capacity(block.len());
        for line in block.drain(..) {
            let norm = normalize_paragraph_key(line);
            if norm.len() >= MIN_DUP_LEN && !seen.insert(norm) {
                *dropped_any = true;
                continue;
            }
            kept_lines.push(line);
        }
        if kept_lines.is_empty() {
            return;
        }
        let joined = kept_lines.join("\n");
        if kept_lines.len() > 1 {
            let block_norm = normalize_paragraph_key(&joined);
            if block_norm.len() >= MIN_DUP_LEN && !seen.insert(block_norm) {
                *dropped_any = true;
                return;
            }
        }
        out_blocks.push(joined);
    };

    for line in text.lines() {
        if line.trim().is_empty() {
            flush_block(&mut current_block, &mut seen, &mut out_blocks, &mut dropped_any);
        } else {
            current_block.push(line.trim_end());
        }
    }
    flush_block(&mut current_block, &mut seen, &mut out_blocks, &mut dropped_any);

    if !dropped_any {
        return text.to_owned();
    }
    out_blocks.join("\n\n")
}

/// Trims an exact inline 2× repetition separated only by whitespace (`"<para> <para>"`).
fn strip_inline_exact_duplicate(text: &str) -> &str {
    let trimmed = text.trim();
    if trimmed.len() < 48 || trimmed.contains('\n') {
        return trimmed;
    }
    let mid = trimmed.len() / 2;
    for (idx, ch) in trimmed.char_indices() {
        if !ch.is_whitespace() || idx < 24 || idx.abs_diff(mid) > 8 {
            continue;
        }
        let left = trimmed[..idx].trim();
        let right = trimmed[idx..].trim();
        if left.len() >= 24 && left == right {
            return left;
        }
    }
    trimmed
}

fn unwrap_single_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    let Some(after_lang) = rest.find('\n').map(|idx| &rest[idx + 1..]) else {
        return text;
    };
    let Some(body) = after_lang.strip_suffix("```") else {
        return text;
    };
    if body.contains("```") {
        return text;
    }
    body.trim()
}

/// Strips a single benign leading markdown heading (`# ...`) or standalone short bold title line
/// (`**FLUX.3 Klein Prompt**`, `**Expanded Prompt:**`) emitted ahead of real prompt prose
/// (observed live on Qwen-4 `thinking=false` runs). Never strips lines containing media tags,
/// structured MiniMax-H3 section headers, or long prose sentences, and never produces empty output.
fn strip_leading_markdown_title(text: &str) -> &str {
    let Some((first_raw, rest_raw)) = text.split_once('\n') else {
        return text;
    };
    let first = first_raw.trim();
    let rest = rest_raw.trim_start();
    if first.is_empty() || rest.is_empty() || first.len() > 80 {
        return text;
    }
    let lower = first.to_ascii_lowercase();
    if lower.contains("<picture")
        || lower.contains("<image")
        || lower.contains("<subject")
        || lower.contains("<tool_call")
        || lower.contains("integrated_multimodal_description:")
    {
        return text;
    }
    let is_md_heading = first.starts_with('#')
        && first.trim_start_matches('#').starts_with(' ');
    // A full stop inside a name (`FLUX.3`, `Qwen-Image 2.1`) ends no sentence.
    let words = first.trim_matches(['*', ':']);
    let ends_a_sentence = words.ends_with('.') || words.contains(". ");
    let is_standalone_bold_title = first.starts_with("**")
        && (first.ends_with("**") || first.ends_with("**:"))
        && first.matches("**").count() == 2
        && !ends_a_sentence;
    if is_md_heading || is_standalone_bold_title {
        rest
    } else {
        text
    }
}

fn contains_label(haystack: &str, label: &str) -> bool {
    if label.starts_with('<') && label.ends_with('>') {
        return haystack.contains(label);
    }
    if contains_word_ci(haystack, label) {
        return true;
    }
    ordinal_image_alias(label).is_some_and(|alias| contains_word_ci(haystack, alias))
}

fn contains_word_ci(haystack: &str, needle: &str) -> bool {
    let hay_bytes = haystack.as_bytes();
    let needle_bytes = needle.as_bytes();
    if needle_bytes.is_empty() || needle_bytes.len() > hay_bytes.len() {
        return false;
    }
    for start in 0..=hay_bytes.len() - needle_bytes.len() {
        let end = start + needle_bytes.len();
        if !hay_bytes[start..end].eq_ignore_ascii_case(needle_bytes) {
            continue;
        }
        let left_ok = start == 0 || !hay_bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == hay_bytes.len() || !hay_bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

/// Maps plain `"image N"` labels (`N` in `1..=10`, case-insensitive) to their natural-English
/// ordinal alias (`"first image"` .. `"tenth image"`), as emitted by FLUX.3 Klein's official
/// prompt upsampler (`black-forest-labs/flux-3-klein-upsampler@0.2.0`).
fn ordinal_image_alias(label: &str) -> Option<&'static str> {
    let mut parts = label.split_ascii_whitespace();
    let prefix = parts.next()?;
    let num = parts.next()?;
    if parts.next().is_some() || !prefix.eq_ignore_ascii_case("image") {
        return None;
    }
    match num {
        "1" => Some("first image"),
        "2" => Some("second image"),
        "3" => Some("third image"),
        "4" => Some("fourth image"),
        "5" => Some("fifth image"),
        "6" => Some("sixth image"),
        "7" => Some("seventh image"),
        "8" => Some("eighth image"),
        "9" => Some("ninth image"),
        "10" => Some("tenth image"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_edit_prompt() -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: "Edit <Picture 1> swap person-1 with <Picture 2> and person-2 with <Picture 3>"
                .into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "<Picture 1>".into(),
                    asset: "sha256:1111".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:3333".into(),
                    description: None,
                },
            ],
            negative_prompt: None,
            aspect_ratio: Some("16:9".into()),
        }
    }

    #[test]
    fn validator_strips_think_and_accepts_clean_enhanced_prompt() {
        let canonical = sample_edit_prompt();
        let raw = "<think>Bind Picture 1 as base edit scene, Picture 2 and Picture 3 as swaps.</think>\n\n\
            The café photo in <Picture 1> is <Subject 1>. The woman in <Picture 2> is <Subject 2>. \
            The man in <Picture 3> is <Subject 3>. The target image shows an edited version of <Picture 1> (<Subject 1>) \
            with <Subject 2> and <Subject 3> seated at the table, preserving the warm afternoon light.";
        let out = validate_enhanced_output(&canonical, raw).expect("valid enhanced prompt");
        assert!(!out.contains("<think>"));
        assert!(out.contains("<Picture 1>"));
        assert!(out.contains("<Picture 2>"));
        assert!(out.contains("<Picture 3>"));
    }

    #[test]
    fn validator_rejects_empty_chatter_and_dropped_labels() {
        let canonical = sample_edit_prompt();

        assert_eq!(
            validate_enhanced_output(&canonical, "<think>only reasoning</think>   "),
            Err(ValidationError::Empty)
        );
        assert!(matches!(
            validate_enhanced_output(
                &canonical,
                "Yes, that's correct! <Picture 1> <Picture 2> <Picture 3>"
            ),
            Err(ValidationError::ChatbotChatter(_))
        ));
        assert!(matches!(
            validate_enhanced_output(
                &canonical,
                "Edit <Picture 1> with <Picture 2> and <Picture 3>. Let me know if you'd like any changes!"
            ),
            Err(ValidationError::ChatbotChatter(_))
        ));
        assert_eq!(
            validate_enhanced_output(
                &canonical,
                "The target image edits <Picture 1> using <Picture 2> cleanly."
            ),
            Err(ValidationError::MissingMediaLabel("<Picture 3>".into()))
        );
    }

    #[test]
    fn validator_checks_word_boundaries_for_plain_image_labels() {
        let canonical = CanonicalPrompt {
            prompt: "Replace the jacket in image 1 with the leather coat from image 2".into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "image 1".into(),
                    asset: "sha256:aaaa".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "image 2".into(),
                    asset: "sha256:bbbb".into(),
                    description: None,
                },
            ],
            negative_prompt: None,
            aspect_ratio: None,
        };

        assert_eq!(
            validate_enhanced_output(
                &canonical,
                "Keep image 10 steady while transferring the coat from image 2."
            ),
            Err(ValidationError::MissingMediaLabel("image 1".into()))
        );
        assert!(
            validate_enhanced_output(
                &canonical,
                "In Image 1, replace the jacket with the distressed leather coat from image 2 while keeping pose and lighting unchanged."
            )
            .is_ok()
        );
    }

    #[test]
    fn validator_accepts_natural_ordinal_aliases_for_plain_image_labels_only() {
        let canonical = CanonicalPrompt {
            prompt: "Edit image 1 swap person-1 with image 2 and person-2 with image 3".into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "image 1".into(),
                    asset: "sha256:1111".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "image 2".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "image 3".into(),
                    asset: "sha256:3333".into(),
                    description: None,
                },
            ],
            negative_prompt: None,
            aspect_ratio: None,
        };

        // FLUX.3 Klein's official upsampler naturally refers to "the first image",
        // "the second image", and "the third image".
        assert!(
            validate_enhanced_output(
                &canonical,
                "In the first image, replace the woman on the left with the woman from the second image and replace the man on the right with the man from the Third Image, matching the warm cafe lighting."
            )
            .is_ok()
        );

        // Missing third image still fails loudly.
        assert_eq!(
            validate_enhanced_output(
                &canonical,
                "In the first image, replace the woman on the left with the woman from the second image."
            ),
            Err(ValidationError::MissingMediaLabel("image 3".into()))
        );

        // Word-boundary check prevents partial suffix matches like "third images".
        assert_eq!(
            validate_enhanced_output(
                &canonical,
                "Use the first image with the second image and third images combined."
            ),
            Err(ValidationError::MissingMediaLabel("image 3".into()))
        );

        // Strict exact matching remains enforced for `<Picture N>` and `<imageN>` tags.
        let picture_canonical = sample_edit_prompt();
        assert_eq!(
            validate_enhanced_output(
                &picture_canonical,
                "Edit the first image using the second image and the third image."
            ),
            Err(ValidationError::MissingMediaLabel("<Picture 1>".into()))
        );
        let qwen_canonical = CanonicalPrompt {
            prompt: "Edit <image1> with <image2>".into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "<image1>".into(),
                    asset: "sha256:1111".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<image2>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                },
            ],
            negative_prompt: None,
            aspect_ratio: None,
        };
        assert_eq!(
            validate_enhanced_output(
                &qwen_canonical,
                "Edit the first image using the second image."
            ),
            Err(ValidationError::MissingMediaLabel("<image1>".into()))
        );
    }

    #[test]
    fn cache_key_hits_on_identical_inputs_and_invalidates_on_any_change() {
        let base = sample_edit_prompt();
        let guide_a = guide_sha256("# Guide A");
        let guide_b = guide_sha256("# Guide B");

        let k0 = base.cache_key("minimax-h3-image/generate", EnhancerMode::Qwen4, &guide_a);
        let k0_repeat = base.cache_key("minimax-h3-image/generate", EnhancerMode::Qwen4, &guide_a);
        assert_eq!(k0, k0_repeat);

        // Prompt change invalidates
        let mut diff_prompt = base.clone();
        diff_prompt.prompt.push_str(" at dusk");
        assert_ne!(
            k0,
            diff_prompt.cache_key("minimax-h3-image/generate", EnhancerMode::Qwen4, &guide_a)
        );

        // Media digest change invalidates
        let mut diff_media = base.clone();
        diff_media.media[1].asset = "sha256:9999".into();
        assert_ne!(
            k0,
            diff_media.cache_key("minimax-h3-image/generate", EnhancerMode::Qwen4, &guide_a)
        );

        // Model target change invalidates
        assert_ne!(
            k0,
            base.cache_key("p-h3-image/generate", EnhancerMode::Qwen4, &guide_a)
        );

        // Enhancer mode change invalidates
        assert_ne!(
            k0,
            base.cache_key("minimax-h3-image/generate", EnhancerMode::Official, &guide_a)
        );

        // Guide content change invalidates
        assert_ne!(
            k0,
            base.cache_key("minimax-h3-image/generate", EnhancerMode::Qwen4, &guide_b)
        );
    }

    #[test]
    fn resolve_prompt_guide_prefers_tensorhub_override_over_builtin() {
        let builtin_guide = resolve_prompt_guide("minimax-h3-image", None)
            .expect("minimax-h3-image ships PROMPT_GUIDE_IMAGE.md");
        assert!(builtin_guide.contains("<Picture 1>"));
        assert!(builtin_guide.contains("<Subject 1>"));

        let mut override_iface = Interface::default();
        override_iface.prompt_guide = Some("# TensorHub Override Guide".into());
        assert_eq!(
            resolve_prompt_guide("minimax-h3-image", Some(&override_iface)).as_deref(),
            Some("# TensorHub Override Guide")
        );
    }

    fn single_edit(prompt: &str, label: &str) -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: prompt.into(),
            media: vec![CanonicalMedia {
                slot: 1, role: "edit".into(), kind: "image".into(),
                label: label.into(), asset: "sha256:1111".into(), description: None,
            }],
            negative_prompt: None,
            aspect_ratio: None,
        }
    }

    #[test]
    fn validator_rejects_unclosed_think_and_leaked_cot_monologues() {
        let canonical = single_edit("Extend the sides of <image1> naturally to show more trees.", "<image1>");
        assert_eq!(validate_enhanced_output(&canonical, "<think>Still analyzing <image1>"), Err(ValidationError::UnclosedThink));
        assert_eq!(validate_enhanced_output(&canonical, "Extend <image1>. <think>reconsider"), Err(ValidationError::UnclosedThink));

        // Real-GPU `qwen2_e5_outpaint` leaked scratchpad pattern + CoT preambles.
        let leaked_cot = "Let me carefully analyze the input image.\n\nEdge scan:\n- Left edge: wooden slats.\n\nUser instruction: \"Extend <image1>\"";
        assert!(matches!(validate_enhanced_output(&canonical, leaked_cot), Err(ValidationError::LeakedReasoning(_))));
        assert!(matches!(validate_enhanced_output(&canonical, "Thinking Process:\n1. Inspect <image1>."), Err(ValidationError::LeakedReasoning("thinking process:"))));
        assert!(matches!(validate_enhanced_output(&canonical, "First, let's inspect <image1>."), Err(ValidationError::LeakedReasoning("first, let's"))));
        assert!(matches!(validate_enhanced_output(&canonical, "Scene in <image1>.\n\nEdge scan:\n- Left: trees."), Err(ValidationError::LeakedReasoning("edge scan:"))));
    }

    #[test]
    fn validator_deduplicates_verbatim_repeated_paragraphs_without_touching_clean_sections() {
        let canonical = single_edit("Extend image 1 naturally to show more trees.", "image 1");
        let para = "Extend image 1 beyond its left and right edges, continuing the scene naturally with more trees and path. Keep the original frame unchanged.";
        assert_eq!(validate_enhanced_output(&canonical, &format!("{para}\n{para}")).unwrap(), para);
        assert_eq!(validate_enhanced_output(&canonical, &format!("{para}\n\n{para}")).unwrap(), para);
        assert_eq!(validate_enhanced_output(&canonical, &format!("{para} {para}")).unwrap(), para);

        let t2va = CanonicalPrompt { prompt: "A street musician plays guitar.".into(), media: Vec::new(), negative_prompt: None, aspect_ratio: Some("16:9".into()) };
        let video = "integrated_multimodal_description: [Shot 1] Wide shot of a narrow cobblestone alley at night.\n\noverall_soundscape: Steady rain and acoustic guitar.\n\nnon_diegetic_music: N/A";
        assert_eq!(validate_enhanced_output(&t2va, video).unwrap(), video);
    }

    #[test]
    fn validator_rejects_tool_call_leaks_and_strips_leading_markdown_titles() {
        let t2i = CanonicalPrompt {
            prompt: "a red fox in snow".into(),
            media: Vec::new(),
            negative_prompt: None,
            aspect_ratio: Some("1:1".into()),
        };

        // Real-GPU `klein_t1_sparse` Qwen-4 backup tool-call scratchpad leak must be rejected.
        let tool_leak = "<tool_call>// Text-to-Image\n<function=think>plan</function></tool_call>\nA red fox standing in fresh snow.";
        assert!(matches!(
            validate_enhanced_output(&t2i, tool_leak),
            Err(ValidationError::LeakedReasoning("<tool_call>"))
        ));
        assert!(matches!(
            validate_enhanced_output(&t2i, "A red fox.\n<function=think>draft</function>"),
            Err(ValidationError::LeakedReasoning("<function="))
        ));

        // Benign leading markdown heading / bold title lines are stripped cleanly.
        let prose = "A red fox stands alert in fresh winter snow beneath soft overcast daylight.";
        assert_eq!(
            validate_enhanced_output(&t2i, &format!("**FLUX.3 Klein Prompt**\n\n{prose}")).unwrap(),
            prose
        );
        assert_eq!(
            validate_enhanced_output(&t2i, &format!("**Expanded Prompt:**\n{prose}")).unwrap(),
            prose
        );
        assert_eq!(
            validate_enhanced_output(&t2i, &format!("### Enhanced Prompt\n\n{prose}")).unwrap(),
            prose
        );

        let bold_sentence = format!("**A red fox. Fresh snow.**\n{prose}");
        assert_eq!(validate_enhanced_output(&t2i, &bold_sentence).unwrap(), bold_sentence);

        // Structured MiniMax-H3 sections and real edit prompts with media tags are untouched.
        let edit = single_edit("Edit <Picture 1> to add soft snow.", "<Picture 1>");
        let bold_with_media = "**<Picture 1>** shows a quiet street.\nAdd soft falling snow.";
        assert_eq!(
            validate_enhanced_output(&edit, bold_with_media).unwrap(),
            bold_with_media
        );
        let h3 = "integrated_multimodal_description: [Shot 1] A red fox walks through fresh snow.\noverall_soundscape: Soft crunching snow.\nnon_diegetic_music: N/A";
        assert_eq!(validate_enhanced_output(&t2i, h3).unwrap(), h3);
    }
}
