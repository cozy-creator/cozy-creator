//! Output sanitization and invariant validation for `_/prompt-enhancer/enhance`
//! (`cl-1454`, `cl-1496`, `cl-1851`).
//!
//! - Qwen-4 (`validate_prompt_body`): validates protective invariants (empty/truncated output,
//!   unclosed `<think>`, leaked CoT/tool-call scratchpads, chatbot refusal/chatter, bold draft
//!   notes across text and JSON leaves, structural `PromptForm` validity, and reference allowlist /
//!   modality limits), while Stage 3 Rust (`needs`) handles semantic tag expansion.
//! - Official native rewriters (`read_rewrite` / `validate_enhanced_output`): cannot omit
//!   references, so requested media-label preservation (`MissingMediaLabel`) stays enforced.

use std::{collections::HashSet, fmt};

use api::{
    canonical_prompt::{CanonicalPrompt, contains_media_label},
    invocation_plan::PromptBody,
    think::{has_unclosed_think_block, strip_think_blocks},
};
use cozy_plugin_spec::PromptForm;

/// What's wrong with an answer, as its writer is told.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidationError {
    Empty,
    UnclosedThink,
    LeakedReasoning(&'static str),
    ChatbotChatter(&'static str),
    MissingMediaLabel(String),
    Notes,
    OnlyTheRequest,
    NotInForm(String),
    UnknownReference(Vec<String>),
    RefLimitExceeded(String),
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("it's empty"),
            Self::UnclosedThink => f.write_str("its <think> block isn't closed"),
            Self::LeakedReasoning(marker) => {
                write!(f, "it holds reasoning ({marker:?})")
            }
            Self::ChatbotChatter(phrase) => {
                write!(f, "it talks to the person ({phrase:?})")
            }
            Self::MissingMediaLabel(label) => {
                write!(f, "it leaves out {label:?}")
            }
            Self::Notes => f.write_str("it holds notes on the way to a prompt"),
            Self::OnlyTheRequest => f.write_str("it only repeats the request"),
            Self::NotInForm(why) => f.write_str(why),
            Self::UnknownReference(ids) => {
                write!(f, "it names unknown reference(s): {}", ids.join(", "))
            }
            Self::RefLimitExceeded(why) => f.write_str(why),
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
    "let me carefully",
    "let me analyze",
    "let me examine",
    "let me inspect",
    "let me break down",
    "let me think",
    "let's analyze",
    "let's carefully",
    "let's examine",
    "let's break down",
    "first, let's",
    "first, let me",
    "thinking process:",
    "thought process:",
    "edge scan:",
    "user instruction:",
    "now let me compose",
    "let me draft:",
];

/// Line-leading scratchpad section headers that never belong in a final generative prompt.
const COT_LINE_PREFIXES: &[&str] = &[
    "edge scan:",
    "user instruction:",
    "thinking process:",
    "thought process:",
    "now let me compose",
    "let me draft:",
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

fn check_clean_prose(cleaned: &str) -> Result<(), ValidationError> {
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
    Ok(())
}

/// Sanitize and validate plain prompt text: strips `<think>...</think>`, unwraps benign markdown
/// fences/titles, trims a closing negative-prompt footer, deduplicates repeated paragraphs, and
/// rejects empty output, unclosed `<think>`, leaked CoT/tool-call blocks, and chatbot refusals.
/// Never scrapes or enforces prose media labels (`cl-1851`).
pub fn validate_prompt_text(raw: &str) -> Result<String, ValidationError> {
    if has_unclosed_think_block(raw) {
        return Err(ValidationError::UnclosedThink);
    }
    let stripped = strip_think_blocks(raw);
    let unwrapped = unwrap_single_fence(stripped.trim()).trim();
    let untitled = unwrap_single_fence(
        before_negative_prompt(strip_leading_markdown_title(unwrapped).trim()),
    )
    .trim();
    if untitled.is_empty() {
        return Err(ValidationError::Empty);
    }

    let deduped = deduplicate_paragraphs(untitled);
    let cleaned = strip_inline_exact_duplicate(&deduped).trim();
    if cleaned.is_empty() {
        return Err(ValidationError::Empty);
    }

    check_clean_prose(cleaned)?;
    Ok(cleaned.to_owned())
}

/// Validate an output string for an official native rewriter: official rewriters cannot omit
/// references, so every media label emitted into `canonical.prompt` must survive intact.
pub fn validate_enhanced_output(
    canonical: &CanonicalPrompt,
    raw: &str,
) -> Result<String, ValidationError> {
    let cleaned = validate_prompt_text(raw)?;
    for media in &canonical.media {
        let label = media.label.trim();
        if label.is_empty() {
            continue;
        }
        // Only require labels that were actually emitted into the compiled prompt.
        if !contains_media_label(&canonical.prompt, label) {
            continue;
        }
        if !contains_media_label(&cleaned, label) {
            return Err(ValidationError::MissingMediaLabel(label.to_owned()));
        }
    }
    Ok(cleaned)
}

/// Validate a [`PromptBody`] (`Text` or native nested `JsonObject`) against `form`,
/// `has_selected_refs`, and `human_prompt` (`cl-1851`).
pub fn validate_prompt_body(
    body: PromptBody,
    form: PromptForm,
    has_selected_refs: bool,
    human_prompt: &str,
) -> Result<PromptBody, ValidationError> {
    match body {
        PromptBody::Text(raw) => {
            let cleaned = validate_prompt_text(&raw)?;
            let cleaned = form.closed(&cleaned).unwrap_or(cleaned);
            if holds_notes(&cleaned) {
                return Err(ValidationError::Notes);
            }
            let missed = |text: &str| form.missed_by(text, has_selected_refs);
            let words = |text: &str| {
                text.split(|c: char| !c.is_alphanumeric())
                    .filter(|word| !word.is_empty())
                    .map(str::to_lowercase)
                    .collect::<Vec<_>>()
            };
            if words(&cleaned) == words(human_prompt)
                && (form == PromptForm::Words || missed(human_prompt).is_some())
            {
                return Err(ValidationError::OnlyTheRequest);
            }
            if let Some(why) = missed(&cleaned) {
                return Err(ValidationError::NotInForm(why));
            }
            // Upgrade valid JSON text on JSON-form models into `PromptBody::JsonObject` so Stage 3
            // expands semantic `<id>` tags safely inside leaf strings without touching JSON keys.
            Ok(PromptBody::from_wire_str(&cleaned, form))
        }
        PromptBody::JsonObject(map) => {
            if map.is_empty() {
                return Err(ValidationError::Empty);
            }
            let body = PromptBody::JsonObject(map);
            let mut leaf_err: Option<ValidationError> = None;
            body.visit_strings(&mut |leaf| {
                if leaf_err.is_some() {
                    return;
                }
                if has_unclosed_think_block(leaf) {
                    leaf_err = Some(ValidationError::UnclosedThink);
                    return;
                }
                let trimmed = leaf.trim();
                if let Err(err) = check_clean_prose(trimmed) {
                    leaf_err = Some(err);
                    return;
                }
                if holds_notes(trimmed) {
                    leaf_err = Some(ValidationError::Notes);
                }
            });
            if let Some(err) = leaf_err {
                return Err(err);
            }
            if let Some(why) = form.missed_by_body(&body, has_selected_refs) {
                return Err(ValidationError::NotInForm(why));
            }
            Ok(body)
        }
    }
}

/// The prompt before a closing "Negative prompt" section, which no guide asks for (cl-1836). That is the label and one line, beside or
/// below it. If more follows, all of `text`: the prompt before it may have been a draft.
fn before_negative_prompt(text: &str) -> &str {
    const LABEL: &str = "negative prompt";
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        let before = &text[..at];
        at += line.len();
        let words = line.trim_start_matches(|c: char| c.is_whitespace() || "#*_".contains(c));
        let Some((label, after)) = words.split_at_checked(LABEL.len()) else { continue };
        let after = after.trim_matches(|c: char| c.is_whitespace() || "*_".contains(c));
        let is_label = label.eq_ignore_ascii_case(LABEL) && (after.is_empty() || after.starts_with([':', '：']));
        let beside = !after.trim_start_matches([':', '：', '*', '_']).trim().is_empty();
        let below = text[at..].lines().filter(|line| !line.trim().is_empty()).count();
        if is_label && !before.trim().is_empty() && usize::from(beside) + below <= 1 {
            return before.trim_end();
        }
    }
    text
}

/// `raw` as a rewrite of `canonical` for a model that reads `form` (used by official upsamplers).
/// Enforces requested media-label preservation (`MissingMediaLabel`) since official rewriters cannot
/// omit references. The request itself is none, unless it was in that form already.
pub fn read_rewrite(canonical: &CanonicalPrompt, form: PromptForm, raw: &str) -> Result<String, ValidationError> {
    let prompt = validate_enhanced_output(canonical, raw)?;
    let prompt = form.closed(&prompt).unwrap_or(prompt);
    let missed = |text: &str| form.missed_by(text, !canonical.media.is_empty());
    let words = |text: &str| text.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect::<Vec<_>>();
    if words(&prompt) == words(&canonical.prompt) && (form == PromptForm::Words || missed(&canonical.prompt).is_some()) {
        return Err(ValidationError::OnlyTheRequest);
    }
    missed(&prompt).map_or(Ok(prompt), |why| Err(ValidationError::NotInForm(why)))
}

/// Whether `text` is Qwen4's notes on the way to a prompt: a line begins with a bold label or title (`1. **Analyze the Request:**`,
/// `**FLUX.3 Klein Prompt** — Text-to-Image`), which no guide asks for.
pub fn holds_notes(text: &str) -> bool {
    let list = |c: char| c.is_whitespace() || c.is_ascii_digit() || "-*•.)".contains(c);
    text.lines().any(|line| {
        let Some((label, after)) = line.split_once("**").filter(|(before, _)| before.chars().all(list)).and_then(|(_, rest)| rest.split_once("**")) else { return false };
        label.trim_end().ends_with([':', '：']) || after.trim_start().starts_with([':', '：', '—', '–', '|', '·'])
    })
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

/// Trims an exact inline 2x repetition separated only by whitespace (`"<para> <para>"`).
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
    let is_md_heading = first.starts_with('#') && first.trim_start_matches('#').starts_with(' ');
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn validator_strips_think_rejects_chatter_and_tool_calls_without_prose_label_scraping() {
        let raw = "<think>Plan scene.</think>\n\nThe woman shown as <ashlyn> walks along a sunlit shore.";
        let out = validate_prompt_text(raw).expect("valid prompt");
        assert_eq!(out, "The woman shown as <ashlyn> walks along a sunlit shore.");

        assert_eq!(
            validate_prompt_text("<think>only reasoning</think>   "),
            Err(ValidationError::Empty)
        );
        assert!(matches!(
            validate_prompt_text("Yes, that's correct! <ashlyn> walks on the beach."),
            Err(ValidationError::ChatbotChatter(_))
        ));
        assert!(matches!(
            validate_prompt_text("A fox in snow. Let me know if you'd like any changes!"),
            Err(ValidationError::ChatbotChatter(_))
        ));
        assert!(matches!(
            validate_prompt_text("<tool_call>plan</tool_call>\nA red fox in snow."),
            Err(ValidationError::LeakedReasoning("<tool_call>"))
        ));
        assert_eq!(
            validate_prompt_text("<think>Unclosed reasoning"),
            Err(ValidationError::UnclosedThink)
        );

        // Grouped / omitted media references are NEVER rejected by prose scraping (`cl-1851`).
        assert!(
            validate_prompt_text("The woman shown across images 2 and 3 stands by the sea.")
                .is_ok()
        );
    }

    #[test]
    fn notes_on_the_way_to_a_prompt_are_no_prompt() {
        for notes in [
            "1.  **Analyze the Request:**\n    *   **User Prompt:** \"A red moth\"\n\nA square album cover of a red moth.",
            "- User wants a large wall print.\n\n**Drafting the prompt:**\n\nA map.\n\n**Refining:** This is good.",
            "A cat naps on a sill.\n\n**Negative prompt:** blurry",
            "**FLUX.3 Klein Prompt** — Text-to-Image · 1:1\n\nA cat naps on a sill.",
            "**分析请求**：一只红色的飞蛾\n\n黑色天鹅绒上的红色飞蛾。",
        ] {
            assert!(holds_notes(notes), "{notes}");
        }
        for prompt in [
            "summary:\n[video editing] A **bold** red coat: wool.\n- Guide plate: partially_preserved",
            "A sign reads **OPEN**. Rain.",
            "**A cat** naps.",
        ] {
            assert!(!holds_notes(prompt), "{prompt}");
        }
    }

    #[test]
    fn a_closing_negative_prompt_is_left_out_and_nothing_else() {
        let prompt = "A cook leans forward in a cramped, narrow kitchen. Shot from a slight low angle.";
        assert_eq!(
            validate_prompt_text(&format!("**FLUX.3 Klein Prompt**\n\n{prompt}\n\n**Negative prompt:** text, logo")).unwrap(),
            prompt
        );
        for closing in [
            "**Negative Prompt**\n\ntext, logo",
            "Negative prompt: text, logo",
            "### Negative prompt\ntext, logo",
            "**Negative prompt**: text, logo\n",
        ] {
            assert_eq!(validate_prompt_text(&format!("{prompt}\n\n{closing}")).unwrap(), prompt, "{closing}");
        }
        for whole in [
            "A cook.\n\n**Negative prompt:** blurry\n\n**Final prompt:** A cook in a narrow kitchen.",
            "Negative prompt: blurry",
            "A cook reads a poster.\nNegative prompts are written on it.",
        ] {
            assert_eq!(validate_prompt_text(whole).unwrap(), whole);
        }
    }

    #[test]
    fn validate_prompt_body_checks_nested_json_objects_and_rejects_chatter_leaves() {
        let ideogram = PromptForm::Json {
            keys: &["high_level_description", "compositional_deconstruction"],
            with_media: &["instruction_caption"],
        };
        let valid_i2i = PromptBody::JsonObject(
            serde_json::from_value(json!({
                "instruction_caption": {
                    "high_level_instruction": "Rear view of <ashlyn> on a beach.",
                    "content_change_instructions": [
                        { "type": "character_add", "desc": "Place <ashlyn.body> facing the ocean." }
                    ],
                    "content_that_stay_the_same": [],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": []
                }
            }))
            .unwrap(),
        );
        assert!(validate_prompt_body(valid_i2i, ideogram, true, "back view of <ashlyn>").is_ok());

        // Rejects I2I JSON when 0 refs were selected (T2I requires high_level_description).
        let mismatched = PromptBody::JsonObject(
            serde_json::from_value(json!({
                "instruction_caption": { "high_level_instruction": "A sunny beach." }
            }))
            .unwrap(),
        );
        assert!(matches!(
            validate_prompt_body(mismatched, ideogram, false, "a beach"),
            Err(ValidationError::NotInForm(_))
        ));

        // Rejects chatbot refusal inside JSON leaf string.
        let refusal = PromptBody::JsonObject(
            serde_json::from_value(json!({
                "high_level_description": "I cannot fulfill this request.",
                "compositional_deconstruction": { "background": "", "elements": [] }
            }))
            .unwrap(),
        );
        assert!(matches!(
            validate_prompt_body(refusal, ideogram, false, "a poster"),
            Err(ValidationError::ChatbotChatter(_))
        ));

        // Rejects bold draft notes (`holds_notes`) inside JSON leaf strings too.
        let notes_in_json = PromptBody::JsonObject(
            serde_json::from_value(json!({
                "high_level_description": "1. **Analyze the Request:**\nA clean poster of a ceramic vase.",
                "compositional_deconstruction": { "background": "", "elements": [] }
            }))
            .unwrap(),
        );
        assert_eq!(
            validate_prompt_body(notes_in_json, ideogram, false, "a ceramic vase poster"),
            Err(ValidationError::Notes)
        );
    }

    #[test]
    fn official_read_rewrite_enforces_missing_media_label() {
        let canonical = CanonicalPrompt {
            prompt: "Make the coat in <Picture 1> crimson red.".into(),
            media: vec![api::canonical_prompt::CanonicalMedia {
                slot: 1,
                role: "edit".into(),
                kind: "image".into(),
                label: "<Picture 1>".into(),
                asset: "sha256:1111".into(),
                description: None,
            }],
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        };
        assert_eq!(
            read_rewrite(&canonical, PromptForm::Words, "A crimson wool coat on a foggy street."),
            Err(ValidationError::MissingMediaLabel("<Picture 1>".into()))
        );
        assert!(
            read_rewrite(
                &canonical,
                PromptForm::Words,
                "Edit <Picture 1> so the coat is deep crimson wool."
            )
            .is_ok()
        );
    }
}
