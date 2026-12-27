//! Strict output sanitization and invariant validation for `_/prompt-enhancer/enhance`
//! (`cl-1454`, moved out of `crates/api/src/canonical_prompt.rs` in `cl-1496`).

use std::{collections::HashSet, fmt};

use api::{
    canonical_prompt::{CanonicalMedia, CanonicalPrompt, contains_media_label},
    think::{has_unclosed_think_block, strip_think_blocks},
};

/// Strict sanity failure returned by [`validate_enhanced_output`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidationError {
    Empty,
    UnclosedThink,
    LeakedReasoning(&'static str),
    ChatbotChatter(&'static str),
    MissingMediaLabel(String),
    DanglingMediaLabel(String),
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
            Self::DanglingMediaLabel(label) => {
                write!(f, "enhancer left dangling out-of-range media reference label {label:?}")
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

/// Strip closed `<think>...</think>` reasoning blocks, reject unclosed reasoning blocks, empty
/// output, leaked chain-of-thought scratchpads, and chatbot refusal/chatter, unwrap a benign
/// leading markdown heading/bold title line, deduplicate exact repeated paragraphs, and verify
/// every referenced media label from `canonical` survived cleanly.
pub fn validate_enhanced_output(
    canonical: &CanonicalPrompt,
    raw: &str,
) -> Result<String, ValidationError> {
    let original_labels: Vec<String> = canonical.media.iter().map(|m| m.label.clone()).collect();
    validate_enhanced_output_for_media(
        canonical,
        &canonical.media,
        &original_labels,
        &[],
        false,
        raw,
    )
}

/// Like [`validate_enhanced_output`], validating against a filtered & atomically renumbered
/// `kept_media` list (`xs-294`):
/// - Any dropped slot whose original label was cited before renumbering (`cited_dropped_labels`)
///   is rejected loudly via [`ValidationError::DanglingMediaLabel`].
/// - Every kept slot with a non-empty label must appear in `cleaned` (always when
///   `require_all_kept_labels` is `true`, i.e. dynamic selection is active, or when its original
///   label was present in `canonical.prompt`).
/// - No stale label from `canonical.media` outside `kept_media`'s labels may linger in `cleaned`.
pub fn validate_enhanced_output_for_media(
    canonical: &CanonicalPrompt,
    kept_media: &[CanonicalMedia],
    kept_original_labels: &[String],
    cited_dropped_labels: &[String],
    require_all_kept_labels: bool,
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

    if let Some(dangling) = cited_dropped_labels
        .iter()
        .map(|s| s.trim())
        .find(|s| !s.is_empty())
    {
        return Err(ValidationError::DanglingMediaLabel(dangling.to_owned()));
    }

    let mut kept_label_keys: HashSet<String> = HashSet::with_capacity(kept_media.len());
    for (media, orig_label) in kept_media.iter().zip(kept_original_labels.iter()) {
        let label = media.label.trim();
        if !label.is_empty() {
            kept_label_keys.insert(label.to_ascii_lowercase());
        }
        let orig = orig_label.trim();
        if label.is_empty() {
            continue;
        }
        // When dynamic selection is active, every kept labeled slot must be explicitly cited
        // (prevents direct-run face/body inversion even when the caller's draft omitted labels).
        if !require_all_kept_labels && (orig.is_empty() || !contains_media_label(&canonical.prompt, orig)) {
            continue;
        }
        if !contains_media_label(cleaned, label) {
            return Err(ValidationError::MissingMediaLabel(label.to_owned()));
        }
    }

    // Ensure no dropped/out-of-range label from the pre-selection media list lingers in `cleaned`.
    for orig in &canonical.media {
        let label = orig.label.trim();
        if label.is_empty() || kept_label_keys.contains(&label.to_ascii_lowercase()) {
            continue;
        }
        if contains_media_label(cleaned, label) {
            return Err(ValidationError::DanglingMediaLabel(label.to_owned()));
        }
    }
    Ok(cleaned.to_owned())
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

#[cfg(test)]
mod tests {
    use api::canonical_prompt::CanonicalMedia;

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
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:3333".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: Some("16:9".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        }
    }

    fn single_edit(prompt: &str, label: &str) -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: prompt.into(),
            media: vec![CanonicalMedia {
                slot: 1,
                role: "edit".into(),
                kind: "image".into(),
                label: label.into(),
                asset: "sha256:1111".into(),
                description: None,
                character_group: None,
                sheet_kind: None,
                pinned: true,
            }],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        }
    }

    #[test]
    fn validator_strips_think_and_accepts_clean_enhanced_prompt() {
        let canonical = sample_edit_prompt();
        let raw = "<think>Keep Picture 1 as base edit scene.</think>\n\n\
            <Picture 1> shows the base scene being edited. The woman in <Picture 2> is <Subject 1>. \
            The man in <Picture 3> is <Subject 2>.";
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
    fn notes_on_the_way_to_a_prompt_are_no_prompt() {
        // Answers of the RC on 2026-12-26, cut short: two with notes, what it put under a third and over a fourth. The last is made up.
        for notes in [
            "1.  **Analyze the Request:**\n    *   **User Prompt:** \"A red moth\"\n\nA square album cover of a red moth.",
            "- User wants a large wall print.\n\n**Drafting the prompt:**\n\nA map.\n\n**Refining:** This is good.",
            "A cat naps on a sill.\n\n**Negative prompt:** blurry",
            "**FLUX.3 Klein Prompt** — Text-to-Image · 1:1\n\nA cat naps on a sill.",
            "**分析请求**：一只红色的飞蛾\n\n黑色天鹅绒上的红色飞蛾。",
        ] {
            assert!(holds_notes(notes), "{notes}");
        }
        for prompt in ["summary:\n[video editing] A **bold** red coat: wool.\n- Guide plate: partially_preserved", "A sign reads **OPEN**. Rain.", "**A cat** naps."] {
            assert!(!holds_notes(prompt), "{prompt}");
        }
    }

    #[test]
    fn validator_checks_word_boundaries_and_natural_ordinal_aliases() {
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
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "image 2".into(),
                    asset: "sha256:bbbb".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        };
        assert_eq!(
            validate_enhanced_output(&canonical, "Keep image 10 steady using image 2."),
            Err(ValidationError::MissingMediaLabel("image 1".into()))
        );
        assert!(
            validate_enhanced_output(
                &canonical,
                "In the first image, replace the jacket with the leather coat from the second image."
            )
            .is_ok()
        );
        assert_eq!(
            validate_enhanced_output(
                &sample_edit_prompt(),
                "Edit the first image using the second image and the third image."
            ),
            Err(ValidationError::MissingMediaLabel("<Picture 1>".into()))
        );
    }

    #[test]
    fn validator_rejects_tool_call_leaks_and_strips_markdown_wrappers() {
        let t2i = CanonicalPrompt {
            prompt: "a red fox in snow".into(),
            media: Vec::new(),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: Some("1:1".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        };

        let tool_leak = "<tool_call>// Text-to-Image\n<function=think>plan</function></tool_call>\nA red fox standing in fresh snow.";
        assert!(matches!(
            validate_enhanced_output(&t2i, tool_leak),
            Err(ValidationError::LeakedReasoning("<tool_call>"))
        ));
        assert!(matches!(
            validate_enhanced_output(&t2i, "A red fox.\n<function=think>draft</function>"),
            Err(ValidationError::LeakedReasoning("<function="))
        ));

        let prose = "A red fox stands alert in fresh winter snow beneath soft overcast daylight.";
        assert_eq!(
            validate_enhanced_output(&t2i, &format!("```markdown\n{prose}\n```")).unwrap(),
            prose
        );
        assert_eq!(
            validate_enhanced_output(&t2i, &format!("**FLUX.3 Klein Prompt**\n\n{prose}")).unwrap(),
            prose
        );
        assert_eq!(
            validate_enhanced_output(&t2i, &format!("### Enhanced Prompt\n\n{prose}")).unwrap(),
            prose
        );

        let edit = single_edit("Extend <image1> naturally.", "<image1>");
        assert_eq!(
            validate_enhanced_output(&edit, "<think>Still analyzing <image1>"),
            Err(ValidationError::UnclosedThink)
        );
        let para = "Extend <image1> beyond its left and right edges, continuing the scene naturally with more trees.";
        assert_eq!(
            validate_enhanced_output(&edit, &format!("{para}\n{para}")).unwrap(),
            para
        );
    }

    #[test]
    fn validator_rejects_dangling_dropped_labels_and_direct_run_manual_renumbering_inversion() {
        use api::canonical_prompt::apply_selected_slots_and_renumber;

        // Direct `cozy run` prompt omitting `<Picture 2>` / `<Picture 3>` in the draft text,
        // with expandable Character face (slot 2) + body (slot 3).
        let direct = CanonicalPrompt {
            prompt: "Edit <Picture 1> to place Alice's silhouette in the doorway.".into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "<Picture 1>".into(),
                    asset: "sha256:edit".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:alice_face".into(),
                    description: None,
                    character_group: Some("alice:default".into()),
                    sheet_kind: Some("face".into()),
                    pinned: false,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:alice_body".into(),
                    description: None,
                    character_group: Some("alice:default".into()),
                    sheet_kind: Some("body".into()),
                    pinned: false,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        };

        // 1. Qwen-4 selects body-only `[1, 3]` BUT prematurely renumbered `<Picture 3>` -> `<Picture 2>`
        //    in its prose: must fail loudly with `DanglingMediaLabel("<Picture 2>")` (never invert face/body!).
        let inverted = apply_selected_slots_and_renumber(
            &direct,
            "Edit <Picture 1> to place the silhouette from <Picture 2> in the doorway.",
            Some(&[1, 3]),
        );
        assert_eq!(
            validate_enhanced_output_for_media(
                &direct,
                &inverted.kept_media,
                &inverted.original_labels,
                &inverted.cited_dropped_labels,
                inverted.selected_slots.is_some(),
                &inverted.prompt,
            ),
            Err(ValidationError::DanglingMediaLabel("<Picture 2>".into()))
        );

        // 2. Qwen-4 selects body-only `[1, 3]` and omits `<Picture 3>` altogether: because dynamic
        //    selection is active, `require_all_kept_labels` rejects with `MissingMediaLabel("<Picture 2>")`
        //    even though `direct.prompt` did not literally contain `<Picture 3>`.
        let omitted = apply_selected_slots_and_renumber(
            &direct,
            "Edit <Picture 1> to place a silhouette in the doorway.",
            Some(&[1, 3]),
        );
        assert_eq!(
            validate_enhanced_output_for_media(
                &direct,
                &omitted.kept_media,
                &omitted.original_labels,
                &omitted.cited_dropped_labels,
                omitted.selected_slots.is_some(),
                &omitted.prompt,
            ),
            Err(ValidationError::MissingMediaLabel("<Picture 2>".into()))
        );

        // 3. Post-renumbering stale label check: direct call with stale `<Picture 3>` remaining
        //    when only `<Picture 1>` and `<Picture 2>` are kept must return `DanglingMediaLabel("<Picture 3>")`.
        let kept_two = direct.media[..2].to_vec();
        let orig_two: Vec<String> = kept_two.iter().map(|m| m.label.clone()).collect();
        assert_eq!(
            validate_enhanced_output_for_media(
                &direct,
                &kept_two,
                &orig_two,
                &[],
                true,
                "Edit <Picture 1> using <Picture 2> and stale <Picture 3>.",
            ),
            Err(ValidationError::DanglingMediaLabel("<Picture 3>".into()))
        );

        // 4. Clean body-only selection citing original `<Picture 3>` renumbers to `<Picture 2>` and passes.
        let clean = apply_selected_slots_and_renumber(
            &direct,
            "Edit <Picture 1> to place the silhouette from <Picture 3> in the doorway.",
            Some(&[1, 3]),
        );
        let validated = validate_enhanced_output_for_media(
            &direct,
            &clean.kept_media,
            &clean.original_labels,
            &clean.cited_dropped_labels,
            clean.selected_slots.is_some(),
            &clean.prompt,
        )
        .expect("clean body-only selection passes");
        assert_eq!(
            validated,
            "Edit <Picture 1> to place the silhouette from <Picture 2> in the doorway."
        );
    }
}
