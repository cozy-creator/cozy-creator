//! Strict output sanitization and invariant validation for `_/prompt-enhancer/enhance`
//! (`cl-1454`, moved out of `crates/api/src/canonical_prompt.rs` in `cl-1496`).

use std::{collections::HashSet, fmt};

use api::{
    canonical_prompt::{CanonicalPrompt, contains_media_label},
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
    MissingWords(String),
    TaggedHeading,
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
            Self::MissingWords(words) => write!(f, "enhancer dropped the quoted words {words:?}"),
            Self::TaggedHeading => f.write_str("enhancer wrote its headings as tags, where they are plain words with a colon"),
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
    if cleaned.lines().all(says_nothing) {
        return Err(ValidationError::Empty);
    }
    if cleaned.lines().any(is_tagged_heading) {
        return Err(ValidationError::TaggedHeading);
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
        if !contains_media_label(&canonical.prompt, label) {
            continue;
        }
        if !contains_media_label(cleaned, label) {
            return Err(ValidationError::MissingMediaLabel(label.to_owned()));
        }
    }

    Ok(cleaned.to_owned())
}

/// What `prompt` says in quotation marks, a line of speech or the words on a sign, stands in `rewritten` too, whatever the marks and capitals. A
/// prompt that is one quotation asks for nothing in it, and one written as JSON quotes for its form.
pub fn keeps_quoted(prompt: &str, rewritten: &str) -> Result<(), ValidationError> {
    if serde_json::from_str::<serde_json::Value>(prompt).is_ok_and(|json| json.is_object() || json.is_array()) {
        return Ok(());
    }
    let letters = |words: &str| words.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect::<String>();
    let (held, chars) = (letters(rewritten), prompt.chars().collect::<Vec<_>>());
    let mut from = 0;
    while from < chars.len() {
        let (open, before, next) = (chars[from], from.checked_sub(1).map(|at| chars[at]), chars.get(from + 1));
        let single = matches!(open, '\'' | '‘' | '‚');
        let ends: &[char] = match open {
            // After a digit it's an inch.
            '"' if !before.is_some_and(|c| c.is_ascii_digit()) && next.is_some_and(|c| !c.is_whitespace()) => &['"'],
            // Within a word, after one, or before a digit ('90s) it's an apostrophe.
            _ if single && !before.is_some_and(char::is_alphanumeric) && next.is_some_and(|c| !c.is_whitespace() && !c.is_ascii_digit()) => &['\'', '’', '‘'],
            '“' => &['”'],
            '„' => &['“', '”'],
            '«' => &['»'],
            '»' => &['«'],
            '「' => &['」'],
            '『' => &['』'],
            _ => &[],
        };
        let ends_at = |at: &usize| ends.contains(&chars[*at]) && !(single && (chars[at - 1].is_whitespace() || chars.get(at + 1).is_some_and(|c| c.is_alphanumeric())));
        let Some(end) = (from + 1..chars.len()).find(ends_at) else {
            from += 1;
            continue;
        };
        let quoted: String = chars[from + 1..end].iter().collect();
        if letters(&quoted) != letters(prompt) && !held.contains(&letters(&quoted)) {
            return Err(ValidationError::MissingWords(quoted.trim().to_owned()));
        }
        from = end + 1;
    }
    Ok(())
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

/// A heading in brackets, `<summary: …>`, or its end, `</retention_analysis>`. `<red_coat>` is a box's name.
fn is_tagged_heading(line: &str) -> bool {
    let Some(tag) = line.trim_start().strip_prefix('<') else { return false };
    let (closes, tag) = tag.strip_prefix('/').map_or((false, tag), |tag| (true, tag));
    let (word, after) = tag.split_at(tag.find(|c: char| !c.is_ascii_lowercase() && c != '_').unwrap_or(tag.len()));
    if closes {
        return word.contains('_') && after.starts_with('>');
    }
    !word.is_empty() && after.strip_prefix(':').is_some_and(|after| after.is_empty() || after.starts_with(char::is_whitespace))
}

/// A blank line, or a section's label with nothing in it (`overall_soundscape: N/A`).
fn says_nothing(line: &str) -> bool {
    let label = |label: &str| label.chars().all(|c| c.is_alphanumeric() || c == '_');
    let said = line.trim().split_once(':').filter(|(before, _)| label(before)).map_or(line, |(_, said)| said).trim();
    said.is_empty() || said.eq_ignore_ascii_case("n/a")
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
            edit_mode: None,
            aspect_ratio: Some("16:9".into()),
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
            }],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: None,
        }
    }

    #[test]
    fn validator_strips_think_and_accepts_clean_enhanced_prompt() {
        let canonical = sample_edit_prompt();
        let raw = "<think>Bind Picture 1 as base edit scene.</think>\n\n\
            The photo in <Picture 1> is <Subject 1>. The woman in <Picture 2> is <Subject 2>. \
            The man in <Picture 3> is <Subject 3>.";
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
        // A whole answer for "Un plan de huit secondes d'une plage vide, muet".
        let plain = CanonicalPrompt { media: vec![], ..canonical.clone() };
        assert_eq!(validate_enhanced_output(&plain, "overall_soundscape: N/A\nnon_diegetic_music: N/A"), Err(ValidationError::Empty));
        assert!(validate_enhanced_output(&plain, "integrated_multimodal_description: [Shot 1] An empty beach.\noverall_soundscape: N/A").is_ok());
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
    fn whats_said_in_quotation_marks_stays() {
        let lost = |prompt: &str, rewritten: &str| keeps_quoted(prompt, rewritten).err();
        // An answer of 2026-12-26, cut short: he shouts, and nobody knows what.
        let paris = "Un homme crie « Au revoir, Paris ! » sur un pont, format carré";
        let shouts = "Un homme prend une grande inspiration et crie vers le ciel. Sa voix résonne contre les parapets.";
        assert_eq!(lost(paris, shouts), Some(ValidationError::MissingWords("Au revoir, Paris !".into())));
        for quoted in ["\"Hello there\"", "“Hello there”", "„Hello there“", "»Hello there«", "「Hello there」", "『Hello there』", "'Hello there'", "‘Hello there’", "‚Hello there‘"] {
            assert_eq!(lost(&format!("She says {quoted}, softly"), "She greets him."), Some(ValidationError::MissingWords("Hello there".into())), "{quoted}");
        }
        assert!(lost("女人说\"早上好\"", "A woman smiles.").is_some());
        for (prompt, rewritten) in [
            (paris, "He says <d><french>Au revoir, Paris!</d>"),
            ("Ein Schild: „Zimmer frei“, und sie ruft ‘Don’t go’", "A sign reads \"ZIMMER FREI\". She calls: don't go."),
            ("女人说“早上好，你吃饭了吗”", "<d><chinese>早上好，你吃饭了吗？</d>"),
            // One whole quotation, inches, apostrophes, and a mark that never ends.
            ("\"A cat sleeps on a red sofa\"", "A tabby naps on a crimson couch."),
            ("A 5\" lens beside a 7\" screen", "A lens lies beside a small screen."),
            ("The dogs' bowl isn't in the cats' room, '90s style, the kids' toys", "A bowl on a tiled floor."),
            ("She says \"hello", "She greets him."),
            (r#"{"subject": "a red fox", "style": "watercolor"}"#, "A fox in loose washes of color."),
        ] {
            assert_eq!(lost(prompt, rewritten), None, "{prompt}");
        }
    }

    #[test]
    fn headings_written_as_tags_are_no_prompt() {
        let canonical = CanonicalPrompt { prompt: "with <gardener> instead".into(), media: vec![], edit_mode: None, negative_prompt: None, aspect_ratio: None };
        // As Qwen4 wrote it for "Ersetze den Mann … durch <gardener>, Ton aus".
        let tagged = "subject_definitions:\n<gardener> is a man in a raincoat.\n</subject_definitions>\n<summary: [video editing + character swap]>\n<retention_analysis:\nGuide plate: partially_preserved\n</retention_analysis>";
        for text in [tagged, "<summary: [video editing]>", "<retention_analysis:\nGuide plate"] {
            assert_eq!(validate_enhanced_output(&canonical, text), Err(ValidationError::TaggedHeading), "{text}");
        }
        for text in ["summary:\n[video editing] With <gardener>.", "<red_coat> is a coat.\nShe says <d><french>Bonne nuit.</french></d>", "<edit:clip> at night"] {
            assert!(validate_enhanced_output(&canonical, text).is_ok(), "{text}");
        }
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
            edit_mode: None,
            aspect_ratio: None,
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
}
