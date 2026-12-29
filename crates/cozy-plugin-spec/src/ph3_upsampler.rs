//! Official Pruna AI P-H3-Image prompt upsampler validation helpers
//! (verbatim port of `p-h3-image/upsampler.py:25-44, 95-101`), shared between
//! `minimax-h3` and `prompt-enhancer`.

/// Whether P-H3-Image edits Picture 1. Pruna's own pipeline does whenever there is one: `pictures > 0`. Cozy does where an edit is asked for,
/// `<edit:name>`, while `<name>` only uses the picture (xs-261).
pub const fn edits_picture_1(asked: bool, pictures: usize) -> bool {
    asked && pictures > 0
}

const PH3_UPSAMPLER_EDIT_SECTIONS: [&str; 6] = [
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
];

fn is_valid_ph3_retention_line(line: &str) -> bool {
    let Some(rest) = line
        .strip_prefix("<Picture ")
        .or_else(|| line.strip_prefix("<Subject "))
    else {
        return false;
    };
    let Some((digits, after_gt)) = rest.split_once('>') else {
        return false;
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let after_opt = if let Some(p) = after_gt.strip_prefix(" (") {
        let Some((_, c)) = p.split_once(')') else {
            return false;
        };
        c
    } else {
        after_gt
    };
    let Some(after_colon) = after_opt.strip_prefix(':') else {
        return false;
    };
    let body = after_colon.trim_start();
    let Some(after_kind) = [
        "fully_preserved",
        "partially_preserved",
        "attribute_transfer",
        "weak_reference",
    ]
    .iter()
    .find_map(|k| body.strip_prefix(k))
    else {
        return false;
    };
    let ws = after_kind.trim_start();
    ws.starts_with('-') || ws.starts_with('–') || ws.starts_with('—')
}

/// Returns `true` when `prompt` is in one of the two edit forms P-H3-Image reads:
/// the canonical 6-section `[keyframe completion]` brief with valid `retention_analysis` lines,
/// or a single-line `"Edit <Picture 1>."` paragraph containing `"Keep"`.
pub fn is_ph3_edit_prompt(prompt: &str) -> bool {
    let text = prompt.trim();
    let (mut sections, mut ret_lines, mut in_ret) = (Vec::new(), Vec::new(), false);
    for raw_line in text.lines() {
        let te = raw_line.trim_end_matches([' ', '\t']);
        if let Some(name) = te.strip_suffix(':')
            && PH3_UPSAMPLER_EDIT_SECTIONS.contains(&name)
        {
            sections.push(name);
            in_ret = name == "retention_analysis";
            continue;
        }
        if in_ret {
            let t = raw_line.trim();
            if !t.is_empty() {
                ret_lines.push(t);
            }
        }
    }
    if !sections.is_empty() {
        return sections.as_slice() == PH3_UPSAMPLER_EDIT_SECTIONS
            && text.matches("[keyframe completion]").count() == 1
            && !ret_lines.is_empty()
            && ret_lines.iter().all(|l| is_valid_ph3_retention_line(l));
    }
    text.starts_with("Edit <Picture 1>.") && text.contains("Keep") && !text.contains('\n')
}

/// Parse raw unstripped P-H3-Image upsampler output containing a single `</think>` delimiter
/// (matching `p-h3-image/upsampler.py:95-101`): requires exactly one `</think>`, at least 5 words
/// in the post-`</think>` prompt, and (when `is_edit`) a valid [`is_ph3_edit_prompt`] structure.
pub fn parse_ph3_upsampler_answer(raw_output: &str, is_edit: bool) -> Option<String> {
    if raw_output.matches("</think>").count() != 1 {
        return None;
    }
    let (_, after) = raw_output.split_once("</think>")?;
    let prompt = after.trim();
    if prompt.split_whitespace().count() < 5 {
        return None;
    }
    if is_edit && !is_ph3_edit_prompt(prompt) {
        return None;
    }
    Some(prompt.to_owned())
}

/// Validate output returned by `qwen3.5/ask` for the P-H3-Image native upsampler.
///
/// Handles both:
/// - Raw output still containing `<think>...</think>` (delegating directly to
///   [`parse_ph3_upsampler_answer`]), and
/// - Post-thinking visible text already split by Strassen's LLM thinking parser into
///   `Part::Thinking` + `Part::Text` (rejecting any unclosed `<think>` and enforcing the exact
///   same `>= 5` words and [`is_ph3_edit_prompt`] invariants via [`parse_ph3_upsampler_answer`]).
pub fn validate_ph3_upsampler_output(raw_output: &str, is_edit: bool) -> Option<String> {
    if raw_output.contains("</think>") {
        parse_ph3_upsampler_answer(raw_output, is_edit)
    } else if raw_output.contains("<think>") {
        None
    } else {
        parse_ph3_upsampler_answer(&format!("</think>{raw_output}"), is_edit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_t2i_and_edit_forms_and_rejects_malformed_answers() {
        let t2i = "<think>Plan composition and lighting.</think>\nA crisp studio photograph of a glass teapot on slate.";
        assert_eq!(
            parse_ph3_upsampler_answer(t2i, false).as_deref(),
            Some("A crisp studio photograph of a glass teapot on slate.")
        );
        assert_eq!(parse_ph3_upsampler_answer("<think>x</think>Too short.", false), None);
        assert_eq!(parse_ph3_upsampler_answer("No think close tag at all here.", false), None);

        let one_line_edit = "<think>Keep subject identity.</think>\nEdit <Picture 1>. Change the jacket to deep crimson wool. Keep the pose, facial expression, and studio lighting unchanged.";
        assert!(parse_ph3_upsampler_answer(one_line_edit, true).is_some());
        assert!(
            validate_ph3_upsampler_output(
                "Edit <Picture 1>. Change the jacket to deep crimson wool. Keep the pose, facial expression, and studio lighting unchanged.",
                true
            )
            .is_some()
        );

        let six_section_edit = "\
subject_definitions:
<Picture 1> is the person in the portrait.
summary:
[keyframe completion] Change the coat color on <Picture 1>.
retention_analysis:
<Picture 1> (portrait): fully_preserved - Keep identity and pose identical.
detailed_description:
Replace the jacket with a matte olive trench coat while keeping lighting identical.
overall_soundscape:
N/A
non_diegetic_music:
N/A";
        assert!(is_ph3_edit_prompt(six_section_edit));
        assert!(validate_ph3_upsampler_output(six_section_edit, true).is_some());

        // Missing "Keep" or wrong prefix or multiline non-section edit must be rejected.
        assert_eq!(
            validate_ph3_upsampler_output(
                "Edit <Picture 1>. Change the jacket to deep crimson wool.",
                true
            ),
            None
        );
        assert_eq!(
            validate_ph3_upsampler_output(
                "Change the jacket in <Picture 1> to deep crimson wool. Keep everything else.",
                true
            ),
            None
        );
        assert_eq!(
            validate_ph3_upsampler_output(
                "Edit <Picture 1>. Change the jacket.\nKeep everything else.",
                true
            ),
            None
        );
        assert_eq!(
            validate_ph3_upsampler_output(
                "<think>unclosed reasoning Edit <Picture 1>. Keep pose unchanged.",
                true
            ),
            None
        );
    }
}
