//! How MiniMax-H3 reads the headings of its prompt, shared between `minimax-h3` and the form a rewrite is checked against.

use serde_json::{Map, Value};

pub const REF2VA_SECTIONS: [&str; 6] = [
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
];

/// The parts of a film from words or from its first and last picture.
pub const BASE_SECTIONS: [&str; 3] = ["integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"];

/// The parts that tell of each person or thing in a line of its own, by which Cozy knows who is who.
pub const LISTED_SECTIONS: [&str; 2] = ["subject_definitions", "retention_analysis"];

/// The prompt as H3 reads it, from an answer with each part by its own name, in H3's order whatever order they came in. As in MiniMax's own
/// guides, the base form has each text beside its heading and the six-part form below it. None: one of them is neither text nor a list of lines, or no part of H3's.
pub fn written_out(parts: &Map<String, Value>) -> Option<String> {
    let place = |name: &str| REF2VA_SECTIONS.iter().position(|part| *part == if name == BASE_SECTIONS[0] { "detailed_description" } else { name });
    let written = |part: &Value| match part {
        Value::String(text) => Some(text.trim().to_owned()),
        Value::Array(lines) => Some(lines.iter().map(|line| Some(line.as_str()?.split_whitespace().collect::<Vec<_>>().join(" "))).collect::<Option<Vec<_>>>()?.join("\n")),
        _ => None,
    };
    let mut texts = parts.iter().map(|(name, part)| Some((place(name)?, name, written(part)?))).collect::<Option<Vec<_>>>()?;
    texts.sort_by_key(|(place, ..)| *place);
    let after = if parts.contains_key(BASE_SECTIONS[0]) { ' ' } else { '\n' };
    Some(texts.iter().map(|(_, name, text)| format!("{name}:{after}{text}")).collect::<Vec<_>>().join("\n\n"))
}

/// A line that begins with a heading. `is_imd`: it's `integrated_multimodal_description`, the base form's name for the description.
#[derive(Clone, Copy, Debug)]
pub struct ParsedSectionLine {
    pub canonical: &'static str,
    pub body_start: usize,
    pub is_bracket: bool,
    pub is_imd: bool,
}

fn canonicalize_header_token(raw: &str) -> Option<(&'static str, bool)> {
    let trimmed = raw.trim_matches([' ', '\t']);
    if trimmed.is_empty() || trimmed.starts_with(['_', '-']) || trimmed.ends_with(['_', '-']) {
        return None;
    }
    let (mut norm, mut prev_sep) = (String::with_capacity(trimmed.len()), false);
    for ch in trimmed.chars() {
        if matches!(ch, ' ' | '_' | '-') {
            if !prev_sep {
                norm.push('_');
                prev_sep = true;
            }
        } else {
            norm.push(ch.to_ascii_lowercase());
            prev_sep = false;
        }
    }
    if norm == "integrated_multimodal_description" {
        return Some(("detailed_description", true));
    }
    REF2VA_SECTIONS.iter().copied().find(|&s| s == norm).map(|s| (s, false))
}

pub fn parse_section_line(line: &str) -> Option<ParsedSectionLine> {
    let indent = line.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
    let rest = &line[indent..];
    if let Some(after_open) = rest.strip_prefix('[')
        && let Some(close) = after_open.find(']')
        && let Some((canonical, is_imd)) = canonicalize_header_token(&after_open[..close])
    {
        let after = &after_open[close + 1..];
        let extra = if after.starts_with(':') { 2 } else if after.is_empty() || after.starts_with([' ', '\t']) { 1 } else { 0 };
        if extra > 0 {
            return Some(ParsedSectionLine { canonical, body_start: indent + 1 + close + extra, is_bracket: true, is_imd });
        }
    }
    if let Some(colon) = rest.find(':')
        && let Some((canonical, is_imd)) = canonicalize_header_token(&rest[..colon])
    {
        return Some(ParsedSectionLine { canonical, body_start: indent + colon + 1, is_bracket: false, is_imd });
    }
    None
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn an_answer_by_section_is_written_in_h3s_order_whatever_order_it_came_in() {
        let written = |answer: Value| written_out(answer.as_object().unwrap());
        let edit = json!({"summary": "[video editing] Snow.", "subject_definitions": ["<Subject 1> is the woman\nin <r1>.", "<Subject 2> is the man in <r2>."], "overall_soundscape": "N/A", "non_diegetic_music": "N/A", "retention_analysis": ["Guide plate: partially_preserved"], "detailed_description": " Grey light. [Shot 1] Snow falls.\n"});
        assert_eq!(written(edit).unwrap(), "subject_definitions:\n<Subject 1> is the woman in <r1>.\n<Subject 2> is the man in <r2>.\n\nsummary:\n[video editing] Snow.\n\nretention_analysis:\nGuide plate: partially_preserved\n\ndetailed_description:\nGrey light. [Shot 1] Snow falls.\n\noverall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A");
        let film = json!({"overall_soundscape": "Wind.", "integrated_multimodal_description": "[Shot 1] A kite.", "non_diegetic_music": "N/A"});
        assert_eq!(written(film).unwrap(), "integrated_multimodal_description: [Shot 1] A kite.\n\noverall_soundscape: Wind.\n\nnon_diegetic_music: N/A");
        assert_eq!(written(json!({"summary": 3})), None);
        assert_eq!(written(json!({"retention_analysis": [3]})), None);
        assert_eq!(written(json!({"notes": "Snow."})), None);
    }
}
