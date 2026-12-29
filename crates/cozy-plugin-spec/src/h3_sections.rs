//! How MiniMax-H3 reads the headings of its prompt, shared between `minimax-h3` and the form a rewrite is checked against.

pub const REF2VA_SECTIONS: [&str; 6] = [
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
];

/// A line that begins with a heading. `is_imd`: it's `integrated_multimodal_description`, the base form's name for the description.
#[derive(Clone, Copy, Debug)]
pub struct ParsedSectionLine {
    pub canonical: &'static str,
    pub body_start: usize,
    pub is_bracket: bool,
    pub is_imd: bool,
}

/// `prompt` with its parts in H3's order, where a rewriter wrote them in another: H3 takes them as they come. What stands before the
/// first heading stays there. None: they're in order, or one is there twice.
pub fn in_order(prompt: &str) -> Option<String> {
    let (mut before, mut parts) = (String::new(), Vec::<(usize, String)>::new());
    for line in prompt.lines() {
        if let Some(head) = parse_section_line(line) {
            parts.push((REF2VA_SECTIONS.iter().position(|part| *part == head.canonical)?, String::new()));
        }
        let into = parts.last_mut().map_or(&mut before, |(_, text)| text);
        into.push_str(line);
        into.push('\n');
    }
    if parts.is_sorted_by_key(|(place, _)| *place) {
        return None;
    }
    parts.sort_by_key(|(place, _)| *place);
    if parts.windows(2).any(|two| two[0].0 == two[1].0) {
        return None;
    }
    let texts = std::iter::once(before.as_str()).chain(parts.iter().map(|(_, text)| text.as_str()));
    Some(texts.map(str::trim).filter(|text| !text.is_empty()).collect::<Vec<_>>().join("\n\n"))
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
    use super::*;

    #[test]
    fn parts_written_in_another_order_are_put_in_h3s_and_nothing_else_is_touched() {
        let right = "subject_definitions:\nN/A\n\nsummary:\n[video editing] Snow.\n\nretention_analysis:\nGuide plate: fully_preserved\n\ndetailed_description:\nGrey light. [Shot 1] Snow falls.\nIt settles.\n\noverall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A";
        assert_eq!(in_order(right), None);
        let (front, rest) = right.split_once("detailed_description:").unwrap();
        let (main, sound) = rest.split_once("overall_soundscape:").unwrap();
        let last = |heading: &str| format!("{front}overall_soundscape:{sound}\n\n{heading}{}", main.trim_end());
        assert_eq!(in_order(&last("detailed_description:")).as_deref(), Some(right));
        // Its other heading keeps its name, which H3 reads as this one.
        assert_eq!(in_order(&last("integrated_multimodal_description:")).unwrap(), right.replace("detailed_description:", "integrated_multimodal_description:"));

        assert_eq!(in_order("Two in one.\noverall_soundscape: Wind.\nintegrated_multimodal_description: [Shot 1] A kite."), Some("Two in one.\n\nintegrated_multimodal_description: [Shot 1] A kite.\n\noverall_soundscape: Wind.".into()));
        assert_eq!(in_order("overall_soundscape: Wind.\nsummary: One.\nsummary: Two."), None);
        assert_eq!(in_order("A kite in a tree."), None);
    }
}
