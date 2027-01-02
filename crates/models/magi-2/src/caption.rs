//! What a text encoder reads of a caption that the maker's prompt step writes as JSON: for the Preview the parts that matter, in few lines
//! (`inference/model/qwen35.py`, `json_to_compact_markdown`), for the Flagship all of it under headings
//! (`inference/prompt_enhancement/pe_markdown.py`). Anything else they read as it is.

use std::fmt::Write as _;

use serde_json::Value as Json;

/// Characters that it reads one by one. Meant for East Asian writing, but its regex library misreads the last range, so `0` to `U`
/// stand alone too: digits, `:;<=>?@` and the capitals up to U.
pub const ALONE: [(char, char); 7] = [('0', 'U'), ('\u{1100}', '\u{11ff}'), ('\u{2e80}', '\u{a4cf}'), ('\u{a840}', '\u{d7af}'), ('\u{f900}', '\u{faff}'), ('\u{fe30}', '\u{fe4f}'), ('\u{ff65}', '\u{ffdc}')];

fn caption(prompt: &str) -> Option<Json> {
    serde_json::from_str::<Json>(prompt).ok().filter(|json| json["global_layer"].is_object())
}

pub fn compact(prompt: &str) -> String {
    caption(prompt).map_or_else(|| prompt.to_owned(), |json| of_json(&json))
}

/// For the Flagship: every value that says something, objects and lists under headings and the rest as `key:value`, one-line fields
/// before the others.
pub fn markdown(prompt: &str) -> String {
    let Some(json) = caption(prompt).and_then(kept) else { return prompt.trim().to_owned() };
    let mut lines = Vec::new();
    for (i, (key, value)) in json.as_object().into_iter().flatten().enumerate() {
        if i > 0 {
            lines.push(String::new());
        }
        under(key, value, 1, &mut lines);
    }
    lines.dedup_by(|next, line| next.is_empty() && line.is_empty());
    let text = lines.iter().map(|line| line.trim_end()).collect::<Vec<_>>().join("\n");
    format!("{}\n", text.trim_end_matches('\n'))
}

/// `of` without what says nothing.
fn kept(of: Json) -> Option<Json> {
    match of {
        Json::Null => None,
        Json::String(s) => (!s.trim().is_empty()).then_some(Json::String(s)),
        Json::Array(items) => Some(items.into_iter().filter_map(kept).collect::<Vec<_>>()).filter(|items| !items.is_empty()).map(Json::Array),
        Json::Object(fields) => Some(fields.into_iter().filter_map(|(key, value)| Some((key, kept(value)?))).collect::<serde_json::Map<_, _>>()).filter(|fields| !fields.is_empty()).map(Json::Object),
        plain => Some(plain),
    }
}

fn is_plain(of: &Json) -> bool {
    !of.is_array() && !of.is_object()
}

fn one_line(of: &Json) -> String {
    of.as_str().map_or_else(|| of.to_string(), |s| s.replace("\r\n", "\\n").replace('\n', "\\n").replace('\r', "\\r").replace('\t', "\\t"))
}

fn heading(level: usize, title: &str) -> [String; 2] {
    [if level > 6 { format!("*{title}*") } else { format!("{} {title}", "#".repeat(level)) }, String::new()]
}

fn under(key: &str, value: &Json, level: usize, lines: &mut Vec<String>) {
    match value {
        Json::Array(items) if items.iter().all(is_plain) => lines.push(format!("{key}:{}", items.iter().map(one_line).collect::<Vec<_>>().join(" | "))),
        Json::Array(items) => {
            lines.extend(heading(level, key));
            numbered(key, items, level, lines);
        }
        Json::Object(of) => {
            lines.extend(heading(level, key));
            fields(of, level + 1, lines);
        }
        plain => lines.push(format!("{key}:{}", one_line(plain))),
    }
}

fn numbered(key: &str, items: &[Json], level: usize, lines: &mut Vec<String>) {
    for (item, n) in items.iter().zip(1..) {
        let title = format!("{key}{n}");
        match item {
            Json::Array(items) => {
                lines.extend(heading(level + 1, &title));
                numbered("item", items, level + 2, lines);
            }
            Json::Object(of) => {
                lines.extend(heading(level + 1, &title));
                fields(of, level + 2, lines);
                lines.push(String::new());
            }
            plain => lines.push(format!("{title}:{}", one_line(plain))),
        }
    }
}

fn fields(of: &serde_json::Map<String, Json>, level: usize, lines: &mut Vec<String>) {
    let (short, long): (Vec<_>, Vec<_>) = of.iter().partition(|(_, value)| is_plain(value) || value.as_array().is_some_and(|items| items.iter().all(is_plain)));
    for (i, (key, value)) in short.into_iter().chain(long).enumerate() {
        if i > 0 && !is_plain(value) && lines.last().is_some_and(|line| !line.is_empty()) {
            lines.push(String::new());
        }
        under(key, value, level, lines);
    }
}

/// A value on one line.
fn words(of: &Json) -> String {
    let text = match of {
        Json::Null => String::new(),
        Json::String(s) => s.clone(),
        Json::Array(items) => joined(items.iter().map(words), ", "),
        other => other.to_string(),
    };
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn joined(parts: impl IntoIterator<Item = String>, by: &str) -> String {
    parts.into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join(by)
}

/// `label=value` of each field that says something.
fn named(of: &Json, fields: &[(&str, &str)]) -> String {
    joined(fields.iter().map(|(label, key)| (label, words(&of[*key]))).filter(|(_, value)| !value.is_empty()).map(|(label, value)| format!("{label}={value}")), "; ")
}

fn items(of: &Json) -> impl Iterator<Item = &Json> {
    of.as_array().into_iter().flatten().filter(|item| item.is_object())
}

fn of_json(json: &Json) -> String {
    let global = &json["global_layer"];
    let mut lines = Vec::new();
    let (context, description) = (words(&global["context"]), words(&global["description"]));
    match (context.is_empty(), description.is_empty()) {
        (false, _) => lines.push(format!("context: {context}")),
        (true, false) => lines.push("context".into()),
        _ => {}
    }
    lines.push(description);
    let mut headed = |head: &str, rest: String| {
        if !rest.is_empty() {
            lines.push(format!("{head}: {rest}"));
        }
    };
    headed("aesthetics", named(&global["aesthetics"], &[("style", "style"), ("mood", "mood_atmosphere"), ("color", "color_scheme")]));
    let (audio, dialogue) = (&global["audio_baseline"], &global["audio_baseline"]["dialogue"]);
    let speakers = match &dialogue["speaker_tags"] {
        Json::Array(tags) => tags.iter().map(words).collect::<Vec<_>>().join(","),
        tag => words(tag),
    };
    let speakers = if speakers.is_empty() { speakers } else { format!("speakers={speakers}") };
    headed("audio", joined([named(dialogue, &[("language", "language")]), speakers, named(audio, &[("ambience", "ambience")])], "; "));

    let mut listed = |head: &str, of: &Json, row: &dyn Fn(&Json) -> String| {
        if of.as_array().is_some_and(|all| !all.is_empty()) {
            lines.push(format!("{head}:"));
            lines.extend(items(of).map(row));
        }
    };
    listed("subjects", &global["alive_subjects_static"], &|s| {
        let mut row = format!(" - {}", joined([words(&s["subject_id"]), words(&s["description"])], " | "));
        let place = joined([words(&s["position"]), words(&s["orientation"])], "; ");
        if !place.is_empty() {
            let _ = write!(row, " ({place})");
        }
        let looks = named(&s["visual_attributes"], &["gender", "age_group", "ethnicity", "clothing", "appearance_details"].map(|a| (a, a)));
        if !looks.is_empty() {
            let _ = write!(row, " :: {looks}");
        }
        row
    });
    listed("objects", &global["objects_static"], &|o| {
        let row = format!(" - {}", joined([words(&o["object_id"]), words(&o["description"])], " | "));
        joined([row, joined([words(&o["shape_and_color"]), words(&o["position"])], "; ")], " :: ")
    });

    let segments = &json["dynamic_layer"]["timeline_segments"];
    if segments.as_array().is_some_and(|all| !all.is_empty()) {
        lines.push("timeline:".into());
    }
    for segment in items(segments) {
        let basic = &segment["segment_basic_info"];
        lines.push(joined([" -".into(), words(&basic["timestamp_range"]), words(&basic["segment_description"])], " "));
        for line in items(&segment["audio"]["dialogue_lines"]) {
            let (speaker, said, at) = (words(&line["speaker"]), words(&line["text"]), words(&line["timestamp"]));
            if !said.is_empty() {
                let who = if speaker.is_empty() { "dialogue".into() } else { format!("dialogue {speaker}") };
                lines.push(format!("   - {who}: {said}{}", if at.is_empty() { at } else { format!(" ({at})") }));
            }
        }
        for (list, id, of, what, keys) in [
            ("alive_subjects", "subject_id", "action", "action", &["primary_action", "interaction", "facial_expression"][..]),
            ("objects", "object_id", "dynamic_state", "objects", &["state_change", "motion_detail"][..]),
        ] {
            for one in items(&segment[list]) {
                let does = joined(keys.iter().map(|key| words(&one[of][*key])), "; ");
                if !does.is_empty() {
                    lines.push(format!("   - {what} {}: {does}", words(&one[id])));
                }
            }
        }
    }
    lines.extend(json["reference_layer"].as_array().into_iter().flatten().map(|line| line.as_str().map_or_else(|| line.to_string(), str::to_owned)));
    lines.retain(|line| !line.trim().is_empty());
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    /// `tests/captions/*.json` with what the maker's own code makes of them.
    #[test]
    fn captions_read_as_in_the_original() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/captions");
        let read = |name: String| std::fs::read_to_string(dir.join(name)).unwrap();
        for case in ["cafe", "edge"] {
            assert_eq!(super::compact(&read(format!("{case}.json"))), read(format!("{case}.preview-compact.md")), "{case}");
            assert_eq!(super::markdown(&read(format!("{case}.json"))), read(format!("{case}.flagship.md")), "{case}");
        }
        assert_eq!(super::markdown(" a red fox\n"), "a red fox");
        assert_eq!(super::compact("a red fox"), "a red fox");
    }
}
