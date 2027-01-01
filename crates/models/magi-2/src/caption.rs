//! What the Preview's text encoder reads of a caption that the maker's prompt step writes as JSON (`inference/model/qwen35.py`,
//! `json_to_compact_markdown`). Anything else it reads as it is.

use std::fmt::Write as _;

use serde_json::Value as Json;

/// Characters that it reads one by one. Meant for East Asian writing, but its regex library misreads the last range, so `0` to `U`
/// stand alone too: digits, `:;<=>?@` and the capitals up to U.
pub const ALONE: [(char, char); 7] = [('0', 'U'), ('\u{1100}', '\u{11ff}'), ('\u{2e80}', '\u{a4cf}'), ('\u{a840}', '\u{d7af}'), ('\u{f900}', '\u{faff}'), ('\u{fe30}', '\u{fe4f}'), ('\u{ff65}', '\u{ffdc}')];

pub fn compact(prompt: &str) -> String {
    match serde_json::from_str::<Json>(prompt) {
        Ok(json) if json["global_layer"].is_object() => of_json(&json),
        _ => prompt.to_owned(),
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
        }
        assert_eq!(super::compact("a red fox"), "a red fox");
    }
}
