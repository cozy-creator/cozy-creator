//! The text the models read, made from the JSON caption their prompt step returns.
//!
//! Both originals turn the caption into the same Markdown (`prompt_enhancement/pe_markdown.py`). A
//! caption that reaches the Preview's text encoder still as JSON goes through a shorter form of its
//! own (`model/qwen35.py::json_to_compact_markdown`).

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

/// JSON with its fields in the order they were written.
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Plain(String),
    Text(String),
    List(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON")
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
                Ok(Json::Plain(v.to_string()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
                Ok(Json::Plain(v.to_string()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
                Ok(Json::Plain(v.to_string()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Json, E> {
                Ok(Json::Plain(format!("{v:?}")))
            }
            fn visit_str<E>(self, v: &str) -> Result<Json, E> {
                Ok(Json::Text(v.to_owned()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut out = Vec::new();
                while let Some(v) = a.next_element()? {
                    out.push(v);
                }
                Ok(Json::List(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut out: Vec<(String, Json)> = Vec::new();
                while let Some((k, v)) = a.next_entry::<String, Json>()? {
                    match out.iter_mut().find(|(have, _)| *have == k) {
                        Some(slot) => slot.1 = v,
                        None => out.push((k, v)),
                    }
                }
                Ok(Json::Object(out))
            }
        }
        d.deserialize_any(V)
    }
}

impl Json {
    fn parse(text: &str) -> Option<Self> {
        serde_json::from_str(text.trim()).ok()
    }

    /// Without null, blank text, and lists and objects that hold nothing.
    fn without_empty(self) -> Option<Self> {
        match self {
            Self::Null => None,
            Self::Text(t) if t.trim().is_empty() => None,
            Self::List(v) => {
                let v: Vec<_> = v.into_iter().filter_map(Self::without_empty).collect();
                (!v.is_empty()).then_some(Self::List(v))
            }
            Self::Object(v) => {
                let v: Vec<_> =
                    v.into_iter().filter_map(|(k, c)| Some((k, c.without_empty()?))).collect();
                (!v.is_empty()).then_some(Self::Object(v))
            }
            plain => Some(plain),
        }
    }

    fn is_plain(&self) -> bool {
        !matches!(self, Self::List(_) | Self::Object(_))
    }

    fn is_one_line(&self) -> bool {
        self.is_plain() || matches!(self, Self::List(v) if v.iter().all(Self::is_plain))
    }

    fn line(&self) -> String {
        match self {
            Self::Text(t) => t
                .replace("\r\n", "\\n")
                .replace('\n', "\\n")
                .replace('\r', "\\r")
                .replace('\t', "\\t"),
            Self::Plain(t) => t.clone(),
            _ => "null".into(),
        }
    }

    fn get(&self, key: &str) -> &Self {
        static NONE: Json = Json::Null;
        match self {
            Self::Object(v) => v.iter().find(|(k, _)| k == key).map_or(&NONE, |(_, c)| c),
            _ => &NONE,
        }
    }

    fn items(&self) -> &[Self] {
        match self {
            Self::List(v) => v,
            _ => &[],
        }
    }

    /// Text with every run of white space as one space; empty if there's none.
    fn words(&self) -> String {
        match self {
            Self::Text(t) | Self::Plain(t) => t.split_whitespace().collect::<Vec<_>>().join(" "),
            _ => String::new(),
        }
    }
}

#[derive(Default)]
struct Markdown {
    lines: Vec<String>,
}

impl Markdown {
    fn heading(&mut self, level: usize, title: &str) {
        self.lines.push(if level <= 6 {
            format!("{} {title}", "#".repeat(level))
        } else {
            format!("*{title}*")
        });
        self.lines.push(String::new());
    }

    fn value(&mut self, key: Option<&str>, value: &Json, level: usize) {
        match value {
            Json::List(items) => {
                if let Some(key) = key {
                    if value.is_one_line() {
                        let all: Vec<_> = items.iter().map(Json::line).collect();
                        self.lines.push(format!("{key}:{}", all.join(" | ")));
                        return;
                    }
                    self.heading(level, key);
                }
                for (i, item) in items.iter().enumerate() {
                    let title = format!("{}{}", key.unwrap_or("item"), i + 1);
                    match item {
                        Json::List(_) => {
                            self.heading(level + 1, &title);
                            self.value(None, item, level + 2);
                        }
                        Json::Object(fields) => {
                            self.heading(level + 1, &title);
                            self.fields(fields, level + 2);
                            self.lines.push(String::new());
                        }
                        plain => self.lines.push(format!("{title}:{}", plain.line())),
                    }
                }
            }
            Json::Object(fields) => {
                let under = usize::from(key.is_some());
                if let Some(key) = key {
                    self.heading(level, key);
                }
                self.fields(fields, level + under);
            }
            plain => self.lines.push(match key {
                Some(key) => format!("{key}:{}", plain.line()),
                None => plain.line(),
            }),
        }
    }

    /// One-line fields first, then the sections.
    fn fields(&mut self, fields: &[(String, Json)], level: usize) {
        let (short, long): (Vec<_>, Vec<_>) = fields.iter().partition(|(_, v)| v.is_one_line());
        for (i, (key, child)) in short.into_iter().chain(long).enumerate() {
            if i > 0 && !child.is_plain() && self.lines.last().is_some_and(|l| !l.is_empty()) {
                self.lines.push(String::new());
            }
            self.value(Some(key), child, level);
        }
    }

    fn finish(self) -> String {
        let mut out: Vec<&str> = Vec::new();
        for (i, line) in self.lines.iter().enumerate() {
            if !(line.is_empty() && i > 0 && self.lines[i - 1].is_empty()) {
                out.push(line.trim_end());
            }
        }
        while out.last().is_some_and(|l| l.is_empty()) {
            out.pop();
        }
        out.join("\n") + "\n"
    }
}

/// The Markdown of the prompt step's JSON caption, or `None` if `caption` isn't JSON.
pub fn caption_markdown(caption: &str) -> Option<String> {
    let json = Json::parse(caption)?;
    let Some(json) = json.without_empty() else { return Some(String::new()) };
    let mut md = Markdown::default();
    if let Json::Object(sections) = &json {
        for (i, (key, child)) in sections.iter().enumerate() {
            if i > 0 {
                md.lines.push(String::new());
            }
            md.value(Some(key), child, 1);
        }
    } else {
        md.value(None, &json, 1);
    }
    Some(md.finish())
}

/// What the Preview's text encoder reads: a caption that's still JSON in its short form, anything
/// else as it is.
pub fn preview_text(prompt: &str) -> String {
    let compact = Json::parse(prompt)
        .and_then(Json::without_empty)
        .filter(|j| !matches!(j.get("global_layer"), Json::Null))
        .map(|j| compact_markdown(&j));
    compact.unwrap_or_else(|| prompt.to_owned())
}

fn joined(parts: Vec<String>, by: &str) -> String {
    parts.into_iter().filter(|p| !p.is_empty()).collect::<Vec<_>>().join(by)
}

fn compact_markdown(json: &Json) -> String {
    let global = json.get("global_layer");
    let mut lines = Vec::new();
    let named = |of: &Json, fields: &[(&str, &str)]| {
        let named = fields.iter().map(|(label, key)| {
            let w = of.get(key).words();
            if w.is_empty() { w } else { format!("{label}={w}") }
        });
        joined(named.collect(), "; ")
    };

    let (context, description) = (global.get("context").words(), global.get("description").words());
    if !context.is_empty() {
        lines.push(format!("context: {context}"));
    } else if !description.is_empty() {
        lines.push("context".into());
    }
    lines.push(description);

    let look = named(
        global.get("aesthetics"),
        &[("style", "style"), ("mood", "mood_atmosphere"), ("color", "color_scheme")],
    );
    if !look.is_empty() {
        lines.push(format!("aesthetics: {look}"));
    }

    let audio = global.get("audio_baseline");
    let dialogue = audio.get("dialogue");
    let speakers = match dialogue.get("speaker_tags") {
        Json::List(v) => v.iter().map(Json::words).collect::<Vec<_>>().join(","),
        one => one.words(),
    };
    let sound = joined(
        vec![
            named(dialogue, &[("language", "language")]),
            if speakers.is_empty() { speakers } else { format!("speakers={speakers}") },
            named(audio, &[("ambience", "ambience")]),
        ],
        "; ",
    );
    if !sound.is_empty() {
        lines.push(format!("audio: {sound}"));
    }

    let subjects = global.get("alive_subjects_static").items();
    if !subjects.is_empty() {
        lines.push("subjects:".into());
    }
    for s in subjects.iter().filter(|s| matches!(s, Json::Object(_))) {
        let mut row = format!(
            " - {}",
            joined(vec![s.get("subject_id").words(), s.get("description").words()], " | ")
        );
        let place = joined(vec![s.get("position").words(), s.get("orientation").words()], "; ");
        if !place.is_empty() {
            let _ = write!(row, " ({place})");
        }
        let attributes = ["gender", "age_group", "ethnicity", "clothing", "appearance_details"];
        let attributes = named(s.get("visual_attributes"), &attributes.map(|a| (a, a)));
        if !attributes.is_empty() {
            let _ = write!(row, " :: {attributes}");
        }
        lines.push(row);
    }

    let objects = global.get("objects_static").items();
    if !objects.is_empty() {
        lines.push("objects:".into());
    }
    for o in objects.iter().filter(|o| matches!(o, Json::Object(_))) {
        let mut row = format!(
            " - {}",
            joined(vec![o.get("object_id").words(), o.get("description").words()], " | ")
        );
        let details = joined(vec![o.get("shape_and_color").words(), o.get("position").words()], "; ");
        if !details.is_empty() {
            let _ = write!(row, " :: {details}");
        }
        lines.push(row);
    }

    let segments = json.get("dynamic_layer").get("timeline_segments").items();
    if !segments.is_empty() {
        lines.push("timeline:".into());
    }
    for seg in segments.iter().filter(|s| matches!(s, Json::Object(_))) {
        let basic = seg.get("segment_basic_info");
        let head = joined(
            vec![
                " -".into(),
                basic.get("timestamp_range").words(),
                basic.get("segment_description").words(),
            ],
            " ",
        );
        lines.push(head);
        for d in seg.get("audio").get("dialogue_lines").items() {
            let (speaker, text) = (d.get("speaker").words(), d.get("text").words());
            if text.is_empty() {
                continue;
            }
            let mut line = if speaker.is_empty() {
                format!("   - dialogue: {text}")
            } else {
                format!("   - dialogue {speaker}: {text}")
            };
            let at = d.get("timestamp").words();
            if !at.is_empty() {
                let _ = write!(line, " ({at})");
            }
            lines.push(line);
        }
        let mut acts = |list: &str, id: &str, of: &str, what: &str, keys: &[&str]| {
            for a in seg.get(list).items() {
                let act = a.get(of);
                let parts = joined(keys.iter().map(|k| act.get(k).words()).collect(), "; ");
                if !parts.is_empty() {
                    lines.push(format!("   - {what} {}: {parts}", a.get(id).words()));
                }
            }
        };
        let subject = ["primary_action", "interaction", "facial_expression"];
        acts("alive_subjects", "subject_id", "action", "action", &subject);
        let object = ["state_change", "motion_detail"];
        acts("objects", "object_id", "dynamic_state", "objects", &object);
    }

    lines.extend(json.get("reference_layer").items().iter().filter_map(|l| match l {
        Json::Text(t) | Json::Plain(t) => Some(t.clone()),
        _ => None,
    }));
    lines.retain(|l| !l.trim().is_empty());
    lines.join("\n")
}

/// The Preview's tokenizer splits every East Asian character off by itself
/// (`qwen35.py`, `pre_tokenizers.Split` before the model's own rule). Returns the pieces to
/// tokenize one after the other; joined they are `text`.
pub fn preview_pieces(text: &str) -> Vec<&str> {
    let alone = |c: char| {
        matches!(u32::from(c),
            0x1100..=0x11ff | 0x2e80..=0xa4cf | 0xa840..=0xd7af | 0xf900..=0xfaff
            | 0xfe30..=0xfe4f | 0xff65..=0xffdc | 0x20000..=0x2ffff)
    };
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices().filter(|&(_, c)| alone(c)) {
        if start < i {
            out.push(&text[start..i]);
        }
        start = i + c.len_utf8();
        out.push(&text[i..start]);
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `tests/captions/*.json` with what each original's own code makes of it.
    #[test]
    fn captions_read_as_in_the_originals() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/captions");
        let read = |name: String| std::fs::read_to_string(dir.join(name)).unwrap();
        for case in ["cafe", "edge"] {
            let json = read(format!("{case}.json"));
            assert_eq!(caption_markdown(&json).unwrap(), read(format!("{case}.md")));
            assert_eq!(preview_text(&json), read(format!("{case}.preview-compact.md")));
        }
        assert_eq!(preview_text("a red fox"), "a red fox");
        assert_eq!(caption_markdown("a red fox"), None);
    }

    #[test]
    fn east_asian_characters_stand_alone_for_the_preview() {
        assert_eq!(preview_pieces("a 北京 street"), ["a ", "北", "京", " street"]);
        assert_eq!(preview_pieces("plain"), ["plain"]);
    }
}
