//! `_/prompt-enhancer/divide`: one shot's description, divided into the segments a video model makes one after another
//! (`cl-1580`). The caller counts the segments out by what its model makes in one go; Qwen-4 only writes the words.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::prelude::*;

/// What the language model is told.
const GUIDE: &str = include_str!("divide.md");

/// Longest text of one field, so that a reply ends.
const MOST: u32 = 1200;

/// What holds in all segments.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, WireSchema)]
pub struct Same {
    pub look: String,
    /// One entry for each person or animal; of one shown in a picture only the name.
    pub people: Vec<String>,
    pub place: String,
    pub light: String,
    pub camera: String,
    pub sound: String,
    /// Empty: no music.
    pub music: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, WireSchema)]
pub struct Segment {
    pub happens: String,
    /// The moment it ends on, where the next one begins.
    pub ends: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, WireSchema)]
pub struct Divided {
    pub same: Same,
    pub segments: Vec<Segment>,
}

/// The request to the language model.
pub(crate) fn asked(prompt: &str, segments: &[Value], pictures: &[String]) -> Map<String, Value> {
    let text = |least: u32| json!({"type": "string", "minLength": least, "maxLength": MOST});
    let record = |fields: &[(&str, Value)]| {
        let names: Vec<_> = fields.iter().map(|(name, _)| *name).collect();
        let fields: Map<_, _> = fields.iter().map(|(name, field)| ((*name).to_owned(), field.clone())).collect();
        json!({"type": "object", "required": names, "additionalProperties": false, "properties": fields})
    };
    let count = segments.len();
    let schema = record(&[
        ("same", record(&[
            ("look", text(1)),
            ("people", json!({"type": "array", "maxItems": 12, "items": text(1)})),
            ("place", text(1)), ("light", text(1)), ("camera", text(1)), ("sound", text(1)), ("music", text(0)),
        ])),
        ("segments", json!({
            "type": "array", "minItems": count, "maxItems": count, "items": record(&[("happens", text(1)), ("ends", text(1))]),
        })),
    ]);
    // Without the brackets, which the language model tends to drop: `named` puts them back.
    let description = pictures.iter().fold(prompt.trim().to_owned(), |text, name| text.replace(&format!("<{name}>"), name));
    let said = json!({"description": description, "pictures": pictures, "segments": segments});
    let mut payload = Map::new();
    payload.insert("system".into(), GUIDE.into());
    payload.insert("prompt".into(), said.to_string().into());
    payload.insert("schema".into(), schema);
    payload.insert("thinking".into(), false.into());
    payload.insert("max_tokens".into(), json!(1024 + 512 * count));
    payload
}

/// The reply, and whether everything the description has in quotation marks is in it.
pub(crate) fn answered(raw: &str, prompt: &str, count: usize, pictures: &[String]) -> std::result::Result<(Divided, bool), String> {
    let text = api::think::strip_think_blocks(raw);
    let mut divided: Divided = serde_json::from_str(api::param_inference::strip_markdown_fence(&text))
        .map_err(|_| "the language model's reply isn't the form it was asked for".to_owned())?;
    if divided.segments.len() != count {
        return Err(format!("the language model wrote {} segments, not {count}", divided.segments.len()));
    }
    let told = heard(&text);
    let whole = spoken(prompt).iter().all(|line| told.contains(&heard(line)));
    let same = &mut divided.same;
    let mut names: Vec<_> = pictures.iter().collect();
    names.sort_by_key(|name| std::cmp::Reverse(name.len()));
    // The language model tends to make up looks for somebody it's told is shown. A made-up look works against the picture.
    for entry in &mut same.people {
        let shown = names.iter().find(|name| entry.strip_prefix(name.as_str()).is_some_and(|rest| !rest.starts_with(char::is_alphanumeric)));
        if let Some(name) = shown {
            *entry = name.to_string();
        }
    }
    for text in same.people.iter_mut()
        .chain([&mut same.look, &mut same.place, &mut same.light, &mut same.camera, &mut same.sound, &mut same.music])
        .chain(divided.segments.iter_mut().flat_map(|segment| [&mut segment.happens, &mut segment.ends]))
    {
        *text = names.iter().fold(std::mem::take(text), |text, name| named(&text, name));
    }
    Ok((divided, whole))
}

/// `text` with each whole `name` in angle brackets.
fn named(text: &str, name: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    let mut rest = text;
    while let Some(at) = rest.find(name).filter(|_| !name.is_empty()) {
        let (before, after) = (&rest[..at], &rest[at + name.len()..]);
        let of_a_word = |c: char| c.is_alphanumeric() || c == '_';
        let whole = !before.chars().next_back().or(out.chars().next_back()).is_some_and(|c| of_a_word(c) || c == '<')
            && !after.chars().next().is_some_and(of_a_word);
        out.push_str(before);
        if whole {
            out.extend(["<", name, ">"]);
        } else {
            out.push_str(name);
        }
        rest = after;
    }
    out + rest
}

/// What stands in quotation marks, of whichever language.
fn spoken(text: &str) -> Vec<String> {
    const MARKS: [(char, &str); 6] =
        [('"', "\""), ('“', "”"), ('„', "“”"), ('«', "»"), ('»', "«"), ('「', "」")];
    let mut lines = Vec::new();
    let mut rest = text;
    while let Some((at, open, close)) = rest.char_indices().find_map(|(at, c)| MARKS.iter().find(|(open, _)| *open == c).map(|(_, close)| (at, c, *close))) {
        let after = &rest[at + open.len_utf8()..];
        let Some(end) = after.find(|c| close.contains(c)) else { break };
        lines.push(after[..end].to_owned());
        rest = &after[end..];
        rest = &rest[rest.chars().next().map_or(0, char::len_utf8)..];
    }
    lines
}

/// Words as they're heard: without marks, capitals and spaces.
fn heard(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(first: &str, second: &str) -> String {
        json!({
            "same": {"look": "anime", "people": ["Amy — a slender woman in black", "Amyl: a man of fifty"], "place": "a stage", "light": "a spotlight",
                     "camera": "circles Amy", "sound": "rain", "music": ""},
            "segments": [{"happens": first, "ends": "Amy stands still."}, {"happens": second, "ends": "Amy bows."}],
        }).to_string()
    }

    #[test]
    fn a_reply_keeps_every_spoken_line_and_gets_its_names_back() {
        let prompt = "<Amy> sings \"Fly me home, tonight!\" and Amyl goes. Then: „Gute Nacht.“";
        let pictures = ["Amy".to_owned()];
        let (divided, whole) = answered(&reply("Amy sings \"fly me home tonight\".", "Amy sagt: Gute Nacht"), prompt, 2, &pictures).unwrap();
        assert!(whole);
        assert_eq!(divided.same.people, ["<Amy>", "Amyl: a man of fifty"]);
        assert_eq!(divided.same.camera, "circles <Amy>");
        assert_eq!(divided.segments[0].happens, "<Amy> sings \"fly me home tonight\".");
        assert_eq!(named("Amyl and <Amy>, Amy's", "Amy"), "Amyl and <Amy>, <Amy>'s");
        assert!(!answered(&reply("Amy sings.", "Gute Nacht"), prompt, 2, &pictures).unwrap().1);
        assert!(answered(&reply("a", "b"), "", 3, &[]).unwrap_err().contains("not 3"));
        assert!(answered("Sure! Here it is", "", 2, &[]).is_err());
    }

    #[test]
    fn the_form_asks_for_exactly_the_segments_and_no_brackets() {
        let segments = [json!({"start_s": 0.0, "end_s": 12.3}), json!({"start_s": 12.3, "end_s": 24.0})];
        let asked = asked("<Amy> waves at <Edit:Video1>", &segments, &["Amy".to_owned()]);
        assert_eq!(asked["schema"]["properties"]["segments"]["minItems"], 2);
        assert_eq!(asked["schema"]["properties"]["segments"]["maxItems"], 2);
        let said: Value = serde_json::from_str(asked["prompt"].as_str().unwrap()).unwrap();
        assert_eq!(said["description"], "Amy waves at <Edit:Video1>");
    }
}
