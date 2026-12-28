//! The form a model reads its prompt in (`cl-1819`) and the universal runtime-wide Stage 2B
//! direct-send template compiler (`cl-1851`).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::h3_sections::parse_section_line;

/// Serializable identifier of a model's declared [`PromptForm`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptFormKind {
    #[default]
    Words,
    Json,
    H3Sections,
}

impl PromptFormKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Words => "words",
            Self::Json => "json",
            Self::H3Sections => "h3_sections",
        }
    }

    pub fn parse_lenient(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "words" | "natural" => Some(Self::Words),
            "json" => Some(Self::Json),
            "h3_sections" | "h3sections" | "six_section" => Some(Self::H3Sections),
            _ => None,
        }
    }
}

/// Model prompt payload produced by Stage 2A (Qwen-4) or Stage 2B (direct-send): either plain/sectioned
/// text OR a native JSON object (eliminating double-escaped JSON strings for JSON-form models such
/// as Ideogram 4.6).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PromptBody {
    Text(String),
    JsonObject(Map<String, Value>),
}

impl PromptBody {
    /// Parse a wire prompt string into a [`PromptBody`]: for [`PromptForm::Json`], parses a JSON
    /// object directly when valid so Stage 3 walks leaf strings safely without touching JSON keys.
    pub fn from_wire_str(raw: &str, form: PromptForm) -> Self {
        if matches!(form, PromptForm::Json { .. })
            && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw.trim())
        {
            return Self::JsonObject(map);
        }
        Self::Text(raw.to_owned())
    }

    pub fn is_empty(&self) -> bool {
        match self {
            Self::Text(text) => text.trim().is_empty(),
            Self::JsonObject(map) => map.is_empty(),
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text.as_str()),
            Self::JsonObject(_) => None,
        }
    }

    pub fn as_json_object(&self) -> Option<&Map<String, Value>> {
        match self {
            Self::JsonObject(map) => Some(map),
            Self::Text(_) => None,
        }
    }

    /// Serialize into the final string wire payload read by downstream models (compact JSON for
    /// `JsonObject`, verbatim text for `Text`).
    pub fn into_rendered_string(self) -> String {
        match self {
            Self::Text(text) => text,
            Self::JsonObject(map) => {
                serde_json::to_string(&Value::Object(map)).unwrap_or_default()
            }
        }
    }

    pub fn to_rendered_string(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::JsonObject(map) => serde_json::to_string(map).unwrap_or_default(),
        }
    }

    /// Apply `f` to every string leaf in this prompt body. For `JsonObject`, recurses into nested
    /// arrays and objects while never modifying JSON object keys.
    pub fn map_strings<F: FnMut(&str) -> String>(&mut self, f: &mut F) {
        match self {
            Self::Text(text) => *text = f(text),
            Self::JsonObject(map) => map_json_object_strings(map, f),
        }
    }

    /// Visit every string leaf in this prompt body.
    pub fn visit_strings<F: FnMut(&str)>(&self, f: &mut F) {
        match self {
            Self::Text(text) => f(text),
            Self::JsonObject(map) => visit_json_object_strings(map, f),
        }
    }
}

fn map_json_value_strings<F: FnMut(&str) -> String>(val: &mut Value, f: &mut F) {
    match val {
        Value::String(s) => *s = f(s),
        Value::Array(items) => {
            for item in items {
                map_json_value_strings(item, f);
            }
        }
        Value::Object(map) => map_json_object_strings(map, f),
        _ => {}
    }
}

fn map_json_object_strings<F: FnMut(&str) -> String>(map: &mut Map<String, Value>, f: &mut F) {
    for val in map.values_mut() {
        map_json_value_strings(val, f);
    }
}

fn visit_json_value_strings<F: FnMut(&str)>(val: &Value, f: &mut F) {
    match val {
        Value::String(s) => f(s),
        Value::Array(items) => {
            for item in items {
                visit_json_value_strings(item, f);
            }
        }
        Value::Object(map) => visit_json_object_strings(map, f),
        _ => {}
    }
}

fn visit_json_object_strings<F: FnMut(&str)>(map: &Map<String, Value>, f: &mut F) {
    for val in map.values() {
        visit_json_value_strings(val, f);
    }
}

/// Lightweight asset descriptor passed to [`PromptForm::render_direct`] for Stage 2B direct send.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectRef<'a> {
    pub id: &'a str,
    pub kind: &'a str,
    pub role: &'a str,
    pub description: Option<&'a str>,
}

/// A rewrite that isn't in its model's form is asked for once more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptForm {
    /// Plain words, of any kind.
    Words,
    /// One JSON object with these keys, or `with_media` where pictures come with it.
    Json { keys: &'static [&'static str], with_media: &'static [&'static str] },
    /// MiniMax-H3's parts under headings, as its own code reads them. That adds what's missing, so H3 can make something of plain words too.
    H3Sections,
}

impl PromptForm {
    /// Its serializable kind tag.
    pub const fn kind(self) -> PromptFormKind {
        match self {
            Self::Words => PromptFormKind::Words,
            Self::Json { .. } => PromptFormKind::Json,
            Self::H3Sections => PromptFormKind::H3Sections,
        }
    }

    /// Its name in a package's manifest and on the Hub.
    pub const fn dialect(self) -> &'static str {
        match self {
            Self::Words => "natural",
            Self::Json { .. } => "json",
            Self::H3Sections => "six_section",
        }
    }

    /// Its model reads nothing else: words that aren't in it are only sent once their person says so.
    pub const fn is_all_it_reads(self) -> bool {
        matches!(self, Self::Json { .. })
    }

    /// Universal Stage 2B direct-send compiler (`cl-1851`): deterministically wraps a raw human
    /// prompt into this model's declared [`PromptForm`] with zero LLM calls.
    ///
    /// Guards:
    /// 1. `preserve_blank_edit` (`cr-584`): leaves single-image pure-outpaint blank prompts
    ///    unwrapped so downstream `settle_pure_outpaint` / `is_blank_edit_prompt` stays `true`.
    /// 2. Already-formatted passthrough: if `human_prompt` already satisfies this `PromptForm`,
    ///    passes it through untouched without double-wrapping.
    pub fn render_direct(
        self,
        human_prompt: &str,
        selected: &[DirectRef<'_>],
        preserve_blank_edit: bool,
    ) -> PromptBody {
        let trimmed = human_prompt.trim();
        if preserve_blank_edit || trimmed.is_empty() {
            return PromptBody::Text(human_prompt.to_owned());
        }
        let with_media = !selected.is_empty();
        match self {
            Self::Words => PromptBody::Text(human_prompt.to_owned()),
            Self::Json { .. } => {
                if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed)
                    && self.missed_by_json_object(&map, with_media).is_none()
                {
                    return PromptBody::JsonObject(map);
                }
                let mut obj = Map::new();
                if !with_media {
                    obj.insert(
                        "high_level_description".into(),
                        Value::String(trimmed.to_owned()),
                    );
                    obj.insert(
                        "compositional_deconstruction".into(),
                        json!({
                            "background": "",
                            "elements": []
                        }),
                    );
                } else {
                    obj.insert(
                        "instruction_caption".into(),
                        json!({
                            "high_level_instruction": trimmed,
                            "content_change_instructions": [
                                { "type": "general_edits", "desc": trimmed }
                            ],
                            "content_that_stay_the_same": [],
                            "style_change_instructions": [],
                            "style_that_stay_the_same": []
                        }),
                    );
                }
                PromptBody::JsonObject(obj)
            }
            Self::H3Sections => {
                if trimmed.lines().any(|l| parse_section_line(l).is_some()) {
                    return PromptBody::Text(human_prompt.to_owned());
                }
                let shot = if trimmed.starts_with("[Shot ") {
                    trimmed.to_owned()
                } else {
                    format!("[Shot 1] {trimmed}")
                };
                if !with_media {
                    PromptBody::Text(format!("integrated_multimodal_description:\n{shot}"))
                } else {
                    let mut out = String::from("subject_definitions:\n");
                    for item in selected {
                        let desc = item
                            .description
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .unwrap_or(item.role);
                        out.push_str(&format!("- <{}>: {desc}\n", item.id));
                    }
                    out.push_str(&format!("\ndetailed_description:\n{shot}"));
                    PromptBody::Text(out)
                }
            }
        }
    }

    /// `prompt` with the brackets at its end put right: Qwen4 now and then closes one too few or one too many there, after a text that's
    /// whole. None: it needs nothing, or that isn't what's wrong.
    pub fn closed(self, prompt: &str) -> Option<String> {
        let is_json = |text: &str| serde_json::from_str::<Value>(text).is_ok();
        if !matches!(self, Self::Json { .. }) || is_json(prompt) {
            return None;
        }
        let body = prompt.trim_end_matches(|c: char| c.is_whitespace() || c == ']' || c == '}');
        let (mut open, mut quoted, mut escaped) = (vec![], false, false);
        for c in body.chars() {
            match c {
                _ if escaped => escaped = false,
                '\\' if quoted => escaped = true,
                '"' => quoted = !quoted,
                '{' if !quoted => open.push('}'),
                '[' if !quoted => open.push(']'),
                '}' | ']' if !quoted && open.pop() != Some(c) => return None,
                _ => {}
            }
        }
        let closed: String = body.chars().chain(open.into_iter().rev()).collect();
        (!quoted && is_json(&closed)).then_some(closed)
    }

    fn missed_by_json_object(self, object: &Map<String, Value>, with_pictures: bool) -> Option<String> {
        let Self::Json { keys, with_media } = self else {
            return None;
        };
        let required = if with_pictures { with_media } else { keys };
        let holds = |key: &&str| match object.get(*key) {
            Some(Value::String(words)) => !words.trim().is_empty(),
            Some(Value::Object(parts)) => !parts.is_empty(),
            _ => false,
        };
        (!required.iter().all(holds))
            .then(|| format!("it isn't one valid JSON object with {}", required.join(" and ")))
    }

    /// What's wrong with a [`PromptBody`], as its writer is told. None: it's in the form.
    pub fn missed_by_body(self, body: &PromptBody, with_pictures: bool) -> Option<String> {
        match (self, body) {
            (Self::Words, PromptBody::Text(text)) => {
                text.trim().is_empty().then(|| "it's empty".into())
            }
            (Self::Words, PromptBody::JsonObject(_)) => {
                Some("it must be plain prompt text, not a JSON object".into())
            }
            (Self::Json { .. }, PromptBody::JsonObject(map)) => {
                self.missed_by_json_object(map, with_pictures)
            }
            (Self::Json { .. }, PromptBody::Text(text)) => self.missed_by(text, with_pictures),
            (Self::H3Sections, PromptBody::Text(text)) => self.missed_by(text, with_pictures),
            (Self::H3Sections, PromptBody::JsonObject(_)) => {
                Some("it must be sectioned text, not a JSON object".into())
            }
        }
    }

    /// What's wrong with `prompt`, as its writer is told. None: it's in the form.
    pub fn missed_by(self, prompt: &str, with_pictures: bool) -> Option<String> {
        match self {
            Self::Words => None,
            Self::Json { keys, with_media } => {
                let keys = if with_pictures { with_media } else { keys };
                let written = serde_json::from_str::<Value>(prompt.trim()).ok();
                let holds = |key: &&str| match written.as_ref().and_then(|object| object.get(key)) {
                    Some(Value::String(words)) => !words.trim().is_empty(),
                    Some(Value::Object(parts)) => !parts.is_empty(),
                    _ => false,
                };
                (!keys.iter().all(holds)).then(|| format!("it isn't one valid JSON object with {}", keys.join(" and ")))
            }
            Self::H3Sections => {
                let described = |line: &str| parse_section_line(line).is_some_and(|part| part.canonical == "detailed_description");
                (!prompt.lines().any(described)).then(|| "it has no part under integrated_multimodal_description: or detailed_description:".into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDEOGRAM: PromptForm = PromptForm::Json {
        keys: &["high_level_description", "compositional_deconstruction"],
        with_media: &["instruction_caption"],
    };

    #[test]
    fn render_direct_compiles_all_three_prompt_forms_and_respects_guards() {
        // 1. Words passes through unchanged.
        assert_eq!(
            PromptForm::Words.render_direct("a red fox in snow", &[], false),
            PromptBody::Text("a red fox in snow".into())
        );

        // 2. Json T2I wraps into Ideogram text_to_image_v1 schema.
        let t2i = IDEOGRAM.render_direct("a red fox in snow", &[], false);
        assert!(IDEOGRAM.missed_by_body(&t2i, false).is_none());
        let t2i_obj = t2i.as_json_object().expect("json object");
        assert_eq!(t2i_obj["high_level_description"], json!("a red fox in snow"));
        assert_eq!(
            t2i_obj["compositional_deconstruction"],
            json!({"background": "", "elements": []})
        );

        // 3. Json I2I wraps into Ideogram image_to_image_v1 schema.
        let refs = [DirectRef {
            id: "ashlyn.body",
            kind: "image",
            role: "character_body",
            description: Some("Full body sheet"),
        }];
        let i2i = IDEOGRAM.render_direct("put <ashlyn> on a beach", &refs, false);
        assert!(IDEOGRAM.missed_by_body(&i2i, true).is_none());
        let i2i_obj = i2i.as_json_object().expect("json object");
        assert_eq!(
            i2i_obj["instruction_caption"]["high_level_instruction"],
            json!("put <ashlyn> on a beach")
        );

        // 4. Blank pure-outpaint edit stays unwrapped (`cr-584`).
        let blank_outpaint = IDEOGRAM.render_direct("<edit:hold>", &refs, true);
        assert_eq!(blank_outpaint, PromptBody::Text("<edit:hold>".into()));

        // 5. Already-formatted Ideogram JSON passes through without double wrapping.
        let pre_json = r#"{"high_level_description":"A poster","compositional_deconstruction":{"background":"Red","elements":[]}}"#;
        let passed = IDEOGRAM.render_direct(pre_json, &[], false);
        assert!(IDEOGRAM.missed_by_body(&passed, false).is_none());
        assert_eq!(
            passed.as_json_object().unwrap()["high_level_description"],
            json!("A poster")
        );

        // 6. H3Sections T2V and Ref2V wrap with canonical headers (`subject_definitions:`).
        let h3_t2v = PromptForm::H3Sections.render_direct("a train crosses a bridge", &[], false);
        assert!(PromptForm::H3Sections.missed_by_body(&h3_t2v, false).is_none());
        assert_eq!(
            h3_t2v.as_text().unwrap(),
            "integrated_multimodal_description:\n[Shot 1] a train crosses a bridge"
        );

        let h3_ref = PromptForm::H3Sections.render_direct("<ashlyn> walks on sand", &refs, false);
        assert!(PromptForm::H3Sections.missed_by_body(&h3_ref, true).is_none());
        let h3_text = h3_ref.as_text().unwrap();
        assert!(h3_text.starts_with("subject_definitions:\n- <ashlyn.body>: Full body sheet\n"));
        assert!(h3_text.contains("\ndetailed_description:\n[Shot 1] <ashlyn> walks on sand"));

        // 7. Already-formatted H3 sections pass through unchanged.
        let pre_h3 = "subject_definitions:\n<Subject 1>\n\ndetailed_description:\n[Shot 1] Walk.";
        assert_eq!(
            PromptForm::H3Sections.render_direct(pre_h3, &refs, false),
            PromptBody::Text(pre_h3.into())
        );

        // 8. Partial H3 section prompts (e.g. starting with `subject_definitions:` or `summary:`
        // without `detailed_description:`) pass through untouched without double-wrapping.
        let partial_summary = "summary:\nA hero walks down a sunlit street.";
        assert_eq!(
            PromptForm::H3Sections.render_direct(partial_summary, &[], false),
            PromptBody::Text(partial_summary.into())
        );
        assert_eq!(
            PromptForm::H3Sections.render_direct(partial_summary, &refs, false),
            PromptBody::Text(partial_summary.into())
        );
        let partial_subjects = "subject_definitions:\n<Subject 1> is <Picture 1>.\n\nsummary:\nWalks.";
        assert_eq!(
            PromptForm::H3Sections.render_direct(partial_subjects, &refs, false),
            PromptBody::Text(partial_subjects.into())
        );
        let bracket_summary = "[summary] A train crosses a bridge.";
        assert_eq!(
            PromptForm::H3Sections.render_direct(bracket_summary, &[], false),
            PromptBody::Text(bracket_summary.into())
        );
    }
}
