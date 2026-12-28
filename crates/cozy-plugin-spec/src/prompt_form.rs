//! The form a model reads its prompt in (`cl-1819`) and the universal runtime-wide Stage 2B
//! direct-send template compiler (`cl-1851`).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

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

    /// Universal Stage 2B direct-send compiler (`cl-1851`): passes the user's raw prompt words
    /// through verbatim with zero LLM calls and zero synthetic JSON or H3-section wrapping
    /// (reference names are expanded strictly to the model's labels by Stage 3, matching RC).
    pub fn render_direct(
        self,
        human_prompt: &str,
        _selected: &[DirectRef<'_>],
        _preserve_blank_edit: bool,
    ) -> PromptBody {
        let _ = self;
        PromptBody::Text(human_prompt.to_owned())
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
    fn render_direct_preserves_verbatim_user_words_across_all_three_prompt_forms() {
        // 1. Words passes through verbatim.
        assert_eq!(
            PromptForm::Words.render_direct("a red fox in snow", &[], false),
            PromptBody::Text("a red fox in snow".into())
        );

        // 2. Json T2I & I2I preserve user words verbatim (no synthetic JSON wrapper when rewriter is off).
        assert_eq!(
            IDEOGRAM.render_direct("a red fox in snow", &[], false),
            PromptBody::Text("a red fox in snow".into())
        );
        let refs = [DirectRef {
            id: "ashlyn.body",
            kind: "image",
            role: "character_body",
            description: Some("Full body sheet"),
        }];
        assert_eq!(
            IDEOGRAM.render_direct("put <ashlyn> on a beach", &refs, false),
            PromptBody::Text("put <ashlyn> on a beach".into())
        );
        assert_eq!(
            IDEOGRAM.render_direct("<edit:hold>", &refs, true),
            PromptBody::Text("<edit:hold>".into())
        );
        let pre_json = r#"{"high_level_description":"A poster","compositional_deconstruction":{"background":"Red","elements":[]}}"#;
        assert_eq!(
            IDEOGRAM.render_direct(pre_json, &[], false),
            PromptBody::Text(pre_json.into())
        );

        // 3. H3Sections T2V & Ref2V preserve user words verbatim (no synthetic subject_definitions/[Shot 1] wrapper).
        assert_eq!(
            PromptForm::H3Sections.render_direct("a train crosses a bridge", &[], false),
            PromptBody::Text("a train crosses a bridge".into())
        );
        assert_eq!(
            PromptForm::H3Sections.render_direct("<ashlyn> walks on sand", &refs, false),
            PromptBody::Text("<ashlyn> walks on sand".into())
        );
        let pre_h3 = "subject_definitions:\n<Subject 1>\n\ndetailed_description:\n[Shot 1] Walk.";
        assert_eq!(
            PromptForm::H3Sections.render_direct(pre_h3, &refs, false),
            PromptBody::Text(pre_h3.into())
        );
    }
}
