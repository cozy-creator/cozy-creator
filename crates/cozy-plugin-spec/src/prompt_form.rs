//! The form a model reads its prompt in (`cl-1819`).

use serde_json::Value;

use crate::h3_sections::parse_section_line;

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
