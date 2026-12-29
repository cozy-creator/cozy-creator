//! Which of a model's workflows the words ask for, which Qwen4 reads in a question of its own (cl-1912). Each comes with the request it would
//! be, as if its keyword had been typed, so the one that's chosen is rewritten as that is.
use std::collections::BTreeMap;

use api::invocation_plan::asset_key;
use cozy_model_catalog::models::prompt_enhancer::EnhanceInput;
use cozy_plugin_spec::{ModelInputs, SchemaError};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

const GUIDE: &str = include_str!("workflow.md");
/// The answer for a new video.
const NEW: &str = "New";

/// What the words may mean beside a new video: `keyword`, on a clip that they name.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Offer {
    keyword: String,
    /// What it does, in its package's words.
    does: String,
    on: String,
    /// `EnhanceInput` as it is with that keyword typed.
    request: Map<String, Value>,
}

/// What the words were taken for.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowRead {
    /// None: a new video.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyword: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<String>,
    /// The person's own words that ask for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub said: Option<String>,
    /// It's a new video only because no answer could be used.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unsure: bool,
}

pub(crate) fn offers(raw: &[Value]) -> Vec<Offer> {
    raw.iter().filter_map(|offer| serde_json::from_value(offer.clone()).ok()).collect()
}

/// The question about `prompt`, whose names stand for `names` (their kinds).
pub(crate) fn asked(prompt: &str, names: &BTreeMap<String, String>, offers: &[Offer]) -> Map<String, Value> {
    let (mut keywords, mut clips, mut system) = (vec![NEW.to_owned()], vec![], GUIDE.trim_end().to_owned());
    for offer in offers {
        if !keywords.contains(&offer.keyword) {
            system.push_str(&format!("\n- `{}`: {}", offer.keyword, offer.does.trim()));
            keywords.push(offer.keyword.clone());
        }
        if !clips.contains(&offer.on) { clips.push(offer.on.clone()); }
    }
    let schema = json!({"type": "object", "required": ["keyword", "on", "said"], "properties": {
        "keyword": {"enum": keywords}, "on": {"enum": clips}, "said": {"type": "string", "maxLength": 200},
    }});
    let mut payload = Map::from_iter([
        ("system".into(), json!(system)),
        ("prompt".into(), json!(json!({"prompt": prompt, "names": names, "clips": clips}).to_string())),
        ("schema".into(), schema),
        ("thinking".into(), json!(false)),
        ("max_tokens".into(), json!(160)),
        ("temperature".into(), json!(0.0)),
    ]);
    api::builtins::plain_sampling("qwen4/ask", &mut payload);
    payload
}

/// `text` as its words alone, in one case and without punctuation.
fn words(text: &str) -> String {
    text.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Whether the words of `said` stand in `prompt` one after the other, and more of them than names.
fn quotes(said: &str, prompt: &str) -> bool {
    let bare = said.split('<').enumerate().map(|(at, part)| if at == 0 { part } else { part.split_once('>').map_or(part, |(_, rest)| rest) }).collect::<Vec<_>>().join(" ");
    !words(&bare).is_empty() && format!(" {} ", words(prompt)).contains(&format!(" {} ", words(said)))
}

/// The offer that `answer` chooses, and what's said of it. Its words have to stand in `prompt`: without them, it's a new video.
pub(crate) fn chosen<'a>(answer: Option<&str>, prompt: &str, offers: &'a [Offer]) -> (Option<&'a Offer>, WorkflowRead) {
    #[derive(Deserialize)]
    struct Read {
        keyword: String,
        on: String,
        said: String,
    }
    let unsure = (None, WorkflowRead { unsure: true, ..Default::default() });
    let Some(Read { keyword, on, said }) = answer.and_then(|answer| serde_json::from_str(answer).ok()) else { return unsure };
    if keyword == NEW { return (None, WorkflowRead::default()) }
    match offers.iter().find(|offer| offer.keyword == keyword && asset_key(&offer.on) == asset_key(&on) && quotes(&said, prompt)) {
        Some(offer) => (Some(offer), WorkflowRead { keyword: Some(offer.keyword.clone()), on: Some(offer.on.clone()), said: Some(said.trim().to_owned()), unsure: false }),
        None => unsure,
    }
}

impl Offer {
    pub(crate) fn request(&self) -> Result<EnhanceInput, SchemaError> {
        EnhanceInput::from_wire_value(Value::Object(self.request.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_is_changed_only_with_the_persons_own_words_for_it() {
        let offer = |keyword: &str, on: &str| json!({"keyword": keyword, "does": "x", "on": on, "request": {}});
        let offers = offers(&[offer("Edit", "Clip"), offer("Motion", "Clip"), offer("Edit", "Night drive")]);
        let prompt = "Mach die Haustür in <Clip>  blau, bitte.";
        let of = |said: &str, keyword: &str, on: &str| chosen(Some(&json!({"keyword": keyword, "on": on, "said": said}).to_string()), prompt, &offers).1;
        assert_eq!(of("", NEW, "Clip"), WorkflowRead::default());
        // Brackets and punctuation are no words of theirs.
        for said in ["Haustür in <Clip> blau", "die haustür in Clip blau", "blau, bitte?}"] {
            assert_eq!(of(said, "Edit", "clip"), WorkflowRead { keyword: Some("Edit".into()), on: Some("Clip".into()), said: Some(said.into()), unsure: false });
        }
        // Words that aren't there, parts of words, or only a name; a clip that wasn't offered with it; no answer that can be read.
        for (said, keyword, on) in [("Make the door blue", "Edit", "Clip"), ("tür in <Clip> blau", "Edit", "Clip"), ("Haustür in <Night drive> blau", "Edit", "Clip"), ("<Clip>", "Edit", "Clip"), ("", "Edit", "Clip"), ("blau", "Motion", "Night drive"), ("blau", "Swap", "Clip")] {
            assert_eq!(of(said, keyword, on), WorkflowRead { unsure: true, ..Default::default() }, "{said} {keyword} {on}");
        }
        for answer in [Some("Edit"), Some("null"), None] {
            assert!(chosen(answer, prompt, &offers).1.unsure);
        }
    }
}
