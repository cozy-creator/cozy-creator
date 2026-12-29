//! The words a row's model read (ev-042). They aren't always those that were sent: on the way a picture's name becomes the label its model
//! knows, by the Calcifer that sends the run and not by the machine that the row's version names.
use api::interface::Type;
use serde_json::{Value, json};
use std::collections::BTreeMap;

use super::{runners::lookup_builtin_callable, schema::CacheRecord};

/// In a row's metadata: the words its model read, and whether that left it a name it doesn't know.
const READ: &str = "prompt_read";
const NAMES: &str = "names_as_typed";

/// Whether `words` have one of the suite's names for a case's pictures, `<ref1>` or `<edit:ref1>`. The first is right where `names` are labels.
fn has_name(words: &str, names: bool) -> bool {
    words.split('<').skip(1).any(|rest| {
        let (name, edit) = rest.strip_prefix("edit:").map_or((rest, false), |name| (name, true));
        let number = name.strip_prefix("ref").and_then(|name| name.split_once('>')).map(|(number, _)| number);
        number.is_some_and(|number| !number.is_empty() && number.bytes().all(|digit| digit.is_ascii_digit())) && (edit || !names)
    })
}

/// Whether the function takes a picture's name as its label, as H3's video tools do.
fn names_are_labels(target: &str) -> bool {
    lookup_builtin_callable(target).is_some_and(|callable| {
        callable.request.fields.iter().any(|field| {
            matches!(field.ty.plain(), Type::Prompt(spec) if spec.labels.is_empty() || spec.labels.iter().any(|rule| rule.template.contains("<{name}>")))
        })
    })
}

/// Keeps in a new row's `metadata` what its model read, by the run's `record`: the prompt there, or if it has none, what was `sent`.
pub(super) fn keep(metadata: &mut BTreeMap<String, Value>, target: &str, sent: &str, record: &Value) -> String {
    let read = record.pointer("/result/prompt").and_then(Value::as_str).unwrap_or(sent).to_owned();
    if has_name(&read, names_are_labels(target)) {
        metadata.insert(NAMES.into(), json!(true));
    }
    metadata.insert(READ.into(), json!(read));
    read
}

/// What a row's model read. `None` if that had a name it doesn't know, or if nobody kept it, as in rows with pictures from before this.
pub(super) fn of(row: &CacheRecord) -> Option<&str> {
    match row.metadata.get(READ).and_then(Value::as_str) {
        _ if row.metadata.get(NAMES) == Some(&json!(true)) => None,
        Some(read) => Some(read),
        None => (row.ref_paths.is_empty() || !has_name(&row.prompt_sent, false)).then_some(&row.prompt_sent),
    }
}

/// In a row's metadata: each timed run's words and seed, how long it took, and how long its text took to encode.
pub(super) const PICTURES: &str = "pictures";

/// The words of a case's timed run, the `nth` from 0. The first has the case's own, and the others all differ in a few at the start, as both
/// ComfyUI and Cozy keep the encoding of a text and would skip that work.
pub(super) fn of_run(prompt: &str, nth: usize) -> String {
    if nth == 0 {
        return prompt.to_owned();
    }
    // Ideogram's captions are JSON and have to stay that: there it's the first text that begins with them.
    let at = if matches!(serde_json::from_str(prompt), Ok(Value::Object(_))) { first_text(prompt).unwrap_or(0) } else { 0 };
    format!("{}Take {}: {}", &prompt[..at], nth + 1, &prompt[at..])
}

/// Where the first text begins that isn't a key, in `json` that is known to be right.
fn first_text(json: &str) -> Option<usize> {
    let mut at = 0;
    loop {
        let start = at + json[at..].find('"')? + 1;
        let mut end = start;
        while json.as_bytes()[end] != b'"' {
            end += if json.as_bytes()[end] == b'\\' { 2 } else { 1 };
        }
        at = end + 1;
        if !json[at..].trim_start().starts_with(':') {
            return Some(start);
        }
    }
}

/// Whether each timed run of a row encoded a text of its own. Until 28 December 2026 the warm ones had the first one's.
pub(super) fn all_new(row: &CacheRecord) -> bool {
    row.warm_times_s.is_empty() || row.metadata.contains_key(PICTURES)
}

/// Whether a finished row stands beside no other, as its words are none that a model knows, or aren't known.
pub(super) fn apart(row: &CacheRecord) -> bool {
    row.status == "ok" && of(row).is_none()
}

/// Whether the models of two rows read the same, as far as the rows can tell.
pub(super) fn same(a: &CacheRecord, b: &CacheRecord) -> bool {
    let kept = |row: &CacheRecord| row.metadata.contains_key(READ);
    match (of(a), of(b)) {
        (Some(read), Some(other)) if kept(a) && kept(b) => read.split_whitespace().eq(other.split_whitespace()),
        (Some(_), Some(_)) => a.prompt_sent == b.prompt_sent,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_timed_run_has_the_words_of_another() {
        assert_eq!([0, 1, 2].map(|nth| of_run("a fox", nth)), ["a fox", "Take 2: a fox", "Take 3: a fox"]);
        let caption = r#"{"high_level_description": "a \"red\" fox", "compositional_deconstruction": {"background": "snow"}}"#;
        let new: Value = serde_json::from_str(&of_run(caption, 1)).unwrap();
        assert_eq!((&new["high_level_description"], &new["compositional_deconstruction"]["background"]), (&json!("Take 2: a \"red\" fox"), &json!("snow")));
        let edit: Value = serde_json::from_str(&of_run(r#"{"instruction_caption": {"high \"level\"" : "a red scarf"}}"#, 1)).unwrap();
        assert_eq!(edit, json!({"instruction_caption": {"high \"level\"": "Take 2: a red scarf"}}));
    }

    #[test]
    fn a_name_no_model_knows_is_told_from_its_labels() {
        for (words, names, unknown) in [
            ("Edit <edit:ref1>: a red scarf", false, true),
            ("the coat of <ref2>", false, true),
            ("the coat of <ref2>", true, false),
            ("<edit:ref1> in the rain", true, true),
            ("the coat of <image2> and <Picture 1>, in <ref_image_0>", false, false),
            ("a < b, <ref>, <refs1>, <ref1", false, false),
        ] {
            assert_eq!(has_name(words, names), unknown, "{words}");
        }
        assert!(names_are_labels("minimax-h3/generate") && !names_are_labels("minimax-h3-image/generate") && !names_are_labels("qwen-image-2/image"));
    }
}
