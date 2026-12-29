//! A prompt's own pictures, called by the labels its model knows (`image 1`, `<Picture 1>`), whichever way the prompt comes in (cl-1807).
//! Calcifer does it as it binds, since the rewriter reads the words before a machine does. The machine does it for whatever reaches it, a
//! package's call too. Done twice, it changes nothing the second time.
use std::collections::HashMap;

use api::{
    canonical_prompt::contains_media_label,
    interface::{PromptSpec, Struct, Type},
};
use serde_json::{Map, Value, json};

/// How a name matches a mention: any case, with `_` and `-` alike. Space folds with them, so a lock from before names lost theirs
/// still finds its versions.
pub fn name_key(name: &str) -> String {
    name.replace(['_', '-'], " ").split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Labels each prompt in `sent`, a request for `schema`.
pub fn settle(schema: &Struct, sent: &mut Map<String, Value>) {
    for field in &schema.fields {
        let Some(mut value) = sent.get(&field.name).filter(|value| has_references(&field.ty, value)).cloned() else { continue };
        let request = Value::Object(sent.clone());
        each(&field.ty, &mut value, &mut |spec, prompt| {
            respell(prompt);
            label(spec, schema, &request, prompt);
        });
        sent.insert(field.name.clone(), value);
    }
}

fn has_references(ty: &Type, value: &Value) -> bool {
    match (ty.plain(), value) {
        (Type::Prompt(_), Value::Object(prompt)) => prompt.contains_key("references"),
        (Type::List(item), Value::Array(rows)) => rows.iter().any(|row| has_references(item, row)),
        (Type::Struct(members), Value::Object(written)) => {
            members.fields.iter().any(|field| written.get(&field.name).is_some_and(|value| has_references(&field.ty, value)))
        }
        _ => false,
    }
}

/// `found` for each prompt in `value` that's given as an object.
pub fn each(ty: &Type, value: &mut Value, found: &mut dyn FnMut(&PromptSpec, &mut Value)) {
    match (ty.plain(), value) {
        (Type::Prompt(spec), prompt) if prompt.is_object() => found(spec, prompt),
        (Type::List(item), Value::Array(rows)) => rows.iter_mut().for_each(|row| each(item, row, found)),
        (Type::Struct(members), Value::Object(written)) => {
            for field in &members.fields {
                if let Some(value) = written.get_mut(&field.name) {
                    each(&field.ty, value, found);
                }
            }
        }
        _ => {}
    }
}

/// Spells the references of `prompt` as a box's: `key`, `file` and `type`. An SDK says `name` and `media`, and a model reads the other
/// words too, the first of these that's there. A file that isn't words, such as a staged one's id, stays where it is.
pub fn respell(prompt: &mut Value) {
    let one = |reference: &mut Value| {
        let Some(reference) = reference.as_object_mut() else { return };
        for (at, words) in [
            ("key", &["name", "key", "id", "label"][..]),
            ("file", &["media", "file", "asset", "ref", "image"][..]),
            ("type", &["type", "kind"][..]),
        ] {
            let said = words.iter().find_map(|word| reference.get(*word).filter(|said| !said.is_null()).cloned());
            let other = words.iter().any(|word| *word != at && reference.contains_key(*word));
            if let Some(said) = said.filter(|said| other && said.is_string()) {
                words.iter().for_each(|word| drop(reference.remove(*word)));
                reference.insert(at.to_owned(), said);
            }
        }
    };
    match prompt.get_mut("references") {
        Some(Value::Array(references)) => references.iter_mut().for_each(one),
        Some(Value::Object(references)) => references.values_mut().for_each(one),
        _ => {}
    }
}

/// The references of `prompt`, in order. They're a list, or a map by key whose values may be just the file. What kind that is, its reader
/// finds out.
pub fn references(prompt: &Value) -> Vec<Value> {
    match prompt.get("references") {
        Some(Value::Array(items)) => items.clone(),
        Some(Value::Object(by_key)) => by_key.iter().filter_map(|(key, one)| match one {
            Value::Object(one) => {
                let mut one = one.clone();
                one.entry("key").or_insert_with(|| json!(key));
                Some(Value::Object(one))
            }
            Value::String(file) if !file.trim().is_empty() => Some(json!({"key": key, "file": file.trim()})),
            _ => None,
        }).collect(),
        _ => vec![],
    }
}

/// Where `prompt`'s words name one of its references (`<hero>`, `<edit:hero>`), its label goes, and the edited one comes first. A label that
/// is the name itself has it as first typed, as from a box. Words that hold a label already are for the order given, so that stays. A model
/// without labels reads the names itself. Answers the names written as edited: a model edits one.
pub fn label(spec: &PromptSpec, schema: &Struct, request: &Value, prompt: &mut Value) -> Vec<String> {
    let mut edited = vec![];
    let Some(text) = prompt.get("text").and_then(Value::as_str).filter(|_| !spec.labels.is_empty()).map(str::to_owned) else { return edited };
    let mut references = references(prompt);
    let given = labels(spec, schema, request, &references, &HashMap::new(), false);
    let ordered = given.iter().any(|(key, label)| *label != format!("<{key}>") && contains_media_label(&text, label));

    // The words between the names, each with the key of the reference named after it.
    let mut parts: Vec<(&str, String)> = vec![];
    let mut names = HashMap::new();
    let (mut from, mut at) = (0, 0);
    while let Some(open) = text[at..].find('<').map(|n| at + n) {
        at = open + 1;
        let Some(close) = text[at..].find(['<', '>', '\n']).map(|n| at + n).filter(|&close| text.as_bytes()[close] == b'>') else { continue };
        let inner = &text[at..close];
        if ordered && given.values().any(|label| *label == text[open..=close]) {
            continue;
        }
        let edits = inner.split_once(':').filter(|(role, _)| role.eq_ignore_ascii_case("edit")).map(|(_, name)| name);
        let typed = edits.unwrap_or(inner);
        let wanted = name_key(typed);
        let is_it = |one: &&mut Value| one.get("key").and_then(Value::as_str).is_some_and(|key| name_key(key) == wanted);
        let Some(one) = references.iter_mut().find(is_it) else { continue };
        if edits.is_some() {
            one["role"] = json!("edit");
            edited.push(inner.to_owned());
        }
        let key = one["key"].as_str().unwrap_or_default().to_owned();
        names.entry(key.clone()).or_insert_with(|| typed.to_owned());
        parts.push((&text[from..open], key));
        (from, at) = (close + 1, close + 1);
    }
    if parts.is_empty() {
        return edited;
    }
    if !ordered {
        promote_edit(spec, &mut references);
    }
    let labels = labels(spec, schema, request, &references, &names, false);
    let mut words: String = parts.iter().map(|(before, key)| format!("{before}{}", labels[key])).collect();
    words.push_str(&text[from..]);
    if spec.renders_description() {
        words = collapse_inline_spaces(&words);
    }
    prompt["text"] = json!(words);
    prompt["references"] = Value::Array(references);
    edited
}

/// Puts the first reference that's edited in front, where the package wants it.
pub fn promote_edit(spec: &PromptSpec, references: &mut [Value]) {
    if spec.promote_edit_to_front && let Some(at) = references.iter().position(|one| one.get("role").and_then(Value::as_str) == Some("edit")) {
        references[..=at].rotate_right(1);
    }
}

/// Each reference's label by its key, in the order they stand. `names` has those shown by another name than their key.
pub fn labels(
    spec: &PromptSpec, schema: &Struct, request: &Value, references: &[Value], names: &HashMap<String, String>, enhanced: bool,
) -> HashMap<String, String> {
    let mut labels = HashMap::with_capacity(references.len());
    for (idx, reference) in references.iter().enumerate() {
        let key = reference.get("key").and_then(Value::as_str).unwrap_or_default();
        let name = names.get(key).map_or(key, String::as_str);
        labels.entry(key.to_owned()).or_insert_with(|| render(spec, schema, request, references, idx, name, enhanced));
    }
    labels
}

/// Apply the package's ordered label rules to a reference after edit promotion.
/// A label is model text. It does not establish a dependency on a project asset.
pub fn render(
    spec: &PromptSpec,
    schema: &Struct,
    request: &Value,
    references: &[Value],
    idx: usize,
    display_name: &str,
    enhanced: bool,
) -> String {
    let r = &references[idx];
    let key = r.get("key").and_then(Value::as_str).unwrap_or_default();
    let role = r.get("role").and_then(Value::as_str).unwrap_or("reference");
    let kind = r.get("type").and_then(Value::as_str).unwrap_or("image");
    let desc = r.get("description").and_then(Value::as_str).unwrap_or_default();
    let current_ref = json!({
        "n": idx + 1,
        "i": idx,
        "role": role,
        "kind": kind,
        "type": kind,
        "name": display_name,
        "key": key,
        "description": desc,
    });
    if spec.labels.is_empty() {
        format!("<{key}>")
    } else {
        let matched = spec.labels.iter().find(|rule| match rule.when.as_deref() {
            None => true,
            Some(when_expr) => crate::eval_label_when(
                when_expr,
                schema,
                request,
                references,
                &current_ref,
            )
            .unwrap_or(false),
        });
        match matched {
            Some(rule) => {
                let effective_desc = if enhanced && spec.renders_description() {
                    ""
                } else {
                    desc
                };
                spec.render_rule(rule, idx, display_name, effective_desc)
            }
            None => format!("<{key}>"),
        }
    }
}

/// Collapse runs of spaces/tabs on each line while preserving intentional newlines (used for empty `{description}` substitutions).
pub fn collapse_inline_spaces(text: &str) -> String {
    text.split('\n')
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MiniMax-H3's video tools and Orbit know a picture by its name. It stays as typed, only `edit:` goes.
    #[test]
    fn a_name_that_is_the_label_stays_as_typed() {
        let schema: Struct = serde_json::from_value(json!({"fields": [{"name": "prompt", "wire": "required", "type": {"prompt": {
            "kinds": ["image", "video"], "labels": [{"as": "<{name}>"}], "promote_edit_to_front": true
        }}}]})).unwrap();
        let mut sent = json!({"prompt": {
            "text": "<clip> opens on <edit:RED-boat>.", "references": {"Clip": "sha256:aa", "Red_Boat": {"file": "sha256:bb"}}
        }});
        for _ in 0..2 {
            settle(&schema, sent.as_object_mut().unwrap());
            assert_eq!(sent["prompt"], json!({
                "text": "<clip> opens on <RED-boat>.",
                "references": [{"key": "Red_Boat", "file": "sha256:bb", "role": "edit"}, {"key": "Clip", "file": "sha256:aa"}]
            }));
        }
    }
}
