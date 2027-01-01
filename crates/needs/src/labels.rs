//! A prompt's own pictures, called by the labels its model knows (`image 1`, `<Picture 1>`), whichever way the prompt comes in (cl-1807).
//! Calcifer does it as it binds, since the rewriter reads the words before a machine does. The machine does it for whatever reaches it, a
//! package's call too. Done twice, it changes nothing the second time.
use std::collections::HashMap;

use api::{
    canonical_prompt::{contains_media_label, ordinal_image_alias},
    interface::{PromptSpec, Struct, Type},
};
use serde_json::{Map, Value, json};

/// How a name matches a mention: any case, with `_` and `-` alike. Space folds with them, so a lock from before names lost theirs
/// still finds its versions.
pub fn name_key(name: &str) -> String {
    name.replace(['_', '-'], " ").split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Labels each prompt in `sent`, a request for `schema`, and has each file in it once (`once`). `content`: what a file's name stands for, as
/// two staged files may hold the same.
pub fn settle(schema: &Struct, sent: &mut Map<String, Value>, content: &dyn Fn(&str) -> String) {
    for field in &schema.fields {
        let Some(mut value) = sent.get(&field.name).filter(|value| has_references(&field.ty, value)).cloned() else { continue };
        let request = Value::Object(sent.clone());
        each(&field.ty, &mut value, &mut |spec, prompt| {
            respell(prompt);
            attach_once(spec, schema, &request, prompt, content);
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

/// Whether `spec`'s model knows its references by their numbers alone (`image 2`), so that two names may mean one of them. H3 and the language
/// models read the names themselves, and attach a file once under both. A model of one picture has nothing to tell apart.
pub fn by_number(spec: &PromptSpec) -> bool {
    spec.max == Some(1) || !spec.labels.is_empty() && spec.labels.iter().all(|rule| (rule.template.contains("{n}") || rule.template.contains("{i}")) && !rule.template.contains("{name}"))
}

/// The reference that `one` is the same as among `held`: the same file, by `content`, for the same place in the picture.
pub fn same_as(held: &[Value], one: &Value, content: &dyn Fn(&str) -> String) -> Option<usize> {
    let file = |one: &Value| one.get("file").and_then(Value::as_str).map(str::trim).filter(|file| !file.is_empty()).map(content);
    let of = file(one)?;
    held.iter().position(|other| file(other).as_ref() == Some(&of) && other.get("box").unwrap_or(&Value::Null) == one.get("box").unwrap_or(&Value::Null))
}

/// `one`, the same file as `held`, is that one: what's edited stays so, and what's said of it is kept.
pub fn joins(held: &mut Value, one: &Value) {
    if one.get("role").and_then(Value::as_str) == Some("edit") {
        held["role"] = json!("edit");
    }
    let said = |one: &Value| one.get("description").and_then(Value::as_str).unwrap_or_default().trim().to_owned();
    if said(held).is_empty() && !said(one).is_empty() {
        held["description"] = json!(said(one));
    }
}

/// Each file among `prompt`'s references once, as a picture sent twice only costs its model time (Paul, 2027-01-01). Every name of it, and every
/// label that stands in the words already, means the one that's left.
fn attach_once(spec: &PromptSpec, schema: &Struct, request: &Value, prompt: &mut Value, content: &dyn Fn(&str) -> String) {
    let all = references(prompt);
    let (mut kept, mut place): (Vec<Value>, Vec<usize>) = (vec![], vec![]);
    for one in all.iter().filter(|_| by_number(spec)) {
        let at = same_as(&kept, one, content);
        match at {
            Some(at) => joins(&mut kept[at], one),
            None => kept.push(one.clone()),
        }
        place.push(at.unwrap_or(kept.len() - 1));
    }
    if place.len() == kept.len() {
        return;
    }
    let label = |references: &[Value], idx: usize| render(spec, schema, request, references, idx, "", false);
    let key = |one: &Value| one.get("key").and_then(Value::as_str).unwrap_or_default().to_owned();
    if let Some(text) = prompt.get("text").and_then(Value::as_str) {
        let mut labels: Vec<(String, String)> = place.iter().enumerate().map(|(was, &is)| (label(&all, was), label(&kept, is))).collect();
        let in_words: Vec<(String, String)> = labels.iter().filter_map(|(was, is)| Some((ordinal_image_alias(was)?.into(), ordinal_image_alias(is)?.into()))).collect();
        labels.extend(in_words);
        let keys: HashMap<String, String> = place.iter().enumerate().map(|(was, &is)| (name_key(&key(&all[was])), key(&kept[is]))).collect();
        prompt["text"] = json!(renamed(text, &labels, &keys));
    }
    prompt["references"] = Value::Array(kept);
}

/// `text` with each of `labels` by its new one, all at once, as `image 3` may become `image 2` while that becomes `image 1`, and each name by the
/// one that `keys` has for it.
fn renamed(text: &str, labels: &[(String, String)], keys: &HashMap<String, String>) -> String {
    let (mut out, mut at) = (String::with_capacity(text.len()), 0);
    while let Some(next) = text[at..].chars().next() {
        let in_word = text[..at].chars().next_back().is_some_and(char::is_alphanumeric);
        let stands = |label: &str| {
            let ends = at + label.len();
            !label.is_empty() && text.get(at..ends).is_some_and(|said| said.eq_ignore_ascii_case(label))
                && (label.starts_with('<') || !in_word && !text[ends..].starts_with(char::is_alphanumeric))
        };
        let (new, len) = if let Some((was, is)) = labels.iter().find(|(was, _)| stands(was)) {
            (is.clone(), was.len())
        } else if let Some(inner) = text[at..].strip_prefix('<').and_then(|rest| rest.split_once('>')).map(|(inner, _)| inner)
            && let (role, name) = inner.split_once(':').filter(|(role, _)| role.eq_ignore_ascii_case("edit")).unwrap_or(("", inner))
            && let Some(key) = keys.get(&name_key(name)).filter(|key| name_key(key) != name_key(name))
        {
            (if role.is_empty() { format!("<{key}>") } else { format!("<{role}:{key}>") }, inner.len() + 2)
        } else {
            (next.to_string(), next.len_utf8())
        };
        out.push_str(&new);
        at += len;
    }
    out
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
            settle(&schema, sent.as_object_mut().unwrap(), &str::to_owned);
            assert_eq!(sent["prompt"], json!({
                "text": "<clip> opens on <RED-boat>.",
                "references": [{"key": "Red_Boat", "file": "sha256:bb", "role": "edit"}, {"key": "Clip", "file": "sha256:aa"}]
            }));
        }
    }

    /// A file under two names is one picture to a model that numbers them, by its content, and the words point to it. Another place for it in the
    /// picture is another.
    #[test]
    fn a_file_is_sent_once_however_many_names_it_has() {
        let schema: Struct = serde_json::from_value(json!({"fields": [{"name": "prompt", "wire": "required", "type": {"prompt": {
            "kinds": ["image"], "labels": [{"as": "image {n}"}], "promote_edit_to_front": true
        }}}]})).unwrap();
        let content = |file: &str| if file == "copy" { "sha256:aa".to_owned() } else { file.to_owned() };
        let sent = |text: &str, references: Value| {
            let mut sent = json!({"prompt": {"text": text, "references": references}});
            for _ in 0..2 { settle(&schema, sent.as_object_mut().unwrap(), &content); }
            let files: Vec<String> = sent["prompt"]["references"].as_array().unwrap().iter().map(|one| one["file"].as_str().unwrap().to_owned()).collect();
            (sent["prompt"]["text"].as_str().unwrap().to_owned(), files.join(" "))
        };
        let [a, same, b] = ["sha256:aa", "copy", "sha256:bb"];
        let three = || json!([{"key": "Ana", "file": a}, {"key": "Big_Ana", "file": same}, {"key": "Hat", "file": b}]);
        for (text, references, told, files) in [
            ("<Ana> and <big-ana> wear <Hat>.", three(), "image 1 and image 1 wear image 2.", "sha256:aa sha256:bb"),
            // The caller's own numbers.
            ("Image 2 wears image 3, image 1 doesn't; image 30 is a word.", three(), "image 1 wears image 2, image 1 doesn't; image 30 is a word.", "sha256:aa sha256:bb"),
            ("The second image wears the third image.", three(), "The first image wears the second image.", "sha256:aa sha256:bb"),
            ("<Hat> on <edit:Big_Ana>, as <Ana>.", three(), "image 2 on image 1, as image 1.", "sha256:aa sha256:bb"),
            ("<Ana> left and <Big_Ana> right.", json!([{"key": "Ana", "file": a, "box": [0, 0, 1, 1]}, {"key": "Big_Ana", "file": same, "box": [1, 0, 1, 1]}]), "image 1 left and image 2 right.", "sha256:aa copy"),
        ] {
            assert_eq!(sent(text, references), (told.to_owned(), files.to_owned()), "{text}");
        }
    }
}
