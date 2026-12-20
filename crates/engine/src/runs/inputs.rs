//! Request-input allowlist enforcement and undeclared-field stripping at engine admission (`cr-359`).
//!
//! Checks every file-typed position declared by a callable's interface (`Asset`, `Media`,
//! `Prompt` references, `Pickup`, `Tree`, recursively through `Struct`, `List`, `Map`, `Union`)
//! against the run's staged `inputs` (`RunSpec.inputs`). Any non-empty value that does not name a
//! staged input by field key or `sha256:` digest is refused with `input_not_staged` before any
//! executor sees the run. Undeclared fields are dropped with an `unknown_field` warning.

use std::collections::BTreeSet;

use api::interface::{Struct, Type};
use executor_api::{INPUT_NOT_STAGED_CODE, parse_sha256_digest};
use serde_json::Value;

use crate::{journal::InputFile, objects::Refused};

/// Top-level request fields accepted across callables beside their declared interface
/// (matching `calcifer::runs::bind`). None of these can open a file path.
const SYSTEM_FIELDS: &[&str] = &["lora_mode", "edit_frame", "face_identity"];

/// Standard metadata keys permitted inside a `Type::Media` wire object beside its declared `extras`.
const MEDIA_OBJECT_KEYS: &[&str] = &["type", "file", "description", "metadata"];

/// Standard keys permitted inside a `Type::Prompt` object.
const PROMPT_OBJECT_KEYS: &[&str] = &["text", "references"];

/// Standard keys permitted inside a `Type::Prompt` reference item object.
const PROMPT_REF_KEYS: &[&str] = &[
    "key",
    "name",
    "id",
    "type",
    "file",
    "image",
    "description",
    "role",
    "asset_type",
    "metadata",
];

/// Disallowed inline / raw-path locator keys that must never smuggle paths or inline payloads
/// inside `Media` or `Prompt` reference objects.
const DISALLOWED_LOCATOR_KEYS: &[&str] = &[
    "path",
    "url",
    "data_uri",
    "rgb_base64",
    "rgba_base64",
    "base64",
    "image_base64",
    "asset_ref",
    "sha256",
    "digest",
];

fn not_staged(path: &str) -> Refused {
    Refused {
        code: INPUT_NOT_STAGED_CODE,
        message: format!("{path} names no file sent with this run"),
        locked: None,
    }
}

fn build_staged_set(inputs: &[InputFile]) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for input in inputs {
        let field = input.input_id.trim();
        if !field.is_empty() && !field.contains('\0') {
            set.insert(field.to_owned());
        }
        let digest = input.digest.trim();
        if !digest.is_empty() && !digest.contains('\0') {
            set.insert(digest.to_owned());
            if let Some(hex) = parse_sha256_digest(digest) {
                set.insert(hex.to_owned());
            } else if is_sha256_hex(digest) {
                set.insert(format!("sha256:{digest}"));
            }
        }
    }
    set
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_staged(raw: &str, staged: &BTreeSet<String>) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return false;
    }
    if staged.contains(trimmed) {
        return true;
    }
    if let Some(hex) = parse_sha256_digest(trimmed) {
        return staged.contains(hex);
    }
    if is_sha256_hex(trimmed) {
        return staged.contains(&format!("sha256:{trimmed}"));
    }
    false
}

fn parse_request_schema(entry: &Value) -> Option<Struct> {
    let req = entry.get("request")?;
    req.get("fields")?;
    serde_json::from_value(req.clone()).ok()
}

/// Validate all file-typed fields in `input` against `entry`'s declared interface and `inputs`
/// without mutating `input` (used synchronously in `Runs::draft` / `Runs::admit`).
pub(super) fn validate_request_inputs(
    entry: &Value,
    input: &Value,
    inputs: &[InputFile],
) -> Result<(), Refused> {
    let Some(schema) = parse_request_schema(entry) else {
        return Ok(());
    };
    let Some(obj) = input.as_object() else {
        return Ok(());
    };
    let staged = build_staged_set(inputs);
    let mut ignored = Vec::new();
    for field in &schema.fields {
        if let Some(val) = obj.get(&field.name) {
            let mut cloned = val.clone();
            check_value(&field.ty, &mut cloned, &field.name, &staged, false, &mut ignored)?;
        } else if let Type::Prompt(spec) = field.ty.plain() {
            check_prompt_min_references(spec, None, &field.name)?;
        }
    }
    Ok(())
}

/// Validate all file-typed fields in `input` against `entry`'s declared interface and `inputs`,
/// and strip any undeclared fields from `input`, returning their dotted paths for warning output.
pub(super) fn validate_and_strip_request(
    entry: &Value,
    input: &mut Value,
    inputs: &[InputFile],
) -> Result<Vec<String>, Refused> {
    let Some(schema) = parse_request_schema(entry) else {
        return Ok(Vec::new());
    };
    let Some(obj) = input.as_object_mut() else {
        return Ok(Vec::new());
    };
    let staged = build_staged_set(inputs);
    let mut ignored = Vec::new();

    for field in &schema.fields {
        if let Some(val) = obj.get_mut(&field.name) {
            check_value(&field.ty, val, &field.name, &staged, true, &mut ignored)?;
        } else if let Type::Prompt(spec) = field.ty.plain() {
            check_prompt_min_references(spec, None, &field.name)?;
        }
    }

    obj.retain(|name, _| {
        if schema.fields.iter().any(|f| f.name == *name) || SYSTEM_FIELDS.contains(&name.as_str()) {
            true
        } else {
            ignored.push(name.clone());
            false
        }
    });

    ignored.sort();
    ignored.dedup();
    Ok(ignored)
}

/// Format the unknown-field warning string for dropped undeclared fields.
pub(super) fn unknown_fields_warning(target: &str, ignored: &[String]) -> Option<String> {
    if ignored.is_empty() {
        return None;
    }
    let noun = if ignored.len() == 1 { "field" } else { "fields" };
    Some(format!(
        "Cozy ignored the {noun} {}, which {target} doesn't have",
        ignored.join(", ")
    ))
}

fn holds_file(ty: &Type) -> bool {
    match ty {
        Type::Asset(_) | Type::Media { .. } | Type::Prompt(_) | Type::Tree => true,
        Type::Union { branches, .. } => branches.iter().any(holds_file),
        Type::List(item) | Type::Map(item) => holds_file(item),
        Type::Struct(s) | Type::Pickup(s) => s.fields.iter().any(|f| holds_file(&f.ty)),
        _ => false,
    }
}

fn non_file_branch_matches(ty: &Type, value: &Value) -> bool {
    if holds_file(ty) {
        return false;
    }
    match (ty, value) {
        (Type::Null, Value::Null) => true,
        (Type::Bool, Value::Bool(_)) => true,
        (Type::Int, Value::Number(n)) => n.is_i64() || n.is_u64(),
        (Type::Seed, Value::Number(n)) => n.is_u64(),
        (Type::Float, Value::Number(_)) => true,
        (Type::Str | Type::Shape, Value::String(_)) => true,
        (Type::Literal(members), value) => members.iter().any(|m| m == value),
        (Type::List(_), Value::Array(_)) => true,
        (Type::Map(_) | Type::Struct(_) | Type::Pickup(_), Value::Object(_)) => true,
        (Type::Model | Type::Unknown, _) => true,
        _ => false,
    }
}

fn check_staged_string(s: &str, path: &str, staged: &BTreeSet<String>) -> Result<(), Refused> {
    if s.trim().is_empty() {
        return Ok(());
    }
    if !is_staged(s, staged) {
        return Err(not_staged(path));
    }
    Ok(())
}

fn check_value(
    ty: &Type,
    value: &mut Value,
    path: &str,
    staged: &BTreeSet<String>,
    strip: bool,
    ignored: &mut Vec<String>,
) -> Result<(), Refused> {
    if value.is_null() {
        if let Type::Prompt(spec) = ty {
            check_prompt_min_references(spec, None, path)?;
        }
        return Ok(());
    }
    match ty {
        Type::Asset(_) | Type::Tree => match value {
            Value::String(s) => check_staged_string(s, path, staged),
            _ => Err(not_staged(path)),
        },
        Type::Media { extras, .. } => match value {
            Value::String(s) => check_staged_string(s, path, staged),
            Value::Object(obj) => {
                for key in DISALLOWED_LOCATOR_KEYS {
                    if obj.get(*key).is_some_and(|v| !v.is_null()) {
                        return Err(not_staged(&format!("{path}.{key}")));
                    }
                }
                match obj.get("file") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(s)) => check_staged_string(s, &format!("{path}.file"), staged)?,
                    Some(_) => return Err(not_staged(&format!("{path}.file"))),
                }
                for field in &extras.fields {
                    if let Some(v) = obj.get_mut(&field.name) {
                        check_value(
                            &field.ty,
                            v,
                            &format!("{path}.{}", field.name),
                            staged,
                            strip,
                            ignored,
                        )?;
                    }
                }
                if strip {
                    obj.retain(|k, _| {
                        if MEDIA_OBJECT_KEYS.contains(&k.as_str())
                            || extras.fields.iter().any(|f| f.name == *k)
                        {
                            true
                        } else {
                            ignored.push(format!("{path}.{k}"));
                            false
                        }
                    });
                }
                Ok(())
            }
            _ => Err(not_staged(path)),
        },
        Type::Prompt(spec) => match value {
            Value::String(_) => check_prompt_min_references(spec, Some(value), path),
            Value::Object(obj) => {
                if let Some(refs_val) = obj.get_mut("references") {
                    check_prompt_references(refs_val, &format!("{path}.references"), staged, strip, ignored)?;
                }
                if strip {
                    obj.retain(|k, _| {
                        if PROMPT_OBJECT_KEYS.contains(&k.as_str()) {
                            true
                        } else {
                            ignored.push(format!("{path}.{k}"));
                            false
                        }
                    });
                }
                check_prompt_min_references(spec, Some(value), path)
            }
            _ => check_prompt_min_references(spec, Some(value), path),
        },
        Type::Str => {
            // Calcifer may pass a structured prompt object `{text, references}` into a `Type::Str`
            // field (cl-944). Still enforce staged references if present.
            if let Value::Object(obj) = value {
                if let Some(refs_val) = obj.get_mut("references") {
                    check_prompt_references(refs_val, &format!("{path}.references"), staged, strip, ignored)?;
                }
            }
            Ok(())
        }
        Type::Struct(members) | Type::Pickup(members) => {
            let Value::Object(obj) = value else {
                return Ok(());
            };
            for field in &members.fields {
                if let Some(v) = obj.get_mut(&field.name) {
                    check_value(
                        &field.ty,
                        v,
                        &format!("{path}.{}", field.name),
                        staged,
                        strip,
                        ignored,
                    )?;
                }
            }
            if strip {
                obj.retain(|k, _| {
                    if members.fields.iter().any(|f| f.name == *k) {
                        true
                    } else {
                        ignored.push(format!("{path}.{k}"));
                        false
                    }
                });
            }
            Ok(())
        }
        Type::List(item_ty) => {
            let Value::Array(items) = value else {
                return Ok(());
            };
            for (idx, item) in items.iter_mut().enumerate() {
                check_value(item_ty, item, &format!("{path}.{idx}"), staged, strip, ignored)?;
            }
            Ok(())
        }
        Type::Map(val_ty) => {
            let Value::Object(map) = value else {
                return Ok(());
            };
            for (k, v) in map.iter_mut() {
                check_value(val_ty, v, &format!("{path}.{k}"), staged, strip, ignored)?;
            }
            Ok(())
        }
        Type::Union {
            branches,
            tag_field,
        } => {
            if let (Some(tag_key), Value::Object(obj)) = (tag_field.as_deref(), &*value) {
                if let Some(tag_val) = obj.get(tag_key).and_then(Value::as_str) {
                    if let Some(branch) = branches.iter().find(|b| {
                        matches!(b, Type::Struct(s) | Type::Pickup(s) if s.tag.as_ref().and_then(Value::as_str) == Some(tag_val))
                    }) {
                        return check_value(branch, value, path, staged, strip, ignored);
                    }
                }
            }
            if branches.iter().any(|b| non_file_branch_matches(b, value)) {
                // Non-file branch matched; if it's a struct/list/map, strip undeclared fields if requested.
                if strip {
                    if let Some(branch) = branches
                        .iter()
                        .find(|b| !holds_file(b) && non_file_branch_matches(b, value))
                    {
                        check_value(branch, value, path, staged, strip, ignored)?;
                    }
                }
                return Ok(());
            }
            let file_branches: Vec<&Type> = branches.iter().filter(|b| holds_file(b)).collect();
            if file_branches.is_empty() {
                return Ok(());
            }
            if file_branches.len() == 1 {
                return check_value(file_branches[0], value, path, staged, strip, ignored);
            }
            let mut first_err = None;
            for branch in file_branches {
                let mut trial = value.clone();
                let mut trial_ignored = Vec::new();
                match check_value(branch, &mut trial, path, staged, strip, &mut trial_ignored) {
                    Ok(()) => {
                        *value = trial;
                        ignored.extend(trial_ignored);
                        return Ok(());
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            Err(first_err.unwrap_or_else(|| not_staged(path)))
        }
        Type::Int
        | Type::Float
        | Type::Bool
        | Type::Null
        | Type::Literal(_)
        | Type::Shape
        | Type::Seed
        | Type::Model
        | Type::Unknown => Ok(()),
    }
}

fn prompt_ref_matches_kinds(item: &Value, kinds: &[String]) -> bool {
    match item {
        Value::Null => false,
        Value::String(s) => !s.trim().is_empty(),
        Value::Object(obj) => {
            let kind = obj.get("type").and_then(Value::as_str).unwrap_or("image");
            if kind.eq_ignore_ascii_case("text") {
                return false;
            }
            if kinds.is_empty() {
                return true;
            }
            kinds.iter().any(|k| {
                k.eq_ignore_ascii_case(kind)
                    || (k == "file" && matches!(kind, "image" | "video" | "audio" | "file"))
            })
        }
        _ => false,
    }
}

fn check_prompt_min_references(
    spec: &api::interface::PromptSpec,
    value: Option<&Value>,
    path: &str,
) -> Result<(), Refused> {
    if spec.min.unwrap_or(0) == 0 {
        return Ok(());
    }
    let count = match value.and_then(Value::as_object).and_then(|o| o.get("references")) {
        Some(Value::Array(items)) => items.iter().filter(|i| prompt_ref_matches_kinds(i, spec.kinds())).count(),
        Some(Value::Object(map)) => map.values().filter(|i| prompt_ref_matches_kinds(i, spec.kinds())).count(),
        _ => 0,
    };
    if let Some(message) = spec.min_references_error(path, count) {
        return Err(Refused { code: "invalid_request", message, locked: None });
    }
    Ok(())
}

fn check_prompt_references(
    refs_val: &mut Value,
    path: &str,
    staged: &BTreeSet<String>,
    strip: bool,
    ignored: &mut Vec<String>,
) -> Result<(), Refused> {
    match refs_val {
        Value::Null => Ok(()),
        Value::Array(arr) => {
            for (i, item) in arr.iter_mut().enumerate() {
                check_prompt_ref_item(item, &format!("{path}.{i}"), staged, strip, ignored)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, item) in map.iter_mut() {
                check_prompt_ref_item(item, &format!("{path}.{k}"), staged, strip, ignored)?;
            }
            Ok(())
        }
        _ => Err(not_staged(path)),
    }
}

fn check_prompt_ref_item(
    item: &mut Value,
    path: &str,
    staged: &BTreeSet<String>,
    strip: bool,
    ignored: &mut Vec<String>,
) -> Result<(), Refused> {
    match item {
        Value::Null => Ok(()),
        Value::String(s) => check_staged_string(s, path, staged),
        Value::Object(obj) => {
            let is_text = obj
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| t.eq_ignore_ascii_case("text"));
            if !is_text {
                for key in DISALLOWED_LOCATOR_KEYS {
                    if obj.get(*key).is_some_and(|v| !v.is_null()) {
                        return Err(not_staged(&format!("{path}.{key}")));
                    }
                }
                for key in ["file", "image"] {
                    match obj.get(key) {
                        None | Some(Value::Null) => {}
                        Some(Value::String(s)) => {
                            check_staged_string(s, &format!("{path}.{key}"), staged)?;
                        }
                        Some(_) => return Err(not_staged(&format!("{path}.{key}"))),
                    }
                }
            }
            if strip {
                obj.retain(|k, _| {
                    if PROMPT_REF_KEYS.contains(&k.as_str()) {
                        true
                    } else {
                        ignored.push(format!("{path}.{k}"));
                        false
                    }
                });
            }
            Ok(())
        }
        _ => Err(not_staged(path)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_input(field: &str, hex_char: char) -> InputFile {
        let hex = std::iter::repeat_n(hex_char, 64).collect::<String>();
        InputFile {
            input_id: field.to_owned(),
            digest: format!("sha256:{hex}"),
            media_type: "image/png".to_owned(),
            length: 42,
            order: 0,
        }
    }

    #[test]
    fn refuses_raw_path_and_unstaged_digest_and_accepts_staged_input() {
        let entry = json!({
            "name": "upscale",
            "request": {
                "fields": [
                    {"name": "image", "type": {"asset": "image"}},
                    {"name": "scale", "type": "int", "wire": "optional"}
                ]
            }
        });
        let staged = vec![sample_input("image", 'a')];

        // Raw worker path refused.
        let mut raw_payload = json!({"image": "/etc/passwd"});
        let err = validate_and_strip_request(&entry, &mut raw_payload, &[]).unwrap_err();
        assert_eq!(err.code, "input_not_staged");
        assert!(err.message.contains("image names no file sent with this run"));

        // Unstaged sha256 digest refused even when another input is staged.
        let other_digest = format!("sha256:{}", "b".repeat(64));
        let mut unstaged_digest = json!({"image": other_digest});
        let err = validate_and_strip_request(&entry, &mut unstaged_digest, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");

        // Inline object smuggled into an Asset field refused.
        let mut obj_payload = json!({"image": {"path": "/etc/passwd"}});
        let err = validate_and_strip_request(&entry, &mut obj_payload, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");

        // Staged digest accepted, and undeclared hidden_states_path dropped with warning list.
        let mut ok_payload = json!({
            "image": staged[0].digest,
            "hidden_states_path": "/etc/passwd",
            "lora_mode": "bake"
        });
        let ignored = validate_and_strip_request(&entry, &mut ok_payload, &staged).unwrap();
        assert_eq!(ignored, vec!["hidden_states_path".to_owned()]);
        assert!(ok_payload.get("hidden_states_path").is_none());
        assert_eq!(ok_payload["lora_mode"], json!("bake"));
        assert_eq!(ok_payload["image"], json!(staged[0].digest));
    }

    #[test]
    fn validates_prompt_references_media_and_pickup_recursively() {
        let entry = json!({
            "name": "generate",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}},
                    {"name": "pickup", "type": {"union": ["null", {"pickup": {"fields": [
                        {"name": "take", "type": {"media": "video", "fields": [
                            {"name": "latents", "type": {"union": ["null", {"asset": "latents"}]}}
                        ]}},
                        {"name": "out_frame", "type": "int"}
                    ]}}]}},
                    {"name": "dataset", "type": {"union": ["null", {"input": "tree"}]}}
                ]
            }
        });
        let img = sample_input("prompt.references.0.file", 'a');
        let vid = sample_input("pickup.take.file", 'b');
        let lat = sample_input("pickup.take.latents", 'c');
        let tree = sample_input("dataset", 'd');
        let staged = vec![img.clone(), vid.clone(), lat.clone(), tree.clone()];

        let mut ok = json!({
            "prompt": {
                "text": "hello <hero>",
                "references": [{"key": "hero", "type": "image", "file": img.digest}]
            },
            "pickup": {
                "take": {"type": "video", "file": vid.digest, "latents": lat.digest},
                "out_frame": 12
            },
            "dataset": tree.digest
        });
        let ignored = validate_and_strip_request(&entry, &mut ok, &staged).unwrap();
        assert!(ignored.is_empty());

        // Raw path inside pickup.take.latents refused.
        let mut bad_pickup = ok.clone();
        bad_pickup["pickup"]["take"]["latents"] = json!("/tmp/secret.safetensors");
        let err = validate_and_strip_request(&entry, &mut bad_pickup, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");
        assert!(err.message.contains("pickup.take.latents"));

        // Raw path inside prompt.references[0].file refused.
        let mut bad_prompt = ok.clone();
        bad_prompt["prompt"]["references"][0]["file"] = json!("/etc/passwd");
        let err = validate_and_strip_request(&entry, &mut bad_prompt, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");
        assert!(err.message.contains("prompt.references.0.file"));

        // Raw path inside tree refused.
        let mut bad_tree = ok.clone();
        bad_tree["dataset"] = json!("/etc");
        let err = validate_and_strip_request(&entry, &mut bad_tree, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");
        assert!(err.message.contains("dataset"));
    }

    #[test]
    fn refuses_orbit_missing_subject_image_at_admission_before_weight_load() {
        let orbit_iface = api::builtins::find_by_application("orbit:app")
            .expect("orbit builtin")
            .interface_value();
        let entry = api::interface::entrypoint(&orbit_iface, "orbit").expect("orbit entrypoint");
        for bad in [
            json!({}),
            json!({"instructions": "smooth 360 degree turn"}),
            json!({"instructions": {"text": "smooth 360 degree turn", "references": []}}),
            json!({"instructions": {"text": "text only", "references": [{"type": "text", "key": "note"}]}}),
        ] {
            let err = validate_request_inputs(entry, &bad, &[]).unwrap_err();
            assert_eq!(err.code, "invalid_request", "payload={bad}");
            assert!(err.message.contains("requires at least 1 image reference"), "{}", err.message);
            assert_eq!(validate_and_strip_request(entry, &mut bad.clone(), &[]).unwrap_err().code, "invalid_request");
        }
        let img = sample_input("instructions.references.0.file", 'e');
        let mut valid = json!({"instructions": {"text": "Turn <hero>", "references": [{"key": "hero", "type": "image", "file": img.digest}]}});
        validate_request_inputs(entry, &valid, std::slice::from_ref(&img)).unwrap();
        assert!(validate_and_strip_request(entry, &mut valid, &[img]).unwrap().is_empty());
    }
}
