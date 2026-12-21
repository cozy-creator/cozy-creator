//! Request-input allowlist enforcement, retired-field refusal, alias folding, and undeclared-field
//! stripping at engine admission (`cr-359`, `N6`).
//!
//! Refuses any retired input field declared by the callable/package interface (or built-in catalog)
//! loudly with `option_retired` and an actionable remedy instead of silently dropping it. Folds
//! declared field aliases (e.g. H3 `duration` -> `duration_s`) before validation and stripping.
//! Checks every file-typed position declared by a callable's interface (`Asset`, `Media`,
//! `Prompt` references, `Pickup`, `Tree`, recursively through `Struct`, `List`, `Map`, `Union`)
//! against the run's staged `inputs` (`RunSpec.inputs`). Any non-empty value that does not name a
//! staged input by field key or `sha256:` digest is refused with `input_not_staged` before any
//! executor sees the run. Remaining undeclared fields are dropped with an `unknown_field` warning.

use std::collections::BTreeSet;

use api::interface::{Field, Struct, Type};
use executor_api::{INPUT_NOT_STAGED_CODE, parse_sha256_digest};
use serde_json::{Map, Value};

use crate::{journal::InputFile, objects::Refused};

/// Refusal code emitted when a caller sends a retired request field (matching `calcifer::runs::bind`).
pub(super) const OPTION_RETIRED_CODE: &str = "option_retired";

/// Top-level request fields accepted across callables beside their declared interface
/// (matching `calcifer::runs::bind`). None of these can open a file path.
const SYSTEM_FIELDS: &[&str] = &["lora_mode", "edit_frame"];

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

fn parse_request_schema(entry: &Value) -> Result<Option<Struct>, Refused> {
    let invalid = |message: String| Refused { code: "package_interface_invalid", message, locked: None };
    let entry = api::interface::normalized_function(entry).map_err(invalid)?;
    let Some(req) = entry.get("request").filter(|r| r.get("fields").is_some()) else {
        return Ok(None);
    };
    serde_json::from_value(req.clone()).map(Some).map_err(|e| invalid(e.to_string()))
}

fn lookup_retired_field(doc: &Value, key: &str) -> Option<String> {
    let map = doc.get("retired_fields")?.as_object()?;
    let val = map.get(key).or_else(|| map.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v))?;
    val.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned)
}

fn check_retired_fields(
    interface: Option<&Value>,
    entry: &Value,
    package: Option<&str>,
    declared_fields: &[Field],
    obj: &Map<String, Value>,
) -> Result<(), Refused> {
    let ep_name = api::interface::name(entry).unwrap_or_default().trim();
    let iface_pkg = interface.and_then(|doc| doc.get("package").and_then(Value::as_str)).map(str::trim).filter(|s| !s.is_empty());
    let primary_pkg = package.map(str::trim).filter(|s| !s.is_empty()).or(iface_pkg);
    let target_for = |pkg: Option<&str>| match (pkg, ep_name) {
        (Some(p), ep) if !ep.is_empty() => Some(format!("{p}/{ep}")),
        (Some(p), _) => Some(p.to_owned()),
        (None, ep) if !ep.is_empty() => Some(ep.to_owned()),
        _ => None,
    };
    let primary_target = target_for(primary_pkg);
    let iface_target = (iface_pkg != primary_pkg).then(|| target_for(iface_pkg)).flatten();

    for key in obj.keys() {
        if declared_fields.iter().any(|f| f.name == *key) {
            continue;
        }
        let lower = key.to_ascii_lowercase();
        let reason = lookup_retired_field(entry, key)
            .or_else(|| interface.and_then(|doc| lookup_retired_field(doc, key)))
            .or_else(|| primary_target.as_deref().and_then(|t| api::builtins::retired_field_reason(t, &lower)))
            .or_else(|| iface_target.as_deref().and_then(|t| api::builtins::retired_field_reason(t, &lower)))
            .or_else(|| primary_pkg.and_then(|p| api::calcifer::tool::retired_option_reason(p, &lower)))
            .or_else(|| iface_pkg.filter(|p| Some(*p) != primary_pkg).and_then(|p| api::calcifer::tool::retired_option_reason(p, &lower)))
            .or_else(|| api::calcifer::tool::retired_option_reason("", &lower));
        if let Some(reason) = reason {
            let remedy = api::calcifer::tool::retired_option_remedy(&lower);
            let detail = if reason.contains(remedy) { reason } else { format!("{reason} {remedy}") };
            let message = match primary_target.as_deref() {
                Some(t) => format!("{t}: {detail}"),
                None => detail,
            };
            return Err(Refused { code: OPTION_RETIRED_CODE, message, locked: None });
        }
    }
    Ok(())
}

fn fold_field_key(schema: &Struct, key: &str) -> Result<Option<String>, Refused> {
    if schema.fields.iter().any(|f| f.name == key) {
        return Ok(None);
    }
    let by_name: Vec<&str> = schema.fields.iter().filter(|f| f.name.eq_ignore_ascii_case(key)).map(|f| f.name.as_str()).collect();
    let matches = if !by_name.is_empty() {
        by_name
    } else {
        schema.fields.iter().filter(|f| f.aliases().any(|a| a.eq_ignore_ascii_case(key))).map(|f| f.name.as_str()).collect()
    };
    match matches.as_slice() {
        [] => Ok(None),
        [one] => Ok(Some((*one).to_owned())),
        _ => Err(Refused { code: "invalid_request", message: format!("{key:?} folds onto more than one declared field"), locked: None }),
    }
}

fn fold_request_aliases(schema: &Struct, obj: &mut Map<String, Value>) -> Result<(), Refused> {
    let renames: Vec<(String, String)> = obj
        .keys()
        .filter_map(|key| match fold_field_key(schema, key) {
            Ok(Some(canonical)) => Some(Ok((key.clone(), canonical))),
            Ok(None) => None,
            Err(err) => Some(Err(err)),
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (old_key, canonical) in renames {
        if let Some(val) = obj.remove(&old_key) {
            obj.entry(canonical).or_insert(val);
        }
    }
    Ok(())
}

/// Validate retired fields, declared aliases, and all file-typed fields in `input` against
/// `entry`'s declared interface (and optional package-level `interface` / `package` name) without
/// mutating `input` (used synchronously in `Runs::draft` / `Runs::admit`).
pub(super) fn validate_request_inputs_with_interface(
    interface: Option<&Value>,
    entry: &Value,
    package: Option<&str>,
    input: &Value,
    inputs: &[InputFile],
) -> Result<(), Refused> {
    let Some(obj) = input.as_object() else {
        return Ok(());
    };
    let schema = parse_request_schema(entry)?;
    let declared = schema.as_ref().map_or(&[][..], |s| s.fields.as_slice());
    check_retired_fields(interface, entry, package, declared, obj)?;
    let Some(schema) = schema else {
        return Ok(());
    };
    let mut folded = obj.clone();
    fold_request_aliases(&schema, &mut folded)?;
    let staged = build_staged_set(inputs);
    let mut ignored = Vec::new();
    for field in &schema.fields {
        if let Some(val) = folded.get_mut(&field.name) {
            check_value(&field.ty, val, &field.name, &staged, false, &mut ignored)?;
        } else if let Type::Prompt(spec) = field.ty.plain() {
            check_prompt_min_references(spec, None, &field.name)?;
        }
    }
    Ok(())
}

/// Validate all file-typed fields in `input` against `entry`'s declared interface and `inputs`
/// without mutating `input`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn validate_request_inputs(
    entry: &Value,
    input: &Value,
    inputs: &[InputFile],
) -> Result<(), Refused> {
    validate_request_inputs_with_interface(None, entry, None, input, inputs)
}

/// Refuse retired fields loudly (`option_retired`), fold declared field aliases onto their
/// canonical names, validate all file-typed fields in `input` against `entry`'s declared interface
/// and `inputs`, and strip remaining undeclared fields from `input` for warning output.
pub(super) fn validate_and_strip_request_with_interface(
    interface: Option<&Value>,
    entry: &Value,
    package: Option<&str>,
    input: &mut Value,
    inputs: &[InputFile],
) -> Result<Vec<String>, Refused> {
    let Some(obj) = input.as_object_mut() else {
        return Ok(Vec::new());
    };
    let schema = parse_request_schema(entry)?;
    let declared = schema.as_ref().map_or(&[][..], |s| s.fields.as_slice());
    check_retired_fields(interface, entry, package, declared, obj)?;
    let Some(schema) = schema else {
        return Ok(Vec::new());
    };
    fold_request_aliases(&schema, obj)?;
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

/// Validate all file-typed fields in `input` against `entry`'s declared interface and `inputs`,
/// and strip any undeclared fields from `input`, returning their dotted paths for warning output.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn validate_and_strip_request(
    entry: &Value,
    input: &mut Value,
    inputs: &[InputFile],
) -> Result<Vec<String>, Refused> {
    validate_and_strip_request_with_interface(None, entry, None, input, inputs)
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
            json!({"prompt": "smooth 360 degree turn"}),
            json!({"prompt": {"text": "smooth 360 degree turn", "references": []}}),
            json!({"prompt": {"text": "text only", "references": [{"type": "text", "key": "note"}]}}),
        ] {
            let err = validate_request_inputs(entry, &bad, &[]).unwrap_err();
            assert_eq!(err.code, "invalid_request", "payload={bad}");
            assert!(err.message.contains("requires at least 1 image reference"), "{}", err.message);
            assert_eq!(validate_and_strip_request(entry, &mut bad.clone(), &[]).unwrap_err().code, "invalid_request");
        }
        let img = sample_input("prompt.references.0.file", 'e');
        let mut valid = json!({"prompt": {"text": "Turn <hero>", "references": [{"key": "hero", "type": "image", "file": img.digest}]}});
        validate_request_inputs(entry, &valid, std::slice::from_ref(&img)).unwrap();
        assert!(validate_and_strip_request(entry, &mut valid, &[img]).unwrap().is_empty());
    }

    #[test]
    fn queued_kandinsky_must_never_drop_old_guidance() {
        let iface = api::builtins::find("kandinsky-6").unwrap().interface_value();
        let entry = api::interface::entrypoint(&iface, "generate").unwrap();
        let check = |p: &mut Value| validate_and_strip_request_with_interface(Some(&iface), entry, None, p, &[]);
        let mut old = json!({"guidance_scale": 4.0});
        assert_eq!(check(&mut old).unwrap_err().code, OPTION_RETIRED_CODE);
        assert_eq!(old["guidance_scale"], 4.0);
        let mut new = json!({"guidance": 4.0});
        assert!(check(&mut new).unwrap().is_empty());
        assert_eq!(new["guidance"], 4.0);
    }

    #[test]
    fn refuses_retired_instructions_and_h3_multi_beat_fields_loudly_at_engine_admission() {
        // 1. Qwen-Image 2: `instructions` and `keep_unchanged` refuse loudly with `option_retired`.
        let qwen_iface = api::builtins::find("qwen-image-2").expect("qwen-image-2").interface_value();
        let qwen_entry = api::interface::entrypoint(&qwen_iface, "generate").expect("qwen generate");
        for mut payload in [
            json!({"instructions": "red lighthouse on rocky coast"}),
            json!({"prompt": "lighthouse", "keep_unchanged": true}),
        ] {
            let e_draft = validate_request_inputs_with_interface(Some(&qwen_iface), qwen_entry, Some("_/qwen-image-2"), &payload, &[]).unwrap_err();
            let e_prep = validate_and_strip_request_with_interface(Some(&qwen_iface), qwen_entry, Some("_/qwen-image-2"), &mut payload, &[]).unwrap_err();
            assert_eq!((e_draft.code, e_prep.code), (OPTION_RETIRED_CODE, OPTION_RETIRED_CODE));
            assert!(e_prep.message.contains("prompt"), "{}", e_prep.message);
        }

        // 2. MiniMax-H3: `instructions`, `summary`, `beats`, `soundscape`, `music`, `face_identity`.
        let h3_iface = api::builtins::find("minimax-h3").expect("minimax-h3").interface_value();
        for ep in ["generate", "edit"] {
            let h3_entry = api::interface::entrypoint(&h3_iface, ep).expect("h3 ep");
            for (k, v) in [
                ("instructions", json!("ocean waves")),
                ("summary", json!({"text": "ocean waves"})),
                ("beats", json!([{"duration": 5, "description": "waves"}])),
                ("soundscape", json!("surf")),
                ("music", json!("ambient")),
                ("face_identity", json!({"mode": "strict"})),
            ] {
                let mut payload = json!({ k: v });
                let e_draft = validate_request_inputs_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &payload, &[]).unwrap_err();
                let e_prep = validate_and_strip_request_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &mut payload, &[]).unwrap_err();
                assert_eq!((e_draft.code, e_prep.code), (OPTION_RETIRED_CODE, OPTION_RETIRED_CODE), "key={k} ep={ep}");
                if matches!(k, "summary" | "beats" | "soundscape" | "music") {
                    assert!(e_prep.message.contains("prompt") && e_prep.message.contains("duration_s"), "{}", e_prep.message);
                }
            }
        }

        // 3. Package-level `retired_fields` on a custom manifest also refuses loudly.
        let custom_iface = json!({
            "format": "cozy.package/1", "package": "acme/demo",
            "retired_fields": { "legacy_prompt": "The `legacy_prompt` field was retired; pass `prompt`." },
            "functions": [{ "name": "run", "request": { "fields": [{ "name": "prompt", "type": "str" }] } }]
        });
        let custom_entry = api::interface::entrypoint(&custom_iface, "run").expect("custom run");
        let err = validate_and_strip_request_with_interface(Some(&custom_iface), custom_entry, Some("acme/demo"), &mut json!({"legacy_prompt": "hi"}), &[]).unwrap_err();
        assert_eq!(err.code, OPTION_RETIRED_CODE);
        assert!(err.message.contains("legacy_prompt"), "{}", err.message);
    }

    #[test]
    fn folds_declared_aliases_like_h3_duration_at_engine_admission_without_warning() {
        let h3_iface = api::builtins::find("minimax-h3").expect("minimax-h3").interface_value();
        let h3_entry = api::interface::entrypoint(&h3_iface, "generate").expect("h3 generate");

        let mut payload = json!({"prompt": "ocean waves at dusk", "duration": 10.0, "bogus_extra": 123});
        validate_request_inputs_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &payload, &[]).expect("draft ok");
        let ignored = validate_and_strip_request_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &mut payload, &[]).expect("prepare ok");
        assert_eq!(ignored, vec!["bogus_extra".to_owned()]);
        assert_eq!(payload["duration_s"], json!(10.0));
        assert!(payload.get("duration").is_none() && payload.get("bogus_extra").is_none());

        // Exact canonical spelling wins when both `duration_s` and `duration` are sent.
        let mut both = json!({"prompt": "ocean waves", "duration_s": 12.0, "duration": 6.0});
        assert!(validate_and_strip_request_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &mut both, &[]).expect("both ok").is_empty());
        assert_eq!(both["duration_s"], json!(12.0));
        assert!(both.get("duration").is_none());
    }
}
