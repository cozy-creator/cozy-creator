//! Request-input allowlist enforcement, retired-field refusal, alias folding, and fail-fast
//! undeclared-field rejection at engine admission (`cr-359`, `N6`, `Owner decision 2026-12-22 /
//! cr-455 / cl-1453`).
//!
//! Refuses any retired input field declared by the callable/package interface (or built-in catalog)
//! loudly with `option_retired` and an actionable remedy instead of silently dropping it. Folds
//! declared field aliases (e.g. H3 `duration` -> `duration_s`) before validation. Rejects any
//! remaining undeclared top-level or nested field with `invalid_request` before weights are
//! downloaded or GPU capacity is reserved. Checks every file-typed position declared by a
//! callable's interface (`Asset`, `Media`, `Prompt` references, `Pickup`, `Tree`, recursively
//! through `Struct`, `List`, `Map`, `Union`) against the run's staged `inputs` (`RunSpec.inputs`).
//! Any non-empty value that does not name a staged input by field key or `sha256:` digest is
//! refused with `input_not_staged` before any executor sees the run.

use std::collections::BTreeSet;

use api::interface::{Field, Struct, Type};
use executor_api::{INPUT_NOT_STAGED_CODE, parse_sha256_digest};
use serde_json::{Map, Value};

use crate::{journal::InputFile, objects::Refused};

/// Refusal code emitted when a caller sends a retired request field (matching `calcifer::runs::bind`).
pub(super) const OPTION_RETIRED_CODE: &str = "option_retired";

/// Top-level host/runtime envelope fields accepted across callables beside their declared
/// interface (matching `calcifer::runs::bind`). None of these can open a file path.
const SYSTEM_FIELDS: &[&str] = api::calcifer::tool::RUNTIME_ENVELOPE_FIELDS;

/// Standard metadata keys permitted inside a `Type::Media` wire object beside its declared `extras`.
const MEDIA_OBJECT_KEYS: &[&str] = &["type", "file", "description", "metadata"];

/// Standard keys permitted inside a `Type::Prompt` object.
const PROMPT_OBJECT_KEYS: &[&str] = &["text", "references"];

/// Standard keys permitted inside a `Type::Prompt` reference item object (matching
/// `cozy-plugin-spec::PromptInput` and `calcifer::runs::bind`).
const PROMPT_REF_KEYS: &[&str] = &[
    "key",
    "name",
    "id",
    "label",
    "type",
    "kind",
    "file",
    "image",
    "media",
    "asset",
    "ref",
    "description",
    "role",
    "box",
    "asset_type",
    "use_audio",
    "voice_owner",
    "began_s",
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

fn format_target(interface: Option<&Value>, entry: &Value, package: Option<&str>) -> Option<String> {
    let ep_name = api::interface::name(entry).unwrap_or_default().trim();
    let iface_pkg = interface
        .and_then(|doc| doc.get("package").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let primary_pkg = package.map(str::trim).filter(|s| !s.is_empty()).or(iface_pkg);
    match (primary_pkg, ep_name) {
        (Some(p), ep) if !ep.is_empty() => Some(format!("{p}/{ep}")),
        (Some(p), _) => Some(p.to_owned()),
        (None, ep) if !ep.is_empty() => Some(ep.to_owned()),
        _ => None,
    }
}

fn refuse_unknown_top_level(
    target: Option<&str>,
    entry: &Value,
    schema: &Struct,
    unknown: &[String],
) -> Refused {
    let single_image = api::calcifer::tool::is_single_image_result_json(entry);
    let label = target.unwrap_or("this operation");
    let mut parts = Vec::new();
    let mut other = Vec::new();
    for name in unknown {
        if single_image && matches!(name.as_str(), "num_images" | "batch_size") {
            parts.push(format!(
                "unexpected field `{name}`: {label} outputs a single image and does not accept `{name}` (invoke the operation once per image instead)"
            ));
        } else {
            other.push(name.as_str());
        }
    }
    if !other.is_empty() {
        let valid: Vec<&str> = schema.fields.iter().map(|f| f.name.as_str()).collect();
        let unexpected = if other.len() == 1 {
            format!("unexpected field `{}`", other[0])
        } else {
            format!(
                "unexpected fields: {}",
                other
                    .iter()
                    .map(|k| format!("`{k}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let suffix = if valid.is_empty() {
            format!(" ({label} accepts no request fields)")
        } else {
            format!(" (valid fields: {})", valid.join(", "))
        };
        parts.push(format!("{unexpected}{suffix}"));
    }
    let message = match target {
        Some(t) => format!("{t}: {}", parts.join("; ")),
        None => parts.join("; "),
    };
    Refused {
        code: "invalid_request",
        message,
        locked: None,
    }
}

fn refuse_unknown_nested(path: &str, key: &str, valid: &[&str]) -> Refused {
    let message = if valid.is_empty() {
        format!("{path}.{key}: unexpected field")
    } else {
        format!("{path}.{key}: unexpected field (valid fields: {})", valid.join(", "))
    };
    Refused {
        code: "invalid_request",
        message,
        locked: None,
    }
}

fn validate_envelope_fields(schema: &Struct, obj: &Map<String, Value>) -> Result<(), Refused> {
    let invalid = |message: String| Refused {
        code: "invalid_request",
        message,
        locked: None,
    };
    for (name, value) in obj {
        if schema.fields.iter().any(|f| f.name == *name) {
            continue;
        }
        match name.as_str() {
            "lora_mode" => {
                api::calcifer::tool::validate_lora_mode_value(value).map_err(invalid)?;
            }
            "profile" => {
                api::calcifer::tool::validate_profile_value(value).map_err(invalid)?;
            }
            "attention_backend" | "attention_kernel" => {
                api::calcifer::tool::validate_attention_backend_value(name, value)
                    .map_err(invalid)?;
            }
            "edit_frame" => {
                if !value.is_null() {
                    let Some(frame) = value.as_object() else {
                        return Err(invalid(
                            "`edit_frame` must be an object with numeric `x`, `y`, `w`, and `h` fields.".to_owned(),
                        ));
                    };
                    let mut unexpected: Vec<&str> = frame
                        .keys()
                        .map(String::as_str)
                        .filter(|k| !matches!(*k, "x" | "y" | "w" | "h"))
                        .collect();
                    unexpected.sort_unstable();
                    if !unexpected.is_empty() {
                        return Err(invalid(format!(
                            "`edit_frame` has unexpected field(s) {} (valid fields: x, y, w, h).",
                            unexpected.join(", ")
                        )));
                    }
                    for key in ["x", "y", "w", "h"] {
                        if !frame
                            .get(key)
                            .and_then(Value::as_f64)
                            .is_some_and(f64::is_finite)
                        {
                            return Err(invalid(format!(
                                "`edit_frame.{key}` must be a finite number."
                            )));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_request_obj(
    interface: Option<&Value>,
    entry: &Value,
    package: Option<&str>,
    obj: &mut Map<String, Value>,
    inputs: &[InputFile],
) -> Result<(), Refused> {
    let schema = parse_request_schema(entry)?;
    let declared = schema.as_ref().map_or(&[][..], |s| s.fields.as_slice());
    check_retired_fields(interface, entry, package, declared, obj)?;
    let Some(schema) = schema else {
        return Ok(());
    };
    fold_request_aliases(&schema, obj)?;
    if !schema.open {
        let mut unknown: Vec<String> = obj
            .keys()
            .filter(|name| {
                !schema.fields.iter().any(|f| f.name == **name)
                    && !SYSTEM_FIELDS.contains(&name.as_str())
            })
            .cloned()
            .collect();
        if !unknown.is_empty() {
            unknown.sort();
            let target = format_target(interface, entry, package);
            return Err(refuse_unknown_top_level(
                target.as_deref(),
                entry,
                &schema,
                &unknown,
            ));
        }
    }
    validate_envelope_fields(&schema, obj)?;
    let content = |file: &str| {
        let file = file.trim();
        inputs.iter().find(|input| input.input_id.trim() == file).map_or_else(|| file.to_owned(), |input| input.digest.trim().to_owned())
    };
    needs::labels::settle(&schema, obj, &content);
    let staged = build_staged_set(inputs);
    for field in &schema.fields {
        if let Some(val) = obj.get_mut(&field.name) {
            check_value(&field.ty, val, &field.name, &staged)?;
        } else if let Type::Prompt(spec) = field.ty.plain() {
            check_prompt_min_references(spec, None, &field.name)?;
        }
    }
    Ok(())
}

/// Validate retired fields, declared aliases, strict schema allowlists, and all file-typed fields
/// in `input` against `entry`'s declared interface (and optional package-level `interface` /
/// `package` name) without mutating `input` (used synchronously in `Runs::draft` / `Runs::admit`).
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
    let mut working = obj.clone();
    validate_request_obj(interface, entry, package, &mut working, inputs)
}

/// Validate all fields and file-typed inputs against `entry`'s declared interface and `inputs`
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
/// canonical names, fail fast on any undeclared top-level or nested field (`invalid_request`),
/// and validate all file-typed fields in `input` against `entry`'s declared interface and `inputs`.
pub(super) fn validate_and_normalize_request_with_interface(
    interface: Option<&Value>,
    entry: &Value,
    package: Option<&str>,
    input: &mut Value,
    inputs: &[InputFile],
) -> Result<(), Refused> {
    let Some(obj) = input.as_object_mut() else {
        return Ok(());
    };
    validate_request_obj(interface, entry, package, obj, inputs)
}

/// Validate and normalize `input` against `entry`'s declared interface and `inputs`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn validate_and_normalize_request(
    entry: &Value,
    input: &mut Value,
    inputs: &[InputFile],
) -> Result<(), Refused> {
    validate_and_normalize_request_with_interface(None, entry, None, input, inputs)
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
        (Type::Model | Type::Json | Type::Unknown, _) => true,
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
                let mut valid: Vec<&str> = MEDIA_OBJECT_KEYS.to_vec();
                for field in &extras.fields {
                    if !valid.contains(&field.name.as_str()) {
                        valid.push(field.name.as_str());
                    }
                }
                let mut unknown: Vec<&str> = obj
                    .keys()
                    .map(String::as_str)
                    .filter(|k| !valid.contains(k))
                    .collect();
                unknown.sort_unstable();
                if let Some(first) = unknown.first() {
                    return Err(refuse_unknown_nested(path, first, &valid));
                }
                match obj.get("file") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(s)) => check_staged_string(s, &format!("{path}.file"), staged)?,
                    Some(_) => return Err(not_staged(&format!("{path}.file"))),
                }
                for field in &extras.fields {
                    if let Some(v) = obj.get_mut(&field.name) {
                        check_value(&field.ty, v, &format!("{path}.{}", field.name), staged)?;
                    }
                }
                Ok(())
            }
            _ => Err(not_staged(path)),
        },
        Type::Prompt(spec) => match value {
            Value::String(_) => check_prompt_min_references(spec, Some(value), path),
            Value::Object(obj) => {
                let mut unknown: Vec<&str> = obj
                    .keys()
                    .map(String::as_str)
                    .filter(|k| !PROMPT_OBJECT_KEYS.contains(k))
                    .collect();
                unknown.sort_unstable();
                if let Some(first) = unknown.first() {
                    return Err(refuse_unknown_nested(path, first, PROMPT_OBJECT_KEYS));
                }
                if let Some(refs_val) = obj.get_mut("references") {
                    check_prompt_references(refs_val, &format!("{path}.references"), staged)?;
                }
                check_prompt_min_references(spec, Some(value), path)
            }
            _ => check_prompt_min_references(spec, Some(value), path),
        },
        Type::Str => {
            // Calcifer may pass a structured prompt object `{text, references}` into a `Type::Str`
            // field (cl-944). Still enforce staged references and prompt keys if present.
            if let Value::Object(obj) = value {
                let mut unknown: Vec<&str> = obj
                    .keys()
                    .map(String::as_str)
                    .filter(|k| !PROMPT_OBJECT_KEYS.contains(k))
                    .collect();
                unknown.sort_unstable();
                if let Some(first) = unknown.first() {
                    return Err(refuse_unknown_nested(path, first, PROMPT_OBJECT_KEYS));
                }
                if let Some(refs_val) = obj.get_mut("references") {
                    check_prompt_references(refs_val, &format!("{path}.references"), staged)?;
                }
            }
            Ok(())
        }
        Type::Struct(members) | Type::Pickup(members) => {
            let Value::Object(obj) = value else {
                return Ok(());
            };
            let mut valid: Vec<&str> = members.fields.iter().map(|f| f.name.as_str()).collect();
            if let Some(tag) = members.tag_field.as_deref() {
                if !valid.contains(&tag) {
                    valid.push(tag);
                }
            }
            let mut unknown: Vec<&str> = obj
                .keys()
                .map(String::as_str)
                .filter(|k| !valid.contains(k))
                .collect();
            unknown.sort_unstable();
            if let Some(first) = unknown.first() {
                return Err(refuse_unknown_nested(path, first, &valid));
            }
            for field in &members.fields {
                if let Some(v) = obj.get_mut(&field.name) {
                    check_value(&field.ty, v, &format!("{path}.{}", field.name), staged)?;
                }
            }
            Ok(())
        }
        Type::List(item_ty) => {
            let Value::Array(items) = value else {
                return Ok(());
            };
            for (idx, item) in items.iter_mut().enumerate() {
                check_value(item_ty, item, &format!("{path}.{idx}"), staged)?;
            }
            Ok(())
        }
        Type::Map(val_ty) => {
            let Value::Object(map) = value else {
                return Ok(());
            };
            for (k, v) in map.iter_mut() {
                check_value(val_ty, v, &format!("{path}.{k}"), staged)?;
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
                        return check_value(branch, value, path, staged);
                    }
                }
            }
            let non_file_branches: Vec<&Type> = branches
                .iter()
                .filter(|b| !holds_file(b) && non_file_branch_matches(b, value))
                .collect();
            if !non_file_branches.is_empty() {
                let mut first_err = None;
                for branch in non_file_branches {
                    let mut trial = value.clone();
                    match check_value(branch, &mut trial, path, staged) {
                        Ok(()) => {
                            *value = trial;
                            return Ok(());
                        }
                        Err(err) => {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                return Ok(());
            }
            let file_branches: Vec<&Type> = branches.iter().filter(|b| holds_file(b)).collect();
            if file_branches.is_empty() {
                return Ok(());
            }
            if file_branches.len() == 1 {
                return check_value(file_branches[0], value, path, staged);
            }
            let mut first_err = None;
            for branch in file_branches {
                let mut trial = value.clone();
                match check_value(branch, &mut trial, path, staged) {
                    Ok(()) => {
                        *value = trial;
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
        | Type::Json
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
) -> Result<(), Refused> {
    match refs_val {
        Value::Null => Ok(()),
        Value::Array(arr) => {
            for (i, item) in arr.iter_mut().enumerate() {
                check_prompt_ref_item(item, &format!("{path}.{i}"), staged)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, item) in map.iter_mut() {
                check_prompt_ref_item(item, &format!("{path}.{k}"), staged)?;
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
            let mut unknown: Vec<&str> = obj
                .keys()
                .map(String::as_str)
                .filter(|k| !PROMPT_REF_KEYS.contains(k))
                .collect();
            unknown.sort_unstable();
            if let Some(first) = unknown.first() {
                return Err(refuse_unknown_nested(path, first, PROMPT_REF_KEYS));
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
        let err = validate_and_normalize_request(&entry, &mut raw_payload, &[]).unwrap_err();
        assert_eq!(err.code, "input_not_staged");
        assert!(err.message.contains("image names no file sent with this run"));

        // Unstaged sha256 digest refused even when another input is staged.
        let other_digest = format!("sha256:{}", "b".repeat(64));
        let mut unstaged_digest = json!({"image": other_digest});
        let err = validate_and_normalize_request(&entry, &mut unstaged_digest, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");

        // Inline object smuggled into an Asset field refused.
        let mut obj_payload = json!({"image": {"path": "/etc/passwd"}});
        let err = validate_and_normalize_request(&entry, &mut obj_payload, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");

        // Owner decision (2026-12-22) / cr-455 / cl-1453: undeclared field `hidden_states_path`
        // fails fast with `invalid_request` instead of being silently dropped with a warning.
        let mut bad_unknown = json!({
            "image": staged[0].digest,
            "hidden_states_path": "/etc/passwd",
            "lora_mode": "bake"
        });
        let err = validate_request_inputs(&entry, &bad_unknown, &staged).unwrap_err();
        assert_eq!(err.code, "invalid_request");
        assert!(err.message.contains("hidden_states_path"), "{}", err.message);
        let err_norm = validate_and_normalize_request(&entry, &mut bad_unknown, &staged).unwrap_err();
        assert_eq!(err_norm.code, "invalid_request");

        // Staged digest and valid runtime envelope fields (`lora_mode`, `profile`) pass cleanly.
        let mut ok_payload = json!({
            "image": staged[0].digest,
            "lora_mode": "bake",
            "profile": "fast"
        });
        validate_and_normalize_request(&entry, &mut ok_payload, &staged).unwrap();
        assert_eq!(ok_payload["lora_mode"], json!("bake"));
        assert_eq!(ok_payload["profile"], json!("fast"));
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
        validate_and_normalize_request(&entry, &mut ok, &staged).unwrap();

        // Raw path inside pickup.take.latents refused.
        let mut bad_pickup = ok.clone();
        bad_pickup["pickup"]["take"]["latents"] = json!("/tmp/secret.safetensors");
        let err = validate_and_normalize_request(&entry, &mut bad_pickup, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");
        assert!(err.message.contains("pickup.take.latents"));

        // Raw path inside prompt.references[0].file refused.
        let mut bad_prompt = ok.clone();
        bad_prompt["prompt"]["references"][0]["file"] = json!("/etc/passwd");
        let err = validate_and_normalize_request(&entry, &mut bad_prompt, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");
        assert!(err.message.contains("prompt.references.0.file"));

        // Raw path inside tree refused.
        let mut bad_tree = ok.clone();
        bad_tree["dataset"] = json!("/etc");
        let err = validate_and_normalize_request(&entry, &mut bad_tree, &staged).unwrap_err();
        assert_eq!(err.code, "input_not_staged");
        assert!(err.message.contains("dataset"));

        // Nested undeclared key inside pickup / prompt / media fails fast (`cr-455`).
        let mut bad_nested = ok.clone();
        bad_nested["pickup"]["bogus_key"] = json!(true);
        let err = validate_request_inputs(&entry, &bad_nested, &staged).unwrap_err();
        assert_eq!(err.code, "invalid_request");
        assert!(err.message.contains("pickup.bogus_key"), "{}", err.message);
    }

    /// Whoever makes the request: a file that came in twice, here under two inputs' names, is one picture to the model (Paul, 2027-01-01).
    #[test]
    fn a_file_that_came_in_twice_is_one_reference() {
        let klein = api::builtins::find("flux.3-klein").unwrap().interface_value();
        let entry = api::interface::entrypoint(&klein, "image").unwrap();
        let (one, copy, other) = (sample_input("prompt.references.0.file", 'a'), sample_input("prompt.references.1.file", 'a'), sample_input("prompt.references.2.file", 'b'));
        let reference = |key: &str, file: &str| json!({"key": key, "type": "image", "file": file});
        let mut asked = json!({"prompt": {"text": "<hat> on <ana>, as in <ana2>.", "references": [
            reference("ana", &one.digest), reference("ana2", &copy.input_id), reference("hat", &other.digest)
        ]}});
        validate_and_normalize_request(entry, &mut asked, &[one.clone(), copy, other.clone()]).unwrap();
        assert_eq!(asked["prompt"]["text"], "image 2 on image 1, as in image 1.");
        let files: Vec<&str> = asked["prompt"]["references"].as_array().unwrap().iter().map(|one| one["file"].as_str().unwrap()).collect();
        assert_eq!(files, [&one.digest, &other.digest]);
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
            assert_eq!(validate_and_normalize_request(entry, &mut bad.clone(), &[]).unwrap_err().code, "invalid_request");
        }
        let img = sample_input("prompt.references.0.file", 'e');
        let mut valid = json!({"prompt": {"text": "Turn <hero>", "references": [{"key": "hero", "type": "image", "file": img.digest}]}});
        validate_request_inputs(entry, &valid, std::slice::from_ref(&img)).unwrap();
        validate_and_normalize_request(entry, &mut valid, &[img]).unwrap();
    }

    /// A queued video upscale/regenerate request that says `strength` (now `denoise`) is refused, never run with the default.
    #[test]
    fn queued_renoise_must_never_drop_old_strength() {
        for (package, function) in [("minimax-h3", "regenerate_shot"), ("minimax-h3", "upscale")] {
            let iface = api::builtins::find(package).unwrap().interface_value();
            let entry = api::interface::entrypoint(&iface, function).unwrap();
            let check = |p: &mut Value| validate_and_normalize_request_with_interface(Some(&iface), entry, None, p, &[]);
            assert_eq!(check(&mut json!({"strength": 0.5})).unwrap_err().code, OPTION_RETIRED_CODE, "{package}/{function}");
            let mut new = json!({"denoise": 0.5});
            check(&mut new).unwrap();
            assert_eq!(new["denoise"], 0.5, "{package}/{function}");
        }
    }

    #[test]
    fn refuses_retired_instructions_and_h3_multi_beat_fields_loudly_at_engine_admission() {
        // 1. Qwen-Image 2: `instructions`, `keep_unchanged`, and `transparent` refuse loudly with `option_retired`.
        let qwen_iface = api::builtins::find("qwen-image-2").expect("qwen-image-2").interface_value();
        let qwen_entry = api::interface::entrypoint(&qwen_iface, "generate").expect("qwen generate");
        for mut payload in [
            json!({"instructions": "red lighthouse on rocky coast"}),
            json!({"prompt": "lighthouse", "keep_unchanged": true}),
        ] {
            let e_draft = validate_request_inputs_with_interface(Some(&qwen_iface), qwen_entry, Some("_/qwen-image-2"), &payload, &[]).unwrap_err();
            let e_prep = validate_and_normalize_request_with_interface(Some(&qwen_iface), qwen_entry, Some("_/qwen-image-2"), &mut payload, &[]).unwrap_err();
            assert_eq!((e_draft.code, e_prep.code), (OPTION_RETIRED_CODE, OPTION_RETIRED_CODE));
            assert!(e_prep.message.contains("prompt"), "{}", e_prep.message);
        }
        {
            let mut payload = json!({"prompt": "lighthouse", "transparent": true});
            let e_draft = validate_request_inputs_with_interface(Some(&qwen_iface), qwen_entry, Some("_/qwen-image-2"), &payload, &[]).unwrap_err();
            let e_prep = validate_and_normalize_request_with_interface(Some(&qwen_iface), qwen_entry, Some("_/qwen-image-2"), &mut payload, &[]).unwrap_err();
            assert_eq!((e_draft.code, e_prep.code), (OPTION_RETIRED_CODE, OPTION_RETIRED_CODE));
            assert!(e_prep.message.contains("transparent") && e_prep.message.contains("birefnet"), "{}", e_prep.message);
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
                let e_prep = validate_and_normalize_request_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &mut payload, &[]).unwrap_err();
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
        let err = validate_and_normalize_request_with_interface(Some(&custom_iface), custom_entry, Some("acme/demo"), &mut json!({"legacy_prompt": "hi"}), &[]).unwrap_err();
        assert_eq!(err.code, OPTION_RETIRED_CODE);
        assert!(err.message.contains("legacy_prompt"), "{}", err.message);
    }

    #[test]
    fn folds_declared_aliases_and_fails_fast_on_unknown_fields_at_engine_admission() {
        let h3_iface = api::builtins::find("minimax-h3").expect("minimax-h3").interface_value();
        let h3_entry = api::interface::entrypoint(&h3_iface, "generate").expect("h3 generate");

        // Owner decision (2026-12-22) / cr-455 / cl-1453: unknown field `bogus_extra` fails fast
        // synchronously at admission (`draft`) AND in `prepare`, rather than being stripped.
        let mut with_bogus = json!({"prompt": "ocean waves at dusk", "duration": 10.0, "bogus_extra": 123});
        let err_draft = validate_request_inputs_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &with_bogus, &[]).unwrap_err();
        let err_prep = validate_and_normalize_request_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &mut with_bogus, &[]).unwrap_err();
        assert_eq!((err_draft.code, err_prep.code), ("invalid_request", "invalid_request"));
        assert!(err_draft.message.contains("bogus_extra"), "{}", err_draft.message);

        // Declared alias `duration` folds onto `duration_s` cleanly.
        let mut payload = json!({"prompt": "ocean waves at dusk", "duration": 10.0});
        validate_request_inputs_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &payload, &[]).expect("draft ok");
        validate_and_normalize_request_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &mut payload, &[]).expect("prepare ok");
        assert_eq!(payload["duration_s"], json!(10.0));
        assert!(payload.get("duration").is_none());

        // Exact canonical spelling wins when both `duration_s` and `duration` are sent.
        let mut both = json!({"prompt": "ocean waves", "duration_s": 12.0, "duration": 6.0});
        validate_and_normalize_request_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &mut both, &[]).expect("both ok");
        assert_eq!(both["duration_s"], json!(12.0));
        assert!(both.get("duration").is_none());

        // `use_audio` and `voice_owner` on structured prompt references pass Engine admission cleanly (`cr-611`).
        let staged = vec![
            sample_input("img_1", '1'),
            InputFile {
                media_type: "video/mp4".into(),
                ..sample_input("vid_1", '2')
            },
            InputFile {
                media_type: "audio/wav".into(),
                ..sample_input("aud_1", '3')
            },
        ];
        let mut audio_refs = json!({
            "prompt": {
                "text": "<Hero> (S1) speaks in <Clip>.",
                "references": [
                    { "key": "Hero", "type": "image", "file": "img_1" },
                    { "key": "Clip", "type": "video", "file": "vid_1", "use_audio": true },
                    { "key": "Voice", "type": "audio", "file": "aud_1", "voice_owner": "Picture 1" }
                ]
            },
            "hear_source_audio": true,
            "generate_audio": true
        });
        validate_request_inputs_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &audio_refs, &staged)
            .expect("draft with use_audio & voice_owner ok");
        validate_and_normalize_request_with_interface(Some(&h3_iface), h3_entry, Some("_/minimax-h3"), &mut audio_refs, &staged)
            .expect("prepare with use_audio & voice_owner ok");
    }

    #[test]
    fn cl1453_engine_admission_refuses_single_image_num_images_and_batch_size() {
        let klein_iface = api::builtins::find("flux-3-klein").expect("flux-3-klein").interface_value();
        let klein_entry = api::interface::entrypoint(&klein_iface, "generate").expect("klein generate");
        for (k, v) in [
            ("num_images", json!(2)),
            ("num_images", json!(0)),
            ("num_images", Value::Null),
            ("batch_size", json!(2)),
        ] {
            let mut payload = json!({"prompt": "a red fox", k: v});
            let err_draft = validate_request_inputs_with_interface(
                Some(&klein_iface),
                klein_entry,
                Some("_/flux.3-klein"),
                &payload,
                &[],
            )
            .unwrap_err();
            let err_prep = validate_and_normalize_request_with_interface(
                Some(&klein_iface),
                klein_entry,
                Some("_/flux.3-klein"),
                &mut payload,
                &[],
            )
            .unwrap_err();
            assert_eq!((err_draft.code, err_prep.code), ("invalid_request", "invalid_request"));
            assert!(
                err_draft.message.contains("outputs a single image")
                    && err_draft.message.contains(k),
                "{}",
                err_draft.message
            );
        }
    }

    #[test]
    fn open_request_schema_allows_custom_fields_while_closed_rejects_them() {
        let open_entry = json!({
            "name": "run",
            "request": {
                "open": true,
                "fields": [
                    { "name": "prompt", "type": "str", "wire": "optional", "default": "" }
                ]
            }
        });
        let closed_entry = json!({
            "name": "run",
            "request": {
                "open": false,
                "fields": [
                    { "name": "prompt", "type": "str", "wire": "optional", "default": "" }
                ]
            }
        });
        let mut payload = json!({
            "prompt": "studio watch",
            "concept": "minimalist editorial",
            "candidates": 3,
            "nested": { "seed": 42 }
        });

        validate_request_inputs(&open_entry, &payload, &[])
            .expect("open: true must accept undeclared custom JSON fields at admission");
        validate_and_normalize_request_with_interface(
            None,
            &open_entry,
            Some("local/bare-pkg"),
            &mut payload,
            &[],
        )
        .expect("open: true must accept undeclared custom JSON fields in prepare");
        assert_eq!(payload["concept"], "minimalist editorial");
        assert_eq!(payload["candidates"], 3);
        assert_eq!(payload["nested"]["seed"], 42);

        let err_closed = validate_request_inputs(&closed_entry, &payload, &[]).unwrap_err();
        assert_eq!(err_closed.code, "invalid_request");
        assert!(err_closed.message.contains("concept") || err_closed.message.contains("candidates"));
    }
}
