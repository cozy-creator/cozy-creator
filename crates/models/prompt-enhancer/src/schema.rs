//! Byte-level `Grammar::JsonSchema` builder for `InvocationPlan` (`cl-1851`).
//!
//! Strictly adheres to `crates/strassen/src/author/json_schema.rs`:
//! - Causal autoregressive key order: `"references"` -> `"params"` -> `"prompt"`.
//! - Uses ONLY supported keywords (`type`, `properties`, `required`, `additionalProperties`,
//!   `items`, `enum`, `const`, `anyOf`, `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`,
//!   `minItems`/`maxItems`, `minLength`/`maxLength`) and NEVER places structural siblings beside
//!   `anyOf` or `$ref`.
//! - Bounds every string and array (`maxLength` / `maxItems`) so Qwen-4 finishes cleanly within
//!   its token budget.

use api::{
    invocation_plan::{PromptBody, PromptBundle},
    param_inference::InferableParamSpec,
};
use cozy_plugin_spec::{PromptForm, h3_sections::{BASE_SECTIONS, LISTED_SECTIONS, REF2VA_SECTIONS}};
use serde_json::{Map, Value, json};

pub const MAX_PROMPT_TEXT_LEN: u32 = 6000;
pub const MAX_DESC_LEN: u32 = 1200;
pub const MAX_TEXT_LITERAL_LEN: u32 = 600;
pub const MAX_TYPE_TAG_LEN: u32 = 80;

/// Returns a retryable truncation reason if `body` hit any `Grammar::JsonSchema` `maxLength` cap
/// (where constrained decoding forcibly closed the string mid-sentence and returned `finish_reason: "stop"`).
pub fn hit_max_length(body: &PromptBody) -> Option<&'static str> {
    match body {
        PromptBody::Text(text) => (text.chars().count() >= MAX_PROMPT_TEXT_LEN as usize)
            .then_some("it hit the prompt length cap and may be truncated"),
        PromptBody::JsonObject(map) => json_object_hit_max_length(map),
    }
}

fn json_object_hit_max_length(map: &Map<String, Value>) -> Option<&'static str> {
    for (key, val) in map {
        match val {
            Value::String(s) => {
                let cap = match key.as_str() {
                    "text" => Some(MAX_TEXT_LITERAL_LEN as usize),
                    "type" => Some(MAX_TYPE_TAG_LEN as usize),
                    "high_level_description"
                    | "background"
                    | "desc"
                    | "high_level_instruction" => Some(MAX_DESC_LEN as usize),
                    _ => None,
                };
                if cap.is_some_and(|limit| s.chars().count() >= limit) {
                    return Some("a prompt JSON field hit its length cap and may be truncated");
                }
            }
            Value::Object(child) => {
                if let Some(reason) = json_object_hit_max_length(child) {
                    return Some(reason);
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Value::Object(child) = item
                        && let Some(reason) = json_object_hit_max_length(child)
                    {
                        return Some(reason);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Build a `Grammar::JsonSchema`-compatible JSON Schema object constraining `_/qwen4/ask` to emit
/// `{ "references": [...], "params": {...}, "prompt": ... }` in causal autoregressive key order.
pub fn build_invocation_plan_schema(bundle: &PromptBundle, form: PromptForm) -> Value {
    let references_schema = build_references_schema(bundle);
    let params_schema = build_params_schema(&bundle.inferable_params);
    let prompt_schema = build_prompt_schema(bundle, form);

    let mut props = Map::new();
    props.insert("references".into(), references_schema);
    props.insert("params".into(), params_schema);
    props.insert("prompt".into(), prompt_schema);

    let mut root = Map::new();
    root.insert("type".into(), json!("object"));
    root.insert("required".into(), json!(["references", "params", "prompt"]));
    root.insert("additionalProperties".into(), json!(false));
    root.insert("properties".into(), Value::Object(props));
    Value::Object(root)
}

fn build_references_schema(bundle: &PromptBundle) -> Value {
    let ids: Vec<Value> = bundle
        .selectable_asset_ids()
        .into_iter()
        .map(|id| Value::String(id.to_owned()))
        .collect();
    if ids.is_empty() {
        return json!({
            "type": "array",
            "maxItems": 0
        });
    }
    let cap = bundle
        .ref_limits
        .as_ref()
        .and_then(|l| l.max_total)
        .unwrap_or(ids.len())
        .min(ids.len());
    let min_items = bundle
        .ref_limits
        .as_ref()
        .and_then(|l| l.min_total)
        .filter(|&m| m > 0)
        .map(|m| m.min(cap));
    let mut obj = Map::new();
    obj.insert("type".into(), json!("array"));
    if let Some(min) = min_items {
        obj.insert("minItems".into(), json!(min));
    }
    obj.insert("maxItems".into(), json!(cap));
    obj.insert(
        "items".into(),
        json!({
            "type": "string",
            "enum": ids
        }),
    );
    Value::Object(obj)
}

pub fn build_params_schema(specs: &[InferableParamSpec]) -> Value {
    let mut props = Map::new();
    for spec in specs {
        if let Some(prop) = inferable_param_schema(spec) {
            props.insert(spec.name.clone(), prop);
        }
    }
    let mut obj = Map::new();
    obj.insert("type".into(), json!("object"));
    obj.insert("properties".into(), Value::Object(props));
    obj.insert("additionalProperties".into(), json!(false));
    Value::Object(obj)
}

fn inferable_param_schema(spec: &InferableParamSpec) -> Option<Value> {
    let mut obj = Map::new();
    match spec.ty.as_str() {
        "bool" => {
            obj.insert("type".into(), json!("boolean"));
        }
        "int" => {
            obj.insert("type".into(), json!("integer"));
            let lo = spec.min.filter(|v| v.is_finite() && v.abs() < 9e15).map(|v| {
                if spec.min_exclusive {
                    ("exclusiveMinimum", v.floor() as i64)
                } else {
                    ("minimum", v.ceil() as i64)
                }
            });
            let hi = spec.max.filter(|v| v.is_finite() && v.abs() < 9e15).map(|v| {
                if spec.max_exclusive {
                    ("exclusiveMaximum", v.ceil() as i64)
                } else {
                    ("maximum", v.floor() as i64)
                }
            });
            let valid_bounds = match (lo, hi) {
                (Some((lk, lv)), Some((hk, hv))) => {
                    let min_val = if lk == "exclusiveMinimum" { lv.saturating_add(1) } else { lv };
                    let max_val = if hk == "exclusiveMaximum" { hv.saturating_sub(1) } else { hv };
                    min_val <= max_val
                }
                _ => true,
            };
            if valid_bounds {
                if let Some((k, v)) = lo {
                    obj.insert(k.into(), json!(v));
                }
                if let Some((k, v)) = hi {
                    obj.insert(k.into(), json!(v));
                }
            }
        }
        "float" => {
            obj.insert("type".into(), json!("number"));
            let lo = spec.min.filter(|v| v.is_finite() && v.abs() < 9e15);
            let hi = spec.max.filter(|v| v.is_finite() && v.abs() < 9e15);
            let valid_bounds = match (lo, hi) {
                (Some(l), Some(h)) => {
                    if spec.min_exclusive || spec.max_exclusive { l < h } else { l <= h }
                }
                _ => true,
            };
            if valid_bounds {
                if let Some(l) = lo {
                    let key = if spec.min_exclusive { "exclusiveMinimum" } else { "minimum" };
                    obj.insert(key.into(), json!(l));
                }
                if let Some(h) = hi {
                    let key = if spec.max_exclusive { "exclusiveMaximum" } else { "maximum" };
                    obj.insert(key.into(), json!(h));
                }
            }
        }
        "seed" => {
            obj.insert("type".into(), json!("integer"));
            obj.insert("minimum".into(), json!(0));
        }
        "str" => {
            obj.insert("type".into(), json!("string"));
            obj.insert("minLength".into(), json!(1));
            obj.insert("maxLength".into(), json!(256));
        }
        "aspect_ratio" => {
            obj.insert("type".into(), json!("string"));
            if !spec.allowed_ratios.is_empty() {
                obj.insert("enum".into(), json!(spec.allowed_ratios));
            } else {
                obj.insert("minLength".into(), json!(3));
                obj.insert("maxLength".into(), json!(12));
            }
        }
        "choice" => {
            if spec.choices.is_empty() {
                return None;
            }
            obj.insert("enum".into(), Value::Array(spec.choices.clone()));
        }
        _ => return None,
    }
    Some(Value::Object(obj))
}

fn ideogram_t2i_schema() -> Value {
    json!({
        "type": "object",
        "required": ["high_level_description", "compositional_deconstruction"],
        "additionalProperties": false,
        "properties": {
            "high_level_description": {
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_DESC_LEN
            },
            "compositional_deconstruction": {
                "type": "object",
                "required": ["background", "elements"],
                "additionalProperties": false,
                "properties": {
                    "background": {
                        "type": "string",
                        "minLength": 0,
                        "maxLength": MAX_DESC_LEN
                    },
                    "elements": {
                        "type": "array",
                        "maxItems": 24,
                        "items": {
                            "anyOf": [
                                {
                                    "type": "object",
                                    "required": ["type", "desc"],
                                    "additionalProperties": false,
                                    "properties": {
                                        "type": { "const": "obj" },
                                        "desc": {
                                            "type": "string",
                                            "minLength": 1,
                                            "maxLength": MAX_DESC_LEN
                                        }
                                    }
                                },
                                {
                                    "type": "object",
                                    "required": ["type", "text", "desc"],
                                    "additionalProperties": false,
                                    "properties": {
                                        "type": { "const": "text" },
                                        "text": {
                                            "type": "string",
                                            "minLength": 1,
                                            "maxLength": MAX_TEXT_LITERAL_LEN
                                        },
                                        "desc": {
                                            "type": "string",
                                            "minLength": 1,
                                            "maxLength": MAX_DESC_LEN
                                        }
                                    }
                                }
                            ]
                        }
                    }
                }
            }
        }
    })
}

fn ideogram_change_entry_schema() -> Value {
    json!({
        "type": "object",
        "required": ["type", "desc"],
        "additionalProperties": false,
        "properties": {
            "type": {
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_TYPE_TAG_LEN
            },
            "desc": {
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_DESC_LEN
            }
        }
    })
}

fn ideogram_i2i_schema() -> Value {
    let entry = ideogram_change_entry_schema();
    json!({
        "type": "object",
        "required": ["instruction_caption"],
        "additionalProperties": false,
        "properties": {
            "instruction_caption": {
                "type": "object",
                "required": [
                    "high_level_instruction",
                    "content_change_instructions",
                    "content_that_stay_the_same",
                    "style_change_instructions",
                    "style_that_stay_the_same"
                ],
                "additionalProperties": false,
                "properties": {
                    "high_level_instruction": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_DESC_LEN
                    },
                    "content_change_instructions": {
                        "type": "array",
                        "maxItems": 20,
                        "items": entry
                    },
                    "content_that_stay_the_same": {
                        "type": "array",
                        "maxItems": 20,
                        "items": entry
                    },
                    "style_change_instructions": {
                        "type": "array",
                        "maxItems": 12,
                        "items": entry
                    },
                    "style_that_stay_the_same": {
                        "type": "array",
                        "maxItems": 12,
                        "items": entry
                    }
                }
            }
        }
    })
}

/// MAGI-2's caption: the parts of its maker's form that its text encoder is told.
fn magi_2_schema() -> Value {
    let words = |least: u32| json!({ "type": "string", "minLength": least, "maxLength": MAX_DESC_LEN });
    let object = |parts: &[(&str, Value)]| {
        let names: Vec<&str> = parts.iter().map(|(name, _)| *name).collect();
        let properties: Map<String, Value> = parts.iter().map(|(name, part)| ((*name).to_owned(), part.clone())).collect();
        json!({ "type": "object", "required": names, "additionalProperties": false, "properties": properties })
    };
    let list = |least: u32, most: u32, of: Value| json!({ "type": "array", "minItems": least, "maxItems": most, "items": of });
    let person = object(&[
        ("subject_id", words(1)),
        ("description", words(1)),
        ("position", words(1)),
        ("orientation", words(0)),
        ("visual_attributes", object(&["gender", "age_group", "ethnicity", "clothing", "appearance_details"].map(|part| (part, words(0))))),
    ]);
    let thing = object(&["object_id", "description", "shape_and_color", "position"].map(|part| (part, words(1))));
    let shot = object(&[
        ("segment_basic_info", object(&["timestamp_range", "segment_description"].map(|part| (part, words(1))))),
        ("alive_subjects", list(0, 10, object(&[
            ("subject_id", words(1)),
            ("action", object(&[("primary_action", words(1)), ("interaction", words(0)), ("facial_expression", words(0))])),
        ]))),
        ("objects", list(0, 10, object(&[
            ("object_id", words(1)),
            ("dynamic_state", object(&[("state_change", words(1)), ("motion_detail", words(0))])),
        ]))),
        ("audio", object(&[("dialogue_lines", list(0, 12, object(&["timestamp", "speaker", "text"].map(|part| (part, words(1))))))])),
    ]);
    object(&[
        ("global_layer", object(&[
            ("context", words(1)),
            ("description", words(1)),
            ("aesthetics", object(&["style", "mood_atmosphere", "color_scheme"].map(|part| (part, words(1))))),
            ("audio_baseline", object(&[
                ("ambience", words(0)),
                ("dialogue", object(&[("language", words(0)), ("speaker_tags", list(0, 10, words(1)))])),
            ])),
            ("alive_subjects_static", list(0, 10, person)),
            ("objects_static", list(0, 10, thing)),
        ])),
        ("dynamic_layer", object(&[("timeline_segments", list(1, 6, shot))])),
    ])
}

fn prompt_text() -> Value {
    json!({ "type": "string", "minLength": 1, "maxLength": MAX_PROMPT_TEXT_LEN })
}

/// Each of H3's sections by its own name, and a line for each person where it tells of them. Written as one text, Qwen4 left the main one out
/// of an edit now and then; as one line, two people ran into each other (cl-1851).
fn sections(names: &[&str]) -> Value {
    let each: Map<String, Value> = names.iter().map(|name| ((*name).to_owned(), if LISTED_SECTIONS.contains(name) { lines() } else { prompt_text() })).collect();
    json!({ "type": "object", "required": names, "additionalProperties": false, "properties": each })
}

fn lines() -> Value {
    json!({ "type": "array", "minItems": 1, "maxItems": 24, "items": prompt_text() })
}

fn needs_reference(bundle: &PromptBundle) -> bool {
    bundle.ref_limits.as_ref().and_then(|limits| limits.min_total).is_some_and(|least| least >= 1)
}

fn build_prompt_schema(bundle: &PromptBundle, form: PromptForm) -> Value {
    match form {
        PromptForm::Words => prompt_text(),
        PromptForm::H3Sections if bundle.has_edit() || bundle.has_locked_selectable_ref() || needs_reference(bundle) => sections(&REF2VA_SECTIONS),
        PromptForm::H3Sections if bundle.selectable_asset_ids().is_empty() => sections(&BASE_SECTIONS),
        PromptForm::H3Sections => json!({ "anyOf": [sections(&REF2VA_SECTIONS), sections(&BASE_SECTIONS)] }),
        PromptForm::Json { keys: ["global_layer", "dynamic_layer"], .. } => magi_2_schema(),
        PromptForm::Json { .. } => {
            // Ideogram 4.6's.
            let has_selectable = !bundle.selectable_asset_ids().is_empty();
            if !has_selectable {
                ideogram_t2i_schema()
            } else if bundle.has_locked_selectable_ref() || needs_reference(bundle) {
                ideogram_i2i_schema()
            } else {
                // Qwen-4 may choose `[]` (T2I) or 1+ references (I2I); zero siblings beside `anyOf`.
                json!({
                    "anyOf": [
                        ideogram_i2i_schema(),
                        ideogram_t2i_schema()
                    ]
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use api::invocation_plan::{AssetRole, AvailableAsset, PromptFormKind, RefLimits};
    use strassen::author::Grammar;

    use super::*;

    const MAGI_2_FORM: PromptForm = PromptForm::Json { keys: &["global_layer", "dynamic_layer"], with_media: &[] };
    const IDEOGRAM_FORM: PromptForm = PromptForm::Json {
        keys: &["high_level_description", "compositional_deconstruction"],
        with_media: &["instruction_caption"],
    };

    fn base_bundle(assets: Vec<AvailableAsset>, inferable: Vec<InferableParamSpec>) -> PromptBundle {
        PromptBundle {
            human_prompt: "a test prompt".into(),
            available_assets: assets,
            target_model: "ideogram-4-6/generate".into(),
            prompt_form: PromptFormKind::Json,
            locked_params: BTreeMap::new(),
            inferable_params: inferable,
            ref_limits: Some(RefLimits {
                min_total: None,
                max_images: Some(10),
                max_videos: None,
                max_audios: None,
                max_total: Some(10),
            }),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        }
    }

    fn sample_assets(locked_edit: bool) -> Vec<AvailableAsset> {
        vec![
            AvailableAsset {
                id: "ashlyn.body".into(),
                group: Some("ashlyn".into()),
                kind: "image".into(),
                role: if locked_edit { AssetRole::Edit } else { AssetRole::CharacterBody },
                asset: "sha256:bbbb".into(),
                description: Some("Full body sheet".into()),
                mentioned: true,
                locked_edit,
                locked_include: locked_edit,
                slot_only: false,
                asset_type: Some("character".into()),
                metadata: Map::new(),
                raw_ref: None,
            },
            AvailableAsset {
                id: "ashlyn.face".into(),
                group: Some("ashlyn".into()),
                kind: "image".into(),
                role: AssetRole::CharacterFace,
                asset: "sha256:aaaa".into(),
                description: Some("Face sheet".into()),
                mentioned: true,
                locked_edit: false,
                locked_include: false,
                slot_only: false,
                asset_type: Some("character".into()),
                metadata: Map::new(),
                raw_ref: None,
            },
        ]
    }

    fn sample_inferable() -> Vec<InferableParamSpec> {
        vec![
            InferableParamSpec {
                name: "aspect_ratio".into(),
                ty: "aspect_ratio".into(),
                choices: vec![],
                min: None,
                min_exclusive: false,
                max: None,
                max_exclusive: false,
                clamp_from_max: None,
                min_ratio: Some(0.16),
                max_ratio: Some(6.0),
                allowed_ratios: vec![],
                default: None,
                keeps: None,
            },
            InferableParamSpec {
                name: "megapixels".into(),
                ty: "choice".into(),
                choices: vec![json!(1), json!(2), json!(4), json!(8)],
                min: None,
                min_exclusive: false,
                max: None,
                max_exclusive: false,
                clamp_from_max: None,
                min_ratio: None,
                max_ratio: None,
                allowed_ratios: vec![],
                default: Some(json!(4)),
                keeps: None,
            },
            InferableParamSpec {
                name: "duration_s".into(),
                ty: "float".into(),
                choices: vec![],
                min: Some(5.0),
                min_exclusive: false,
                max: Some(15.0),
                max_exclusive: false,
                clamp_from_max: None,
                min_ratio: None,
                max_ratio: None,
                allowed_ratios: vec![],
                default: Some(json!(5.0)),
                keeps: None,
            },
            InferableParamSpec {
                name: "generate_audio".into(),
                ty: "bool".into(),
                choices: vec![],
                min: None,
                min_exclusive: false,
                max: None,
                max_exclusive: false,
                clamp_from_max: None,
                min_ratio: None,
                max_ratio: None,
                allowed_ratios: vec![],
                default: Some(json!(true)),
                keeps: None,
            },
        ]
    }

    #[test]
    fn every_generated_invocation_plan_schema_passes_strassen_json_schema_parser_and_key_order() {
        let cases = [
            ("words_t2i", PromptForm::Words, base_bundle(vec![], vec![])),
            ("words_i2i_params", PromptForm::Words, base_bundle(sample_assets(false), sample_inferable())),
            ("h3_t2v", PromptForm::H3Sections, base_bundle(vec![], sample_inferable())),
            ("h3_ref2v", PromptForm::H3Sections, base_bundle(sample_assets(false), sample_inferable())),
            ("ideogram_t2i", IDEOGRAM_FORM, base_bundle(vec![], sample_inferable())),
            ("ideogram_i2i_optional", IDEOGRAM_FORM, base_bundle(sample_assets(false), sample_inferable())),
            ("ideogram_i2i_locked", IDEOGRAM_FORM, base_bundle(sample_assets(true), sample_inferable())),
            ("magi_2", MAGI_2_FORM, base_bundle(vec![], sample_inferable())),
        ];

        for (label, form, bundle) in cases {
            let schema = build_invocation_plan_schema(&bundle, form);
            // Causal autoregressive key order: references -> params -> prompt.
            let keys: Vec<&str> = schema["properties"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(keys, vec!["references", "params", "prompt"], "{label}: wrong key order");
            assert_eq!(
                schema["required"],
                json!(["references", "params", "prompt"]),
                "{label}: wrong required order"
            );

            let form_of = |schema: &Value| schema["required"].as_array().map(Vec::len);
            match label {
                "magi_2" => assert_eq!(schema["properties"]["prompt"]["required"], json!(["global_layer", "dynamic_layer"])),
                "h3_t2v" => assert_eq!(form_of(&schema["properties"]["prompt"]), Some(3)),
                "h3_ref2v" => assert_eq!(schema["properties"]["prompt"]["anyOf"].as_array().unwrap().iter().map(form_of).collect::<Vec<_>>(), [Some(6), Some(3)]),
                _ => {}
            }

            // Must parse cleanly under Strassen's strict `JsonSchema::parse`!
            let serialized = serde_json::to_string(&schema).expect("serialize schema");
            Grammar::json_schema(serialized)
                .validate()
                .unwrap_or_else(|err| panic!("{label}: JsonSchema::parse rejected schema: {err}"));
        }

        // Required minimum references (`min_total: Some(1)`) emits valid `minItems: 1`.
        let mut required_bundle = base_bundle(sample_assets(false), vec![]);
        required_bundle.ref_limits = Some(RefLimits {
            min_total: Some(1),
            max_images: Some(9),
            max_videos: Some(3),
            max_audios: Some(3),
            max_total: Some(12),
        });
        let req_schema = build_invocation_plan_schema(&required_bundle, PromptForm::H3Sections);
        assert_eq!(req_schema["properties"]["references"]["minItems"], json!(1));
        Grammar::json_schema(req_schema.to_string())
            .validate()
            .expect("minItems schema must validate");

        // `hit_max_length` detects exact cap hits on text and JSON fields.
        assert!(hit_max_length(&PromptBody::Text("a".repeat(MAX_PROMPT_TEXT_LEN as usize - 1))).is_none());
        assert!(hit_max_length(&PromptBody::Text("a".repeat(MAX_PROMPT_TEXT_LEN as usize))).is_some());
        let long_json = PromptBody::JsonObject(
            serde_json::from_value(json!({
                "high_level_description": "x".repeat(MAX_DESC_LEN as usize),
                "compositional_deconstruction": { "background": "", "elements": [] }
            }))
            .unwrap(),
        );
        assert!(hit_max_length(&long_json).is_some());
    }
}
