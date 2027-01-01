//! Stage 3 shared deterministic model binder (`cl-1851`).
//!
//! Takes any `(PromptBundle, InvocationPlan)` emitted by Stage 2 (Qwen-4 / Official /
//! custom `.wasm` enhancer) and deterministically produces the model-ready prompt text,
//! pruned & edit-promoted `references`, native model labels (`image 1`, `<image1>`,
//! `<Picture 1>`), and user-locked sanitized `params`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use api::{
    interface::{Callable, PromptSpec},
    invocation_plan::{
        AvailableAsset, InvocationPlan, PromptBundle, expand_semantic_tags,
        resolve_plan_references,
    },
    param_inference::{is_param_locked, sanitize_param_value},
};
use serde_json::{Map, Value, json};

use crate::labels;

/// Final deterministic output of Stage 3 [`bind_invocation_plan`].
#[derive(Clone, Debug, PartialEq)]
pub struct BoundInvocationPlan {
    /// Final model-ready prompt text (compact JSON string for `PromptBody::JsonObject`, plain or
    /// sectioned text for `PromptBody::Text`).
    pub prompt_text: String,
    /// Ordered, edit-promoted, pruned model `references[]` payload objects.
    pub references: Vec<Value>,
    /// Canonical semantic IDs kept in this model call (in final post-promotion slot order).
    pub selected_ids: Vec<String>,
    /// Canonical semantic IDs offered in `bundle.available_assets` that were omitted (including
    /// any overflow assets truncated by `prompt_spec.max`).
    pub omitted_ids: Vec<String>,
    /// Subset of `omitted_ids` dropped solely due to `prompt_spec.max` overflow (enforced before
    /// label rendering and semantic tag expansion so no dangling native label ever leaks).
    pub truncated_ids: Vec<String>,
    /// Validated inferred parameters applied strictly under user-locked precedence (`xs-291`).
    pub applied_params: BTreeMap<String, Value>,
    /// Structured non-fatal warnings (e.g. unknown reference IDs ignored from a custom enhancer).
    pub warnings: Vec<String>,
}

/// Stage 3 deterministic binder: validates `plan.references` against `bundle.available_assets`,
/// prunes unchosen optional references, enforces `locked_edit` / `locked_include`, promotes edit
/// plates to slot 0, computes exact model-native labels via [`labels::render`], expands every
/// semantic `<id>` / `<group>` tag in `plan.prompt` (including leaf strings inside nested JSON
/// objects), and merges `plan.params` strictly under user-locked precedence.
pub fn bind_invocation_plan(
    bundle: &PromptBundle,
    mut plan: InvocationPlan,
    callable: &Callable,
    prompt_spec: Option<&PromptSpec>,
    request_context: &Map<String, Value>,
    enhanced_labels: bool,
) -> BoundInvocationPlan {
    let resolved = resolve_plan_references(bundle, plan.references.as_deref(), &plan.prompt);
    let mut warnings = Vec::new();
    if !resolved.unknown_ids.is_empty() {
        warnings.push(format!(
            "Ignored unknown reference ID(s) not in available assets: {}.",
            resolved.unknown_ids.join(", ")
        ));
    }

    // Build ordered (AvailableAsset, wire reference JSON) pairs so edit promotion keeps both
    // the wire reference array and the semantic asset order strictly aligned.
    // When `asset.raw_ref` is present, preserve every caller-supplied field verbatim (e.g.
    // `voice_owner`, `use_audio`, `began_s`, `box`, absent `key`/`type`) and only update `role`
    // when explicitly locked/overridden (`cl-1851`).
    let mut paired: Vec<(&AvailableAsset, Value)> = resolved
        .selected
        .into_iter()
        .map(|(asset, role_override)| {
            let mut obj = if let Some(orig) = &asset.raw_ref {
                orig.clone()
            } else {
                let mut m = Map::new();
                m.insert("key".into(), json!(asset.id));
                m.insert("type".into(), json!(asset.kind));
                m.insert("file".into(), json!(asset.asset));
                m.insert(
                    "description".into(),
                    json!(asset.description.as_deref().unwrap_or_default()),
                );
                if let Some(asset_type) = &asset.asset_type {
                    m.insert("asset_type".into(), json!(asset_type));
                }
                if !asset.metadata.is_empty() {
                    m.insert("metadata".into(), Value::Object(asset.metadata.clone()));
                }
                m
            };
            if asset.locked_edit {
                obj.insert("role".into(), json!("edit"));
            } else if let Some(role_override) = role_override {
                obj.insert("role".into(), json!(role_override));
            } else if !obj.contains_key("role") && asset.raw_ref.is_none() {
                obj.insert("role".into(), json!(asset.role.wire_role()));
            }
            (asset, Value::Object(obj))
        })
        .collect();

    // Promote edit reference to slot 0 when declared by the target model's PromptSpec.
    if let Some(spec) = prompt_spec
        && spec.promote_edit_to_front
        && let Some(edit_pos) = paired
            .iter()
            .position(|(_, r)| r.get("role").and_then(Value::as_str) == Some("edit"))
        && edit_pos > 0
    {
        paired[..=edit_pos].rotate_right(1);
    }

    // Enforce `spec.max` BEFORE label rendering and semantic tag expansion so no dangling native
    // `<imageN>` / `image N` label ever remains in `prompt_text`, and overflow IDs are recorded
    // cleanly in both `truncated_ids` and `omitted_ids`.
    let mut omitted_ids = resolved.omitted_ids;
    let mut truncated_ids = Vec::new();
    if let Some(max_refs) = prompt_spec.and_then(|s| s.max)
        && paired.len() > max_refs
    {
        let dropped = paired.split_off(max_refs);
        for (asset, _) in dropped {
            truncated_ids.push(asset.id.clone());
            if !omitted_ids.iter().any(|id| id == &asset.id) {
                omitted_ids.push(asset.id.clone());
            }
        }
    }

    let ordered_assets: Vec<&AvailableAsset> = paired.iter().map(|(a, _)| *a).collect();
    let references: Vec<Value> = paired.into_iter().map(|(_, v)| v).collect();
    let selected_ids: Vec<String> = ordered_assets.iter().map(|a| a.id.clone()).collect();

    // Compute each kept reference's exact native label once via `needs::labels::render`.
    let request_val = Value::Object(request_context.clone());
    let mut label_by_id: HashMap<String, String> = HashMap::with_capacity(ordered_assets.len());
    for (idx, asset) in ordered_assets.iter().enumerate() {
        let label = match prompt_spec {
            Some(spec) => labels::render(
                spec,
                &callable.request,
                &request_val,
                &references,
                idx,
                &asset.id,
                enhanced_labels,
            ),
            None => format!("<{}>", asset.id),
        };
        label_by_id.insert(asset.id.clone(), label);
    }

    // Deterministically expand semantic `<id>` and `<group>` mentions across text or JSON leaves.
    expand_semantic_tags(&mut plan.prompt, bundle, &ordered_assets, &label_by_id);

    let mut prompt_text = plan.prompt.into_rendered_string();
    if prompt_spec.is_some_and(PromptSpec::renders_description) && !references.is_empty() {
        prompt_text = labels::collapse_inline_spaces(&prompt_text);
    }

    // Apply inferred params strictly under user-locked precedence (`xs-291`).
    let locked_keys: BTreeSet<String> = bundle.locked_params.keys().cloned().collect();
    let has_edit_frame = locked_keys.contains("edit_frame")
        || request_context
            .get("edit_frame")
            .is_some_and(|v| !v.is_null());
    let mut applied_params = BTreeMap::new();
    for (key, raw_val) in &plan.params {
        if is_param_locked(callable, key, &locked_keys)
            || (key == "aspect_ratio" && has_edit_frame)
        {
            continue;
        }
        let Some(spec) = bundle.inferable_params.iter().find(|s| s.name == *key) else {
            continue;
        };
        if let Some(clean) = sanitize_param_value(raw_val, spec) {
            applied_params.insert(key.clone(), clean);
        }
    }

    BoundInvocationPlan {
        prompt_text,
        references,
        selected_ids,
        omitted_ids,
        truncated_ids,
        applied_params,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use api::{
        interface::Type,
        invocation_plan::{AssetRole, AvailableAsset, PromptBody, PromptFormKind, SelectedRef},
        param_inference::InferableParamSpec,
    };

    use super::*;

    fn ideogram_callable_and_spec() -> (Callable, PromptSpec) {
        let iface = api::builtins::find("ideogram-4-6")
            .expect("ideogram-4-6 builtin")
            .interface();
        let callable = iface
            .callables
            .into_iter()
            .find(|c| c.name == "generate")
            .expect("generate callable");
        let spec = callable
            .request
            .fields
            .iter()
            .find_map(|f| match f.ty.plain() {
                Type::Prompt(spec) => Some(spec.clone()),
                _ => None,
            })
            .expect("prompt spec");
        (callable, spec)
    }

    fn ashlyn_bundle(form: PromptFormKind) -> PromptBundle {
        PromptBundle {
            human_prompt: "<ashlyn> walking on a beach at sunset".into(),
            available_assets: vec![
                AvailableAsset {
                    id: "ashlyn.body".into(),
                    group: Some("ashlyn".into()),
                    kind: "image".into(),
                    role: AssetRole::CharacterBody,
                    asset: "sha256:bbbb".into(),
                    description: Some("Full-body studio sheet of Ashlyn".into()),
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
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
                    description: Some("Face sheet of Ashlyn".into()),
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: Some("character".into()),
                    metadata: Map::new(),
                    raw_ref: None,
                },
            ],
            target_model: "ideogram-4-6/generate".into(),
            prompt_form: form,
            locked_params: BTreeMap::from([("steps".into(), json!(12))]),
            inferable_params: vec![InferableParamSpec {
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
            }],
            ref_limits: None,
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            shots_before: None,
        }
    }

    #[test]
    fn stage3_binds_qwen4_ideogram_plan_prunes_omitted_face_and_respects_locked_params() {
        let (callable, spec) = ideogram_callable_and_spec();
        let bundle = ashlyn_bundle(PromptFormKind::Json);
        let plan = InvocationPlan {
            workflow: None,
            references: Some(vec![SelectedRef::new("ashlyn.body")]),
            params: BTreeMap::from([
                ("aspect_ratio".into(), json!("16:9")),
                ("steps".into(), json!(4)), // user-locked -> must be ignored!
            ]),
            prompt: PromptBody::JsonObject(
                serde_json::from_value(json!({
                    "instruction_caption": {
                        "high_level_instruction": "Rear view of <ashlyn> walking toward the ocean.",
                        "content_change_instructions": [
                            { "type": "character_add", "desc": "Back view of <ashlyn.body> in an olive wool coat." }
                        ],
                        "content_that_stay_the_same": [],
                        "style_change_instructions": [],
                        "style_that_stay_the_same": []
                    }
                }))
                .unwrap(),
            ),
        };

        let bound = bind_invocation_plan(&bundle, plan, &callable, Some(&spec), &Map::new(), true);
        assert_eq!(bound.selected_ids, vec!["ashlyn.body"]);
        assert_eq!(bound.omitted_ids, vec!["ashlyn.face"]);
        assert_eq!(bound.references.len(), 1);
        assert_eq!(bound.references[0]["file"], json!("sha256:bbbb"));
        assert_eq!(
            bound.applied_params,
            BTreeMap::from([("aspect_ratio".into(), json!("16:9"))])
        );
        let parsed: Value = serde_json::from_str(&bound.prompt_text).expect("valid compact JSON");
        assert_eq!(
            parsed["instruction_caption"]["high_level_instruction"],
            json!("Rear view of image 1 walking toward the ocean.")
        );
        assert_eq!(
            parsed["instruction_caption"]["content_change_instructions"][0]["desc"],
            json!("Back view of image 1 in an olive wool coat.")
        );
    }

    #[test]
    fn stage3_preserves_caller_raw_ref_fields_verbatim_including_unnamed_and_typeless() {
        let h3_iface = api::builtins::find("minimax-h3")
            .expect("minimax-h3 builtin")
            .interface();
        let h3_call = h3_iface
            .callables
            .into_iter()
            .find(|c| c.name == "generate")
            .expect("generate callable");
        let h3_spec = h3_call
            .request
            .fields
            .iter()
            .find_map(|f| match f.ty.plain() {
                Type::Prompt(spec) => Some(spec.clone()),
                _ => None,
            })
            .expect("prompt spec");

        let voice_raw = json!({
            "key": "Voice",
            "type": "audio",
            "file": "sha256:aud1",
            "voice_owner": "<Subject 1>",
            "began_s": 2.5
        })
        .as_object()
        .unwrap()
        .clone();
        let video_raw = json!({
            "key": "Clip",
            "file": "sha256:vid1",
            "use_audio": true,
            "box": [0.1, 0.2, 0.8, 0.9]
        })
        .as_object()
        .unwrap()
        .clone();
        let unnamed_pic_raw = json!({
            "file": "sha256:img1",
            "role": "reference"
        })
        .as_object()
        .unwrap()
        .clone();

        let bundle = PromptBundle {
            human_prompt: "Speak with <Voice> matching <Clip>".into(),
            available_assets: vec![
                AvailableAsset {
                    id: "Voice".into(),
                    group: None,
                    kind: "audio".into(),
                    role: AssetRole::Audio,
                    asset: "sha256:aud1".into(),
                    description: None,
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: None,
                    metadata: Map::new(),
                    raw_ref: Some(voice_raw.clone()),
                },
                AvailableAsset {
                    id: "Clip".into(),
                    group: None,
                    kind: "video".into(),
                    role: AssetRole::Reference,
                    asset: "sha256:vid1".into(),
                    description: None,
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: None,
                    metadata: Map::new(),
                    raw_ref: Some(video_raw.clone()),
                },
                AvailableAsset {
                    id: "ref_3".into(),
                    group: None,
                    kind: "image".into(),
                    role: AssetRole::Reference,
                    asset: "sha256:img1".into(),
                    description: None,
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: None,
                    metadata: Map::new(),
                    raw_ref: Some(unnamed_pic_raw.clone()),
                },
            ],
            target_model: "minimax-h3/generate".into(),
            prompt_form: PromptFormKind::H3Sections,
            locked_params: BTreeMap::new(),
            inferable_params: vec![],
            ref_limits: None,
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            shots_before: None,
        };
        let plan = InvocationPlan {
            workflow: None,
            references: Some(vec![
                SelectedRef::new("Clip"),
                SelectedRef::new("Voice"),
                SelectedRef::new("ref_3"),
            ]),
            params: BTreeMap::new(),
            prompt: PromptBody::Text(
                "subject_definitions:\n<Voice> is voice for <Subject 1>.\n<Clip> is motion.\n<ref_3> is portrait."
                    .into(),
            ),
        };
        let bound = bind_invocation_plan(&bundle, plan, &h3_call, Some(&h3_spec), &Map::new(), true);
        assert_eq!(bound.references.len(), 3);
        // Reordered according to plan, with EVERY caller field preserved verbatim and ZERO fabricated fields!
        assert_eq!(bound.references[0], Value::Object(video_raw));
        assert!(bound.references[0].get("type").is_none());
        assert_eq!(bound.references[0]["use_audio"], json!(true));
        assert_eq!(bound.references[0]["box"], json!([0.1, 0.2, 0.8, 0.9]));
        assert_eq!(bound.references[1], Value::Object(voice_raw));
        assert_eq!(bound.references[1]["voice_owner"], json!("<Subject 1>"));
        assert_eq!(bound.references[1]["began_s"], json!(2.5));
        assert_eq!(bound.references[2], Value::Object(unnamed_pic_raw));
        assert!(bound.references[2].get("key").is_none());
    }

    #[test]
    fn stage3_enforces_spec_max_before_labeling_and_tag_expansion() {
        let (callable, mut spec) = ideogram_callable_and_spec();
        spec.max = Some(2);
        let mut bundle = ashlyn_bundle(PromptFormKind::Words);
        bundle.available_assets.push(AvailableAsset {
            id: "beach_plate".into(),
            group: None,
            kind: "image".into(),
            role: AssetRole::Edit,
            asset: "sha256:eeee".into(),
            description: Some("Sunset beach plate".into()),
            mentioned: true,
            locked_edit: true,
            locked_include: true,
            slot_only: false,
            asset_type: None,
            metadata: Map::new(),
            raw_ref: None,
        });
        // All 3 assets selected (`beach_plate` promoted to slot 0, `ashlyn.body` slot 1,
        // `ashlyn.face` overflows `spec.max == 2` and must be truncated BEFORE labeling).
        let plan = InvocationPlan {
            workflow: None,
            references: Some(vec![
                SelectedRef::new("ashlyn.body"),
                SelectedRef::new("ashlyn.face"),
                SelectedRef::new("beach_plate"),
            ]),
            params: BTreeMap::new(),
            prompt: PromptBody::Text(
                "Edit <beach_plate> to place <ashlyn> (<ashlyn.face>) walking on the sand.".into(),
            ),
        };

        let bound = bind_invocation_plan(&bundle, plan, &callable, Some(&spec), &Map::new(), true);
        assert_eq!(bound.references.len(), 2);
        assert_eq!(bound.selected_ids, vec!["beach_plate", "ashlyn.body"]);
        assert_eq!(bound.truncated_ids, vec!["ashlyn.face"]);
        assert_eq!(bound.omitted_ids, vec!["ashlyn.face"]);
        assert!(
            !bound.prompt_text.contains("image 3"),
            "dangling native label leaked into prompt: {}",
            bound.prompt_text
        );
        assert!(
            !bound.prompt_text.contains("<ashlyn.face>"),
            "raw semantic tag leaked for truncated ref: {}",
            bound.prompt_text
        );
        assert_eq!(
            bound.prompt_text,
            "Edit image 1 to place image 2 (Ashlyn (Face sheet of Ashlyn)) walking on the sand."
        );
    }
}
