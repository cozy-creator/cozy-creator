//! Inspect the saved draft using the live rewriter's preparation, stopping before any image
//! read or backend selection. The only query parameters are a field and a source, never text.
use std::sync::Arc;

use ::api::{
    calcifer::{
        node,
        tool::{self, FieldType, Tool, ToolField},
    },
    error::{Error, Kind},
    model_ref::ModelRef,
};
use axum::{
    Json,
    extract::{Path, Query, State, rejection::QueryRejection},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{MAX_REWRITE_PROMPT_BYTES, RewriteHttpRequest, RewriteProject};
use crate::{
    api::{Api, Refusal},
    project::{
        Doc,
        format::{Asset, EnhancedPrompt, PRIMARY_PROMPT_FIELDS},
        graph, nodes, vault,
    },
    rewrite::{self, RewriteMode},
    toolbox,
};

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Source {
    #[default]
    Active,
    Original,
    Enhanced,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::project) struct Asked {
    field: String,
    #[serde(default)]
    source: Source,
}

pub(in crate::project) async fn read(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    query: Result<Query<Asked>, QueryRejection>,
) -> Result<Json<Value>, Refusal> {
    let Query(asked) = query?;
    let project = api.projects.get(&api, &id)?;
    let _access = vault::admit_root(project.folder_root())
        .await
        .map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    let snapshot = project.folder.node_snapshot().map_err(Refusal)?;
    let doc = Doc::of(&project.folder, &snapshot.written, &snapshot.lock).map_err(Refusal)?;
    let i = doc.find(&name).ok_or_else(|| {
        Refusal(Error::new(
            Kind::NotFound,
            "node_unknown",
            format!("There's no node called {name} in this project."),
        ))
    })?;
    let asset = &doc.assets[i];
    let tool = asset
        .tool
        .as_deref()
        .filter(|id| ::api::target::Published::parse(id).is_ok())
        .ok_or_else(|| {
            Refusal(Error::new(
                Kind::Validation,
                "prompt_tool_missing",
                "Choose a tool with a prompt field on this node first.",
            ))
        })?;
    let schema = toolbox::installed_tool_for_kind(&api, tool, Some(&asset.kind));
    let inputs = RewriteProject::new(&api, &project.folder, &doc, &snapshot.lock);
    let result = context(
        &inputs,
        asset,
        schema.as_ref(),
        asked,
        &node::rev_of(&snapshot.heads),
    )
    .map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    Ok(Json(result))
}

fn invalid_field() -> Error {
    Error::new(
        Kind::Validation,
        "prompt_field_invalid",
        "Choose a positive prompt field on this node, such as summary, instructions or beats.0.description.",
    )
}

/// The page edits the written text, with text-node mentions intact. A beat's description
/// never inherits the whole node's Enhanced prompt.
fn saved_field<'a>(
    written: &'a Map<String, Value>,
    fields: Option<&'a [ToolField]>,
    field: &str,
) -> Result<(&'a str, bool), Error> {
    let mut parts = field.split('.');
    let key = parts.next().ok_or_else(invalid_field)?;
    let Some(fields) = fields else {
        if PRIMARY_PROMPT_FIELDS.contains(&field) {
            return written
                .get(field)
                .and_then(Value::as_str)
                .map(|s| (s, true))
                .ok_or_else(invalid_field);
        }
        return Err(invalid_field());
    };
    let primary = fields
        .iter()
        .find(|f| f.ty == FieldType::Prompt && f.field != "negative_prompt")
        .or_else(|| {
            fields.iter().find(|f| {
                f.ty == FieldType::Words && PRIMARY_PROMPT_FIELDS.contains(&f.field.as_str())
            })
        });
    let mut spec = fields
        .iter()
        .find(|f| f.field == key)
        .ok_or_else(invalid_field)?;
    let mut value = written.get(key);
    while let Some(part) = parts.next() {
        let member = if spec.list {
            let index = part.parse::<usize>().map_err(|_| invalid_field())?;
            value = Some(value.and_then(|v| v.get(index)).ok_or_else(invalid_field)?);
            parts.next().ok_or_else(invalid_field)?
        } else {
            part
        };
        spec = spec
            .members
            .iter()
            .find(|f| f.field == member)
            .ok_or_else(invalid_field)?;
        value = value.and_then(|v| v.get(member));
    }
    let is_primary = primary.is_some_and(|f| f.field == field);
    if field == "negative_prompt" || !(is_primary || spec.ty == FieldType::Prompt) {
        return Err(invalid_field());
    }
    let text = match value.filter(|v| !v.is_null()).or(spec.default.as_ref()) {
        Some(v) => v.as_str().ok_or_else(invalid_field)?,
        None => "",
    };
    Ok((text, is_primary))
}

/// Model references can also be provider URLs, which may contain credentials.
fn public_reference(model: &str) -> bool {
    let (reference, _) = ::api::model_ref::components(model);
    matches!(
        ModelRef::parse(reference),
        Ok(ModelRef::Hub { .. } | ModelRef::Checkpoint { .. } | ModelRef::Local(_))
    )
}

/// Media slots and the H3 edit selector are saved separately from the draft. Show them
/// as authoring facts, never as extra mentions or images in the writer's messages.
fn workflow(asset: &Asset, schema: &Tool) -> Value {
    let mut media = Map::new();
    for slot in schema
        .fields
        .iter()
        .filter(|field| field.ty == FieldType::Slot)
    {
        if let Some(value) = asset.inputs.get(&slot.field) {
            let mentions: Vec<_> = graph::mentions_in(value)
                .into_iter()
                .map(|key| format!("<{key}>"))
                .collect();
            if !mentions.is_empty() {
                media.insert(slot.field.clone(), json!(mentions));
            }
        }
    }
    let mut facts = json!({"media_slots": media});
    if schema.id == "minimax-h3/edit" {
        let block = nodes::block(&asset.made, Some(schema));
        // This tool's edit mode selects the model slot of the same name.
        if let Some(edit) = asset
            .inputs
            .get("edit")
            .or_else(|| block.get("edit"))
            .and_then(Value::as_str)
            && schema.models.iter().any(|model| model.slot == edit)
        {
            facts["edit"] = json!(edit);
            if let Some(choice) = block.get(edit)
                && let Some(model) = choice
                    .get("ref")
                    .unwrap_or(choice)
                    .as_str()
                    .filter(|m| public_reference(m))
            {
                facts["edit_adapter"] = json!(model);
            }
        }
    }
    facts
}

/// The two prompt fields are always present in the inspection API, including
/// when no enhanced draft exists. Beat descriptions and provenance are optional.
#[derive(Serialize)]
struct ContextPrompt<'a> {
    prompt: Option<&'a str>,
    negative_prompt: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    beats: Option<&'a [String]>,
}

#[derive(Serialize)]
struct EnhancedContext<'a> {
    #[serde(flatten)]
    text: ContextPrompt<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rewriter: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rewriter_label: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    checkpoint: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reused: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timing_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    manual: Option<bool>,
}

impl<'a> EnhancedContext<'a> {
    fn new(draft: Option<&'a EnhancedPrompt>) -> Self {
        Self {
            text: ContextPrompt {
                prompt: draft.and_then(EnhancedPrompt::prompt_non_empty),
                negative_prompt: draft.and_then(EnhancedPrompt::negative_non_empty),
                beats: draft.and_then(EnhancedPrompt::beats_non_empty),
            },
            rewriter: draft.and_then(|e| e.rewriter.as_deref()),
            rewriter_label: draft.and_then(|e| e.rewriter_label.as_deref()),
            checkpoint: draft.and_then(|e| e.checkpoint.as_deref()),
            reused: draft.and_then(|e| e.reused),
            timing_ms: draft.and_then(|e| e.timing_ms),
            manual: draft.and_then(|e| e.manual),
        }
    }
}

fn context(
    inputs: &RewriteProject<'_>,
    asset: &Asset,
    schema: Option<&Tool>,
    asked: Asked,
    rev: &str,
) -> Result<Value, Error> {
    let fields = schema.map(|tool| tool.fields.as_slice());
    let written = asset.written.as_ref().unwrap_or(&asset.inputs);
    let (original, primary) = saved_field(written, fields, &asked.field)?;
    let enhanced = EnhancedContext::new(asset.shown_enhanced().filter(|_| primary));
    let positive = enhanced.text.prompt;
    // What a render sends now: the shown draft only while it was written from this Original and these references.
    let in_force = inputs
        .doc
        .find(&asset.name)
        .is_some_and(|i| inputs.doc.enhanced_in_force(i, &inputs.doc.stand(inputs.lock)).is_some());
    let negative = enhanced.text.negative_prompt;
    let manual = primary
        .then(|| written.get("negative_prompt").and_then(Value::as_str))
        .flatten();
    let use_enhanced = match asked.source {
        Source::Active => in_force && positive.is_some(),
        Source::Original => false,
        Source::Enhanced if positive.is_some() => true,
        Source::Enhanced => {
            return Err(Error::new(
                Kind::Validation,
                "prompt_enhanced_missing",
                "This field has no Enhanced prompt for the selected model.",
            ));
        }
    };
    let draft = if use_enhanced {
        positive.unwrap_or_default()
    } else {
        original
    };
    if draft.len() > MAX_REWRITE_PROMPT_BYTES {
        return Err(Error::new(
            Kind::Validation,
            "rewrite_prompt_too_long",
            "The saved draft exceeds the live rewrite limit.",
        ));
    }
    let request = RewriteHttpRequest {
        asset: Some(asset.name.clone()),
        tool: None,
        model: None,
        model_tags: vec![],
        aspect_ratio: None,
        prompt: draft.to_owned(),
        field: asked.field,
        mode: if use_enhanced {
            RewriteMode::Polish
        } else {
            RewriteMode::Auto
        },
        include_images: true,
        supports_negative: None,
        rewriter: asset.rewriter.clone(),
        speculative: false,
        force: false,
        beats: Vec::new(),
    };
    let tool = inputs.tool(&request);
    let mut prepared = inputs.prepare(request, tool, schema);
    // Redact the CRDT key as well as the request when it embeds a provider URL.
    let private_model = prepared
        .request
        .model
        .as_deref()
        .is_some_and(|model| !public_reference(model));
    if private_model {
        prepared.request.model = None;
    }
    let supports_negative = prepared.request.supports_negative;
    let is_auto = tool::is_auto(&prepared.request.tool);
    let tool_id = prepared.request.tool.clone();
    let expert = prepared.request.expert.clone();
    let effective_tags =
        rewrite::effective_model_tags(&prepared.request.model_tags, expert.as_ref());
    let lineage = (!is_auto)
        .then(|| rewrite::lineage_for(&tool_id, prepared.request.model.as_deref(), &effective_tags))
        .flatten();
    let guide = lineage.and_then(::api::guides::find);
    let images: Vec<_> = prepared.image_targets.iter().map(|(sha, _)| sha).collect();
    let choice = crate::rewrite_policy::EnhancementChoice::parse(prepared.rewriter.as_deref(), false)
        .unwrap_or(crate::rewrite_policy::EnhancementChoice::Auto);
    let resolved_enh = crate::rewrite_policy::resolve_enhancer(&choice, &tool_id, schema, None)
        .unwrap_or(crate::rewrite_policy::ResolvedEnhancer::Ineligible);
    let (resolved_mode, resolved_id, resolved_label) =
        crate::enhance_prep::resolved_summary(&resolved_enh);
    let auto_enh = crate::rewrite_policy::resolve_enhancer(
        &crate::rewrite_policy::EnhancementChoice::Auto,
        &tool_id,
        schema,
        None,
    )
    .unwrap_or(crate::rewrite_policy::ResolvedEnhancer::Ineligible);
    let (_, auto_id, auto_label) = crate::enhance_prep::resolved_summary(&auto_enh);
    let mut payload = json!({
        "rev": rev, "name": asset.name,
        "tool": tool_id,
        "source": if use_enhanced { "enhanced" } else { "original" },
        "original": { "prompt": original, "negative_prompt": manual },
        "enhanced": enhanced,
        "effective": ContextPrompt {
            prompt: Some(positive.filter(|_| in_force).unwrap_or(original)),
            negative_prompt: if supports_negative { negative.filter(|_| in_force).or(manual).filter(|s| !s.trim().is_empty()) } else { None },
            beats: enhanced.text.beats.filter(|_| in_force),
        },
        "enhancement": {
            "eligible": !matches!(auto_enh, crate::rewrite_policy::ResolvedEnhancer::Ineligible),
            "choice": choice.basis_key(),
            "mode": resolved_mode,
            "rewriter": resolved_id,
            "rewriter_label": resolved_label,
            "auto_rewriter": auto_id,
            "auto_rewriter_label": auto_label,
        },
        "model_key": (!private_model && !is_auto).then_some(prepared.model_key),
        "model_redacted": private_model,
        "supports_negative": supports_negative,
        "workflow": schema.map(|schema| workflow(asset, schema)),
        "default_model": schema.and_then(|schema| schema.model.as_ref()?.default.as_deref()).filter(|m| public_reference(m)),
        "schema_source": if schema.is_some() { "installed" } else { "fallback" },
        "profile": prepared.profile.id,
        "profile_label": prepared.profile.label,
        "edit_mode": prepared.profile.edit_mode,
        "request": prepared.request,
        // The reference labels a rewrite must keep, or it is refused.
        "preserve": prepared.labels,
        "image_digests": images, "image_limit": crate::vlm::picture_limit(crate::vlm::QWEN4_ASK),
        "messages": { "system": prepared.system, "user": prepared.user },
        "temperature": prepared.profile.temperature, "max_tokens": prepared.max_tokens,
    });
    if let Some(expert) = expert {
        payload["expert"] = json!(expert);
    }
    if let Some(lineage) = lineage {
        payload["lineage"] = json!(lineage);
    }
    if let Some(guide) = guide {
        payload["guide"] = json!({
            "lineage": guide.lineage,
            "family": guide.family,
            "summary": guide.summary,
            "dialect": guide.prompting.dialect,
        });
    }
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        hub::ModelTags,
        project::{
            folder::{Folder, Lock},
            written::{Boxed, Written},
        },
    };

    #[test]
    fn enhanced_context_keeps_explicit_false_zero_and_only_nonempty_beats() {
        let mut draft = EnhancedPrompt {
            prompt: Some("Fog lifts.".into()),
            beats: Some(vec!["First shot".into(), "Second shot".into()]),
            rewriter: Some("native".into()),
            rewriter_label: Some("Native".into()),
            checkpoint: Some("example/model@1".into()),
            reused: Some(false),
            timing_ms: Some(0),
            manual: Some(false),
            ..Default::default()
        };
        let view = json!(EnhancedContext::new(Some(&draft)));
        assert_eq!(view, json!({
            "prompt": "Fog lifts.", "negative_prompt": null,
            "beats": ["First shot", "Second shot"],
            "rewriter": "native", "rewriter_label": "Native", "checkpoint": "example/model@1",
            "reused": false, "timing_ms": 0, "manual": false,
        }));
        draft.beats = Some(vec!["  ".into()]);
        assert!(json!(EnhancedContext::new(Some(&draft))).get("beats").is_none());
    }

    #[test]
    fn saved_context_matches_live_messages_before_backend_selection() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let cache = ModelTags::load(dir.path());
        let pony_card: ::api::hub::types::ModelCard = serde_json::from_value(json!({
            "model": {
                "org": "studio",
                "name": "pony-v6",
                "tags": ["dialect:pony", "sdxl"]
            }
        }))
        .unwrap();
        cache.record_card("https://tensorhub.com", &pony_card);
        let mut lock = Lock::default();
        // The reference and endpoint cases need live targets. A missing or
        // discarded numbered take must not select Ref2VA (cl-1436).
        lock.asset_mut("hero", "image").versions.push(crate::project::folder::Version {
            number: 2,
            files: crate::project::folder::Files::from([("image".into(), format!("sha256:{}", "a".repeat(64)))]),
            ..Default::default()
        });
        for (tool, field, draft, profile, rule) in [
            (
                "minimax-h3/generate",
                "summary",
                "Slow crane up.",
                "minimax-h3",
                "pure T2VA",
            ),
            (
                "minimax-h3/generate",
                "summary",
                "Follow <hero.3>.",
                "minimax-h3",
                "pure T2VA",
            ),
            (
                "minimax-h3/generate",
                "summary",
                "Follow <hero.2>.",
                "minimax-h3",
                "retention_analysis:",
            ),
            (
                "minimax-h3/generate",
                "beats.0.description",
                "<first-frame:hero> to <last-frame:end>",
                "minimax-h3",
                "role=last_frame",
            ),
            (
                "minimax-h3/edit",
                "summary",
                "Follow the plate.",
                "minimax-h3-edit",
                "background continuity",
            ),
            (
                "qwen-image-2/image",
                "instructions",
                "Relight <edit:hero>.",
                "qwen-image-2-edit",
                "preserving all untouched",
            ),
            (
                "sdxl/image",
                "instructions",
                "A boat, no rain.",
                "dialect-pony",
                "NEGATIVE:",
            ),
        ] {
            let mut fields = vec![
                ("tool".into(), json!(tool)),
                ("aspect_ratio".into(), json!("16:9")),
            ];
            if field.starts_with("beats.") {
                fields.push(("beats".into(), json!([{"description": draft}])));
                fields.push((
                    "enhanced".into(),
                    json!({"minimax-h3/generate": {"prompt": "unrelated"}}),
                ));
            } else {
                fields.push((field.into(), json!(draft)));
            }
            if tool == "minimax-h3/edit" {
                fields.push(("plate".into(), json!("<guide.1>")));
                fields.push(("edit".into(), json!("motion_transfer")));
            }
            if tool == "sdxl/image" {
                fields.push((
                    "models".into(),
                    json!({"model": {"ref":"studio/pony-v6@1.2.3"}}),
                ));
            }
            let written = Written {
                head: vec![],
                boxes: vec![
                    Boxed {
                        id: "id".into(),
                        name: "shot".into(),
                        fields,
                        at: None,
                    },
                    Boxed {
                        id: "end".into(),
                        name: "end".into(),
                        fields: vec![("node_kind".into(), json!("image"))],
                        at: None,
                    },
                    Boxed {
                        id: "hero".into(),
                        name: "hero".into(),
                        fields: vec![
                            ("node_kind".into(), json!("image")),
                            ("description".into(), json!("Striped jacket.")),
                        ],
                        at: None,
                    },
                ],
            };
            let doc = Doc::of(&folder, &written, &lock).unwrap();
            let project = RewriteProject {
                folder: &folder,
                doc: &doc,
                lock: &lock,
                cache: &cache,
                hub: "https://tensorhub.com".into(),
            };
            let schema = ::api::builtins::tool_of(tool).unwrap();
            let saved = context(
                &project,
                &doc.assets[0],
                Some(&schema),
                Asked {
                    field: field.into(),
                    source: Source::Active,
                },
                "rev",
            )
            .unwrap();
            let live = serde_json::from_value(json!({
                "asset": "shot", "tool": tool, "field": field, "prompt": draft, "aspect_ratio": "16:9", "mode": "auto"
            }))
            .unwrap();
            let prepared = project.prepare(live, tool.into(), Some(&schema));
            assert_eq!(saved["tool"], tool);
            assert_eq!(saved["supports_negative"], prepared.request.supports_negative);
            assert_eq!(saved["messages"]["system"], prepared.system);
            assert_eq!(saved["messages"]["user"], prepared.user);
            assert_eq!(saved["request"], json!(prepared.request));
            assert_eq!(saved["max_tokens"], prepared.max_tokens);
            assert_eq!(saved["profile"], profile);
            assert!(
                prepared.system.contains(rule),
                "{tool} {field}: {}",
                prepared.system
            );
            assert!(!saved.to_string().contains("unrelated"));
            if tool == "minimax-h3/edit" {
                let workflow = &saved["workflow"];
                assert_eq!(workflow["media_slots"]["plate"], json!(["<guide.1>"]));
                assert_eq!(workflow["edit"], "motion_transfer");
                assert!(
                    workflow["edit_adapter"]
                        .as_str()
                        .unwrap()
                        .contains("motion-transfer")
                );
                assert_eq!(saved["image_digests"], json!([]));
                assert!(!prepared.system.contains("<guide.1>"));
            }
        }
    }

    #[test]
    fn missing_schema_redacts_provider_and_ignores_inactive_model_slots() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let cache = ModelTags::load(dir.path());
        let pony_card: ::api::hub::types::ModelCard = serde_json::from_value(json!({
            "model": {
                "org": "studio",
                "name": "pony-v6",
                "tags": ["dialect:pony", "sdxl"]
            }
        }))
        .unwrap();
        cache.record_card("https://tensorhub.com", &pony_card);
        let lock = Lock::default();
        let written = Written {
            head: vec![],
            boxes: vec![Boxed {
                id: "id".into(),
                name: "shot".into(),
                at: None,
                fields: vec![
                    ("tool".into(), json!("sdxl/image")),
                    ("instructions".into(), json!("")),
                    (
                        "models".into(),
                        json!({"model": {"ref": "https://example.invalid/checkpoint?token=hidden"}}),
                    ),
                    ("negative_prompt".into(), json!("fog")),
                    (
                        "enhanced".into(),
                        json!({"sdxl/image": {"prompt": "inactive"}}),
                    ),
                ],
            }],
        };
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let project = RewriteProject {
            folder: &folder,
            doc: &doc,
            lock: &lock,
            cache: &cache,
            hub: "https://tensorhub.com".into(),
        };
        let get = |field: &str| {
            context(
                &project,
                &doc.assets[0],
                None,
                Asked {
                    field: field.into(),
                    source: Source::Active,
                },
                "rev",
            )
        };
        let saved = get("instructions").unwrap();
        assert_eq!(saved["schema_source"], "fallback");
        assert_eq!(saved["model_redacted"], true);
        assert!(saved["model_key"].is_null());
        assert_eq!(saved["source"], "original");
        assert_eq!(saved["effective"]["negative_prompt"], "fog");
        assert!(!saved.to_string().contains("hidden"));
        assert!(!saved.to_string().contains("inactive"));
        assert_eq!(
            get("models.model.ref").unwrap_err().code,
            "prompt_field_invalid"
        );
    }

    #[test]
    fn cached_tensorhub_expert_and_enhanced_prompt_match_live_rewrite() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let hub = "https://tensorhub.com";
        let cache = ModelTags::load(dir.path());
        let pony_card: ::api::hub::types::ModelCard = serde_json::from_value(json!({
            "model": {
                "org": "studio",
                "name": "pony-v6",
                "tags": ["dialect:pony", "sdxl"]
            }
        }))
        .unwrap();
        cache.record_card("https://tensorhub.com", &pony_card);
        let checkpoint_card: ::api::hub::types::ModelCard = serde_json::from_value(json!({
            "model": {
                "org": "studio",
                "name": "cel-shade-xl",
                "tags": ["anime"],
                "expert": {
                    "summary": "Cel-shaded anime checkpoint",
                    "prompting": {
                        "dialect": "illustrious",
                        "rules": "Use concise Danbooru tags.",
                        "avoid": ["blurry filler"]
                    }
                }
            }
        }))
        .unwrap();
        cache.record_card(hub, &checkpoint_card);

        let default_card: ::api::hub::types::ModelCard = serde_json::from_value(json!({
            "model": {
                "org": "qwen",
                "name": "qwen-image-2.1",
                "tags": ["photoreal"],
                "expert": {
                    "summary": "Qwen Image 2.1 base",
                    "prompting": {
                        "dialect": "natural",
                        "rules": "Describe materials and three depth layers."
                    }
                }
            }
        }))
        .unwrap();
        cache.record_card(hub, &default_card);

        let lock = Lock::default();
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "still-id".into(),
                    name: "still".into(),
                    at: None,
                    fields: vec![
                        ("tool".into(), json!("sdxl/image")),
                        ("instructions".into(), json!("A fox beside <hero>")),
                        ("negative_prompt".into(), json!("rain")),
                        (
                            "models".into(),
                            json!({"model": {"ref": "studio/cel-shade-xl@0.1.0"}}),
                        ),
                        (
                            "enhanced".into(),
                            json!({
                                "sdxl/image@studio/cel-shade-xl": {
                                    "prompt": "masterpiece, <hero>, red fox in snow",
                                    "negative_prompt": "blurry, rain",
                                    "active": true
                                }
                            }),
                        ),
                    ],
                },
                Boxed {
                    id: "default-id".into(),
                    name: "qwen_shot".into(),
                    at: None,
                    fields: vec![
                        ("tool".into(), json!("qwen-image-2/image")),
                        ("instructions".into(), json!("A glass greenhouse at dusk")),
                    ],
                },
                Boxed {
                    id: "hero-id".into(),
                    name: "hero".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("description".into(), json!("Scout in a blue coat.")),
                    ],
                },
            ],
        };
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let project = RewriteProject {
            folder: &folder,
            doc: &doc,
            lock: &lock,
            cache: &cache,
            hub: hub.into(),
        };

        // Explicit checkpoint override + shown enhanced entry + cached ModelExpert.
        let sdxl_schema = ::api::builtins::tool_of("sdxl/image").unwrap();
        let saved = context(
            &project,
            &doc.assets[0],
            Some(&sdxl_schema),
            Asked {
                field: "instructions".into(),
                source: Source::Enhanced,
            },
            "rev",
        )
        .unwrap();
        assert_eq!(saved["tool"], "sdxl/image");
        assert_eq!(saved["model_key"], "sdxl/image@studio/cel-shade-xl");
        assert_eq!(saved["supports_negative"], true);
        assert_eq!(saved["source"], "enhanced");
        assert_eq!(
            saved["original"],
            json!({"prompt": "A fox beside <hero>", "negative_prompt": "rain"})
        );
        assert_eq!(
            saved["enhanced"],
            json!({"prompt": "masterpiece, <hero>, red fox in snow", "negative_prompt": "blurry, rain"})
        );
        // Shown, but written from nothing known (no basis): a render sends the Original.
        assert_eq!(saved["effective"], saved["original"]);
        assert_eq!(saved["profile"], "dialect-illustrious");
        assert_eq!(saved["lineage"], "sdxl:illustrious");
        assert_eq!(saved["guide"]["lineage"], "sdxl:illustrious");
        assert_eq!(saved["guide"]["dialect"], "danbooru");
        assert_eq!(saved["expert"]["summary"], "Cel-shaded anime checkpoint");
        assert_eq!(saved["expert"]["prompting"]["dialect"], "illustrious");
        assert_eq!(saved["request"]["expert"], saved["expert"]);
        let system = saved["messages"]["system"].as_str().unwrap();
        assert!(system.contains(
            "CHECKPOINT NOTES (from TensorHub — do not override the model's required template or reference syntax above):"
        ));
        assert!(system.contains("Use concise Danbooru tags."));
        assert!(system.contains("blurry filler"));
        assert!(system.contains("NEGATIVE:"));

        // Parity with live RewriteProject::prepare on the same inputs.
        let live: RewriteHttpRequest = serde_json::from_value(json!({
            "asset": "still",
            "tool": "sdxl/image",
            "field": "instructions",
            "prompt": "masterpiece, <hero>, red fox in snow",
            "mode": "polish"
        }))
        .unwrap();
        let prepared = project.prepare(live, "sdxl/image".into(), Some(&sdxl_schema));
        assert_eq!(saved["messages"]["system"], prepared.system);
        assert_eq!(saved["messages"]["user"], prepared.user);
        assert_eq!(saved["request"], json!(prepared.request));

        // Tool default model fallback resolves cached ModelExpert when no override is set.
        let qwen_schema = ::api::builtins::tool_of("qwen-image-2/image").unwrap();
        let qwen_saved = context(
            &project,
            &doc.assets[1],
            Some(&qwen_schema),
            Asked {
                field: "instructions".into(),
                source: Source::Active,
            },
            "rev",
        )
        .unwrap();
        assert_eq!(qwen_saved["model_key"], "qwen-image-2/image");
        assert_eq!(qwen_saved["lineage"], "qwen-image-2");
        assert_eq!(qwen_saved["guide"]["lineage"], "qwen-image-2");
        assert_eq!(qwen_saved["supports_negative"], false);
        assert_eq!(qwen_saved["expert"]["summary"], "Qwen Image 2.1 base");
        assert!(
            qwen_saved["messages"]["system"]
                .as_str()
                .unwrap()
                .contains("Describe materials and three depth layers.")
        );
    }

    #[test]
    fn cozy_auto_node_reports_original_prompt_and_resolved_mentions_gracefully() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let cache = ModelTags::load(dir.path());
        let pony_card: ::api::hub::types::ModelCard = serde_json::from_value(json!({
            "model": {
                "org": "studio",
                "name": "pony-v6",
                "tags": ["dialect:pony", "sdxl"]
            }
        }))
        .unwrap();
        cache.record_card("https://tensorhub.com", &pony_card);
        let lock = Lock::default();
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "auto-id".into(),
                    name: "auto_shot".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!("cozy/auto")),
                        (
                            "instructions".into(),
                            json!("Studio portrait of <hero> in rain"),
                        ),
                        ("aspect_ratio".into(), json!("3:4")),
                        (
                            "enhanced".into(),
                            json!({"flux-2/image": {"prompt": "routed prompt"}}),
                        ),
                    ],
                },
                Boxed {
                    id: "hero-id".into(),
                    name: "hero".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("character")),
                        (
                            "description".into(),
                            json!("Tall ranger in a waxed canvas coat."),
                        ),
                    ],
                },
            ],
        };
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let project = RewriteProject {
            folder: &folder,
            doc: &doc,
            lock: &lock,
            cache: &cache,
            hub: "https://tensorhub.com".into(),
        };
        let schema = ::api::calcifer::tool::auto_tool("image");
        let saved = context(
            &project,
            &doc.assets[0],
            Some(&schema),
            Asked {
                field: "instructions".into(),
                source: Source::Active,
            },
            "rev",
        )
        .unwrap();
        assert_eq!(saved["tool"], "cozy/auto");
        assert_eq!(saved["request"]["tool"], "cozy/auto");
        assert!(saved["model_key"].is_null());
        assert_eq!(saved["supports_negative"], false);
        assert_eq!(saved["request"]["supports_negative"], false);
        assert_eq!(saved["source"], "original");
        assert_eq!(
            saved["original"],
            json!({"prompt": "Studio portrait of <hero> in rain", "negative_prompt": null})
        );
        assert_eq!(
            saved["enhanced"],
            json!({"prompt": null, "negative_prompt": null})
        );
        assert_eq!(saved["effective"], saved["original"]);
        assert_eq!(saved["preserve"], json!(["image 1"]));
        assert_eq!(saved["request"]["mentions"][0]["key"], "hero");
        assert_eq!(
            saved["request"]["mentions"][0]["description"],
            "Tall ranger in a waxed canvas coat."
        );
        assert!(
            saved["messages"]["system"]
                .as_str()
                .unwrap()
                .contains("Tall ranger in a waxed canvas coat.")
        );
        assert!(saved.get("expert").is_none());

        let err = context(
            &project,
            &doc.assets[0],
            Some(&schema),
            Asked {
                field: "instructions".into(),
                source: Source::Enhanced,
            },
            "rev",
        )
        .unwrap_err();
        assert_eq!(err.code, "prompt_enhanced_missing");
    }
}
