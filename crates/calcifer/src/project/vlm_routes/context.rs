//! Read-only inspection of a node's saved prompt inputs (`GET /v1/projects/{id}/assets/{name}/prompt-context`).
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

use super::collect_context_from_prompts;
use crate::{
    api::{Api, Refusal},
    project::{
        Doc,
        folder::{Folder, Lock},
        format::{self, Asset, PRIMARY_PROMPT_FIELDS},
        graph, nodes, vault,
    },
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
    let hub = api.machines.hubs.default_origin();
    let result = context(
        &project.folder,
        &doc,
        &snapshot.lock,
        &api.machines.hubs.model_tags,
        &hub,
        i,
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
        "Choose a positive prompt field on this node, such as prompt.",
    )
}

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

fn public_reference(model: &str) -> bool {
    let (reference, _) = ::api::model_ref::components(model);
    matches!(
        ModelRef::parse(reference),
        Ok(ModelRef::Hub { .. } | ModelRef::Checkpoint { .. } | ModelRef::Local(_))
    )
}

fn infer_asset_model(asset: &Asset) -> Option<String> {
    format::primary_model_ref(asset.made.get("models"))
        .or_else(|| format::primary_model_ref(asset.inputs.get("checkpoint")))
        .or_else(|| format::primary_model_ref(asset.inputs.get("model")))
}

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

#[derive(Serialize)]
struct ContextPrompt<'a> {
    prompt: Option<&'a str>,
    negative_prompt: Option<&'a str>,
}

#[allow(clippy::too_many_arguments)]
fn context(
    folder: &Folder,
    doc: &Doc,
    lock: &Lock,
    cache: &crate::hub::ModelTags,
    hub: &str,
    asset_idx: usize,
    schema: Option<&Tool>,
    asked: Asked,
    rev: &str,
) -> Result<Value, Error> {
    let asset = &doc.assets[asset_idx];
    let fields = schema.map(|tool| tool.fields.as_slice());
    let written = asset.written.as_ref().unwrap_or(&asset.inputs);
    let (original, primary) = saved_field(written, fields, &asked.field)?;
    let stand = doc.stand(lock);
    let enhanced_in_force = primary
        .then(|| doc.enhanced_in_force(asset_idx, &stand))
        .flatten();
    if matches!(asked.source, Source::Enhanced) && enhanced_in_force.is_none() {
        return Err(Error::new(
            Kind::Validation,
            "prompt_enhanced_missing",
            "No fresh enhanced prompt is saved for this node yet.",
        ));
    }
    let use_enhanced = matches!(asked.source, Source::Active | Source::Enhanced)
        && enhanced_in_force.is_some();
    let manual_neg = primary
        .then(|| written.get("negative_prompt").and_then(Value::as_str))
        .flatten();
    let tool_id = asset.tool.clone().unwrap_or_default();
    let is_auto = tool::is_auto(&tool_id);
    let raw_model = infer_asset_model(asset);
    let private_model = raw_model
        .as_deref()
        .is_some_and(|model| !public_reference(model));
    let public_model = (!private_model).then_some(raw_model).flatten();
    let model_key = format::model_key(
        &tool_id,
        public_model.as_deref().map(|m| json!(m)).as_ref(),
    );
    let supports_negative = match schema {
        Some(held) => held.fields.iter().any(|f| f.field == "negative_prompt"),
        None => ::api::builtins::tool_of(&tool_id)
            .is_some_and(|t| t.fields.iter().any(|f| f.field == "negative_prompt")),
    };
    let tags = doc.tags(asset_idx).map_or(&[][..], Vec::as_slice);
    let expanded = doc.expand_text_mentions(original, tags);
    let (mentions, image_targets, _) = collect_context_from_prompts(
        folder,
        doc,
        lock,
        &stand,
        Some(asset_idx),
        &[expanded.as_str()],
        tags,
        true,
    )?;
    let images: Vec<_> = image_targets.iter().map(|(sha, _)| sha).collect();
    let expert = public_model
        .as_deref()
        .and_then(|model| cache.expert_for(hub, model));

    let effective_prompt = if use_enhanced {
        enhanced_in_force
            .and_then(|ep| ep.prompt_non_empty())
            .or(Some(original))
    } else {
        Some(original)
    };
    let effective_neg = if supports_negative {
        if use_enhanced {
            enhanced_in_force
                .and_then(|ep| ep.negative_non_empty())
                .or_else(|| manual_neg.filter(|s| !s.trim().is_empty()))
        } else {
            manual_neg.filter(|s| !s.trim().is_empty())
        }
    } else {
        None
    };

    let mut payload = json!({
        "rev": rev,
        "name": asset.name,
        "tool": tool_id,
        "source": if use_enhanced { "enhanced" } else { "original" },
        "original": { "prompt": original, "negative_prompt": manual_neg },
        "effective": ContextPrompt {
            prompt: effective_prompt,
            negative_prompt: effective_neg,
        },
        "model_key": (!private_model && !is_auto).then_some(model_key),
        "model_redacted": private_model,
        "supports_negative": supports_negative,
        "workflow": schema.map(|schema| workflow(asset, schema)),
        "default_model": schema
            .and_then(|schema| schema.model.as_ref()?.default.as_deref())
            .filter(|m| public_reference(m)),
        "schema_source": if schema.is_some() { "installed" } else { "fallback" },
        "mentions": mentions,
        "image_digests": images,
    });
    if let Some(expert) = expert {
        payload["expert"] = json!(expert);
    }
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        hub::ModelTags,
        project::written::{Boxed, Written},
    };

    #[test]
    fn missing_schema_redacts_provider_and_validates_prompt_field() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let cache = ModelTags::load(dir.path());
        let lock = Lock::default();
        let written = Written {
            head: vec![],
            boxes: vec![Boxed {
                id: "id".into(),
                name: "shot".into(),
                at: None,
                fields: vec![
                    ("tool".into(), json!("flux.3-klein/image")),
                    ("prompt".into(), json!("A red fox")),
                    (
                        "models".into(),
                        json!({"model": {"ref": "https://example.invalid/checkpoint?token=hidden"}}),
                    ),
                    ("negative_prompt".into(), json!("fog")),
                ],
            }],
        };
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let get = |field: &str| {
            context(
                &folder,
                &doc,
                &lock,
                &cache,
                "https://tensorhub.com",
                0,
                None,
                Asked {
                    field: field.into(),
                    source: Source::Active,
                },
                "rev",
            )
        };
        let saved = get("prompt").unwrap();
        assert_eq!(saved["schema_source"], "fallback");
        assert_eq!(saved["model_redacted"], true);
        assert!(saved["model_key"].is_null());
        assert_eq!(saved["source"], "original");
        assert_eq!(saved["effective"]["prompt"], "A red fox");
        // No built-in canvas tool takes a negative prompt: it's kept, not used.
        assert_eq!(saved["original"]["negative_prompt"], "fog");
        assert_eq!(saved["supports_negative"], false);
        assert!(saved["effective"]["negative_prompt"].is_null());
        assert!(!saved.to_string().contains("hidden"));
        assert_eq!(
            get("models.model.ref").unwrap_err().code,
            "prompt_field_invalid"
        );
    }

    #[test]
    fn cozy_auto_node_reports_original_prompt_and_resolved_mentions() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let cache = ModelTags::load(dir.path());
        let lock = Lock::default();
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "auto-id".into(),
                    name: "shot".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!("cozy/auto")),
                        ("prompt".into(), json!("Portrait of <hero> in rain")),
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
        let schema = ::api::calcifer::tool::auto_tool("image");
        let saved = context(
            &folder,
            &doc,
            &lock,
            &cache,
            "https://tensorhub.com",
            0,
            Some(&schema),
            Asked {
                field: "prompt".into(),
                source: Source::Original,
            },
            "rev",
        )
        .unwrap();
        assert_eq!(saved["name"], "shot");
        assert_eq!(saved["tool"], "cozy/auto");
        assert_eq!(saved["source"], "original");
        assert_eq!(saved["effective"]["prompt"], "Portrait of <hero> in rain");
        assert_eq!(saved["mentions"][0]["key"], "hero");
    }
}
