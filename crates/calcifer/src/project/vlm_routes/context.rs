//! Inspect the saved draft using the live rewriter's preparation, stopping before any image
//! read or backend selection. The only query parameters are a field and a source, never text.
use std::sync::Arc;

use ::api::{
    calcifer::{
        node,
        tool::{FieldType, Tool, ToolField},
    },
    error::{Error, Kind},
    model_ref::ModelRef,
};
use axum::{
    Json,
    extract::{Path, Query, State},
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{MAX_REWRITE_IMAGES, MAX_REWRITE_PROMPT_BYTES, RewriteHttpRequest, RewriteProject};
use crate::{
    api::{Api, Refusal},
    project::{
        Doc,
        format::{Asset, PRIMARY_PROMPT_FIELDS},
        vault,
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
    Query(asked): Query<Asked>,
) -> Result<Json<Value>, Refusal> {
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
    let schema = toolbox::installed_tool(&api, tool);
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
    let text = match value.or(spec.default.as_ref()) {
        Some(v) => v.as_str().ok_or_else(invalid_field)?,
        None => "",
    };
    Ok((text, is_primary))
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
    let enhanced = asset.active_enhanced().filter(|_| primary);
    let positive = enhanced.and_then(|e| e.prompt_non_empty());
    let negative = enhanced.and_then(|e| e.negative_non_empty());
    let manual = primary
        .then(|| written.get("negative_prompt").and_then(Value::as_str))
        .flatten();
    let use_enhanced = match asked.source {
        Source::Active => positive.is_some(),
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
    };
    let tool = inputs.tool(&request);
    let mut prepared = inputs.prepare(request, tool, fields);
    // A provider URL may contain credentials. It can also appear inside the CRDT key.
    let private_model = prepared.request.model.as_deref().is_some_and(|model| {
        !matches!(
            ModelRef::parse(model),
            Ok(ModelRef::Hub { .. } | ModelRef::Checkpoint { .. } | ModelRef::Local(_))
        )
    });
    if private_model {
        prepared.request.model = None;
    }
    let supports_negative = prepared.request.supports_negative;
    let images: Vec<_> = prepared.image_targets.iter().map(|(sha, _)| sha).collect();
    Ok(json!({
        "rev": rev, "name": asset.name,
        "source": if use_enhanced { "enhanced" } else { "original" },
        "original": { "prompt": original, "negative_prompt": manual },
        "enhanced": { "prompt": positive, "negative_prompt": negative },
        "effective": {
            "prompt": positive.unwrap_or(original),
            "negative_prompt": if supports_negative { negative.or(manual).filter(|s| !s.trim().is_empty()) } else { None }
        },
        "model_key": (!private_model).then_some(prepared.model_key),
        "model_redacted": private_model,
        "schema_source": if schema.is_some() { "installed" } else { "fallback" },
        "profile": prepared.profile.id,
        "profile_label": prepared.profile.label,
        "edit_mode": prepared.profile.edit_mode,
        "request": prepared.request,
        "preserve": rewrite::extract_mention_tokens(draft),
        "image_digests": images, "image_limit": MAX_REWRITE_IMAGES,
        "messages": { "system": prepared.system, "user": prepared.user },
        "temperature": prepared.profile.temperature, "max_tokens": prepared.max_tokens,
    }))
}
