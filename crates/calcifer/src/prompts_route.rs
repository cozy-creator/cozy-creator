//! `POST /v1/prompts/route`: standalone Qwen4-35B auto-router endpoint (`#4550`).
//!
//! Inspects user intent + optional attached references + Calcifer's synced TensorHub expert
//! catalog + official lineage prompt guides (`crates/api/guides/lineages.json`), and returns exact
//! chosen `{ model, checkpoint, loras, params, positive_prompt, negative_prompt, rationale }`.
use std::{collections::BTreeMap, sync::Arc};

use ::api::{
    calcifer::project::{AutoBetter, AutoRouteLora},
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{State, rejection::BytesRejection},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    api::{Api, Refusal, parse},
    router::{AutoRoutePlan, RouteInput, RouteMention},
    vlm::VlmBackend,
};

const MAX_PROMPT_BYTES: usize = 65_536;

/// Optional attached input/reference descriptor supplied to `POST /v1/prompts/route`.
#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct PromptRouteReference {
    #[serde(default)]
    pub(crate) key: String,
    #[serde(default)]
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) asset_type: Option<String>,
    #[serde(default)]
    pub(crate) description: Option<String>,
}

/// Request payload for `POST /v1/prompts/route`.
#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct PromptRouteRequest {
    /// Raw user prompt intent.
    pub(crate) prompt: String,
    /// Optional target media kind (`"image"`, `"video"`, or `"audio"`).
    #[serde(default)]
    pub(crate) kind: Option<String>,
    /// Without `kind`, what it says of it: `t2v`, `i2v` and the like make a video, `tts` and `music` audio, anything else a picture.
    #[serde(default)]
    pub(crate) capability: Option<String>,
    /// Optional model selection (defaults to `"auto"`).
    #[serde(default)]
    pub(crate) model: Option<String>,
    /// Optional project id, name, or path (used to resolve ready GPU machines and project tools).
    #[serde(default)]
    pub(crate) project: Option<String>,
    /// Optional Hub origin override.
    #[serde(default)]
    pub(crate) hub: Option<String>,
    /// Optional explicit user-set parameters (`aspect_ratio`, `megapixels`, `duration`, `seed`).
    #[serde(default)]
    pub(crate) params: Map<String, Value>,
    /// Optional attached references / inputs.
    #[serde(default, alias = "inputs")]
    pub(crate) references: Vec<PromptRouteReference>,
    /// Force a fresh TensorHub expert catalog refresh before routing.
    #[serde(default)]
    pub(crate) refresh_catalog: bool,
}

/// Response payload for `POST /v1/prompts/route`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct PromptRouteResponse {
    /// Observed placement and queue priority of the router itself.
    #[serde(flatten)]
    pub(crate) execution: crate::vlm::ChatExecution,
    /// Chosen concrete model/tool identifier (same as `tool`).
    pub(crate) model: String,
    /// Concrete installed tool ID (e.g. `"qwen-image-2/image"`, `"sdxl/image"`).
    pub(crate) tool: String,
    /// Deterministic per-model key (`<tool>` or `<tool>@<checkpoint>`).
    pub(crate) model_key: String,
    /// Optional chosen fine-tune checkpoint reference.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) checkpoint: Option<String>,
    /// Chosen LoRAs with validated strengths and trigger words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) loras: Vec<AutoRouteLora>,
    /// Whitelisted tool parameters (preserving user-set params).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) params: BTreeMap<String, Value>,
    /// Compiled model-native positive prompt.
    pub(crate) positive_prompt: String,
    /// Optional compiled negative prompt (only when supported by chosen tool/lineage).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) negative_prompt: Option<String>,
    /// Concise rationale for the selected model, checkpoint, and LoRAs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rationale: Option<String>,
    /// The model that would have suited better, but can't run now or isn't on this computer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) better: Option<AutoBetter>,
    /// Router model identifier (e.g. Qwen4-35B checkpoint name).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) router_model: Option<String>,
    /// Any non-fatal routing/validation warnings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) warnings: Vec<String>,
}

impl PromptRouteResponse {
    fn new(plan: AutoRoutePlan, execution: crate::vlm::ChatExecution) -> Self {
        Self {
            execution,
            model: plan.tool.clone(),
            tool: plan.tool,
            model_key: plan.model_key,
            checkpoint: plan.provenance.checkpoint,
            loras: plan.provenance.loras,
            params: plan.params,
            positive_prompt: plan.prompt,
            negative_prompt: plan.negative_prompt,
            rationale: plan.provenance.rationale,
            better: plan.provenance.better,
            router_model: plan.provenance.router_model,
            warnings: plan.provenance.warnings,
        }
    }
}

pub(crate) fn infer_kind(kind: Option<&str>, capability: Option<&str>) -> Result<String, Error> {
    if let Some(raw) = kind.map(str::trim).filter(|s| !s.is_empty()) {
        let norm = raw.to_ascii_lowercase();
        if matches!(norm.as_str(), "image" | "video" | "audio") {
            return Ok(norm);
        }
        return Err(Error::new(
            Kind::Validation,
            "auto_kind_invalid",
            "Auto routing supports image, video, or audio.",
        ));
    }
    if let Some(cap) = capability.map(str::trim).filter(|s| !s.is_empty()) {
        let norm = cap.to_ascii_lowercase();
        if matches!(norm.as_str(), "t2v" | "i2v" | "ref2v" | "v2v" | "flf2v") {
            return Ok("video".to_owned());
        }
        if matches!(norm.as_str(), "tts" | "t2a" | "audio" | "music") {
            return Ok("audio".to_owned());
        }
    }
    Ok("image".to_owned())
}

/// `POST /v1/prompts/route`
pub(crate) async fn route(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<PromptRouteResponse>, Refusal> {
    let asked: PromptRouteRequest = parse(&body?)?;
    let prompt = asked.prompt.trim().to_owned();
    if prompt.is_empty() {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "auto_prompt_empty",
            "Write a prompt before routing.",
        )));
    }
    if prompt.len() > MAX_PROMPT_BYTES {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "auto_prompt_too_long",
            format!("Prompt exceeds the {MAX_PROMPT_BYTES}-byte limit for Auto routing."),
        )));
    }

    if let Some(model) = asked
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !model.eq_ignore_ascii_case("auto")
        && !::api::calcifer::tool::is_auto(model)
    {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "auto_model_not_auto",
            format!(
                "POST /v1/prompts/route is opt-in for model=\"auto\" (got {model:?}); call explicit models directly."
            ),
        )));
    }

    let node_kind = infer_kind(asked.kind.as_deref(), asked.capability.as_deref()).map_err(Refusal)?;

    let project_id = match asked
        .project
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(named) => Some(
            api.projects
                .store(&api, named)
                .await
                .map_err(Refusal)?
                .project_id()
                .to_owned(),
        ),
        None => None,
    };

    // Its project's choice of machines may be passed over: said with the answer.
    let placed = crate::placement::candidates(&api, &crate::placement::Work::for_project(project_id.as_deref())).map_err(Refusal)?;
    let backend = VlmBackend::resolve(&api, project_id.as_deref()).map_err(Refusal)?;

    let mentions: Vec<RouteMention> = asked
        .references
        .into_iter()
        .filter(|r| !r.key.trim().is_empty())
        .map(|r| RouteMention {
            key: r.key.trim().to_owned(),
            role: if r.role.trim().is_empty() {
                "reference".to_owned()
            } else {
                r.role.trim().to_owned()
            },
            kind: if r.kind.trim().is_empty() {
                "image".to_owned()
            } else {
                r.kind.trim().to_owned()
            },
            asset_type: r.asset_type,
            description: r.description,
        })
        .collect();

    let user_params: Map<String, Value> = asked
        .params
        .into_iter()
        .filter(|(_, v)| !v.is_null())
        .collect();

    let input = RouteInput {
        node_kind,
        original_prompt: prompt,
        mentions,
        user_params,
        images: Vec::new(),
        on: placed.machines.clone(),
    };
    let hub = asked.hub.as_deref().unwrap_or("");
    let prepared = crate::router::prepare_route_with_api(&api, project_id.as_deref(), hub, input, asked.refresh_catalog).await.map_err(Refusal)?;
    let (ranked, execution) = crate::router::route(&backend, &prepared, ::api::machine::Priority::Interactive, Default::default(), Some(api.stop_signal())).await.map_err(Refusal)?;
    let plan = crate::project::auto::settle(&api, hub, &placed.machines, ranked, None).await;

    let mut answer = PromptRouteResponse::new(plan, execution);
    answer.warnings.extend(placed.warnings);
    Ok(Json(answer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_route_facts_are_top_level_and_missing_evidence_is_omitted() {
        let plan = AutoRoutePlan {
            tool: "sdxl/image".into(),
            title: "SDXL".into(),
            model_key: "sdxl/image".into(),
            prompt_field: "prompt".into(),
            models_override: None,
            lora_override: None,
            params: BTreeMap::new(),
            prompt: "Lighthouse".into(),
            negative_prompt: None,
            provenance: Default::default(),
            unasked: false,
        };
        let response = |execution| {
            serde_json::to_value(PromptRouteResponse::new(plan.clone(), execution)).unwrap()
        };
        let absent = response(Default::default());
        assert_eq!(absent["model"], "sdxl/image");
        assert!(absent.get("executed_machine").is_none());
        assert!(absent.get("effective_priority").is_none());

        let observed = response(crate::vlm::ChatExecution {
            executed_machine: Some("gpu-a".into()),
            effective_priority: Some(::api::machine::Priority::Interactive),
        });
        assert_eq!(observed["executed_machine"], "gpu-a");
        assert_eq!(observed["effective_priority"], "interactive");
    }

    #[test]
    fn infer_kind_maps_video_and_audio_capabilities() {
        assert_eq!(infer_kind(None, Some("t2v")).unwrap(), "video");
        assert_eq!(infer_kind(None, Some("i2v")).unwrap(), "video");
        assert_eq!(infer_kind(None, Some("t2i")).unwrap(), "image");
        assert_eq!(infer_kind(None, None).unwrap(), "image");
        assert_eq!(infer_kind(Some("video"), Some("t2i")).unwrap(), "video");
        assert!(infer_kind(Some("text"), None).is_err());
    }
}
