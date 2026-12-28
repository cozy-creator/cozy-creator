//! `POST /v1/projects/{id}/assets/{name}/shots/{shot}/segments`: a shot that's longer than its model makes in one go, divided by Qwen-4 into
//! the segments the model makes one after another (cl-1580, cl-1746). Nothing is saved: the answer goes on the shot as it's shown.
use std::sync::Arc;

use ::api::{calcifer::On, error::{Error, Kind}, machine::Priority};
use axum::{Json, body::Bytes, extract::{Path, State, rejection::BytesRejection}};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{Doc, format, graph, video_timeline, vault, vlm_routes::{project_cancel_signal, resolve_tool_interface}};
use crate::{api::{Api, Refusal, parse}, enhance::Place, vlm};

const DIVIDE: &str = "_/prompt-enhancer/divide";

/// As many as `divide` takes.
const MOST: usize = 64;

#[derive(Default, Deserialize)]
struct Ask {
    /// The machines it may use. None named: Calcifer picks.
    #[serde(default)]
    on: Vec<On>,
}

/// What `divide` answers (`prompt_enhancer::divide::Divided`).
#[derive(Deserialize)]
struct Divided {
    same: Value,
    segments: Vec<Words>,
    /// What the person should know of these words.
    #[serde(default)]
    warnings: Vec<String>,
}

#[derive(Deserialize)]
struct Words {
    happens: String,
    ends: String,
    #[serde(default)]
    in_picture: Option<Vec<String>>,
    #[serde(default)]
    place_in_picture: Option<bool>,
}

/// A shot as it's divided: where its segments begin and end, in frames of it, and what `divide` is asked.
struct Asked {
    from: u32,
    ends: Vec<u32>,
    input: Map<String, Value>,
}

/// What `divide` is asked of `shot` of the box called `name`. None: its model makes all of it in one go.
fn asked(api: &Api, doc: &Doc, name: &str, shot: &str) -> Result<Option<Asked>, Error> {
    let bad = |why: &str| format::invalid(format::VIDEO_TIMELINE, why.to_owned());
    let i = doc.find(name).ok_or_else(|| Error::new(Kind::Validation, "asset_unknown", format!("There's no box called {name} in this project.")))?;
    let asset = &doc.assets[i];
    let tool = asset.tool.as_deref().and_then(|tool| resolve_tool_interface(api, tool));
    let callable = tool.as_ref().and_then(|(_, _, function, interface)| interface.callables.iter().find(|callable| callable.name == *function));
    let Some((callable, goes)) = callable.and_then(|callable| Some((callable, video_timeline::goes_of(callable.goes_on.as_ref()?)?))) else {
        return Err(Error::new(Kind::NotFound, "one_go_only", format!("{} makes no video longer than it makes in one go.", asset.tool.as_deref().unwrap_or(name))));
    };
    let raw = asset
        .video_timeline
        .as_ref()
        .filter(|v| !v.is_null())
        .ok_or_else(|| bad("Save a video timeline first."))?;
    let timeline = video_timeline::parse(raw)?.ok_or_else(|| bad("Save a video timeline first."))?;
    if !timeline.edit_sources.is_empty() {
        return Err(bad("What changes a finished video is one part: only a new shot is divided."));
    }
    if !timeline.fps.equals_int(goes.fps) {
        return Err(bad(&format!("This model needs a timeline of {} fps.", goes.fps)));
    }
    // Support legacy v1 undivided spans (>362f) directly via raw JSON so Qwen-4 `divide`
    // continues working until retired in Phase 2 (`cl-1846`).
    let (span_start, span_end, span_prompt) = if raw.get("version").and_then(Value::as_u64) == Some(1) {
        let span = raw
            .get("generate")
            .and_then(Value::as_array)
            .and_then(|arr| arr.iter().find(|s| s.get("id").and_then(Value::as_str) == Some(shot)))
            .ok_or_else(|| bad("This shot isn't on the timeline any more."))?;
        let start = u32::try_from(span.get("start").and_then(Value::as_u64).unwrap_or(0)).unwrap_or(0);
        let end = u32::try_from(span.get("end").and_then(Value::as_u64).unwrap_or(0)).unwrap_or(0);
        let prompt = span.get("prompt").and_then(Value::as_str).unwrap_or_default().to_owned();
        (start, end, prompt)
    } else {
        let s = timeline
            .shot(shot)
            .ok_or_else(|| bad("This shot isn't on the timeline any more."))?;
        let start = timeline
            .clips
            .iter()
            .filter(|c| strassen_media::timeline::name_key(&c.shot_id) == strassen_media::timeline::name_key(&s.id))
            .map(|c| c.at)
            .min()
            .unwrap_or(0);
        (start, start + s.frames, s.prompt.clone())
    };
    if span_prompt.trim().is_empty() {
        return Err(bad("Say what happens in this shot first."));
    }
    let ends = goes.ends(span_end.saturating_sub(span_start), false);
    if ends.len() < 2 {
        return Ok(None);
    }
    if ends.len() > MOST {
        return Err(bad(&format!("A shot is at most {MOST} segments long, and this one would be {}.", ends.len())));
    }
    let tags = callable.tool.as_ref().map(|tool| tool.reserved.clone()).unwrap_or_default();
    // What the video model is shown needs no description.
    let mut pictures: Vec<String> = vec![];
    for said in graph::mentions(&span_prompt) {
        let shown = !doc.literal_tag(&tags, said)
            && graph::mention(said).and_then(|said| doc.find(said.name)).is_some_and(|j| matches!(doc.assets[j].kind.as_str(), "image" | "video"));
        if shown && !pictures.iter().any(|p| p == said) {
            pictures.push(said.to_owned());
        }
    }
    let seconds = |frame: u32| f64::from(frame) / f64::from(goes.fps);
    let segments: Vec<Value> = std::iter::once(&0).chain(&ends).zip(&ends).map(|(start, end)| json!({"start_s": seconds(*start), "end_s": seconds(*end)})).collect();
    let input = Map::from_iter([("prompt".into(), json!(span_prompt)), ("segments".into(), json!(segments)), ("pictures".into(), json!(pictures))]);
    Ok(Some(Asked { from: span_start, ends, input }))
}

pub(super) async fn divide_shot(
    State(api): State<Arc<Api>>,
    Path((id, name, shot)): Path<(String, String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Value>, Refusal> {
    let body = body?;
    let ask: Ask = if body.iter().all(u8::is_ascii_whitespace) { Ask::default() } else { parse(&body)? };
    let project = api.projects.get(&api, &id)?;
    let asked = {
        let _access = vault::admit_root(project.folder_root()).await.map_err(Refusal)?;
        project.require_view().map_err(Refusal)?;
        asked(&api, &Doc::load(&project.folder).map_err(Refusal)?, &name, &shot).map_err(Refusal)?
    };
    let Some(Asked { from, ends, input }) = asked else {
        return Ok(Json(json!({"segments": []})));
    };
    // Asked while a person types, as a rewrite made ahead is: only of an idle machine that has Qwen4, and nothing is rented or downloaded for
    // it. Refused, it's divided as it's rendered.
    let place = Place {
        project: Some(project.id.clone()), on: ask.on, hub: api.machines.hubs.default_origin(), priority: Priority::Batch,
        cancel: Some(project_cancel_signal(&api, &project.root)), ..Default::default()
    };
    let said = Box::pin(vlm::run_json_call(&api, place, DIVIDE, input)).await.map_err(Refusal)?;
    let answer = |why: String| Refusal(Error::new(Kind::Internal, "shot_divided", why));
    let Divided { same, segments, warnings } = serde_json::from_value(said).map_err(|error| answer(format!("The division can't be read: {error}")))?;
    if segments.len() != ends.len() {
        return Err(answer(format!("The shot was divided into {} segments, not {}.", segments.len(), ends.len())));
    }
    let segments: Vec<_> = std::iter::once(&0).chain(&ends).zip(&ends).zip(segments).map(|((start, end), Words { happens, ends, in_picture, place_in_picture })| {
        strassen_media::timeline::Segment { start: from + start, end: from + end, prompt: happens, ends, in_picture, place_in_picture }
    }).collect();
    Ok(Json(json!({"same": same, "segments": segments, "warnings": warnings})))
}
