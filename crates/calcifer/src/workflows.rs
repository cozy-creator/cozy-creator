//! Calcifer proxy routes for detached sandboxed `.wasm` workflows (`WORKFLOWS_V1`, `#4590`):
//! - `POST /v1/workflows`
//! - `GET /v1/workflows`
//! - `GET /v1/workflows/{id}` (JSON or SSE stream)
//! - `DELETE /v1/workflows/{id}`
//!
//! Strictly accepts compiled `.wasm` binaries (`\0asm` magic, max 32 MiB) and proxies to the
//! selected machine (explicit `machine` / `?machine=` or default `local`).

use std::convert::Infallible;
use std::sync::Arc;

use api::{
    calcifer::{
        WorkflowEventKind, WorkflowList, WorkflowRequest, WorkflowState, decode_workflow_wasm,
        validate_workflow_id,
    },
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{
        Path, Query, State,
        rejection::{BytesRejection, QueryRejection},
    },
    http::{HeaderMap, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{self, KeepAlive, Sse},
    },
};
use futures_util::StreamExt as _;
use serde::Deserialize;

use crate::{
    api::{Api, Refusal},
    link::{Link, LinkError},
};

/// Maximum HTTP body size for `POST /v1/workflows` (48 MiB to carry a 32 MiB `.wasm` in base64).
pub(crate) const MAX_WORKFLOW_BODY: usize = 48 << 20;

#[derive(Default, Deserialize)]
pub(crate) struct WorkflowQuery {
    #[serde(default)]
    machine: Option<String>,
    #[serde(default)]
    after: u64,
}

fn wants_events(headers: &HeaderMap) -> bool {
    headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("text/event-stream"))
}

fn map_link_error(machine: &str, err: LinkError) -> Error {
    match err {
        LinkError::NotFound | LinkError::NoRun => Error::new(
            Kind::NotFound,
            "workflow_not_found",
            format!(
                "no workflow found on {machine} (or the machine does not support workflows_v1)"
            ),
        ),
        LinkError::Refused {
            code,
            message,
            remedy,
            next,
        } => {
            let kind = match code.as_str() {
                "workflow_not_found" => Kind::NotFound,
                "workflow_id_conflict" => Kind::Conflict,
                "wasm_runtime_disabled" => Kind::Unavailable,
                _ => Kind::Validation,
            };
            let mut e = Error::new(kind, code, message);
            if let Some(r) = remedy {
                e = e.remedy(r);
            }
            for n in next {
                e = e.next(n);
            }
            e
        }
        LinkError::Unauthorized(msg) => Error::new(Kind::Credential, "machine_unauthorized", msg),
        LinkError::Released(msg) => Error::new(Kind::Unavailable, "machine_released", msg),
        LinkError::Unreachable(msg) => Error::new(
            Kind::Unavailable,
            "machine_unreachable",
            format!("{machine}: {msg}"),
        ),
        LinkError::Unanswered(msg) => Error::new(
            Kind::Unavailable,
            "machine_unanswered",
            format!("{machine}: {msg}"),
        ),
        LinkError::Broken { code, message } => Error::new(Kind::Internal, code, message),
    }
}

async fn resolve_target_machine(
    api: &Arc<Api>,
    requested: Option<&str>,
) -> Result<(String, Link), Error> {
    let target = requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("local");
    if target == "local" {
        let _ = api.machines.local_up().await;
    }
    let (row, link) = api.machines.linked(target)?;
    Ok((row.name, link))
}

async fn resolve_workflow_machine(
    api: &Arc<Api>,
    id: &str,
    explicit: Option<&str>,
) -> Result<(String, Link), Error> {
    if let Some(name) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_target_machine(api, Some(name)).await;
    }
    let remembered = api
        .workflow_machines
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(id)
        .cloned();
    if let Some(name) = remembered {
        return resolve_target_machine(api, Some(&name)).await;
    }
    // Scan live linked machines to locate a workflow started before a Calcifer restart.
    let rows = api
        .machines
        .store()
        .live_machines()
        .map_err(|e| Error::internal("store_unreadable", e.to_string()))?;
    for row in rows {
        if let Ok(Some(link)) = api.calcifer.link(&row.name)
            && link.get_workflow(id).await.is_ok()
        {
            api.workflow_machines
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id.to_owned(), row.name.clone());
            return Ok((row.name, link));
        }
    }
    // Fallback to local if started.
    if let Ok((name, link)) = resolve_target_machine(api, Some("local")).await {
        return Ok((name, link));
    }
    Err(Error::not_found(
        "workflow_not_found",
        format!("no workflow named {id:?}"),
    ))
}

/// `POST /v1/workflows`: validate `.wasm` magic header and launch on the target machine.
pub(crate) async fn create(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let body = body.map_err(Refusal::from)?;
    let mut req: WorkflowRequest = serde_json::from_slice(&body).map_err(|e| {
        Refusal(Error::validation(
            "body_invalid",
            format!("Cannot read workflow request: {e}"),
        ))
    })?;
    // Fail loudly on raw `.py`/`.sh` or non-WASM payloads before forwarding to any machine.
    let _ = decode_workflow_wasm(&req.wasm_base64, req.wasm_sha256.as_deref())
        .map_err(|(code, msg)| Refusal(Error::validation(code, msg)))?;
    if !req.id.trim().is_empty() {
        validate_workflow_id(req.id.trim())
            .map_err(|(code, msg)| Refusal(Error::validation(code, msg)))?;
    }

    let requested_machine = req.machine.take();
    let (machine_name, link) = resolve_target_machine(&api, requested_machine.as_deref())
        .await
        .map_err(Refusal)?;
    let mut state = link
        .create_workflow(&req)
        .await
        .map_err(|e| Refusal(map_link_error(&machine_name, e)))?;
    state.machine = Some(machine_name.clone());
    api.workflow_machines
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(state.id.clone(), machine_name);
    Ok((StatusCode::CREATED, Json(state)).into_response())
}

/// `GET /v1/workflows`: list active and recent workflows across live machines (or `?machine=`).
pub(crate) async fn list(
    State(api): State<Arc<Api>>,
    query: Result<Query<WorkflowQuery>, QueryRejection>,
) -> Result<Json<WorkflowList>, Refusal> {
    let Query(query) = query.map_err(Refusal::from)?;
    if let Some(name) = query
        .machine
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (machine_name, link) = resolve_target_machine(&api, Some(name))
            .await
            .map_err(Refusal)?;
        let mut list = link
            .list_workflows()
            .await
            .map_err(|e| Refusal(map_link_error(&machine_name, e)))?;
        for wf in &mut list.workflows {
            wf.machine = Some(machine_name.clone());
        }
        return Ok(Json(list));
    }

    let rows = api
        .machines
        .store()
        .live_machines()
        .map_err(|e| Refusal(Error::internal("store_unreadable", e.to_string())))?;
    let mut workflows: Vec<WorkflowState> = Vec::new();
    for row in rows {
        if let Ok(Some(link)) = api.calcifer.link(&row.name)
            && let Ok(mut part) = link.list_workflows().await
        {
            for wf in &mut part.workflows {
                wf.machine = Some(row.name.clone());
                api.workflow_machines
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(wf.id.clone(), row.name.clone());
            }
            workflows.extend(part.workflows);
        }
    }
    workflows.sort_by(|a, b| b.started_at_ms.cmp(&a.started_at_ms));
    Ok(Json(WorkflowList { workflows }))
}

/// `GET /v1/workflows/{id}`: workflow snapshot JSON, or live RAM-only SSE stream when
/// `Accept: text/event-stream` is present.
pub(crate) async fn show(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    query: Result<Query<WorkflowQuery>, QueryRejection>,
    headers: HeaderMap,
) -> Result<Response, Refusal> {
    let Query(query) = query.map_err(Refusal::from)?;
    let (machine_name, link) = resolve_workflow_machine(&api, &id, query.machine.as_deref())
        .await
        .map_err(Refusal)?;
    if !wants_events(&headers) {
        let mut state = link
            .get_workflow(&id)
            .await
            .map_err(|e| Refusal(map_link_error(&machine_name, e)))?;
        state.machine = Some(machine_name);
        return Ok(Json(state).into_response());
    }
    let last = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());
    let after = last.unwrap_or(query.after);
    let stream = link
        .follow_workflow(&id, after)
        .await
        .map_err(|e| Refusal(map_link_error(&machine_name, e)))?;
    let events = stream
        .take_while(|item| std::future::ready(item.is_ok()))
        .filter_map(move |item| {
            let machine_name = machine_name.clone();
            let ev = item.ok().map(|mut ev| {
                match &mut ev.kind {
                    WorkflowEventKind::Status { state } | WorkflowEventKind::Done { state } => {
                        state.machine = Some(machine_name);
                    }
                    _ => {}
                }
                let data = serde_json::to_string(&ev).expect("workflow event serializes");
                Ok::<_, Infallible>(sse::Event::default().id(ev.seq.to_string()).data(data))
            });
            std::future::ready(ev)
        })
        .take_until(api.stopped());
    Ok(Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// `DELETE /v1/workflows/{id}`: cancel a detached `.wasm` workflow on its machine.
pub(crate) async fn cancel(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    query: Result<Query<WorkflowQuery>, QueryRejection>,
) -> Result<Json<WorkflowState>, Refusal> {
    let Query(query) = query.map_err(Refusal::from)?;
    let (machine_name, link) = resolve_workflow_machine(&api, &id, query.machine.as_deref())
        .await
        .map_err(Refusal)?;
    let mut state = link
        .cancel_workflow(&id)
        .await
        .map_err(|e| Refusal(map_link_error(&machine_name, e)))?;
    state.machine = Some(machine_name);
    Ok(Json(state))
}
