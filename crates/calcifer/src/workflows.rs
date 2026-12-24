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
    http::{HeaderMap, HeaderValue, StatusCode, header},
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
    on: Option<String>,
    #[serde(default)]
    after: u64,
}

impl WorkflowQuery {
    fn target_machine(&self) -> Option<&str> {
        self.on
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                self.machine
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
    }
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
                "workflow_not_found"
                | "workflow_output_not_found"
                | "run_not_found"
                | "output_not_found"
                | "artifact_not_found"
                | "object_not_found" => Kind::NotFound,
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
    // Scan already-live linked machines first so remote workflows (e.g. on a rental) resolve
    // immediately without waiting for `local` to boot after a Calcifer restart.
    let rows = api
        .machines
        .store()
        .live_machines()
        .map_err(|e| Error::internal("store_unreadable", e.to_string()))?;
    let mut checked_local = false;
    for row in rows {
        if let Ok(Some(link)) = api.calcifer.link(&row.name) {
            if row.name == "local" {
                checked_local = true;
            }
            if link.get_workflow(id).await.is_ok() {
                api.workflow_machines
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(id.to_owned(), row.name.clone());
                return Ok((row.name, link));
            }
        }
    }
    // Wake `local` lazily only if no already-live machine held the workflow.
    if !checked_local
        && api.machines.local_up().await.is_ok()
        && let Ok(Some(link)) = api.calcifer.link("local")
        && link.get_workflow(id).await.is_ok()
    {
        api.workflow_machines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.to_owned(), "local".to_owned());
        return Ok(("local".to_owned(), link));
    }
    Err(Error::not_found(
        "workflow_not_found",
        format!("no workflow named {id:?}"),
    ))
}

// Only inputs explicitly staged by a client are transferred. A machine's existing
// artifact references need no local copy and are passed through unchanged.
fn bind_inputs(
    inputs: &mut std::collections::BTreeMap<String, String>,
) -> Result<Vec<api::ids::Digest>, Error> {
    let mut staged = std::collections::BTreeSet::new();
    for (name, value) in inputs {
        let Some(raw) = value.strip_prefix(api::workflow::STAGED_INPUT_PREFIX) else {
            continue;
        };
        let digest = raw.parse::<api::ids::Digest>().map_err(|why| {
            Error::validation("workflow_input_invalid", format!("Input {name}: {why}"))
        })?;
        staged.insert(digest);
        *value = format!("artifact:{digest}");
    }
    Ok(staged.into_iter().collect())
}

fn map_input_transfer_error(machine: &str, err: LinkError) -> Error {
    match err {
        LinkError::NotFound | LinkError::NoRun => Error::new(
            Kind::Unavailable,
            "workflow_input_transfer_unsupported",
            format!("{machine} does not support object store transfers for workflow inputs"),
        ),
        other => map_link_error(machine, other),
    }
}

async fn transfer_inputs(
    calcifer: &crate::Calcifer,
    machine: &str,
    link: &Link,
    inputs: &mut std::collections::BTreeMap<String, String>,
) -> Result<(), Error> {
    let digests = bind_inputs(inputs)?;
    if digests.is_empty() {
        return Ok(());
    }
    let held = link
        .held_many(&digests)
        .await
        .map_err(|e| map_input_transfer_error(machine, e))?;
    let missing = tokio::task::spawn_blocking(move || {
        let mut missing = Vec::new();
        for (digest, held) in digests.into_iter().zip(held) {
            let path = crate::runs::files::held(&digest).ok_or_else(|| {
                Error::validation("workflow_input_missing", format!("Re-upload workflow input {digest}"))
            })?;
            let length = std::fs::metadata(&path).map_err(|e| {
                Error::validation("workflow_input_unreadable", format!("{digest}: {e}"))
            })?.len();
            if !crate::whole(&held, length) {
                missing.push(crate::Lacking { digest, length, path, name: digest.to_string(), held });
            }
        }
        Ok::<_, Error>(missing)
    })
    .await.map_err(|e| Error::internal("workflow_input_transfer", e.to_string()))??;
    calcifer
        .lacking_to(link, machine, missing, 0, crate::RUN, &|_| {})
        .await
        .map_err(|e| map_input_transfer_error(machine, e))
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
    transfer_inputs(&api.calcifer, &machine_name, &link, &mut req.inputs)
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
    if let Some(name) = query.target_machine() {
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
    let (machine_name, link) = resolve_workflow_machine(&api, &id, query.target_machine())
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
    let workflow_id = id.clone();
    let upstream_machine = machine_name.clone();
    let events = stream
        .take_while(move |item| {
            if let Err(err) = item {
                tracing::warn!(
                    workflow_id = %workflow_id,
                    machine = %upstream_machine,
                    error = %err,
                    "upstream workflow SSE stream ended with error"
                );
            }
            std::future::ready(item.is_ok())
        })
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
    let (machine_name, link) = resolve_workflow_machine(&api, &id, query.target_machine())
        .await
        .map_err(Refusal)?;
    let mut state = link
        .cancel_workflow(&id)
        .await
        .map_err(|e| Refusal(map_link_error(&machine_name, e)))?;
    state.machine = Some(machine_name);
    Ok(Json(state))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RequestedRange {
    Whole,
    Explicit(u64, u64),
    OpenFrom(u64),
    Suffix(u64),
}

fn parse_requested_range(headers: &HeaderMap) -> Result<RequestedRange, Error> {
    let Some(raw) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) else {
        return Ok(RequestedRange::Whole);
    };
    let invalid = || Error::validation("range_unsatisfiable", "invalid HTTP Range header");
    let Some((first, last)) = raw
        .trim()
        .strip_prefix("bytes=")
        .and_then(|r| r.split_once('-'))
    else {
        return Err(invalid());
    };
    let number = |text: &str| text.trim().parse::<u64>().map_err(|_| invalid());
    match (first.trim(), last.trim()) {
        ("", suffix) => {
            let n = number(suffix)?;
            if n == 0 {
                return Err(invalid());
            }
            Ok(RequestedRange::Suffix(n))
        }
        (start, "") => Ok(RequestedRange::OpenFrom(number(start)?)),
        (start, end) => {
            let start = number(start)?;
            let last = number(end)?;
            if start > last {
                return Err(invalid());
            }
            let end_excl = last.checked_add(1).ok_or_else(invalid)?;
            Ok(RequestedRange::Explicit(start, end_excl))
        }
    }
}

fn parse_if_match_rev(headers: &HeaderMap) -> (Option<&str>, u64) {
    let Some(raw) = headers.get(header::IF_MATCH).and_then(|v| v.to_str().ok()) else {
        return (None, 0);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "*" || trimmed.contains(',') {
        return (Some(trimmed), 0);
    }
    let rev = trimmed.trim_matches('"').parse::<u64>().unwrap_or(0);
    (Some(trimmed), rev)
}

fn if_match_allows(header_val: Option<&str>, rev: u64) -> bool {
    let Some(wanted) = header_val else {
        return true;
    };
    let tag = format!("\"{rev}\"");
    wanted.trim() == "*" || wanted.split(',').any(|t| t.trim() == tag)
}

fn sanitize_content_type(media_type: &str) -> HeaderValue {
    HeaderValue::from_str(media_type.trim())
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| HeaderValue::from_static("application/octet-stream"))
}

fn status_envelope_response(status: StatusCode, err: Error) -> Response {
    (status, Json(api::error::Envelope { error: err })).into_response()
}

fn build_workflow_output_response(
    output: crate::machine_client::Output,
    range_requested: bool,
) -> Response {
    let content_type = sanitize_content_type(&output.media_type);
    let etag = HeaderValue::from_str(&format!("\"{}\"", output.rev))
        .unwrap_or_else(|_| HeaderValue::from_static("\"1\""));
    let (status, content_length, content_range) =
        if range_requested && output.range.1 > output.range.0 {
            let len = output.range.1 - output.range.0;
            let cr = format!(
                "bytes {}-{}/{}",
                output.range.0,
                output.range.1 - 1,
                output.length
            );
            (
                StatusCode::PARTIAL_CONTENT,
                len,
                HeaderValue::from_str(&cr).ok(),
            )
        } else {
            (StatusCode::OK, output.length, None)
        };
    let mut builder = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::ETAG, etag)
        .header(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"))
        .header(header::CONTENT_LENGTH, content_length);
    if let Some(cr) = content_range {
        builder = builder.header(header::CONTENT_RANGE, cr);
    }
    let stream = output
        .body
        .map(|chunk| chunk.map_err(std::io::Error::other));
    builder
        .body(axum::body::Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// `GET /v1/workflows/{id}/outputs/{name}`: proxy an emitted workflow output's bytes from its machine.
pub(crate) async fn output(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    query: Result<Query<WorkflowQuery>, QueryRejection>,
    headers: HeaderMap,
) -> Result<Response, Refusal> {
    let Query(query) = query.map_err(Refusal::from)?;
    let requested = match parse_requested_range(&headers) {
        Ok(r) => r,
        Err(err) => {
            return Ok(status_envelope_response(
                StatusCode::RANGE_NOT_SATISFIABLE,
                err,
            ));
        }
    };
    let (if_match_raw, if_match_rev) = parse_if_match_rev(&headers);
    let (machine_name, link) = resolve_workflow_machine(&api, &id, query.target_machine())
        .await
        .map_err(Refusal)?;

    let map_output_err = |err: LinkError| -> Result<Response, Refusal> {
        match err {
            LinkError::NotFound | LinkError::NoRun => Err(Refusal(Error::not_found(
                "workflow_output_not_found",
                format!("workflow {id:?} has no emitted output {name:?} on {machine_name}"),
            ))),
            LinkError::Refused {
                code,
                message,
                remedy,
                next,
            } if code == "output_revision_moved" => {
                let mut e = Error::conflict(code, message);
                if let Some(r) = remedy {
                    e = e.remedy(r);
                }
                for n in next {
                    e = e.next(n);
                }
                Ok(status_envelope_response(StatusCode::PRECONDITION_FAILED, e))
            }
            LinkError::Refused {
                code,
                message,
                remedy,
                next,
            } if code == "range_unsatisfiable" => {
                let mut e = Error::validation(code, message);
                if let Some(r) = remedy {
                    e = e.remedy(r);
                }
                for n in next {
                    e = e.next(n);
                }
                Ok(status_envelope_response(
                    StatusCode::RANGE_NOT_SATISFIABLE,
                    e,
                ))
            }
            other => Err(Refusal(map_link_error(&machine_name, other))),
        }
    };

    let (range_tuple, range_requested) = match requested {
        RequestedRange::Whole => ((0, 0), false),
        RequestedRange::Explicit(start, end) => ((start, end), true),
        RequestedRange::OpenFrom(start) => ((start, u64::MAX), true),
        RequestedRange::Suffix(n) => {
            let probe = match link
                .read_workflow_output(&id, &name, (0, 1), if_match_rev)
                .await
            {
                Ok(p) => p,
                Err(e) => return map_output_err(e),
            };
            let start = probe.length.saturating_sub(n);
            ((start, probe.length), true)
        }
    };

    let output = match link
        .read_workflow_output(&id, &name, range_tuple, if_match_rev)
        .await
    {
        Ok(out) => out,
        Err(e) => return map_output_err(e),
    };
    if !if_match_allows(if_match_raw, output.rev) {
        return Ok(status_envelope_response(
            StatusCode::PRECONDITION_FAILED,
            Error::conflict(
                "output_revision_moved",
                format!("the output is at revision {}", output.rev),
            ),
        ));
    }
    Ok(build_workflow_output_response(output, range_requested))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_only_staged_digests_once_before_admission() {
        let digest = api::ids::Digest::of(b"input");
        let mut inputs = std::collections::BTreeMap::from([
            ("a".to_owned(), format!("staged:{digest}")),
            ("b".to_owned(), format!("staged:{digest}")),
            ("c".to_owned(), "run:child/outputs/image".into()),
        ]);
        assert_eq!(bind_inputs(&mut inputs).unwrap(), vec![digest]);
        assert_eq!(inputs["a"], format!("artifact:{digest}"));
        assert_eq!(inputs["b"], inputs["a"]);
        assert_eq!(inputs["c"], "run:child/outputs/image");
        assert!(bind_inputs(&mut inputs).unwrap().is_empty());
        inputs.insert("d".to_owned(), "staged:./file.png".into());
        assert!(bind_inputs(&mut inputs).is_err());
    }

    #[test]
    fn input_transfer_not_found_maps_to_unsupported_instead_of_workflow_not_found() {
        let err = map_input_transfer_error("gpu-1", LinkError::NotFound);
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "workflow_input_transfer_unsupported");
        assert!(
            !err.message.contains("no workflow found"),
            "unexpected misleading message: {}",
            err.message
        );
    }

    const TRANSFER_FIXTURE_ENV: &str = "COZY_WORKFLOW_INPUT_TRANSFER_FIXTURE";
    const TRANSFER_FIXTURE_TEST: &str =
        "workflows::tests::stage_and_transfer_workflow_inputs_fixture";

    #[test]
    fn stage_and_transfer_workflow_inputs_end_to_end() {
        let root = tempfile::tempdir().unwrap();
        let calcifer_home = root.path().join("calcifer-home");
        std::fs::create_dir_all(&calcifer_home).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TRANSFER_FIXTURE_TEST, "--nocapture"])
            .env(TRANSFER_FIXTURE_ENV, root.path())
            .env("HOME", &calcifer_home)
            .env("USERPROFILE", &calcifer_home)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "workflow input transfer fixture failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[tokio::test]
    async fn stage_and_transfer_workflow_inputs_fixture() {
        let Some(root) = std::env::var_os(TRANSFER_FIXTURE_ENV) else {
            return;
        };
        let root = std::path::PathBuf::from(root);

        // 1. Stage a non-empty file and an empty file through Calcifer's `/v1/files/{digest}` handler.
        let non_empty_bytes = b"workflow input payload bytes";
        let non_empty_digest = api::ids::Digest::of(non_empty_bytes);
        let empty_bytes: &[u8] = b"";
        let empty_digest = api::ids::Digest::of(empty_bytes);
        let passthrough_digest = api::ids::Digest::of(b"already-on-remote-machine");
        let missing_digest = api::ids::Digest::of(b"never-uploaded-to-calcifer");

        for (digest, bytes) in [
            (non_empty_digest, non_empty_bytes.as_slice()),
            (empty_digest, empty_bytes),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(
                header::CONTENT_LENGTH,
                HeaderValue::from_str(&bytes.len().to_string()).unwrap(),
            );
            let resp = crate::runs::files::put(
                Path(digest.to_string()),
                headers,
                axum::body::Body::from(bytes.to_vec()),
            )
            .await
            .expect("PUT /v1/files/{digest} stages file");
            assert_eq!(resp.status(), StatusCode::CREATED);
        }

        // 2. Boot a real in-process Engine with a separate TensorFS object store.
        let home = platform::paths::Home::under(&root.join("home"));
        home.open().unwrap();
        let machine_root = root.join("engine-root");
        let engine_store_dir = root.join("engine-tensorfs");

        let mut cfg = api::config::Config::default();
        cfg.machine.root = Some(machine_root);
        cfg.machine.store = Some(engine_store_dir.clone());
        cfg.machine.visible_devices = Some(String::new());

        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let machines = crate::machines::Machines::start(calcifer.clone(), home, &root, &cfg);
        machines.local_up().await.unwrap();
        let link = calcifer.link("local").unwrap().expect("in-process local link");

        // 3. Transfer staged non-empty + empty files and pass through valid `artifact:` ref unchanged.
        let mut inputs = std::collections::BTreeMap::from([
            (
                "hero".to_owned(),
                format!("{}{}", api::workflow::STAGED_INPUT_PREFIX, non_empty_digest),
            ),
            (
                "empty".to_owned(),
                format!("{}{}", api::workflow::STAGED_INPUT_PREFIX, empty_digest),
            ),
            (
                "remote".to_owned(),
                format!("artifact:{passthrough_digest}"),
            ),
        ]);
        transfer_inputs(&calcifer, "local", &link, &mut inputs)
            .await
            .expect("transfer_inputs succeeds");

        assert_eq!(inputs["hero"], format!("artifact:{non_empty_digest}"));
        assert_eq!(inputs["empty"], format!("artifact:{empty_digest}"));
        assert_eq!(inputs["remote"], format!("artifact:{passthrough_digest}"));

        // Verify non-empty object is held whole on Engine's object store.
        let held = link.held_many(&[non_empty_digest]).await.unwrap();
        assert_eq!(held.len(), 1);
        assert_eq!(
            api::machine::held_bytes(&held[0]),
            non_empty_bytes.len() as u64
        );

        // 4. Missing staged digest must fail before launch with `workflow_input_missing`.
        let mut missing_inputs = std::collections::BTreeMap::from([(
            "missing".to_owned(),
            format!("{}{}", api::workflow::STAGED_INPUT_PREFIX, missing_digest),
        )]);
        let err = transfer_inputs(&calcifer, "local", &link, &mut missing_inputs)
            .await
            .expect_err("missing staged digest must fail");
        assert_eq!(err.code, "workflow_input_missing");

        // Shut down Engine cleanly, then verify both non-empty and empty objects landed in Engine's store.
        assert!(machines.local_stopped_if(machines.local.host_generation()).await);
        machines.close();
        calcifer.close();

        let engine_store = tensorfs::store::ReadOnlyStore::open(&engine_store_dir).unwrap();
        let non_empty_ref = tensorfs::format::ObjectRef {
            sha256: hex::encode(non_empty_digest.bytes()),
            length: non_empty_bytes.len() as u64,
        };
        assert!(engine_store.inner().has_object(&non_empty_ref).unwrap());
        let stored_path = engine_store.inner().object_path(&non_empty_ref).unwrap();
        assert_eq!(std::fs::read(&stored_path).unwrap(), non_empty_bytes);

        let empty_ref = tensorfs::format::ObjectRef {
            sha256: hex::encode(empty_digest.bytes()),
            length: 0,
        };
        assert!(engine_store.inner().has_object(&empty_ref).unwrap());
        let stored_empty_path = engine_store.inner().object_path(&empty_ref).unwrap();
        assert_eq!(std::fs::read(&stored_empty_path).unwrap(), empty_bytes);
    }

    #[tokio::test]
    async fn workflow_output_response_sanitizes_media_type_and_supports_partial_range() {
        let make = |media_type: &str, range: (u64, u64), length: u64, bytes: &'static [u8]| {
            crate::machine_client::Output {
                rev: 7,
                length,
                range,
                media_type: media_type.to_owned(),
                body: Box::pin(futures_util::stream::once(std::future::ready(Ok(
                    Bytes::from_static(bytes),
                )))),
            }
        };

        // Control chars / CRLF injection in remote media_type must fall back safely without panicking.
        let injected = build_workflow_output_response(
            make("image/png\r\nX-Injected: bad", (0, 5), 5, b"hello"),
            false,
        );
        assert_eq!(injected.status(), StatusCode::OK);
        assert_eq!(
            injected.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/octet-stream"
        );
        assert_eq!(
            injected.headers().get(header::ACCEPT_RANGES).unwrap(),
            "bytes"
        );

        // Empty media type falls back to application/octet-stream.
        let empty = build_workflow_output_response(make("   ", (0, 5), 5, b"hello"), false);
        assert_eq!(empty.status(), StatusCode::OK);
        assert_eq!(
            empty.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/octet-stream"
        );

        // Partial range emits 206 + Content-Range + exact slice Content-Length.
        let partial = build_workflow_output_response(make("image/png", (2, 6), 10, b"cdef"), true);
        assert_eq!(partial.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            partial.headers().get(header::CONTENT_TYPE).unwrap(),
            "image/png"
        );
        assert_eq!(partial.headers().get(header::CONTENT_LENGTH).unwrap(), "4");
        assert_eq!(
            partial.headers().get(header::CONTENT_RANGE).unwrap(),
            "bytes 2-5/10"
        );
        assert_eq!(partial.headers().get(header::ETAG).unwrap(), "\"7\"");

        // Invalid range header parses as Err rather than panicking.
        let mut bad_headers = HeaderMap::new();
        bad_headers.insert(header::RANGE, HeaderValue::from_static("bytes=10-5"));
        assert!(parse_requested_range(&bad_headers).is_err());

        let mut open_headers = HeaderMap::new();
        open_headers.insert(header::RANGE, HeaderValue::from_static("bytes=4-"));
        assert_eq!(
            parse_requested_range(&open_headers).unwrap(),
            RequestedRange::OpenFrom(4)
        );
    }
}
