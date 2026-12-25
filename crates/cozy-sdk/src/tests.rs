//! Unit and local HTTP integration tests for `cozy-sdk`.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::artifact::{ArtifactBackend, ScopedArtifact};
use crate::ctx::{CozyCtx, LaunchWasmRunOptions};
use crate::error::CozyError;
use crate::models::{
    Flux3KleinImageRegionsItem, Flux3KleinImageRequest, Qwen4AskRequest,
    Seedvr2UpscaleImageRequest, targets,
};
use crate::native::ClientConfig;
use crate::types::{
    ArtifactRef, CallSpec, LlmRequest, MediaInput, ModelRequest, RunEvent, RunList, RunOutput,
    RunState, RunStatus, WASM_MAGIC, normalize_target, validate_wasm_bytes,
};

struct RecordingBackend {
    released: Arc<Mutex<Vec<String>>>,
    bytes: Vec<u8>,
}

impl ArtifactBackend for RecordingBackend {
    fn release_best_effort(&self, artifact: &ArtifactRef) {
        self.released
            .lock()
            .unwrap()
            .push(artifact.release_reference().to_owned());
    }

    fn read_bytes<'a>(
        &'a self,
        _artifact: &'a ArtifactRef,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, CozyError>> + Send + 'a>> {
        let data = self.bytes.clone();
        Box::pin(async move { Ok(data) })
    }
}

fn make_scoped(id: &str, released: &Arc<Mutex<Vec<String>>>) -> ScopedArtifact {
    let mut info = ArtifactRef::from_sha256(id);
    info.lease_id = Some(format!("lease-{id}"));
    let backend = Arc::new(RecordingBackend {
        released: Arc::clone(released),
        bytes: b"png-bytes".to_vec(),
    });
    ScopedArtifact::new_native(info, Some(backend))
}

#[test]
fn scoped_artifact_releases_on_normal_drop_error_and_panic_unwind() {
    let released = Arc::new(Mutex::new(Vec::new()));

    // 1. Normal scope exit releases early.
    {
        let art = make_scoped("drop-normal", &released);
        assert!(!art.is_persisted());
        assert_eq!(art.id(), "artifact:sha256:drop-normal");
    }
    assert_eq!(*released.lock().unwrap(), vec!["lease-drop-normal"]);

    // 2. Early `?` error return unwind releases automatically.
    let err_flow = || -> Result<(), CozyError> {
        let _art = make_scoped("drop-on-err", &released);
        Err(CozyError::validation("boom", "simulated failure"))
    };
    assert!(err_flow().is_err());
    assert_eq!(
        *released.lock().unwrap(),
        vec!["lease-drop-normal", "lease-drop-on-err"]
    );

    // 3. Panic unwind releases automatically without double-panicking.
    let rel_clone = Arc::clone(&released);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _art = make_scoped("drop-on-panic", &rel_clone);
        panic!("simulated panic");
    }));
    assert!(caught.is_err());
    assert_eq!(
        *released.lock().unwrap(),
        vec!["lease-drop-normal", "lease-drop-on-err", "lease-drop-on-panic"]
    );
}

#[test]
fn scoped_artifact_persist_and_take_handle_suppress_early_release() {
    let released = Arc::new(Mutex::new(Vec::new()));

    {
        let mut art = make_scoped("persisted-ref", &released);
        art.persist();
        assert!(art.is_persisted());
    }
    assert!(released.lock().unwrap().is_empty());

    let detached = {
        let art = make_scoped("taken-ref", &released);
        art.take_handle().expect("handle returned")
    };
    assert_eq!(detached.id, "artifact:sha256:taken-ref");
    assert!(released.lock().unwrap().is_empty());

    let kept = {
        let art = make_scoped("into-persisted", &released);
        art.into_persisted()
    };
    assert_eq!(kept.id, "artifact:sha256:into-persisted");
    assert!(released.lock().unwrap().is_empty());
}

#[test]
fn decoded_llm_json_string_stays_a_string() {
    let call = crate::ctx::CallOutput {
        result: json!({"texts":[r#""42""#], "json":"42"}),
        artifacts: vec![], run_id: None, streamed_text: String::new(),
    };
    assert_eq!(call.json::<Value>().unwrap(), json!("42"));
}

#[test]
fn typed_generated_model_requests_serialize_canonically() {
    let flux_req = Flux3KleinImageRequest {
        prompt: Some("Golden-hour editorial portrait".into()),
        aspect_ratio: Some("16:9".into()),
        megapixels: Some(2),
        seed: Some(1001),
        regions: Some(vec![Flux3KleinImageRegionsItem {
            r#box: vec![0.1, 0.2, 0.8, 0.9],
            prompt: "subject portrait".into(),
            text: None,
        }]),
        ..Default::default()
    };
    let spec = flux_req.to_call_spec().expect("serialize flux spec");
    assert_eq!(spec.target, targets::flux_3_klein::IMAGE);
    assert_eq!(spec.target, "flux.3-klein/image");
    assert_eq!(spec.input["prompt"], "Golden-hour editorial portrait");
    assert_eq!(spec.input["aspect_ratio"], "16:9");
    assert_eq!(spec.input["megapixels"], 2);
    assert_eq!(spec.input["seed"], 1001);
    assert_eq!(spec.input["regions"][0]["box"], json!([0.1, 0.2, 0.8, 0.9]));
    assert!(spec.input.get("turbo").is_none());

    let released = Arc::new(Mutex::new(Vec::new()));
    let draft = make_scoped("deadbeef", &released);
    let upscale_req = Seedvr2UpscaleImageRequest {
        image: (&draft).into(),
        resolution: Some("2160p".into()),
        ..Default::default()
    };
    let up_spec = upscale_req.to_call_spec().expect("serialize upscale spec");
    assert_eq!(up_spec.target, targets::seedvr2::UPSCALE_IMAGE);
    assert_eq!(up_spec.target, "seedvr2/upscale_image");
    assert_eq!(up_spec.input["image"], "artifact:sha256:deadbeef");
    assert_eq!(up_spec.input["resolution"], "2160p");

    let ask_req = Qwen4AskRequest {
        prompt: Some("Grade this image".into()),
        images: Some(vec![MediaInput::from(&draft)]),
        ..Default::default()
    };
    let ask_spec = ask_req.to_call_spec().expect("serialize qwen4 spec");
    assert_eq!(ask_spec.target, "qwen4/ask");
    assert_eq!(ask_spec.input["images"], json!(["artifact:sha256:deadbeef"]));
}

#[test]
fn target_normalization_and_wasm_validation_work() {
    assert_eq!(normalize_target("_/flux.3-klein/image").unwrap(), "flux.3-klein/image");
    assert_eq!(normalize_target("seedvr2/upscale_image").unwrap(), "seedvr2/upscale_image");
    assert_eq!(normalize_target("acme/my-pkg/run@1.2.3").unwrap(), "acme/my-pkg/run@1.2.3");
    assert!(normalize_target("").is_err());

    assert!(validate_wasm_bytes(b"#!/usr/bin/env python3\nprint('no')").is_err());
    let mut valid_wasm = WASM_MAGIC.to_vec();
    valid_wasm.extend_from_slice(&[1, 0, 0, 0]);
    let sha = validate_wasm_bytes(&valid_wasm).unwrap();
    assert_eq!(sha.len(), 64);
}

const ASKED: &str = "```json\n{\"passed\": true, \"score\": 9.5, \"feedback\": \"crisp\"}\n```";

#[derive(Default)]
struct MockServerState {
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    run_counter: AtomicUsize,
    released_refs: Mutex<Vec<String>>,
    submitted_bodies: Mutex<Vec<Value>>,
    runs: Mutex<BTreeMap<String, RunState>>,
}

async fn start_mock_calcifer() -> (String, Arc<MockServerState>) {
    let state = Arc::new(MockServerState::default());

    let app = Router::new()
        .route(
            "/v1/projects/{project}/runs/submit",
            post(
                |State(st): State<Arc<MockServerState>>, Json(body): Json<Value>| async move {
                    let now = st.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    st.max_in_flight.fetch_max(now, Ordering::SeqCst);
                    st.submitted_bodies.lock().unwrap().push(body.clone());

                    let target = body["target"].as_str().unwrap_or("").to_owned();
                    let seed = body["input"]["seed"].as_i64().unwrap_or(0);
                    let run_num = st.run_counter.fetch_add(1, Ordering::SeqCst) + 1;

                    if target == "flux.3-klein/image" {
                        tokio::time::sleep(std::time::Duration::from_millis(35)).await;
                    }
                    st.in_flight.fetch_sub(1, Ordering::SeqCst);

                    if body.get("code").is_some() {
                        let id = format!("run-wasm-{run_num}");
                        let run = RunState {
                            id: id.clone(),
                            target: target.clone(),
                            status: RunStatus::InProgress,
                            machine: Some("local".into()),
                            output: vec![RunOutput {
                                id: format!("{run_num}/final"),
                                name: "final".into(),
                                index: 0,
                                media_type: "image/png".into(),
                                sha256: None,
                                url: None,
                            }],
                            ..RunState::default()
                        };
                        st.runs.lock().unwrap().insert(id, run.clone());
                        return Json(json!({ "run": run }));
                    }

                    if body["input"]["prompt"] == "FAIL_ME" {
                        return Json(json!({
                            "run": {
                                "id": format!("run-{run_num}"),
                                "status": "failed",
                                "target": target,
                                "reason": { "code": "model_err", "message": "intentional failure" }
                            }
                        }));
                    }

                    if target == "qwen3.5/ask" {
                        return Json(json!({
                            "run": {
                                "id": format!("run-{run_num}"),
                                "status": "in_progress",
                                "target": target,
                            }
                        }));
                    }

                    let digest = format!("sha256:{:064x}", seed.max(run_num as i64));
                    Json(json!({
                        "run": {
                            "id": format!("run-{run_num}"),
                            "status": "completed",
                            "target": target,
                            "machine": "local",
                            "result": { "seed": seed },
                            "output": [{
                                "id": format!("out-{run_num}"),
                                "name": "image",
                                "index": 0,
                                "media_type": "image/png",
                                "artifact": format!("artifact:{digest}"),
                                "sha256": digest,
                                "lease_id": format!("lease-run-{run_num}-seed-{seed}")
                            }]
                        }
                    }))
                },
            ),
        )
        .route(
            "/v1/projects",
            get(|| async { Json(json!({ "projects": [{ "id": "proj-auto" }] })) }),
        )
        .route(
            "/v1/projects/{project}/runs",
            get(|State(st): State<Arc<MockServerState>>| async move {
                let runs = st.runs.lock().unwrap().values().cloned().collect();
                Json(RunList { runs })
            }),
        )
        .route(
            "/v1/projects/{project}/runs/{run_id}",
            get(
                |State(st): State<Arc<MockServerState>>, Path((_, id)): Path<(String, String)>| async move {
                    let run = st.runs.lock().unwrap().get(&id).cloned().unwrap_or_default();
                    Json(run)
                },
            ),
        )
        .route(
            "/v1/projects/{project}/runs/{run_id}/events",
            get(
                |State(st): State<Arc<MockServerState>>, Path((_, id)): Path<(String, String)>| async move {
                    if let Some(mut run) = st.runs.lock().unwrap().get(&id).cloned() {
                        run.status = RunStatus::Completed;
                        let ev1 = RunEvent {
                            kind: "run.progress".into(),
                            sequence_number: None,
                            run: None,
                            item: None,
                            progress: Some(json!({ "stage": "generate", "fraction": 0.5 })),
                            delta: None,
                        };
                        let ev2 = RunEvent {
                            kind: "run.completed".into(),
                            sequence_number: Some(2),
                            run: Some(run),
                            item: None,
                            progress: None,
                            delta: None,
                        };
                        let body = format!(
                            "data: {}\n\nid: 2\ndata: {}\n\n",
                            serde_json::to_string(&ev1).unwrap(),
                            serde_json::to_string(&ev2).unwrap(),
                        );
                        return ([(axum::http::header::CONTENT_TYPE, "text/event-stream")], body);
                    }
                    let said = |attempt: u32, delta: &str| json!({ "type": "output_text.delta", "attempt": attempt, "output_index": 0, "item_id": "texts/1", "delta": delta, "byte_offset": 0 });
                    let run = json!({ "id": id, "status": "completed", "target": "qwen3.5/ask", "result": { "texts": [ASKED] } });
                    // The run starts over partway, and what the second attempt said comes again, as to a client that reconnects.
                    let events = [said(1, "It isn't"), said(2, &ASKED[..12]), said(2, ASKED), json!({ "type": "run.completed", "sequence_number": 1, "run": run })];
                    let sse: String = events.iter().map(|event| format!("data: {event}\n\n")).collect();
                    ([(axum::http::header::CONTENT_TYPE, "text/event-stream")], sse)
                },
            ),
        )
        .route(
            "/v1/projects/{project}/runs/{run_id}/cancel",
            post(
                |State(st): State<Arc<MockServerState>>, Path((_, id)): Path<(String, String)>| async move {
                    let mut guard = st.runs.lock().unwrap();
                    let run = guard.get_mut(&id).expect("run exists");
                    run.status = RunStatus::Canceled;
                    Json(run.clone())
                },
            ),
        )
        .route(
            "/v1/projects/{project}/runs/{run_id}/outputs/{name}",
            get(|Path((_, _, name)): Path<(String, String, String)>| async move {
                if name == "final" {
                    (StatusCode::OK, b"RUN_OUTPUT_BYTES".to_vec())
                } else {
                    (StatusCode::OK, b"\x89PNG-MOCK".to_vec())
                }
            }),
        )
        .route(
            "/v1/artifacts/release",
            post(
                |State(st): State<Arc<MockServerState>>, Json(body): Json<Value>| async move {
                    if let Some(r) = body["reference"].as_str() {
                        st.released_refs.lock().unwrap().push(r.to_owned());
                    }
                    Json(json!({ "released": [] }))
                },
            ),
        )
        .route(
            "/v1/project-files/{digest}",
            axum::routing::put(|Path(digest): Path<String>| async move {
                Json(json!({ "digest": digest }))
            }),
        )
        .route(
            "/v1/guides",
            get(|| async {
                Json(json!({ "lineage": "flux.3-klein", "summary": "Natural language photographic descriptions" }))
            }),
        )
        .route(
            "/v1/runs",
            get(|| async {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": { "code": "not_in_a_project", "message": "Ask a project for its runs." } })),
                )
            }),
        )
        .with_state(Arc::clone(&state));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), state)
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct JudgeVerdict {
    passed: bool,
    score: f64,
    feedback: String,
}

#[tokio::test]
async fn native_http_join_all_memo_ask_json_rewrite_workflows_and_raii_release() {
    let (base_url, state) = start_mock_calcifer().await;
    let memo_dir = tempfile::tempdir().unwrap();
    let ctx = CozyCtx::from_config(
        ClientConfig::default()
            .with_base_url(&base_url)
            .with_project("proj-test")
            .with_max_batch_concurrency(4)
            .with_memo_dir(memo_dir.path()),
    )
    .expect("build CozyCtx");

    // 1. Memo hit/miss + disk persistence
    let compute_calls = Arc::new(AtomicUsize::new(0));
    let c1 = Arc::clone(&compute_calls);
    let first: String = ctx
        .memo("prompt:hero", || async move {
            c1.fetch_add(1, Ordering::SeqCst);
            Ok("cached-prompt".to_owned())
        })
        .await
        .unwrap();
    let c2 = Arc::clone(&compute_calls);
    let second: String = ctx
        .memo("prompt:hero", || async move {
            c2.fetch_add(1, Ordering::SeqCst);
            Ok("should-not-run".to_owned())
        })
        .await
        .unwrap();
    assert_eq!(first, "cached-prompt");
    assert_eq!(second, "cached-prompt");
    assert_eq!(compute_calls.load(Ordering::SeqCst), 1);

    // 2. Guide lookup
    let guide = ctx.guide("flux.3-klein").await.unwrap();
    assert_eq!(guide["lineage"], "flux.3-klein");
    let expanded_prompt = "Expanded: cyberpunk cat".to_owned();

    // 3. join_all parallel fan-out preserves input order + handles per-item failure
    let specs: Vec<CallSpec> = vec![
        Flux3KleinImageRequest {
            prompt: Some(expanded_prompt.clone().into()),
            seed: Some(10),
            ..Default::default()
        }
        .to_call_spec()
        .unwrap(),
        Flux3KleinImageRequest {
            prompt: Some("FAIL_ME".into()),
            seed: Some(20),
            ..Default::default()
        }
        .to_call_spec()
        .unwrap(),
        Flux3KleinImageRequest {
            prompt: Some(expanded_prompt.clone().into()),
            seed: Some(30),
            ..Default::default()
        }
        .to_call_spec()
        .unwrap(),
    ];
    let mut results = ctx.join_all(specs).await.unwrap();
    assert_eq!(results.len(), 3);
    assert!(
        state.max_in_flight.load(Ordering::SeqCst) >= 2,
        "join_all must run calls concurrently"
    );
    let out0 = results.remove(0).unwrap();
    let out1 = results.remove(0);
    let out2 = results.remove(0).unwrap();
    assert_eq!(out0.result["seed"], 10);
    assert!(out1.is_err());
    assert_eq!(out2.result["seed"], 30);

    // Verify zero `stays` key was ever sent on the wire.
    for body in state.submitted_bodies.lock().unwrap().iter() {
        assert!(body.get("stays").is_none(), "SDK must never send legacy stays key");
    }

    // 4. LLM ask_json parses fenced JSON into typed struct
    let winner = out0.into_artifact().unwrap();
    let verdict: JudgeVerdict = ctx
        .llm()
        .ask_json(
            LlmRequest::new("Grade this hero shot")
                .with_image(&winner)
                .with_json_schema(json!({
                    "type": "object",
                    "required": ["passed", "score", "feedback"]
                })),
        )
        .await
        .unwrap();
    assert!(verdict.passed);
    assert_eq!(verdict.score, 9.5);
    let asked = ctx
        .call(CallSpec::new(
            "qwen3.5/ask",
            json!({ "prompt": "Grade it" }),
        ))
        .await
        .unwrap();
    assert_eq!(asked.streamed_text, ASKED);

    // 5. Typed models() upscale + emit_output persists final while dropping rejected candidate releases it
    let mut final_art = ctx
        .models()
        .seedvr2()
        .upscale_image(Seedvr2UpscaleImageRequest {
            image: (&winner).into(),
            resolution: Some("2160p".into()),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_artifact()
        .unwrap();
    assert_eq!(final_art.read_bytes().await.unwrap(), b"\x89PNG-MOCK");
    ctx.emit_output("hero_shot", &mut final_art).await.unwrap();
    assert!(final_art.is_persisted());

    // Drop `out2` (un-persisted) and `winner` (un-persisted) and `final_art` (persisted).
    drop(out2);
    drop(winner);
    drop(final_art);
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let released = state.released_refs.lock().unwrap().clone();
    assert!(
        released.iter().any(|r| r.contains("seed-30")),
        "un-persisted out2 artifact must be released on drop; got {released:?}"
    );
    assert!(
        released.iter().any(|r| r.contains("seed-10")),
        "un-persisted winner artifact must be released on drop; got {released:?}"
    );
    assert_eq!(
        released.len(),
        2,
        "persisted final_art must NOT be released on drop; got {released:?}"
    );

    // 6. Unified Runs client (/v1/runs) with .wasm package upload
    let mut valid_wasm = WASM_MAGIC.to_vec();
    valid_wasm.extend_from_slice(&[1, 0, 0, 0]);
    let launched = ctx
        .runs()
        .submit_wasm_bytes(
            &valid_wasm,
            LaunchWasmRunOptions {
                name: Some("hero.wasm".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(launched.id.starts_with("run-wasm-"));
    let listed = ctx.runs().list(None).await.unwrap();
    assert_eq!(listed.runs.len(), 1);
    let mut seen_events = Vec::new();
    let done = ctx
        .runs()
        .watch(&launched.id, 0, |ev| seen_events.push(ev))
        .await
        .unwrap();
    assert_eq!(done.status, RunStatus::Completed);
    assert_eq!(seen_events.len(), 2);
    let fetched = ctx.runs().get(&launched.id).await.unwrap();
    assert_eq!(fetched.id, launched.id);
    let out_bytes = ctx
        .runs()
        .download_output(&launched.id, "final")
        .await
        .unwrap();
    assert_eq!(out_bytes, b"RUN_OUTPUT_BYTES");
    let canceled = ctx.runs().cancel(&launched.id).await.unwrap();
    assert_eq!(canceled.status, RunStatus::Canceled);

    // 7. Auto-discovered project (no explicit `with_project`) still uses project-scoped routes
    //    for `.wasm` upload, submit, list, get, watch, output download, and cancel.
    let auto_ctx = CozyCtx::from_config(ClientConfig::default().with_base_url(&base_url))
        .expect("build auto-discover CozyCtx");
    let auto_launched = auto_ctx
        .runs()
        .submit_wasm_bytes(
            &valid_wasm,
            LaunchWasmRunOptions {
                name: Some("auto.wasm".into()),
                entrypoint: Some("heroShot".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(auto_launched.target, "heroShot");
    let auto_list = auto_ctx.runs().list(None).await.unwrap();
    assert!(auto_list.runs.iter().any(|r| r.id == auto_launched.id));
    let auto_got = auto_ctx.runs().get(&auto_launched.id).await.unwrap();
    assert_eq!(auto_got.id, auto_launched.id);
}
