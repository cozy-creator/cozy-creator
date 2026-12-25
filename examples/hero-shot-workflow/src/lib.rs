//! Canonical dual-target Hero-Shot package example (`cr-405`, `cl-1497`).
//!
//! The exact same `run_hero_shot` function compiles and runs:
//! - **Natively** over HTTP/2 via `cargo run -p hero-shot-workflow -- "<concept>"`
//! - **Sandboxed on Engine** via `wasm32-wasip2` (`cozy:package@0.3.0`) on `/v1/runs`
//!
//! Demonstrates:
//! - `ctx.memo(...)` caching guide-driven prompt expansion via `ctx.guide(...)` + `ctx.llm().ask(...)`
//! - `ctx.join_all(...)` parallel candidate fan-out with `flux.3-klein/image`
//! - `ctx.llm().ask_json::<JudgeVerdict>(...)` structured VLM grading
//! - RAII [`ScopedArtifact`] automatic early release of losing drafts on drop
//! - Typed `ctx.models().upscale_models().upscale_image(...)` final 4K upscale
//! - `ctx.emit_output("hero_shot", &mut final_art)` persisting the final output

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use cozy_sdk::models::{Flux3KleinImageRequest, UpscaleModelsUpscaleImageRequest};
use cozy_sdk::{CozyCtx, CozyError, LlmRequest, LogLevel, ModelRequest, ScopedArtifact};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Input parameters accepted by the Hero-Shot package (JSON on both native CLI and `.wasm`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeroShotParams {
    pub concept: String,
    #[serde(default = "default_candidates")]
    pub candidates: usize,
    #[serde(default = "default_aspect_ratio")]
    pub aspect_ratio: String,
    #[serde(default = "default_resolution")]
    pub resolution: String,
}

fn default_candidates() -> usize {
    3
}

fn default_aspect_ratio() -> String {
    "16:9".to_owned()
}

fn default_resolution() -> String {
    "2160p".to_owned()
}

/// Structured JSON verdict returned by `ctx.llm().ask_json::<JudgeVerdict>(...)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JudgeVerdict {
    pub passed: bool,
    pub score: f64,
    pub feedback: String,
}

/// Summary returned by the Hero-Shot package.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeroShotSummary {
    pub prompt: String,
    pub winning_seed: i64,
    pub winning_score: f64,
    pub output_artifact: String,
}

/// Execute the full Hero-Shot pipeline: memoized guide + LLM prompt expansion -> parallel
/// `flux.3-klein/image` fan-out -> VLM `ask_json` judging -> RAII cleanup of losing drafts ->
/// `upscale-models/upscale_image`.
pub async fn run_hero_shot(
    ctx: &CozyCtx,
    params: HeroShotParams,
) -> Result<HeroShotSummary, CozyError> {
    let candidate_count = params.candidates.clamp(1, 8);
    ctx.progress(
        "expand",
        Some(0.1),
        Some("Expanding concept using FLUX.3 Klein prompting guide"),
    );

    // 1. Memoize guide-backed LLM prompt expansion so retries reuse the exact expanded prompt.
    let memo_key = format!("hero-shot:expand:{}", params.aspect_ratio);
    let prompt: String = ctx
        .memo(&memo_key, || {
            let concept = params.concept.clone();
            let aspect_ratio = params.aspect_ratio.clone();
            async move {
                let guide = ctx.guide("flux.3-klein").await?;
                let guide_summary = guide
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Write a vivid, cohesive single-paragraph visual prompt.");
                let expanded = ctx
                    .llm()
                    .ask(
                        LlmRequest::new(format!(
                            "Expand this concept into a single cinematic {} image prompt: {}",
                            aspect_ratio, concept
                        ))
                        .with_system(format!(
                            "Follow the FLUX.3 Klein prompting guide: {guide_summary}. Return only the final prompt text."
                        )),
                    )
                    .await?;
                Ok(expanded.text.trim().to_owned())
            }
        })
        .await?;

    // 2. Parallel fan-out via `join_all` (`call-batch` on wasm32, concurrent HTTP/2 on native).
    ctx.progress(
        "generate",
        Some(0.3),
        Some("Generating candidate hero shots in parallel"),
    );
    let mut specs = Vec::with_capacity(candidate_count);
    let mut seeds = Vec::with_capacity(candidate_count);
    for idx in 0..candidate_count {
        let seed = 1001 + idx as i64;
        seeds.push(seed);
        let req = Flux3KleinImageRequest {
            prompt: Some(prompt.clone().into()),
            aspect_ratio: Some(params.aspect_ratio.clone()),
            megapixels: Some(2),
            seed: Some(seed),
            ..Default::default()
        };
        specs.push(req.to_call_spec()?);
    }

    let draft_results = ctx.join_all(specs).await?;

    // 3. Judge each candidate with structured JSON VLM output; losing ScopedArtifacts drop
    // immediately at the end of each loop iteration, releasing their remote leases early.
    ctx.progress("judge", Some(0.6), Some("Scoring candidates with VLM judge"));
    let judge_schema = json!({
        "type": "object",
        "required": ["passed", "score", "feedback"],
        "properties": {
            "passed": { "type": "boolean" },
            "score": { "type": "number", "minimum": 0, "maximum": 10 },
            "feedback": { "type": "string" }
        }
    });

    let mut best: Option<(ScopedArtifact, i64, f64)> = None;
    for (seed, outcome) in seeds.into_iter().zip(draft_results) {
        let draft = match outcome {
            Ok(out) => out.into_artifact()?,
            Err(err) => {
                ctx.log(
                    LogLevel::Warn,
                    &format!("candidate seed={seed} failed: {err}"),
                );
                continue;
            }
        };

        let verdict: JudgeVerdict = ctx
            .llm()
            .ask_json(
                LlmRequest::new(format!(
                    "Grade this hero shot against brief {:?}. Check framing, lighting, and anatomy.",
                    params.concept,
                ))
                .with_image(&draft)
                .with_json_schema(judge_schema.clone()),
            )
            .await?;

        ctx.log(
            LogLevel::Info,
            &format!(
                "seed={seed}: passed={} score={:.2} ({})",
                verdict.passed, verdict.score, verdict.feedback
            ),
        );

        let is_better = match &best {
            None => true,
            Some((_, _, prev_score)) => verdict.score > *prev_score,
        };
        if is_better {
            // Replacing `best` immediately drops the previous runner-up `ScopedArtifact`!
            best = Some((draft, seed, verdict.score));
        }
        // Any non-winning `draft` drops right here and triggers early lease release.
    }

    let (winner, winning_seed, winning_score) = best.ok_or_else(|| {
        CozyError::validation("no_candidates", "all hero-shot candidate generations failed")
    })?;

    // 4. Final 4K upscale using typed `upscale-models/upscale_image`.
    ctx.progress("upscale", Some(0.85), Some("Upscaling winning hero shot"));
    let mut upscaled = ctx
        .models()
        .upscale_models()
        .upscale_image(UpscaleModelsUpscaleImageRequest {
            image: (&winner).into(),
            resolution: Some(params.resolution),
        })
        .await?
        .into_artifact()?;

    // 5. Emit & persist the final output; `winner` drops automatically right after scope exit.
    ctx.emit_output("hero_shot", &mut upscaled).await?;
    ctx.progress("done", Some(1.0), Some("Hero shot ready"));

    Ok(HeroShotSummary {
        prompt,
        winning_seed,
        winning_score,
        output_artifact: upscaled.id().to_owned(),
    })
}

#[cfg(target_arch = "wasm32")]
cozy_sdk::export_package!(run_hero_shot);

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use axum::extract::State;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use cozy_sdk::ClientConfig;
    use serde_json::{Value, json};

    use super::*;

    #[derive(Default)]
    struct MockState {
        counter: AtomicUsize,
        released: Mutex<Vec<String>>,
    }

    #[tokio::test]
    async fn hero_shot_package_runs_end_to_end_and_releases_losing_drafts() {
        let state = Arc::new(MockState::default());
        let app = Router::new()
            .route(
                "/v1/guides",
                get(|| async {
                    Json(json!({
                        "lineage": "flux.3-klein",
                        "summary": "Natural language photographic descriptions with lighting and lens cues"
                    }))
                }),
            )
            .route(
                "/v1/projects/{project}/runs/submit",
                post(
                    |State(st): State<Arc<MockState>>, Json(body): Json<Value>| async move {
                        let id = st.counter.fetch_add(1, Ordering::SeqCst) + 1;
                        let target = body["target"].as_str().unwrap_or("");
                        if target == "qwen3.5/ask" || target == "qwen4/ask" {
                            if let Some(img) = body["input"]["images"][0].as_str() {
                                let score = if img.ends_with("1002") { 9.4 } else { 6.5 };
                                return Json(json!({
                                    "run": {
                                        "id": format!("run-{id}"),
                                        "status": "completed",
                                        "target": target,
                                        "result": {
                                            "text": json!({
                                                "passed": score >= 8.0,
                                                "score": score,
                                                "feedback": "looks good"
                                            }).to_string()
                                        }
                                    }
                                }));
                            }
                            return Json(json!({
                                "run": {
                                    "id": format!("run-{id}"),
                                    "status": "completed",
                                    "target": target,
                                    "result": {
                                        "text": "Cinematic editorial studio portrait with golden rim light"
                                    }
                                }
                            }));
                        }
                        if target == "upscale-models/upscale_image" {
                            return Json(json!({
                                "run": {
                                    "id": format!("run-{id}"),
                                    "status": "completed",
                                    "target": target,
                                    "output": [{
                                        "id": format!("out-{id}"),
                                        "name": "image",
                                        "index": 0,
                                        "media_type": "image/png",
                                        "artifact": "artifact:sha256:final4k",
                                        "lease_id": "lease-final-4k"
                                    }]
                                }
                            }));
                        }
                        let seed = body["input"]["seed"].as_i64().unwrap_or(0);
                        Json(json!({
                            "run": {
                                "id": format!("run-{id}"),
                                "status": "completed",
                                "target": target,
                                "output": [{
                                    "id": format!("out-{id}"),
                                    "name": "image",
                                    "index": 0,
                                    "media_type": "image/png",
                                    "artifact": format!("artifact:sha256:draft-{seed}"),
                                    "lease_id": format!("lease-draft-{seed}")
                                }]
                            }
                        }))
                    },
                ),
            )
            .route(
                "/v1/artifacts/release",
                post(
                    |State(st): State<Arc<MockState>>, Json(body): Json<Value>| async move {
                        if let Some(r) = body["reference"].as_str() {
                            st.released.lock().unwrap().push(r.to_owned());
                        }
                        Json(json!({ "released": [] }))
                    },
                ),
            )
            .with_state(Arc::clone(&state));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let ctx = CozyCtx::from_config(
            ClientConfig::default()
                .with_base_url(format!("http://{addr}"))
                .with_project("demo"),
        )
        .unwrap();

        let summary = run_hero_shot(
            &ctx,
            HeroShotParams {
                concept: "Editorial studio portrait".into(),
                candidates: 3,
                aspect_ratio: "16:9".into(),
                resolution: "2160p".into(),
            },
        )
        .await
        .unwrap();

        assert_eq!(summary.winning_seed, 1002);
        assert_eq!(summary.winning_score, 9.4);
        assert_eq!(summary.output_artifact, "artifact:sha256:final4k");

        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        let released = state.released.lock().unwrap().clone();
        // All 3 intermediate drafts were dropped and released; final emitted output was persisted!
        assert!(released.contains(&"lease-draft-1001".to_owned()));
        assert!(released.contains(&"lease-draft-1002".to_owned()));
        assert!(released.contains(&"lease-draft-1003".to_owned()));
        assert!(!released.contains(&"lease-final-4k".to_owned()));
    }
}
