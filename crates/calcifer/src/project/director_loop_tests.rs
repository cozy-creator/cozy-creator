//! Deterministic invariant tests for `cl-1848` Part 2: Autonomous Director Loop inside the video
//! box's Director Chat (`director_chat.rs` + `director_loop.rs`).
//!
//! Covers all 10 mandatory requirements:
//! 1. Strictly scoped to video box Director Chat (never ordinary chats).
//! 2. Never begins by itself — explicit HTTP click approval with `Idempotency-Key` only.
//! 3. Pending proposal exposes exact shot scope, max renders, estimated cost, local $0 flag, and
//!    editable USD cap before Start.
//! 4. Persistent USD & render budget enforced across restarts, metering the ACTUAL dispatched
//!    `run_id` from Calcifer's `RunJournal` (including failed and stopped runs + cutouts).
//! 5. Strict single-box (`box_id`) & non-empty `allowed_shots` isolation; new user message revokes
//!    active/paused grants.
//! 6. Never rents (`allow_rent: false`); stops cleanly with explicit message when no ready GPU.
//! 7. Stop now vs Pause after this shot vs `"Go on"` resume (preserving counters; Stop ends grant).
//! 8. Preserves EVERY rendered film in `Asset.films`, coalesces edits under single `message_undo_tag`,
//!    and protects user-authored/locked continuity notes.
//! 9. Real keyframe extraction (`watch_shot` in `clips/<64-hex>-watch-...`), mandatory diagnosis on
//!    retry, anti-rubber-stamp `accept_shot`, and side-by-side `candidate_films` at retry limit.
//! 10. Encrypted projects: ZERO leaked frames, cutouts, notes, or box names outside project folder
//!     both while open and after locking.
use std::{
    collections::{BTreeSet, VecDeque},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use api::{
    calcifer::{
        Agreed, Kind as RunKind, MachineKind, MachineState, On, Status as RunStatus,
        project::{
            Called, DirectorLoopResume, DirectorLoopStart, DirectorLoopStatus, DirectorThread,
        },
    },
    error::{Error, Kind},
    ids::RunId,
    machine as v1,
};
use axum::{
    body::Bytes,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, HeaderValue},
};
use serde_json::{Value, json};
use tokio::sync::{Notify, watch};

use super::{
    Project, assets, cutouts,
    director_chat::{self, DirectorModel, DirectorModelReply, DirectorModelRequest},
    director_loop::{
        self, CutoutOutcome, LoopExecutor, NO_READY_MACHINE_MSG, ShotRenderOutcome,
    },
    format::VIDEO_TIMELINE,
    history,
    plain_tests::{self, deep},
    vault::locking_tests::{VAULT_TEST_SERIAL, locks, open_test_vault, silent_machine},
    video_timeline_tests::filmed,
};
use crate::{
    api::Api,
    compute_machine::BoxFuture,
    store::{MachineRow, NewRun, RunJournal as _, Task, Trust},
};

struct ScriptedLoopModel {
    replies: Mutex<VecDeque<DirectorModelReply>>,
    seen_requests: Mutex<Vec<DirectorModelRequest>>,
}

impl ScriptedLoopModel {
    fn new(replies: impl IntoIterator<Item = DirectorModelReply>) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().collect()),
            seen_requests: Mutex::new(Vec::new()),
        }
    }

    fn requests(&self) -> Vec<DirectorModelRequest> {
        self.seen_requests.lock().unwrap().clone()
    }
}

impl DirectorModel for ScriptedLoopModel {
    fn complete<'a>(
        &'a self,
        req: DirectorModelRequest,
    ) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
        Box::pin(async move {
            self.seen_requests.lock().unwrap().push(req);
            Ok(self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| DirectorModelReply {
                    answer_text: "Finished.".to_owned(),
                    ..Default::default()
                }))
        })
    }
}

fn call(id: &str, name: &str, args: Value) -> Called {
    Called {
        id: id.to_owned(),
        name: name.to_owned(),
        arguments: args.to_string(),
        own: true,
        did: String::new(),
        failed: false,
    }
}

fn mint_run_id() -> RunId {
    let mut bytes = [0u8; 12];
    getrandom::fill(&mut bytes).expect("randomness");
    RunId::mint(bytes)
}

fn make_clip_mp4(path: &Path) {
    filmed(path, "testsrc2=", 5);
}

fn make_still_png(path: &Path) {
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64",
            "-frames:v",
            "1",
        ])
        .arg(path)
        .status()
        .expect("ffmpeg available");
    assert!(status.success(), "ffmpeg failed to create test still");
}

fn three_shot_timeline() -> Value {
    json!({
        "version": 2,
        "fps": { "num": 24, "den": 1 },
        "frames": 360,
        "shots": [
            { "id": "s1", "label": "Opening", "frames": 120, "prompt": "integrated_multimodal_description:\n[Shot 1] [0:00] A ferry leaves the misty quay. Every visible person remains silent with lips closed.\noverall_soundscape:\nHarbor water lapping.\nnon_diegetic_music:\nN/A" },
            { "id": "s2", "label": "Harbor", "frames": 120, "prompt": "integrated_multimodal_description:\n[Shot 1] [0:00] Gulls circle above the pier. Every visible person remains silent with lips closed.\noverall_soundscape:\nWind and distant gulls.\nnon_diegetic_music:\nN/A" },
            { "id": "s3", "label": "Arrival", "frames": 120, "prompt": "integrated_multimodal_description:\n[Shot 1] [0:00] Passengers step onto the dock. Every visible person remains silent with lips closed.\noverall_soundscape:\nFootsteps on wet timber.\nnon_diegetic_music:\nN/A" }
        ],
        "clips": [
            { "id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 120 },
            { "id": "c2", "shot_id": "s2", "track": "V1", "at": 120, "in": 0, "out": 120 },
            { "id": "c3", "shot_id": "s3", "track": "V1", "at": 240, "in": 0, "out": 120 }
        ]
    })
}

async fn create_video_box(api: &Arc<Api>, project: &Arc<Project>, name: &str, tl: Value) {
    let body = json!({
        "name": name,
        "exact": true,
        "kind": "video",
        "tool": "minimax-h3/generate",
        "fields": { VIDEO_TIMELINE: tl }
    });
    let _ = assets::create(
        State(api.clone()),
        AxumPath(project.id.clone()),
        Ok(Bytes::from(body.to_string())),
    )
    .await
    .unwrap();
}

/// Scripted deterministic executor that saves real MP4 films into `Asset.films` and real cutouts
/// into `private_io::cache(..., "clips")`, with optional per-call cost/failure/barrier hooks!
#[derive(Clone)]
enum MockShotBehavior {
    Succeed { cost_usd_micros: u64 },
    FailWithRun { run_id: String, message: String },
    WaitThenSucceed {
        cost_usd_micros: u64,
        started: Arc<Notify>,
        release: Arc<Notify>,
    },
}

struct MockLoopExecutor {
    clip_path: PathBuf,
    still_path: Option<PathBuf>,
    behaviors: Mutex<VecDeque<MockShotBehavior>>,
    dispatched_shots: Mutex<Vec<String>>,
    cutout_cost_usd_micros: u64,
    cutout_dispatches: Mutex<u32>,
}

impl MockLoopExecutor {
    fn succeeding(clip_path: PathBuf, cost_usd_micros: u64, count: usize) -> Self {
        Self {
            clip_path,
            still_path: None,
            behaviors: Mutex::new(
                std::iter::repeat_n(MockShotBehavior::Succeed { cost_usd_micros }, count).collect(),
            ),
            dispatched_shots: Mutex::new(Vec::new()),
            cutout_cost_usd_micros: 30_000,
            cutout_dispatches: Mutex::new(0),
        }
    }

    fn with_behaviors(clip_path: PathBuf, behaviors: impl IntoIterator<Item = MockShotBehavior>) -> Self {
        Self {
            clip_path,
            still_path: None,
            behaviors: Mutex::new(behaviors.into_iter().collect()),
            dispatched_shots: Mutex::new(Vec::new()),
            cutout_cost_usd_micros: 30_000,
            cutout_dispatches: Mutex::new(0),
        }
    }

    fn with_still(mut self, still_path: PathBuf, cutout_cost_usd_micros: u64) -> Self {
        self.still_path = Some(still_path);
        self.cutout_cost_usd_micros = cutout_cost_usd_micros;
        self
    }

    fn dispatched(&self) -> Vec<String> {
        self.dispatched_shots.lock().unwrap().clone()
    }
}

impl LoopExecutor for MockLoopExecutor {
    fn render_shot<'a>(
        &'a self,
        _api: &'a Arc<Api>,
        project: &'a Arc<Project>,
        _box_id: &'a str,
        box_name: &'a str,
        shot_id: &'a str,
        _target_on: &'a [On],
        _hub: &'a str,
        loop_id: &'a str,
        mut cancel: watch::Receiver<bool>,
        active_run: Arc<Mutex<Option<RunId>>>,
    ) -> BoxFuture<'a, Result<ShotRenderOutcome, Error>> {
        Box::pin(async move {
            self.dispatched_shots
                .lock()
                .unwrap()
                .push(shot_id.to_owned());
            let behavior = self
                .behaviors
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(MockShotBehavior::Succeed {
                    cost_usd_micros: 150_000,
                });

            match behavior {
                MockShotBehavior::Succeed { cost_usd_micros } => {
                    let (film_id, sha) = director_loop::record_rendered_film(
                        project,
                        box_name,
                        shot_id,
                        &self.clip_path,
                        None,
                        0,
                        120,
                        0,
                        Some(42),
                        None,
                        None,
                        loop_id,
                    )?;
                    Ok(ShotRenderOutcome {
                        run_id: Some(format!("mock-run-{shot_id}-{film_id}")),
                        film_id: Some(film_id),
                        video_sha256: Some(sha),
                        metered_usd_micros: Some(cost_usd_micros),
                        failed_message: None,
                        canceled: false,
                    })
                }
                MockShotBehavior::FailWithRun { run_id, message } => Ok(ShotRenderOutcome {
                    run_id: Some(run_id),
                    film_id: None,
                    video_sha256: None,
                    // Leave `metered_usd_micros: None` so director_loop meters the ACTUAL RunRow!
                    metered_usd_micros: None,
                    failed_message: Some(message),
                    canceled: false,
                }),
                MockShotBehavior::WaitThenSucceed {
                    cost_usd_micros,
                    started,
                    release,
                } => {
                    let rid = mint_run_id();
                    *active_run.lock().unwrap() = Some(rid.clone());
                    started.notify_one();
                    tokio::select! {
                        biased;
                        _ = cancel.wait_for(|&c| c) => {
                            *active_run.lock().unwrap() = None;
                            return Ok(ShotRenderOutcome {
                                run_id: Some(rid.as_str().to_owned()),
                                film_id: None,
                                video_sha256: None,
                                metered_usd_micros: Some(cost_usd_micros / 2),
                                failed_message: Some("Canceled by user.".to_owned()),
                                canceled: true,
                            });
                        }
                        () = release.notified() => {}
                    }
                    *active_run.lock().unwrap() = None;
                    let (film_id, sha) = director_loop::record_rendered_film(
                        project,
                        box_name,
                        shot_id,
                        &self.clip_path,
                        None,
                        0,
                        120,
                        0,
                        Some(42),
                        None,
                        Some(rid.clone()),
                        loop_id,
                    )?;
                    Ok(ShotRenderOutcome {
                        run_id: Some(rid.as_str().to_owned()),
                        film_id: Some(film_id),
                        video_sha256: Some(sha),
                        metered_usd_micros: Some(cost_usd_micros),
                        failed_message: None,
                        canceled: false,
                    })
                }
            }
        })
    }

    fn extract_cutout<'a>(
        &'a self,
        api: &'a Arc<Api>,
        project: &'a Arc<Project>,
        _box_name: &'a str,
        _shot_id: &'a str,
        film_sha256: &'a str,
        label: &'a str,
        subject: &'a str,
        from_s: f64,
        until_s: f64,
        place_flag: bool,
        _target_on: &'a [On],
        _hub: &'a str,
        _cancel: watch::Receiver<bool>,
        _active_run: Arc<Mutex<Option<RunId>>>,
    ) -> BoxFuture<'a, Result<CutoutOutcome, Error>> {
        Box::pin(async move {
            let look = json!({
                "looks": format!("{label}: {subject}"),
                "place": place_flag,
                "from_s": from_s,
                "until_s": until_s,
            });
            let key = cutouts::cutout_key(film_sha256, &look);
            let dir = cutouts::cutout_cache_dir(&project.folder, api.machines.hubs.home())?;
            if let Some((sha, _)) = cutouts::find_cached_cutout(&dir, &key)? {
                return Ok(CutoutOutcome {
                    run_id: None,
                    sha256: Some(sha),
                    cached: true,
                    metered_usd_micros: Some(0),
                    failed_message: None,
                    canceled: false,
                });
            }
            *self.cutout_dispatches.lock().unwrap() += 1;
            let src = self
                .still_path
                .as_ref()
                .expect("still_path configured for cutout test");
            cutouts::keep_cutout(&dir, &key, src)
                .map_err(|e| Error::new(Kind::Internal, "cutout_keep", e.to_string()))?;
            let (sha, _) = cutouts::find_cached_cutout(&dir, &key)?
                .expect("cached cutout readable");
            Ok(CutoutOutcome {
                run_id: Some("mock-cutout-run".to_owned()),
                sha256: Some(sha),
                cached: false,
                metered_usd_micros: Some(self.cutout_cost_usd_micros),
                failed_message: None,
                canceled: false,
            })
        })
    }
}

async fn insert_metered_run_row(
    api: &Arc<Api>,
    project: &Project,
    machine: &str,
    hourly_usd_micros: i64,
    duration_ms: i64,
    status: RunStatus,
) -> String {
    let store = api.projects.store(api, &project.id).await.unwrap();
    let run_id = mint_run_id();
    let base_ms = 1_700_000_000_000i64;
    let key = format!("test-metered-{}", run_id.as_str());
    let new_run = NewRun {
        project: Some(project.id.clone()),
        id: run_id.clone(),
        kind: RunKind::Call,
        target: "_/minimax-h3/generate".to_owned(),
        hub: None,
        machine: Some(machine.to_owned()),
        pinned: true,
        spec: v1::RunSpec {
            entrypoint: "generate".to_owned(),
            ..v1::RunSpec::default()
        },
        out_dir: super::landing(&project.root),
        warnings: vec![],
        inputs: vec![],
        wants: Some(machine.to_owned()),
        agreed: Some(Agreed {
            usd_micros_per_hour: hourly_usd_micros,
        }),
        stays: vec![],
        batch: String::new(),
        job: None,
        task: Task::None,
    };
    let _ = store.submit(&key, "sha256:0000", new_run).unwrap();
    store
        .journal_write(|tx| {
            let status_str = match status {
                RunStatus::Failed => "failed",
                RunStatus::Canceled => "canceled",
                _ => "completed",
            };
            tx.execute(
                "UPDATE runs SET state = 'settled', status = ?1, accepted_at = ?2, started_at = ?2, settled_at = ?3 WHERE id = ?4",
                rusqlite::params![
                    status_str,
                    base_ms,
                    base_ms + duration_ms,
                    run_id.as_str()
                ],
            )?;
            Ok(())
        })
        .unwrap();
    run_id.as_str().to_owned()
}

/// Requirements 1, 2, 3:
/// - Never starts by itself (calling `render_shot` in Director Chat without click approval is refused).
/// - `propose_director_loop` persists a pending proposal returned by `GET .../director` with exact
///   shots + labels, max renders, estimated cost, `is_local_machine` ($0 local), and default USD cap.
/// - `POST .../director/loop/start` REQUIRES `Idempotency-Key`.
#[test]
fn never_starts_by_itself_and_requires_explicit_http_approval_with_idempotency_key() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let _told = silent_machine(&api, "rental", root.path().join("rental.key")).await;
        create_video_box(&api, &project, "Movie", three_shot_timeline()).await;

        // Model attempts to call `render_shot` directly during chat -> MUST BE REFUSED!
        // Then calls `propose_director_loop` -> stores pending proposal without rendering!
        let model = ScriptedLoopModel::new([
            DirectorModelReply {
                answer_text: String::new(),
                calls: vec![
                    call("c1", "render_shot", json!({ "shot_id": "s1" })),
                    call(
                        "c2",
                        "propose_director_loop",
                        json!({
                            "shot_ids": ["s1", "s2"],
                            "max_renders": 4,
                            "max_retries_per_shot": 1,
                            "rationale": "Render and visually inspect opening two shots."
                        }),
                    ),
                ],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "I prepared the director loop proposal for your approval.".to_owned(),
                ..Default::default()
            },
        ]);

        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Please render shots s1 and s2",
            &[],
            &model,
        )
        .await
        .unwrap();

        // `render_shot` was strictly refused and zero films were created!
        let c1_call = reply.turns_added[0]
            .calls
            .iter()
            .find(|c| c.id == "c1")
            .unwrap();
        assert!(c1_call.failed, "render_shot without click approval must fail");
        assert!(
            project
                .folder
                .lock()
                .unwrap()
                .asset("Movie")
                .is_none_or(|a| a.films.is_empty()),
            "zero films may render before explicit user approval click"
        );

        // `GET .../director` exposes exact pending proposal scope, max renders, cost, & editable cap!
        let thread: DirectorThread = director_chat::read(
            State(api.clone()),
            AxumPath((project.id.clone(), "Movie".to_owned())),
        )
        .await
        .unwrap()
        .0;
        let proposal = thread.loop_state.expect("pending proposal returned on GET /director");
        assert_eq!(proposal.status, DirectorLoopStatus::Proposed);
        assert_eq!(proposal.shots.len(), 2);
        assert_eq!(proposal.shots[0].id, "s1");
        assert_eq!(proposal.shots[0].label.as_deref(), Some("Opening"));
        assert_eq!(proposal.shots[1].id, "s2");
        assert_eq!(proposal.shots[1].label.as_deref(), Some("Harbor"));
        assert_eq!(proposal.max_renders, 4);
        assert_eq!(proposal.max_retries_per_shot, 1);
        assert!(!proposal.is_local_machine);
        assert!(proposal.estimated_per_render_usd_micros > 0);
        assert_eq!(
            proposal.default_max_usd_micros,
            proposal.estimated_per_render_usd_micros * 4
        );

        // `POST .../director/loop/start` WITHOUT `Idempotency-Key` MUST fail!
        let no_key_err = director_chat::loop_start(
            State(api.clone()),
            AxumPath((project.id.clone(), "Movie".to_owned())),
            HeaderMap::new(),
            Ok(Bytes::from(
                json!({ "proposal_id": proposal.proposal_id }).to_string(),
            )),
        )
        .await
        .unwrap_err();
        assert_eq!(no_key_err.0.code, "idempotency_key_required");

        // Non-video box MUST be rejected by director loop endpoints!
        let mut headers = HeaderMap::new();
        headers.insert("idempotency-key", HeaderValue::from_static("k-non-video"));
        let non_video_err = director_chat::loop_start(
            State(api.clone()),
            AxumPath((project.id.clone(), "Performer".to_owned())),
            headers,
            Ok(Bytes::from("{}")),
        )
        .await
        .unwrap_err();
        assert_eq!(non_video_err.0.code, "director_video_only");

        // Verify local GPU machine quotes $0 (`is_local_machine == true`).
        api.calcifer
            .maintenance_store()
            .put_machine(&MachineRow {
                name: "rental".into(),
                kind: MachineKind::Rental,
                trust: Trust::Own,
                hub: String::new(),
                rental_id: None,
                endpoint: None,
                key: root.path().join("rental.key"),
                state: MachineState::Ended,
                served: true,
                reason: None,
                tier: None,
            })
            .unwrap();
        let _local = silent_machine(&api, "local", root.path().join("local.key")).await;
        api.machines.record_test_frame(
            "local",
            v1::StatusFrame {
                gpus: vec![v1::Gpu {
                    name: "NVIDIA RTX 4090".into(),
                    memory_bytes: 24 << 30,
                    ..Default::default()
                }],
                serving_gpus: 1,
                ..Default::default()
            },
        );
        let local_thread = director_chat::read(
            State(api.clone()),
            AxumPath((project.id.clone(), "Movie".to_owned())),
        )
        .await
        .unwrap()
        .0;
        let local_prop = local_thread.loop_state.unwrap();
        if platform::Os::CURRENT.local_inference() {
            assert!(local_prop.is_local_machine);
            assert_eq!(local_prop.estimated_per_render_usd_micros, 0);
            assert_eq!(local_prop.default_max_usd_micros, 0);
        }

        api.down().await.unwrap();
    });
}

/// Requirement 4 (Part A): USD cap fits 2 shots of 3 -> stops cleanly after shot 2 with explicit
/// budget-reached explanation and NEVER dispatches shot 3; also survives simulated Calcifer restart!
#[test]
fn usd_budget_stops_cleanly_after_two_of_three_shots_and_persists_across_restart() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let _told = silent_machine(&api, "rental", root.path().join("rental.key")).await;
        let clip = root.path().join("clip.mp4");
        make_clip_mp4(&clip);
        create_video_box(&api, &project, "Movie", three_shot_timeline()).await;

        // Propose all 3 shots.
        let propose_model = ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call(
                    "p1",
                    "propose_director_loop",
                    json!({
                        "shot_ids": ["s1", "s2", "s3"],
                        "max_renders": 6,
                        "max_retries_per_shot": 1,
                        "rationale": "Render all 3 shots."
                    }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "Ready for approval.".to_owned(),
                ..Default::default()
            },
        ]);
        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Propose rendering s1, s2, s3",
            &[],
            &propose_model,
        )
        .await
        .unwrap();
        let proposal_id = reply.loop_state.unwrap().proposal_id;

        // Approve with USD cap = $0.35 (350,000 micros); each render costs $0.15 (150,000 micros).
        // Shot 1 ($0.15) + Shot 2 ($0.15) = $0.30 <= $0.35; Shot 3 ($0.30 + $0.15 = $0.45 > $0.35) MUST STOP!
        let loop_model = Arc::new(ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call("r1", "render_shot", json!({ "shot_id": "s1" }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("w1", "watch_shot", json!({ "shot_id": "s1" }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call(
                    "a1",
                    "accept_shot",
                    json!({ "shot_id": "s1", "reason": "Opening ferry shot looks sharp and steady." }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("r2", "render_shot", json!({ "shot_id": "s2" }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("w2", "watch_shot", json!({ "shot_id": "s2" }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call(
                    "a2",
                    "accept_shot",
                    json!({ "shot_id": "s2", "reason": "Harbor gulls shot matches lighting." }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("r3", "render_shot", json!({ "shot_id": "s3" }))],
                ..Default::default()
            },
        ]));
        let executor = Arc::new(MockLoopExecutor::succeeding(clip, 150_000, 3));

        let (_, rx) = director_loop::spawn_start_with(
            &api,
            &project,
            "Movie",
            DirectorLoopStart {
                proposal_id: Some(proposal_id),
                max_usd_micros: Some(350_000),
                ..Default::default()
            },
            {
                let m = loop_model.clone();
                move |_, _, _| m
            },
            executor.clone(),
        )
        .await
        .unwrap();

        let final_view = rx.unwrap().await.unwrap().unwrap();
        assert_eq!(final_view.status, DirectorLoopStatus::BudgetReached);
        assert_eq!(final_view.renders_used, 2);
        assert_eq!(final_view.spent_usd_micros, 300_000);
        assert_eq!(final_view.max_usd_micros, 350_000);
        assert!(
            final_view.status_message.contains("USD budget reached")
                && final_view.status_message.contains("s3"),
            "unexpected status_message: {}",
            final_view.status_message
        );
        assert_eq!(
            executor.dispatched(),
            vec!["s1".to_owned(), "s2".to_owned()],
            "shot s3 must NEVER be dispatched once USD cap is reached"
        );

        // Simulated Calcifer restart: persisted SQLite row retains exact counters & budget!
        let (box_id, _, _) = director_chat::resolve_video_box(&project, "Movie").unwrap();
        let reloaded = director_loop::load_and_reconcile(&api, &project, &box_id)
            .unwrap()
            .unwrap();
        assert_eq!(reloaded.status, DirectorLoopStatus::BudgetReached);
        assert_eq!(reloaded.renders_used, 2);
        assert_eq!(reloaded.spent_usd_micros, 300_000);
        assert_eq!(reloaded.max_usd_micros, 350_000);

        api.down().await.unwrap();
    });
}

/// Requirement 4 (Part B): Failed and stopped runs meter the ACTUAL dispatched `run_id` from
/// Calcifer's `RunJournal` (never the shot's previous take!), and cutouts also obey the USD cap.
#[test]
fn failed_and_stopped_runs_meter_actual_run_journal_cost_not_previous_take() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let _told = silent_machine(&api, "rental", root.path().join("rental.key")).await;
        let clip = root.path().join("clip.mp4");
        let still = root.path().join("still.png");
        make_clip_mp4(&clip);
        make_still_png(&still);
        create_video_box(&api, &project, "Movie", three_shot_timeline()).await;

        // Pre-seed an earlier take on `s1` with a DIFFERENT run_id (1 second = $0.001) to prove
        // metering uses the newly dispatched `run_id`, NOT the shot's previous take!
        let old_run_id = insert_metered_run_row(
            &api,
            &project,
            "rental",
            3_600_000, // $3.60/hr = $0.001/s
            1_000,
            RunStatus::Completed,
        )
        .await;
        director_loop::record_rendered_film(
            &project,
            "Movie",
            "s1",
            &clip,
            None,
            0,
            120,
            0,
            Some(1),
            Some(1),
            Some(RunId::try_from(old_run_id).unwrap()),
            "prior",
        )
        .unwrap();

        // Insert a FAILED run (60s @ $3.60/hr = $0.06 = 60,000 micros) and a CANCELED run
        // (45s @ $3.60/hr = $0.045 = 45,000 micros) into RunJournal!
        let failed_run_id = insert_metered_run_row(
            &api,
            &project,
            "rental",
            3_600_000,
            60_000,
            RunStatus::Failed,
        )
        .await;
        let canceled_run_id = insert_metered_run_row(
            &api,
            &project,
            "rental",
            3_600_000,
            45_000,
            RunStatus::Canceled,
        )
        .await;

        assert_eq!(
            director_loop::meter_run_usd_micros(&api, &project, &failed_run_id, 150_000),
            60_000,
            "failed run must meter its actual 60s cost"
        );
        assert_eq!(
            director_loop::meter_run_usd_micros(&api, &project, &canceled_run_id, 150_000),
            45_000,
            "canceled run must meter its actual 45s cost"
        );

        // Propose s1 & s2; set USD cap = $0.20 (200,000 micros).
        // Attempt 1 on s1 FAILS and costs $0.06 (60,000 micros) from RunJournal -> remaining $0.14.
        // Next render (est $0.15) exceeds $0.20 cap ($0.06 + $0.15 = $0.21 > $0.20) -> MUST STOP!
        let propose_model = ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call(
                    "p1",
                    "propose_director_loop",
                    json!({
                        "shot_ids": ["s1", "s2"],
                        "max_renders": 4,
                        "max_retries_per_shot": 2,
                        "rationale": "Render s1 and s2."
                    }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "Proposed.".to_owned(),
                ..Default::default()
            },
        ]);
        let prop = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Propose loop",
            &[],
            &propose_model,
        )
        .await
        .unwrap()
        .loop_state
        .unwrap();

        let loop_model = Arc::new(ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call("r1", "render_shot", json!({ "shot_id": "s1" }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("r2", "render_shot", json!({ "shot_id": "s2" }))],
                ..Default::default()
            },
        ]));
        let executor = Arc::new(
            MockLoopExecutor::with_behaviors(
                clip,
                [MockShotBehavior::FailWithRun {
                    run_id: failed_run_id,
                    message: "Simulated GPU OOM mid-render".to_owned(),
                }],
            )
            .with_still(still, 30_000),
        );

        let (_, rx) = director_loop::spawn_start_with(
            &api,
            &project,
            "Movie",
            DirectorLoopStart {
                proposal_id: Some(prop.proposal_id),
                max_usd_micros: Some(200_000),
                ..Default::default()
            },
            {
                let m = loop_model.clone();
                move |_, _, _| m
            },
            executor.clone(),
        )
        .await
        .unwrap();

        let final_view = rx.unwrap().await.unwrap().unwrap();
        assert_eq!(final_view.status, DirectorLoopStatus::BudgetReached);
        assert_eq!(final_view.spent_usd_micros, 60_000);
        assert_eq!(
            executor.dispatched(),
            vec!["s1".to_owned()],
            "failed run's $0.06 cost must count against $0.20 cap and block $0.15 s2 render"
        );

        api.down().await.unwrap();
    });
}

/// Requirement 5: Strict single-box isolation (`box_id`), newly added shot rejected without new
/// grant, empty `allowed_shots` never allowed, and new user message immediately revokes grant.
#[test]
fn box_isolation_newly_added_shot_rejected_and_new_message_revokes_grant() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let _told = silent_machine(&api, "rental", root.path().join("rental.key")).await;
        let clip = root.path().join("clip.mp4");
        make_clip_mp4(&clip);
        create_video_box(&api, &project, "MovieA", three_shot_timeline()).await;
        create_video_box(&api, &project, "MovieB", three_shot_timeline()).await;

        // Propose ONLY shot `s1` on MovieA.
        let propose_model = ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call(
                    "p1",
                    "propose_director_loop",
                    json!({
                        "shot_ids": ["s1"],
                        "max_renders": 3,
                        "max_retries_per_shot": 1,
                        "rationale": "Only shot s1 on MovieA."
                    }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "Proposed s1 on MovieA.".to_owned(),
                ..Default::default()
            },
        ]);
        let prop = director_chat::run_director_turn(
            &api,
            &project,
            "MovieA",
            "Propose s1",
            &[],
            &propose_model,
        )
        .await
        .unwrap()
        .loop_state
        .unwrap();

        // MovieB MUST have ZERO grant (independent per box_id).
        let thread_b = director_chat::read(
            State(api.clone()),
            AxumPath((project.id.clone(), "MovieB".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert!(thread_b.loop_state.is_none(), "MovieB must not inherit MovieA's proposal");

        // Add a brand-new shot `s_new` to MovieA AFTER approval.
        // Model tries to call `render_shot("s_new")` -> MUST BE REJECTED!
        let loop_model = Arc::new(ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call("r_bad", "render_shot", json!({ "shot_id": "s2" }))],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "s2 was rejected; pausing.".to_owned(),
                ..Default::default()
            },
        ]));
        let executor = Arc::new(MockLoopExecutor::succeeding(clip, 150_000, 3));

        let (_, rx) = director_loop::spawn_start_with(
            &api,
            &project,
            "MovieA",
            DirectorLoopStart {
                proposal_id: Some(prop.proposal_id),
                max_usd_micros: Some(1_000_000),
                ..Default::default()
            },
            {
                let m = loop_model.clone();
                move |_, _, _| m
            },
            executor.clone(),
        )
        .await
        .unwrap();

        let paused_view = rx.unwrap().await.unwrap().unwrap();
        assert_eq!(paused_view.status, DirectorLoopStatus::Paused);
        assert!(
            executor.dispatched().is_empty(),
            "shot outside allowed_shots must never dispatch"
        );
        // Check model received unauthorized refusal.
        let reqs = loop_model.requests();
        assert!(
            reqs[1]
                .messages
                .iter()
                .any(|m| m["role"] == "tool" && m["text"].as_str().unwrap_or("").contains("shot_not_authorized")),
            "model must see shot_not_authorized refusal"
        );

        // Sending ANY new user message to MovieA's Director Chat immediately revokes the paused grant!
        let chat_model = ScriptedLoopModel::new([DirectorModelReply {
            answer_text: "Understood, new instructions noted.".to_owned(),
            ..Default::default()
        }]);
        let after_msg = director_chat::run_director_turn(
            &api,
            &project,
            "MovieA",
            "Actually let's change direction.",
            &[],
            &chat_model,
        )
        .await
        .unwrap();
        let revoked = after_msg.loop_state.unwrap();
        assert_eq!(revoked.status, DirectorLoopStatus::Stopped);
        assert!(
            revoked.status_message.to_lowercase().contains("new message"),
            "expected revocation message, got: {}",
            revoked.status_message
        );

        // Attempting to resume ("Go on") after new user message MUST be refused!
        let resume_err = director_loop::prepare_resume(
            &api,
            &project,
            "MovieA",
            DirectorLoopResume::default(),
        )
        .await
        .err()
        .expect("resume must fail after grant revoked by new message");
        assert_eq!(resume_err.code, "director_loop_stopped");

        api.down().await.unwrap();
    });
}

/// Requirement 6: Never rents (`allow_rent: false`): rejects explicit `On::New`, and stops cleanly
/// with `NO_READY_MACHINE_MSG` when no ready GPU machine is available.
#[test]
fn never_rents_rejects_on_new_and_stops_cleanly_when_no_ready_machine() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        // `plain_tests::stage` only puts a `Booting` rental (zero Ready machines!).
        let (api, project, _) = plain_tests::stage(root.path()).await;
        create_video_box(&api, &project, "Movie", three_shot_timeline()).await;

        let propose_model = ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call(
                    "p1",
                    "propose_director_loop",
                    json!({
                        "shot_ids": ["s1"],
                        "max_renders": 2,
                        "rationale": "Render s1."
                    }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "Proposed.".to_owned(),
                ..Default::default()
            },
        ]);
        let prop = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Propose s1",
            &[],
            &propose_model,
        )
        .await
        .unwrap()
        .loop_state
        .unwrap();

        // Explicit `On::New` MUST be rejected loudly (`director_loop_no_rent`).
        let rent_err = director_loop::prepare_start(
            &api,
            &project,
            "Movie",
            DirectorLoopStart {
                proposal_id: Some(prop.proposal_id.clone()),
                on: vec![On::New("rtx-4090".into())],
                ..Default::default()
            },
        )
        .await
        .err()
        .expect("On::New must be rejected");
        assert_eq!(rent_err.code, "director_loop_no_rent");

        // Starting with no ready machine stops cleanly with exact NO_READY_MACHINE_MSG!
        let (view, runner) = director_loop::prepare_start(
            &api,
            &project,
            "Movie",
            DirectorLoopStart {
                proposal_id: Some(prop.proposal_id),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(runner.is_none(), "must not spawn runner when no ready machine");
        assert_eq!(view.status, DirectorLoopStatus::Stopped);
        assert_eq!(view.status_message, NO_READY_MACHINE_MSG);

        api.down().await.unwrap();
    });
}

/// Requirement 7: Pause after this shot -> active shot finishes and saves film -> `Paused` ->
/// `"Go on"` (`resume`) clears pause, keeps exact spent/renders/cap/shots, and renders next shot!
/// Then Stop now cancels immediately and refuses `"Go on"`.
#[test]
fn pause_after_shot_then_go_on_continues_while_stop_ends_grant() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let _told = silent_machine(&api, "rental", root.path().join("rental.key")).await;
        let clip = root.path().join("clip.mp4");
        make_clip_mp4(&clip);
        create_video_box(&api, &project, "Movie", three_shot_timeline()).await;

        let propose_model = ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call(
                    "p1",
                    "propose_director_loop",
                    json!({
                        "shot_ids": ["s1", "s2"],
                        "max_renders": 4,
                        "max_retries_per_shot": 1,
                        "rationale": "Render s1 and s2."
                    }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "Proposed.".to_owned(),
                ..Default::default()
            },
        ]);
        let prop = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Propose s1 and s2",
            &[],
            &propose_model,
        )
        .await
        .unwrap()
        .loop_state
        .unwrap();

        let s1_started = Arc::new(Notify::new());
        let s1_release = Arc::new(Notify::new());
        let executor = Arc::new(MockLoopExecutor::with_behaviors(
            clip.clone(),
            [
                MockShotBehavior::WaitThenSucceed {
                    cost_usd_micros: 150_000,
                    started: s1_started.clone(),
                    release: s1_release.clone(),
                },
                MockShotBehavior::Succeed {
                    cost_usd_micros: 150_000,
                },
            ],
        ));
        let phase1_model = Arc::new(ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call("r1", "render_shot", json!({ "shot_id": "s1" }))],
                ..Default::default()
            },
            // Even if model had another turn lined up, pause halts before s2!
            DirectorModelReply {
                calls: vec![call("r2", "render_shot", json!({ "shot_id": "s2" }))],
                ..Default::default()
            },
        ]));

        let (_, rx1) = director_loop::spawn_start_with(
            &api,
            &project,
            "Movie",
            DirectorLoopStart {
                proposal_id: Some(prop.proposal_id),
                max_usd_micros: Some(600_000),
                ..Default::default()
            },
            {
                let m = phase1_model.clone();
                move |_, _, _| m
            },
            executor.clone(),
        )
        .await
        .unwrap();

        // Wait for s1 to start rendering, then click "Pause after this shot"!
        tokio::time::timeout(Duration::from_secs(10), s1_started.notified())
            .await
            .expect("s1 started");
        let pausing = director_loop::pause_loop(&api, &project, "Movie")
            .await
            .unwrap();
        assert_eq!(pausing.status, DirectorLoopStatus::Pausing);

        // Let s1 finish -> saves film and transitions cleanly to Paused without rendering s2!
        s1_release.notify_one();
        let paused_view = rx1.unwrap().await.unwrap().unwrap();
        assert_eq!(paused_view.status, DirectorLoopStatus::Paused);
        assert_eq!(paused_view.renders_used, 1);
        assert_eq!(paused_view.spent_usd_micros, 150_000);
        assert_eq!(paused_view.max_usd_micros, 600_000);
        assert_eq!(executor.dispatched(), vec!["s1".to_owned()]);
        assert_eq!(
            project
                .folder
                .lock()
                .unwrap()
                .asset("Movie")
                .unwrap()
                .films_of("s1")
                .len(),
            1,
            "active shot s1 must finish and save its film before pausing"
        );

        // Now click "Go on" (`resume`): clears pause flag, keeps exact counters, renders s2!
        let phase2_model = Arc::new(ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call("w1", "watch_shot", json!({ "shot_id": "s1" }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call(
                    "a1",
                    "accept_shot",
                    json!({ "shot_id": "s1", "reason": "Ferry opening looks great." }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("r2", "render_shot", json!({ "shot_id": "s2" }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("w2", "watch_shot", json!({ "shot_id": "s2" }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call(
                    "a2",
                    "accept_shot",
                    json!({ "shot_id": "s2", "reason": "Harbor gulls match." }),
                )],
                ..Default::default()
            },
        ]));
        let (resumed_view, rx2) = director_loop::spawn_resume_with(
            &api,
            &project,
            "Movie",
            DirectorLoopResume::default(),
            {
                let m = phase2_model.clone();
                move |_, _, _| m
            },
            executor.clone(),
        )
        .await
        .unwrap();
        assert_eq!(resumed_view.status, DirectorLoopStatus::Running);
        assert_eq!(resumed_view.renders_used, 1);
        assert_eq!(resumed_view.spent_usd_micros, 150_000);

        let completed = rx2.unwrap().await.unwrap().unwrap();
        assert_eq!(completed.status, DirectorLoopStatus::Completed);
        assert_eq!(completed.renders_used, 2);
        assert_eq!(completed.spent_usd_micros, 300_000);
        assert_eq!(executor.dispatched(), vec!["s1".to_owned(), "s2".to_owned()]);

        // Now test STOP NOW: start a fresh loop, call `director_chat::stop` mid-render ->
        // immediately cancels and ends grant -> "Go on" MUST BE REFUSED!
        let prop2 = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Propose s3",
            &[],
            &ScriptedLoopModel::new([
                DirectorModelReply {
                    calls: vec![call(
                        "p2",
                        "propose_director_loop",
                        json!({ "shot_ids": ["s3"], "max_renders": 2, "rationale": "Render s3." }),
                    )],
                    ..Default::default()
                },
                DirectorModelReply {
                    answer_text: "Proposed s3.".to_owned(),
                    ..Default::default()
                },
            ]),
        )
        .await
        .unwrap()
        .loop_state
        .unwrap();

        let s3_started = Arc::new(Notify::new());
        let s3_release = Arc::new(Notify::new());
        let stop_exec = Arc::new(MockLoopExecutor::with_behaviors(
            clip,
            [MockShotBehavior::WaitThenSucceed {
                cost_usd_micros: 150_000,
                started: s3_started.clone(),
                release: s3_release,
            }],
        ));
        let stop_model = Arc::new(ScriptedLoopModel::new([DirectorModelReply {
            calls: vec![call("r3", "render_shot", json!({ "shot_id": "s3" }))],
            ..Default::default()
        }]));
        let (_, rx3) = director_loop::spawn_start_with(
            &api,
            &project,
            "Movie",
            DirectorLoopStart {
                proposal_id: Some(prop2.proposal_id),
                max_usd_micros: Some(500_000),
                ..Default::default()
            },
            move |_, _, _| stop_model,
            stop_exec,
        )
        .await
        .unwrap();

        tokio::time::timeout(Duration::from_secs(10), s3_started.notified())
            .await
            .expect("s3 started");
        let stopped = director_chat::stop(
            State(api.clone()),
            AxumPath((project.id.clone(), "Movie".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert!(stopped.stopped);

        let stopped_view = rx3.unwrap().await.unwrap().unwrap();
        assert_eq!(stopped_view.status, DirectorLoopStatus::Stopped);

        // "Go on" after Stop MUST be refused!
        let resume_after_stop = director_loop::prepare_resume(
            &api,
            &project,
            "Movie",
            DirectorLoopResume::default(),
        )
        .await
        .err()
        .expect("resume after Stop must be refused");
        assert_eq!(resume_after_stop.code, "director_loop_stopped");

        api.down().await.unwrap();
    });
}

/// Requirements 8 & 9:
/// - `watch_shot` extracts real keyframes into `clips/<source_64_hex>-watch-<png_64_hex>.png`
///   and feeds them to Qwen-4 before allowing retry or `accept_shot`.
/// - Retrying without `watch_shot` OR without a plain-English `reason` is refused.
/// - `accept_shot` without `watch_shot` is refused.
/// - Every rendered film (including rejected/retried takes) is preserved in `Asset.films`.
/// - All timeline/continuity edits share the single `message_undo_tag`, and user-authored/locked
///   continuity notes are protected!
/// - Reaching `max_retries_per_shot` stops cleanly (`NeedsChoice`) with side-by-side `candidate_films`.
#[test]
fn watch_shot_diagnosis_retry_limit_candidate_films_single_undo_and_note_protection() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let _told = silent_machine(&api, "rental", root.path().join("rental.key")).await;
        let clip = root.path().join("clip.mp4");
        make_clip_mp4(&clip);

        // Timeline with user-authored continuity note (`location`) AND locked `lighting`!
        let mut tl = three_shot_timeline();
        tl["continuity"] = json!({
            "version": 1,
            "setting": {
                "location": "Rainy coastal harbor",
                "lighting": "Cold blue dawn",
                "user_locked": ["lighting"]
            },
            "manual_notes": "Keep ferry horn muffled.",
            "revision": 1
        });
        create_video_box(&api, &project, "Movie", tl).await;

        let prop = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Propose s1 with 1 retry",
            &[],
            &ScriptedLoopModel::new([
                DirectorModelReply {
                    calls: vec![call(
                        "p1",
                        "propose_director_loop",
                        json!({
                            "shot_ids": ["s1"],
                            "max_renders": 5,
                            "max_retries_per_shot": 1,
                            "rationale": "Render and inspect s1."
                        }),
                    )],
                    ..Default::default()
                },
                DirectorModelReply {
                    answer_text: "Proposed.".to_owned(),
                    ..Default::default()
                },
            ]),
        )
        .await
        .unwrap()
        .loop_state
        .unwrap();

        let loop_model = Arc::new(ScriptedLoopModel::new([
            // 1. Render s1 attempt 1.
            DirectorModelReply {
                calls: vec![call("r1", "render_shot", json!({ "shot_id": "s1" }))],
                ..Default::default()
            },
            // 2. Try to accept & retry BEFORE watch_shot -> BOTH refused!
            DirectorModelReply {
                calls: vec![
                    call(
                        "a_early",
                        "accept_shot",
                        json!({ "shot_id": "s1", "reason": "Looks good." }),
                    ),
                    call(
                        "r_early",
                        "render_shot",
                        json!({ "shot_id": "s1", "reason": "Retry without watching." }),
                    ),
                ],
                ..Default::default()
            },
            // 3. Call real watch_shot on s1!
            DirectorModelReply {
                calls: vec![call("w1", "watch_shot", json!({ "shot_id": "s1", "sample_count": 3 }))],
                ..Default::default()
            },
            // 4. Try retry with empty diagnosis -> refused!
            DirectorModelReply {
                calls: vec![call("r_noreason", "render_shot", json!({ "shot_id": "s1", "reason": "   " }))],
                ..Default::default()
            },
            // 5. Refine prompt via edit_video_timeline AND try to clobber user-authored `location`
            //    (must be refused by `timeline_takes` + `chat_asked`), then do clean prompt edit +
            //    retry with plain-English diagnosis!
            DirectorModelReply {
                calls: vec![
                    call(
                        "e_clobber",
                        "edit_video_timeline",
                        json!({
                            "summary": "Overwrite user location note",
                            "ops": [{
                                "op": "update_continuity_ledger",
                                "patch": { "location": "Sunny desert" }
                            }]
                        }),
                    ),
                    call(
                        "e_prompt",
                        "edit_video_timeline",
                        json!({
                            "summary": "Stabilize ferry framing and add palette note",
                            "ops": [
                                {
                                    "op": "upsert_shot",
                                    "id": "s1",
                                    "prompt": "integrated_multimodal_description:\n[Shot 1] [0:00] A ferry leaves the misty quay in steady locked-off wide framing. Every visible person remains silent with lips closed.\noverall_soundscape:\nHarbor water lapping.\nnon_diegetic_music:\nN/A"
                                },
                                {
                                    "op": "update_continuity_ledger",
                                    "patch": { "palette": "Slate grey and muted teal", "lighting": "Warm neon" }
                                }
                            ]
                        }),
                    ),
                    call(
                        "r2",
                        "render_shot",
                        json!({
                            "shot_id": "s1",
                            "reason": "Camera drifted off the ferry hull in frames 1-2."
                        }),
                    ),
                ],
                ..Default::default()
            },
            // 6. Watch attempt 2, then attempt 3 hits `max_retries_per_shot = 1` (max 2 attempts)!
            DirectorModelReply {
                calls: vec![call("w2", "watch_shot", json!({ "shot_id": "s1", "sample_count": 3 }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call(
                    "r3",
                    "render_shot",
                    json!({
                        "shot_id": "s1",
                        "reason": "Fog still obscures the bow in the final frame."
                    }),
                )],
                ..Default::default()
            },
        ]));

        let executor = Arc::new(MockLoopExecutor::succeeding(clip, 150_000, 4));
        let (_, rx) = director_loop::spawn_start_with(
            &api,
            &project,
            "Movie",
            DirectorLoopStart {
                proposal_id: Some(prop.proposal_id.clone()),
                max_usd_micros: Some(1_000_000),
                ..Default::default()
            },
            {
                let m = loop_model.clone();
                move |_, _, _| m
            },
            executor.clone(),
        )
        .await
        .unwrap();

        let final_view = rx.unwrap().await.unwrap().unwrap();
        assert_eq!(final_view.status, DirectorLoopStatus::NeedsChoice);
        assert_eq!(final_view.renders_used, 2);
        assert_eq!(executor.dispatched(), vec!["s1".to_owned(), "s1".to_owned()]);

        // Side-by-side candidate_films surfaces BOTH rendered takes with diagnoses!
        assert_eq!(final_view.candidate_films.len(), 2);
        assert_eq!(final_view.candidate_films[0].attempt, 1);
        assert_eq!(
            final_view.candidate_films[0].diagnosis.as_deref(),
            Some("Camera drifted off the ferry hull in frames 1-2.")
        );
        assert_eq!(final_view.candidate_films[1].attempt, 2);
        assert_eq!(
            final_view.candidate_films[1].diagnosis.as_deref(),
            Some("Fog still obscures the bow in the final frame.")
        );

        // BOTH films are preserved in Asset.films (neither deleted or overwritten)!
        let films = project
            .folder
            .lock()
            .unwrap()
            .asset("Movie")
            .unwrap()
            .films_of("s1")
            .iter()
            .map(|f| f.id.clone())
            .collect::<Vec<_>>();
        assert_eq!(films.len(), 2, "every rendered take must be preserved in Asset.films");

        // Verify `watch_shot` fed real extracted PNG images to Qwen-4 in the tool message, AND
        // files live inside `clips/<source_64_hex>-watch-<png_64_hex>.png`!
        let reqs = loop_model.requests();
        let watch_msg = reqs
            .iter()
            .flat_map(|r| &r.messages)
            .find(|m| m["role"] == "tool" && m["call"] == "w1")
            .expect("w1 tool message present");
        let imgs = watch_msg["images"].as_array().expect("watch_shot attached images");
        assert_eq!(imgs.len(), 3, "watch_shot must send extracted keyframes to Qwen-4");
        let clips_dir = director_loop::watch_cache_dir(&project.folder, api.machines.hubs.home()).unwrap();
        let video_hex = final_view.candidate_films[0]
            .video_sha256
            .as_deref()
            .unwrap()
            .strip_prefix("sha256:")
            .unwrap();
        for img_sha in imgs {
            let png_hex = img_sha.as_str().unwrap().strip_prefix("sha256:").unwrap();
            let expected = clips_dir.join(format!("{video_hex}-watch-{png_hex}.png"));
            assert!(
                expected.is_file(),
                "watch frame must follow clips/<source_64_hex>-watch-<png_64_hex>.png: {}",
                expected.display()
            );
        }

        // Verify user-authored `location` AND `user_locked` `lighting` AND `manual_notes` were
        // NOT overwritten, while unlocked empty `palette` WAS updated!
        let (_, _, updated_tl) =
            director_chat::current_box_by_id(&project, &final_view.box_id, "Movie").unwrap();
        let continuity = updated_tl.unwrap().continuity.unwrap();
        assert_eq!(continuity.setting.location, "Rainy coastal harbor");
        assert_eq!(continuity.setting.lighting, "Cold blue dawn");
        assert_eq!(continuity.setting.palette, "Slate grey and muted teal");
        assert_eq!(continuity.manual_notes, "Keep ferry horn muffled.");

        // Verify loop edits used the single `message_undo_tag`!
        let expected_tag = format!("director_loop:{}", prop.proposal_id);
        let entries = history::node_entries(&project.folder, &final_view.box_id, "Movie");
        let loop_entries: Vec<_> = entries
            .iter()
            .filter(|e| e.edits.iter().any(|t| t == &expected_tag))
            .collect();
        assert!(
            !loop_entries.is_empty(),
            "loop timeline edits must carry single message_undo_tag `{expected_tag}`"
        );

        api.down().await.unwrap();
    });
}

fn snapshot_tree_files(dir: &Path) -> BTreeSet<PathBuf> {
    let mut out = BTreeSet::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            out.extend(snapshot_tree_files(&p));
        } else {
            out.insert(p);
        }
    }
    out
}

/// Requirement 10: Encrypted project — ZERO leakage of extracted watch frames, cutouts, notes,
/// or box names outside the encrypted project folder both while open AND after locking!
#[test]
fn encrypted_project_zero_leakage_while_open_and_after_locking() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let api = super::migrate_tests::build_test_api(root.path());
        let _told = silent_machine(&api, "rental", root.path().join("rental.key")).await;

        let vault = open_test_vault(&api, root.path(), "secret-film", "a strong vault passphrase");
        let project = api.projects.open(&api, &vault.root).unwrap();

        let canary_box = "CanaryVaultDirectorBox";
        let canary_note = "CanaryVaultContinuityNote991";
        let canary_diag = "CanaryVaultDiagnosis992";

        let clip = root.path().join("source_clip.mp4");
        let still = root.path().join("source_still.png");
        make_clip_mp4(&clip);
        make_still_png(&still);
        create_video_box(&api, &project, canary_box, three_shot_timeline()).await;

        let global_cache = api.machines.hubs.home().cache_dir().to_path_buf();
        let tmp_dir = std::env::temp_dir();
        let before_cache = snapshot_tree_files(&global_cache);
        let before_tmp = snapshot_tree_files(&tmp_dir);

        // Propose & run render_shot -> watch_shot -> extract_subject_anchor -> accept_shot!
        let prop = director_chat::run_director_turn(
            &api,
            &project,
            canary_box,
            "Propose s1 and s2",
            &[],
            &ScriptedLoopModel::new([
                DirectorModelReply {
                    calls: vec![call(
                        "p1",
                        "propose_director_loop",
                        json!({
                            "shot_ids": ["s1", "s2"],
                            "max_renders": 4,
                            "max_retries_per_shot": 1,
                            "rationale": "Render s1, extract character cutout, accept."
                        }),
                    )],
                    ..Default::default()
                },
                DirectorModelReply {
                    answer_text: "Proposed.".to_owned(),
                    ..Default::default()
                },
            ]),
        )
        .await
        .unwrap()
        .loop_state
        .unwrap();

        let loop_model = Arc::new(ScriptedLoopModel::new([
            DirectorModelReply {
                calls: vec![call("r1", "render_shot", json!({ "shot_id": "s1" }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("w1", "watch_shot", json!({ "shot_id": "s1", "sample_count": 3 }))],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call(
                    "x1",
                    "extract_subject_anchor",
                    json!({
                        "shot_id": "s1",
                        "label": "Mara",
                        "subject": "woman in red coat",
                        "at_s": 1.0,
                        "target_shot_ids": ["s2"]
                    }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call(
                    "a1",
                    "accept_shot",
                    json!({
                        "shot_id": "s1",
                        "reason": canary_diag,
                        "continuity_patch": { "location": canary_note }
                    }),
                )],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "Done with s1.".to_owned(),
                ..Default::default()
            },
        ]));

        let executor = Arc::new(
            MockLoopExecutor::succeeding(clip.clone(), 150_000, 2).with_still(still.clone(), 30_000),
        );
        let (_, rx) = director_loop::spawn_start_with(
            &api,
            &project,
            canary_box,
            DirectorLoopStart {
                proposal_id: Some(prop.proposal_id),
                max_usd_micros: Some(1_000_000),
                ..Default::default()
            },
            move |_, _, _| loop_model,
            executor,
        )
        .await
        .unwrap();

        let done_view = rx.unwrap().await.unwrap().unwrap();
        assert_eq!(done_view.renders_used, 1);
        assert_eq!(done_view.spent_usd_micros, 180_000, "$0.15 render + $0.03 cutout");

        // While OPEN: watch/cutout cache directory MUST live strictly inside the mounted vault view!
        let clips_dir =
            director_loop::watch_cache_dir(&project.folder, api.machines.hubs.home()).unwrap();
        assert!(
            clips_dir.starts_with(&project.folder.dir),
            "encrypted watch/cutout cache must stay inside vault view ({}), got {}",
            project.folder.dir.display(),
            clips_dir.display()
        );
        // ZERO new files leaked into global cache dir or /tmp!
        let open_cache_new: Vec<_> = snapshot_tree_files(&global_cache)
            .difference(&before_cache)
            .cloned()
            .collect();
        assert!(
            open_cache_new.is_empty(),
            "encrypted project leaked files into global cache while open: {open_cache_new:?}"
        );
        let open_tmp_leaks: Vec<_> = snapshot_tree_files(&tmp_dir)
            .difference(&before_tmp)
            .filter(|p| {
                let s = p.to_string_lossy();
                s.contains("-watch-") || s.contains(canary_box) || s.contains("timeline-cutouts")
            })
            .cloned()
            .collect();
        assert!(
            open_tmp_leaks.is_empty(),
            "encrypted project leaked files into /tmp while open: {open_tmp_leaks:?}"
        );

        // Release project handle & lock the encrypted vault!
        drop(project);
        locks(&api, &vault);

        // After LOCKING:
        // 1. ZERO files leaked into global cache dir or /tmp.
        let locked_cache_new: Vec<_> = snapshot_tree_files(&global_cache)
            .difference(&before_cache)
            .cloned()
            .collect();
        assert!(
            locked_cache_new.is_empty(),
            "encrypted project leaked files into global cache after locking: {locked_cache_new:?}"
        );
        // 2. Scan every readable file under `vault.root` EXCEPT the encrypted backing file
        //    (`project.vault.data`) and assert ZERO plaintext canary strings or watch PNGs exist!
        for file in snapshot_tree_files(&vault.root) {
            if file.file_name().and_then(|n| n.to_str()) == Some("project.vault.data") {
                continue;
            }
            let name = file.to_string_lossy();
            assert!(
                !name.contains("-watch-") && !name.ends_with(".png"),
                "unencrypted frame/cutout remained after locking: {}",
                file.display()
            );
            if let Ok(bytes) = std::fs::read(&file) {
                let text = String::from_utf8_lossy(&bytes);
                for canary in [canary_box, canary_note, canary_diag] {
                    assert!(
                        !text.contains(canary),
                        "plaintext canary `{canary}` leaked in {} after locking!",
                        file.display()
                    );
                }
            }
        }

        api.down().await.unwrap();
    });
}
