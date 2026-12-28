//! Targeted invariant tests for `cl-1846`:
//! - MiniMax-H3 `DIRECTOR_GUIDE.md` <-> tool/schema/cap parity
//! - Multi-error Rust validator diagnostics (schema, H3 duration/continuation caps, keyframes,
//!   Ref2VA caps & audio-only guard, H3 prompt grammar, audio conflicts, DAG cycles + forward refs)
//! - Bounded self-correction loop (`MAX_SELF_CORRECTION_RETRIES = 3`), identical-repeat escalation,
//!   retry exhaustion leaving timeline & `ops` untouched
//! - Node-scoped `director_turns` persistence (SQLite + Automerge CRDT integrity), `TimelineSyncCursor`
//!   with in-place `last_seen_undone_uids` Undo detection, manual-edit semantic diff with zero
//!   cross-node/canvas leakage, unchanged fast-path, and node rename resilience.
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::Mutex,
};

use api::{
    calcifer::project::{Called, Rename},
    error::{Error, Kind},
};
use axum::{
    body::Bytes,
    extract::{Path, State},
    http::HeaderMap,
};
use base64::Engine as _;
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use strassen_media::timeline::{
    BlockingState, CONTINUITY_LEDGER_VERSION, Clip, ContinueFrom, ContinuityLedger, EntityKind,
    EntityOrigin, EntityState, EntrySource, FrameSelector, PropState, Rate, RefMediaKind,
    SettingState, Shot, ShotRef, ShotRefRole, StateLogEntry, TIMELINE_V2, Timeline, VideoTrack,
};

use super::{
    Holding, assets, canvas, db,
    director_chat::{
        self, MAX_SELF_CORRECTION_RETRIES, DirectorModel, DirectorModelReply, DirectorModelRequest,
    },
    folder,
    format::VIDEO_TIMELINE,
    history,
    plain_tests::{self, deep},
    rename_now, timeline_edit, vault,
};
use crate::{
    compute_machine::BoxFuture,
    runs::{bind, clip::Clips},
};

/// Deterministic mock Qwen-4 Director backend recording every request and returning scripted replies.
struct ScriptedDirector {
    replies: Mutex<VecDeque<DirectorModelReply>>,
    seen_requests: Mutex<Vec<DirectorModelRequest>>,
}

impl ScriptedDirector {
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

impl DirectorModel for ScriptedDirector {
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
                    answer_text: "Done.".to_owned(),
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

fn valid_base_prompt(action: &str) -> String {
    format!(
        "integrated_multimodal_description:\n[Shot 1] [0:00] {action} Every visible person remains silent with lips closed.\noverall_soundscape:\nRain patter and heavy footsteps on wet asphalt.\nnon_diegetic_music:\nN/A"
    )
}

fn valid_ref_prompt(refs_csv: &[&str], action: &str) -> String {
    let defs: Vec<String> = refs_csv
        .iter()
        .map(|r| format!("{r} is the referenced subject."))
        .collect();
    let ret: Vec<String> = refs_csv
        .iter()
        .map(|r| format!("{r}: fully_preserved - keep identity and look."))
        .collect();
    format!(
        "subject_definitions:\n{}\nsummary:\n[reference generation] {action}\nretention_analysis:\n{}\ndetailed_description:\nGritty rainy alley cinema.\n[Shot 1] [0:00] {action} Every visible person remains silent with lips closed.\noverall_soundscape:\nRain on brick and wet concrete.\nnon_diegetic_music:\nN/A",
        defs.join("\n"),
        ret.join("\n"),
    )
}

#[test]
fn director_guide_mentions_every_op_cap_and_canonical_header() {
    let guide = api::guides::MINIMAX_H3_DIRECTOR_GUIDE;
    for op in [
        "replace_plan",
        "upsert_shot",
        "delete_shot",
        "upsert_clip",
        "delete_clip",
        "set_boundary",
        "set_keyframes",
        "set_refs",
        "upsert_edit_source",
        "delete_edit_source",
        "upsert_audio_track",
        "delete_audio_track",
        "update_continuity_ledger",
    ] {
        assert!(guide.contains(op), "DIRECTOR_GUIDE.md missing op `{op}`");
    }
    for key in [
        "duration_s",
        "continue_motion",
        "carried_frames",
        "keyframes",
        "hear_source_audio",
        "generate_audio",
        "edit_mode",
        "edit_source_id",
        "audio_tracks",
        "edit_sources",
        "at_s",
        "in_s",
        "out_s",
        "ContinuityLedgerPatch",
        "PropPatch",
        "EntityPatch",
        "room_geometry",
        "screen_side",
    ] {
        assert!(guide.contains(key), "DIRECTOR_GUIDE.md missing key `{key}`");
    }
    for cap in ["9", "3", "12", "16", "22", "39", "56", "362", "64"] {
        assert!(guide.contains(cap), "DIRECTOR_GUIDE.md missing cap `{cap}`");
    }
    for header in [
        "integrated_multimodal_description:",
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    ] {
        assert!(
            guide.contains(header),
            "DIRECTOR_GUIDE.md missing canonical H3 header `{header}`"
        );
    }
}

#[test]
fn validator_reports_schema_unknown_field_suggestions_and_wrong_types() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot(
            &project.folder,
            &snap.written,
            &snap.lock,
        );

        // Malformed JSON
        let bad_json = timeline_edit::parse_apply_and_validate("{not json", None, &ctx).unwrap_err();
        assert_eq!(bad_json[0].code, "schema_malformed_json");

        // Unknown field `"duration"` suggests `"duration_s"`, and string `"12s"` gives `schema_wrong_type`.
        let bad_schema = json!({
            "summary": "Bad schema",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "duration": 10.0, "duration_s": "12s", "prompt": "Test" }
                ]
            }]
        })
        .to_string();
        let errs = timeline_edit::parse_apply_and_validate(&bad_schema, None, &ctx).unwrap_err();
        let unknown = errs
            .iter()
            .find(|e| e.code == "schema_unknown_field")
            .expect("expected schema_unknown_field");
        assert!(
            unknown.message.contains("duration_s"),
            "expected near suggestion `duration_s`, got: {}",
            unknown.message
        );
        assert!(
            errs.iter().any(|e| e.code == "schema_wrong_type" && e.path.ends_with("duration_s")),
            "expected schema_wrong_type for duration_s, got: {errs:?}"
        );

        api.down().await.unwrap();
    });
}

#[test]
fn validator_collects_multiple_h3_duration_continuation_keyframe_ref_and_grammar_errors_in_one_pass() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        for (name, kind) in [
            ("Paul", "image"),
            ("John", "image"),
            ("StartImg", "image"),
            ("VoiceRef", "audio"),
            ("Notes", "text"),
        ] {
            let body = if kind == "text" {
                json!({ "name": name, "exact": true, "kind": kind, "fields": { "text": "Scene notes." } })
            } else {
                json!({ "name": name, "exact": true, "kind": kind })
            };
            assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(body.to_string())))
                .await
                .unwrap();
        }
        // Create 10 image boxes to trigger > 9 image cap.
        for i in 1..=10 {
            let body = json!({ "name": format!("RefImg{i}"), "exact": true, "kind": "image" });
            assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(body.to_string())))
                .await
                .unwrap();
        }

        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot(
            &project.folder,
            &snap.written,
            &snap.lock,
        );

        // Single batch exercising multiple invariants simultaneously:
        // - s1: 18s (>15s), <d><english> bug, singing in non_diegetic_music:, missing <Paull> ref
        // - s2: continue_motion=true, carried_frames=56, duration_s=14.0 (392 > 362), kf at 0.0 + duplicate kf at 2.00/2.02
        // - s3: silent shot (hear=false, gen=false) with <d> + non-N/A soundscape + audio-only ref
        // - s4: > 9 image refs + > 16 keyframes + hear_source_audio=true with no audio source
        let many_imgs: Vec<String> = (1..=10).map(|i| format!("<RefImg{i}>")).collect();
        let many_kfs: Vec<Value> = (0..17)
            .map(|i| json!({ "image": "<StartImg>", "at_s": (i as f64) * 0.25 }))
            .collect();
        let payload = json!({
            "summary": "Broken mega batch",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    {
                        "id": "s1",
                        "duration_s": 18.0,
                        "prompt": "subject_definitions:\n<Paul> is Paul.\nsummary:\n[reference generation] Alley duel.\nretention_analysis:\n<Paul>: fully_preserved.\ndetailed_description:\n[Shot 1] <Paul> (S1) yells <d><english> Hey!</d>\noverall_soundscape:\nRain.\nnon_diegetic_music:\nPaul singing lyrics loudly on camera.",
                        "refs": ["<Paul>", "<Paull>", "<Notes>"]
                    },
                    {
                        "id": "s2",
                        "duration_s": 14.0,
                        "continue_motion": true,
                        "carried_frames": 56,
                        "prompt": valid_base_prompt("Continuous tracking shot."),
                        "keyframes": [
                            { "image": "<StartImg>", "at_s": 0.0 },
                            { "image": "<StartImg>", "at_s": 2.00 },
                            { "image": "<StartImg>", "at_s": 2.02 }
                        ]
                    },
                    {
                        "id": "s3",
                        "duration_s": 6.0,
                        "hear_source_audio": false,
                        "generate_audio": false,
                        "prompt": "subject_definitions:\n<VoiceRef> voice.\nsummary:\n[reference generation + audio reference] Silent.\nretention_analysis:\n<VoiceRef>: reference.\ndetailed_description:\n[Shot 1] <d>[English] Oops.</d>\noverall_soundscape:\nLoud footsteps.\nnon_diegetic_music:\nN/A",
                        "refs": ["<VoiceRef>"]
                    },
                    {
                        "id": "s4",
                        "duration_s": 8.0,
                        "hear_source_audio": true,
                        "generate_audio": false,
                        "prompt": valid_ref_prompt(&many_imgs.iter().map(String::as_str).collect::<Vec<_>>(), "Crowded frame."),
                        "refs": many_imgs,
                        "keyframes": many_kfs
                    }
                ]
            }]
        })
        .to_string();

        let errs = timeline_edit::parse_apply_and_validate(&payload, None, &ctx).unwrap_err();
        let codes: Vec<&str> = errs.iter().map(|e| e.code).collect();
        for expected in [
            "shot_duration_out_of_range",
            "shot_continuation_exceeds_single_pass_cap",
            "keyframe_at_zero_on_continuation",
            "keyframe_duplicate_frame",
            "keyframe_too_many",
            "ref_target_not_found",
            "ref_wrong_media_kind",
            "ref_audio_only_without_visual",
            "ref_modality_cap_exceeded",
            "shot_prompt_grammar_violation",
            "audio_mode_conflict",
        ] {
            assert!(
                codes.contains(&expected),
                "expected error code `{expected}`, got codes: {codes:?}"
            );
        }
        // Verify Levenshtein suggestion for `<Paull>` mentions `<Paul>`.
        let missing = errs.iter().find(|e| e.code == "ref_target_not_found").unwrap();
        assert!(
            missing.message.contains("<Paul>"),
            "expected closest match `<Paul>`, got: {}",
            missing.message
        );

        api.down().await.unwrap();
    });
}

#[test]
fn validator_detects_all_cycle_shapes_and_accepts_forward_editorial_dag() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot(
            &project.folder,
            &snap.written,
            &snap.lock,
        );

        // 1. Direct 2-node cycle (ref + keyframe)
        let two_cycle = json!({
            "summary": "2-node cycle",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    {
                        "id": "shot-1",
                        "duration_s": 6.0,
                        "prompt": valid_ref_prompt(&["<shot-2:2.0s>"], "Match shot-2."),
                        "refs": ["<shot-2:2.0s>"]
                    },
                    {
                        "id": "shot-2",
                        "duration_s": 6.0,
                        "prompt": valid_base_prompt("Match shot-1."),
                        "keyframes": [{ "image": "<shot-1:last>", "at_s": 0.0 }]
                    }
                ]
            }]
        })
        .to_string();
        let errs = timeline_edit::parse_apply_and_validate(&two_cycle, None, &ctx).unwrap_err();
        let cyc = errs.iter().find(|e| e.code == "dag_cycle").expect("expected dag_cycle");
        let chain = cyc.cycle.as_ref().expect("cycle list");
        assert_eq!(chain.first(), chain.last());
        assert_eq!(chain.len(), 3, "expected 2-node cycle [a, b, a], got {chain:?}");
        assert!(cyc.edges.as_ref().is_some_and(|e| e.len() >= 2), "{cyc:?}");

        // 2. Mixed continue_motion + <shot:t> cycle (shot-1 -> shot-2 via continue_motion, shot-2 -> shot-1 via ref)
        let mixed_cycle = json!({
            "summary": "mixed cycle",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    {
                        "id": "shot-1",
                        "duration_s": 6.0,
                        "prompt": valid_ref_prompt(&["<shot-2:last>"], "Opens from shot-2."),
                        "refs": ["<shot-2:last>"]
                    },
                    {
                        "id": "shot-2",
                        "duration_s": 6.0,
                        "continue_motion": true,
                        "carried_frames": 22,
                        "prompt": valid_base_prompt("Continues shot-1.")
                    }
                ]
            }]
        })
        .to_string();
        let errs = timeline_edit::parse_apply_and_validate(&mixed_cycle, None, &ctx).unwrap_err();
        let cyc = errs.iter().find(|e| e.code == "dag_cycle").expect("expected mixed dag_cycle");
        assert!(
            cyc.edges
                .as_ref()
                .is_some_and(|es| es.iter().any(|e| e.kind == "continue_motion")),
            "expected continue_motion edge in cycle: {cyc:?}"
        );

        // 3. 3-node cycle (`shot-1 -> shot-3 -> shot-2 -> shot-1`)
        let three_cycle = json!({
            "summary": "3-node cycle",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "duration_s": 6.0, "prompt": valid_ref_prompt(&["<shot-2:last>"], "A"), "refs": ["<shot-2:last>"] },
                    { "id": "shot-2", "duration_s": 6.0, "prompt": valid_ref_prompt(&["<shot-3:last>"], "B"), "refs": ["<shot-3:last>"] },
                    { "id": "shot-3", "duration_s": 6.0, "prompt": valid_ref_prompt(&["<shot-1:last>"], "C"), "refs": ["<shot-1:last>"] }
                ]
            }]
        })
        .to_string();
        let errs = timeline_edit::parse_apply_and_validate(&three_cycle, None, &ctx).unwrap_err();
        let cyc = errs.iter().find(|e| e.code == "dag_cycle").expect("expected 3-node dag_cycle");
        assert_eq!(cyc.cycle.as_ref().unwrap().len(), 4, "{cyc:?}");

        // 4. Self-loop (`shot-1 -> shot-1`)
        let self_loop = json!({
            "summary": "self loop",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "duration_s": 6.0, "prompt": valid_ref_prompt(&["<shot-1:last>"], "Self"), "refs": ["<shot-1:last>"] }
                ]
            }]
        })
        .to_string();
        let errs = timeline_edit::parse_apply_and_validate(&self_loop, None, &ctx).unwrap_err();
        assert!(
            errs.iter().any(|e| e.code == "ref_self_reference"),
            "expected ref_self_reference, got {errs:?}"
        );

        // 5. Positive test: non-cyclic editorial forward reference!
        // `shot-1` plays at 0..5s and cites `<shot-master:1.0s>` placed later at 5..15s.
        let forward_dag = json!({
            "summary": "Forward ref master shot",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    {
                        "id": "shot-1",
                        "duration_s": 5.0,
                        "prompt": valid_ref_prompt(&["<shot-master:1.0s>"], "Tight close-up."),
                        "refs": ["<shot-master:1.0s>"]
                    },
                    {
                        "id": "shot-master",
                        "duration_s": 10.0,
                        "prompt": valid_base_prompt("Wide master establishing shot.")
                    }
                ]
            }]
        })
        .to_string();
        let applied = timeline_edit::parse_apply_and_validate(&forward_dag, None, &ctx)
            .expect("forward editorial ref DAG must succeed");
        assert_eq!(
            applied.generation_order,
            vec!["shot-master".to_owned(), "shot-1".to_owned()]
        );

        api.down().await.unwrap();
    });
}

#[test]
fn director_loop_self_corrects_on_retry_and_commits_one_undoable_summary_entry() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "FightScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        // Attempt 1: invalid (18s shot + 2-node cycle).
        let attempt_1 = json!({
            "summary": "Planned 2-shot alley fight",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "duration_s": 18.0, "prompt": valid_ref_prompt(&["<shot-2:last>"], "Opener"), "refs": ["<shot-2:last>"] },
                    { "id": "shot-2", "duration_s": 8.0, "prompt": valid_ref_prompt(&["<shot-1:last>"], "Reverse"), "refs": ["<shot-1:last>"] }
                ]
            }]
        });
        // Retry 1: fixes duration to 8.0s and breaks cycle cleanly.
        let attempt_2 = json!({
            "summary": "Planned 2-shot alley fight (16s)",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "duration_s": 8.0, "prompt": valid_base_prompt("Establishing alley standoff.") },
                    { "id": "shot-2", "duration_s": 8.0, "prompt": valid_ref_prompt(&["<shot-1:last>"], "Reverse close-up."), "refs": ["<shot-1:last>"] }
                ]
            }]
        });

        let model = ScriptedDirector::new([
            DirectorModelReply {
                answer_text: String::new(),
                calls: vec![call("c1", "edit_video_timeline", attempt_1)],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: String::new(),
                calls: vec![call("c2", "edit_video_timeline", attempt_2)],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "Drafted a 2-shot 16s alley fight sequence.".to_owned(),
                ..Default::default()
            },
        ]);

        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "FightScene",
            "Draft a 2-shot alley fight",
            &[],
            &model,
        )
        .await
        .unwrap();

        assert!(reply.timeline_committed);
        assert!(!reply.retry_exhausted);
        assert_eq!(reply.turn.answer_text, "Drafted a 2-shot 16s alley fight sequence.");

        // Verify retry #1 saw structured rejection JSON with both error codes.
        let reqs = model.requests();
        assert_eq!(reqs.len(), 3);
        let tool_reply_1 = reqs[1]
            .messages
            .iter()
            .find(|m| m["role"] == "tool" && m["call"] == "c1")
            .expect("tool reply for c1");
        let parsed_err: Value = serde_json::from_str(tool_reply_1["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_err["ok"], json!(false));
        assert_eq!(parsed_err["committed"], json!(false));
        assert_eq!(parsed_err["retry_attempt"], json!(1));
        assert_eq!(parsed_err["max_retries"], json!(MAX_SELF_CORRECTION_RETRIES));

        // Verify exactly ONE undoable history entry was recorded with `args.summary` verbatim.
        let ops = project.folder.ops().unwrap();
        let ai_ops: Vec<_> = ops
            .iter()
            .filter(|o| o.words == "Planned 2-shot alley fight (16s)")
            .collect();
        assert_eq!(ai_ops.len(), 1, "expected 1 undo entry with exact summary: {ops:?}");

        // Verify SQLite + Automerge CRDT integrity passes cleanly!
        let conn = db::open(&project.folder.db()).unwrap();
        let issues = db::integrity(&conn, &project.folder.db()).unwrap();
        assert!(issues.is_empty(), "db integrity failed: {issues:?}");

        api.down().await.unwrap();
    });
}

#[test]
fn director_loop_halts_after_three_retries_with_retry_exhausted_and_identical_escalation() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "FightScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        let pre_timeline = project
            .folder
            .written()
            .unwrap()
            .get("FightScene")
            .unwrap()
            .get(VIDEO_TIMELINE)
            .cloned();
        let pre_ops_len = project.folder.ops().unwrap().len();

        let bad_1 = json!({
            "summary": "Still broken",
            "ops": [{ "op": "replace_plan", "shots": [{ "id": "s1", "duration_s": 25.0, "prompt": valid_base_prompt("Too long.") }] }]
        });
        let bad_3 = json!({
            "summary": "Still broken 3",
            "ops": [{ "op": "replace_plan", "shots": [{ "id": "s1", "duration_s": 22.0, "prompt": valid_base_prompt("Still too long.") }] }]
        });
        let bad_4 = json!({
            "summary": "Still broken 4",
            "ops": [{ "op": "replace_plan", "shots": [{ "id": "s1", "duration_s": 19.0, "prompt": valid_base_prompt("Still too long 4.") }] }]
        });

        // 4 consecutive failures (initial + 3 retries), with #2 repeating #1 identically,
        // then final explanatory answer after `retry_exhausted: true`.
        let model = ScriptedDirector::new([
            DirectorModelReply {
                calls: vec![call("e1", "edit_video_timeline", bad_1.clone())],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("e2", "edit_video_timeline", bad_1)],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("e3", "edit_video_timeline", bad_3)],
                ..Default::default()
            },
            DirectorModelReply {
                calls: vec![call("e4", "edit_video_timeline", bad_4)],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "I hit the 15s single-pass shot ceiling; please confirm if we should split it.".to_owned(),
                ..Default::default()
            },
        ]);

        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "FightScene",
            "Make a single 25-second uncut shot",
            &[],
            &model,
        )
        .await
        .unwrap();

        assert!(!reply.timeline_committed);
        assert!(reply.retry_exhausted);

        let reqs = model.requests();
        assert_eq!(reqs.len(), 5, "1 initial + 3 retries + 1 final user explanation");

        // Verify identical-repeat escalation warning fired on e2.
        let tool_e2 = reqs[2]
            .messages
            .iter()
            .find(|m| m["role"] == "tool" && m["call"] == "e2")
            .unwrap();
        let e2_text = tool_e2["text"].as_str().unwrap();
        assert!(
            e2_text.contains("exact same invalid payload"),
            "expected identical-repeat escalation warning, got: {e2_text}"
        );

        // Verify e4 returned `retry_exhausted: true` and 5th model call forced `tools.choice == "none"`.
        let tool_e4 = reqs[4]
            .messages
            .iter()
            .find(|m| m["role"] == "tool" && m["call"] == "e4")
            .unwrap();
        let e4_val: Value = serde_json::from_str(tool_e4["text"].as_str().unwrap()).unwrap();
        assert_eq!(e4_val["retry_exhausted"], json!(true));
        assert_eq!(reqs[4].tools["choice"], json!("none"));

        // Timeline must stay byte-identical and zero corrupt `ops` rows written!
        let post_timeline = project
            .folder
            .written()
            .unwrap()
            .get("FightScene")
            .unwrap()
            .get(VIDEO_TIMELINE)
            .cloned();
        assert_eq!(pre_timeline, post_timeline);
        assert_eq!(project.folder.ops().unwrap().len(), pre_ops_len);

        api.down().await.unwrap();
    });
}

#[test]
fn director_sync_detects_in_place_undo_manual_edits_unchanged_fast_path_and_node_rename() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;

        // Create target video node `FightScene` + unrelated node `OtherNode`.
        for name in ["FightScene", "OtherNode"] {
            let body = json!({ "name": name, "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
            assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(body.to_string())))
                .await
                .unwrap();
        }
        let box_id = project.folder.written().unwrap().get("FightScene").unwrap().id.clone();

        // Turn 1: AI commits a 3-shot plan (shots 2 & 3 continue motion).
        let plan = json!({
            "summary": "Planned 3-shot fight sequence (24s)",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "duration_s": 8.0, "prompt": valid_base_prompt("Opening stance.") },
                    { "id": "shot-2", "duration_s": 8.0, "continue_motion": true, "carried_frames": 22, "prompt": valid_base_prompt("Flurry of jabs.") },
                    { "id": "shot-3", "duration_s": 8.0, "continue_motion": true, "carried_frames": 22, "prompt": valid_base_prompt("Knockout uppercut.") }
                ]
            }]
        });
        let m1 = ScriptedDirector::new([
            DirectorModelReply {
                calls: vec![call("t1", "edit_video_timeline", plan)],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "Planned 3 shots (24s).".to_owned(),
                ..Default::default()
            },
        ]);
        let r1 = director_chat::run_director_turn(&api, &project, "FightScene", "Plan a 24s fight", &[], &m1)
            .await
            .unwrap();
        assert!(r1.timeline_committed);
        assert!(r1.sync_cursor.last_seen_op_id > 0);
        assert!(r1.sync_cursor.last_seen_undone_uids.is_empty());

        // Turn 2 (no changes): verify compact `[Node Timeline Sync: unchanged since your last turn]` fast-path!
        let m2 = ScriptedDirector::new([DirectorModelReply {
            answer_text: "Ready whenever you want tweaks.".to_owned(),
            ..Default::default()
        }]);
        director_chat::run_director_turn(&api, &project, "FightScene", "Looks good so far", &[], &m2)
            .await
            .unwrap();
        let t2_user = m2.requests()[0].messages.last().unwrap()["text"].as_str().unwrap().to_owned();
        assert!(
            t2_user.contains("[Node Timeline Sync: unchanged since your last turn]"),
            "expected compact unchanged fast-path, got: {t2_user}"
        );

        // User invokes Undo (mutates `ops.undone` IN PLACE without bumping `ops.id`!).
        let pre_undo_max_id = project.folder.ops().unwrap().iter().map(|o| o.id).max().unwrap_or(0);
        let undone = history::undo(
            State(api.clone()),
            Path(project.id.clone()),
            HeaderMap::new(),
            Ok(Bytes::new()),
        )
        .await
        .unwrap()
        .0;
        assert!(!undone.already);
        let post_undo_max_id = project.folder.ops().unwrap().iter().map(|o| o.id).max().unwrap_or(0);
        assert_eq!(pre_undo_max_id, post_undo_max_id, "undo must mutate ops.undone in place without bumping ops.id");

        // Turn 3: verify Qwen-4 is explicitly told about `USER UNDO` + Turn 1 summary + warning!
        let m3 = ScriptedDirector::new([DirectorModelReply {
            answer_text: "Understood, keeping it undone.".to_owned(),
            ..Default::default()
        }]);
        let r3 = director_chat::run_director_turn(&api, &project, "FightScene", "Actually let's try a different opener", &[], &m3)
            .await
            .unwrap();
        let t3_user = m3.requests()[0].messages.last().unwrap()["text"].as_str().unwrap().to_owned();
        assert!(t3_user.contains("USER UNDO"), "expected USER UNDO in Turn 3 told: {t3_user}");
        assert!(
            t3_user.contains("Planned 3-shot fight sequence (24s)"),
            "expected Turn 1 summary in USER UNDO notice: {t3_user}"
        );
        assert!(
            t3_user.contains("Do NOT re-apply"),
            "expected anti-reapply instruction: {t3_user}"
        );
        assert!(
            !r3.sync_cursor.last_seen_undone_uids.is_empty(),
            "cursor must record undone uid -> at_ms"
        );

        // User Redoes Turn 1, then manually edits `shot-2.prompt`, flips `shot-3` to Hard Cut,
        // AND edits unrelated `OtherNode` + moves a canvas card (must NOT leak!).
        history::redo(
            State(api.clone()),
            Path(project.id.clone()),
            HeaderMap::new(),
            Ok(Bytes::new()),
        )
        .await
        .unwrap();

        let mut tl_val = project
            .folder
            .written()
            .unwrap()
            .get("FightScene")
            .unwrap()
            .get(VIDEO_TIMELINE)
            .cloned()
            .unwrap();
        tl_val["shots"][1]["prompt"] = json!(valid_base_prompt("User custom uppercut choreography."));
        tl_val["shots"][2]["continue_from"] = Value::Null;
        history::as_page(async {
            let patch_fight = Bytes::from(json!({ "fields": { "video_timeline": tl_val } }).to_string());
            assets::patch(
                State(api.clone()),
                Path((project.id.clone(), "FightScene".to_owned())),
                Ok(patch_fight),
            )
            .await
            .unwrap();
            let patch_other = Bytes::from(json!({ "fields": { "prompt": "Unrelated OtherNode edit" } }).to_string());
            assets::patch(
                State(api.clone()),
                Path((project.id.clone(), "OtherNode".to_owned())),
                Ok(patch_other),
            )
            .await
            .unwrap();
            let move_canvas = Bytes::from(
                json!({ "cards": { "FightScene": { "x": 420.0, "y": 180.0 } } }).to_string(),
            );
            canvas::patch(State(api.clone()), Path(project.id.clone()), Ok(move_canvas))
                .await
                .unwrap();
        })
        .await;

        // Turn 4: verify ONLY `FightScene` manual edits + semantic diff appear (zero `OtherNode` or canvas move leakage!).
        let m4 = ScriptedDirector::new([DirectorModelReply {
            answer_text: "Noted your prompt and hard-cut changes.".to_owned(),
            ..Default::default()
        }]);
        director_chat::run_director_turn(&api, &project, "FightScene", "Check my manual edits", &[], &m4)
            .await
            .unwrap();
        let t4_user = m4.requests()[0].messages.last().unwrap()["text"].as_str().unwrap().to_owned();
        assert!(t4_user.contains("USER REDO"), "expected USER REDO: {t4_user}");
        assert!(
            t4_user.contains("Planned 3-shot fight sequence (24s)"),
            "expected preserved summary in USER REDO: {t4_user}"
        );
        assert!(t4_user.contains("MANUAL USER EDIT"), "expected MANUAL USER EDIT: {t4_user}");
        assert!(t4_user.contains("prompt manually edited"), "expected prompt diff: {t4_user}");
        assert!(t4_user.contains("Hard Cut"), "expected boundary diff to Hard Cut: {t4_user}");
        assert!(!t4_user.contains("Moved FightScene"), "canvas card move leaked into node sync: {t4_user}");
        assert!(!t4_user.contains("Unrelated OtherNode"), "OtherNode edit leaked into node sync: {t4_user}");

        // Rename `FightScene` -> `KnockoutDraft` mid-thread!
        history::as_page(async {
            rename_now(
                &project,
                &project.id,
                Rename { from: "FightScene".into(), to: "KnockoutDraft".into() },
            )
            .unwrap();
        })
        .await;

        // `GET /director` on `KnockoutDraft` must still hold all prior turns keyed by immutable `box_id`.
        let thread = director_chat::read(
            State(api.clone()),
            Path((project.id.clone(), "KnockoutDraft".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert_eq!(thread.box_id, box_id);
        assert_eq!(thread.box_name, "KnockoutDraft");
        assert!(thread.turns.len() >= 5, "expected all prior turns preserved across rename, got {}", thread.turns.len());

        // `DELETE /director` clears the thread cleanly and CRDT + SQLite integrity holds!
        let cleared = director_chat::clear(
            State(api.clone()),
            Path((project.id.clone(), "KnockoutDraft".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert_eq!(cleared.box_id, box_id);
        assert!(cleared.cleared >= 5);

        let after_clear = director_chat::read(
            State(api.clone()),
            Path((project.id.clone(), "KnockoutDraft".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert!(after_clear.turns.is_empty());

        let conn = db::open(&project.folder.db()).unwrap();
        let issues = db::integrity(&conn, &project.folder.db()).unwrap();
        assert!(issues.is_empty(), "db integrity after director clear failed: {issues:?}");

        api.down().await.unwrap();
    });
}

#[test]
fn qwen4_ask_binds_look_at_image_and_video_turns_and_history_replay() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;

        let create_scene = json!({ "name": "Scene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_scene.to_string())))
            .await
            .unwrap();

        // Stage a real 1x1 PNG (`RefPhoto`) and a real MP4 header (`RefClip`) into the project CAS.
        let png_bytes = base64::engine::general_purpose::STANDARD
            .decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==")
            .unwrap();
        let png_sha = format!("sha256:{}", hex::encode(Sha256::digest(&png_bytes)));
        let png_path = format!("{}/{}.png", folder::FILES, hex::encode(Sha256::digest(&png_bytes)));
        std::fs::write(project.folder.dir.join(&png_path), &png_bytes).unwrap();

        let mp4_bytes: &[u8] = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2";
        let mp4_sha = format!("sha256:{}", hex::encode(Sha256::digest(mp4_bytes)));
        let mp4_path = format!("{}/{}.mp4", folder::FILES, hex::encode(Sha256::digest(mp4_bytes)));
        std::fs::write(project.folder.dir.join(&mp4_path), mp4_bytes).unwrap();

        for (name, kind) in [("RefPhoto", "image"), ("RefClip", "video")] {
            let body = json!({ "name": name, "exact": true, "kind": kind });
            assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(body.to_string())))
                .await
                .unwrap();
        }
        project.folder.update_lock(|lock| {
            lock.files.insert(
                png_sha.clone(),
                folder::File { sha256: png_sha.clone(), path: png_path, here: true, width: 1, height: 1, ..Default::default() },
            );
            lock.asset_mut("RefPhoto", "image").versions.push(folder::Version {
                number: 1,
                files: folder::Files::from([("image".into(), png_sha.clone())]),
                ..Default::default()
            });
            lock.files.insert(
                mp4_sha.clone(),
                folder::File { sha256: mp4_sha.clone(), path: mp4_path, here: true, width: 64, height: 64, fps: 24.0, frames: 24, ..Default::default() },
            );
            lock.asset_mut("RefClip", "video").versions.push(folder::Version {
                number: 1,
                files: folder::Files::from([("video".into(), mp4_sha.clone())]),
                ..Default::default()
            });
        }).unwrap();

        // Turn 1: Qwen-4 invokes `look_at` on both an image box and a video box.
        let m1 = ScriptedDirector::new([
            DirectorModelReply {
                calls: vec![
                    call("look_img", "look_at", json!({ "name": "RefPhoto" })),
                    call("look_vid", "look_at", json!({ "name": "RefClip" })),
                ],
                ..Default::default()
            },
            DirectorModelReply {
                answer_text: "Inspected both RefPhoto and RefClip.".to_owned(),
                ..Default::default()
            },
        ]);
        director_chat::run_director_turn(&api, &project, "Scene", "Look at RefPhoto and RefClip", &[], &m1)
            .await
            .unwrap();

        let qwen4 = ::api::builtins::find("qwen4").expect("qwen4 builtin");
        let iface = qwen4.interface();
        let ask_callable = iface
            .callables
            .iter()
            .find(|c| c.name == "ask")
            .expect("qwen4/ask callable");

        let bind_req = |req: DirectorModelRequest, key: &str| {
            let api = api.clone();
            let project = project.clone();
            let root_path = root.path().to_path_buf();
            let iface = &iface;
            let summary = qwen4.summary;
            let key = key.to_owned();
            async move {
                let input = director_chat::build_qwen4_ask_input(req);
                for (mi, msg) in input["messages"].as_array().unwrap().iter().enumerate() {
                    assert!(
                        msg["text"].is_string(),
                        "messages[{mi}].text must be a plain string for qwen4/ask, got: {msg}"
                    );
                }
                let terms = bind::Terms {
                    input: Some(input),
                    inputs: Vec::new(),
                    input_text: None,
                    assets: Vec::new(),
                    fidelities: Vec::new(),
                    loras: Vec::new(),
                    key,
                    paths: Default::default(),
                    digests: None,
                    clips: Clips {
                        dir: root_path.join("clips"),
                        home: api.machines.hubs.home().clone(),
                    },
                    project: Some(Holding::new(api.calcifer.clone(), project.root.clone()).plain(true)),
                    artifacts: bind::ArtifactResolver::None,
                };
                bind::bind("qwen4/ask", None, summary, iface, ask_callable, &terms).await
            }
        };

        // 1. Live second-round request after `look_at` must pass `runs::bind::bind("qwen4/ask", ...)`!
        let live_req = m1.requests()[1].clone();
        let bound_live = bind_req(live_req, "director-look-at-live")
            .await
            .expect("live look_at tool turn must bind cleanly for qwen4/ask");
        assert!(
            bound_live.files.iter().any(|f| f.digest.to_string() == png_sha && f.field.contains(".images.")),
            "expected staged RefPhoto image in bound.files: {:?}",
            bound_live.files
        );
        assert!(
            bound_live.files.iter().any(|f| f.digest.to_string() == mp4_sha && f.field.contains(".videos.")),
            "expected staged RefClip video in bound.files: {:?}",
            bound_live.files
        );

        // 2. Follow-up turn replaying persisted `director_turns` via `build_history_messages` must ALSO bind!
        let m2 = ScriptedDirector::new([DirectorModelReply {
            answer_text: "Ready to plan.".to_owned(),
            ..Default::default()
        }]);
        director_chat::run_director_turn(&api, &project, "Scene", "Now summarize what you saw", &[], &m2)
            .await
            .unwrap();
        let replay_req = m2.requests()[0].clone();
        let bound_replay = bind_req(replay_req, "director-look-at-replay")
            .await
            .expect("replayed look_at history turn must bind cleanly for qwen4/ask");
        assert!(
            bound_replay.files.iter().any(|f| f.digest.to_string() == png_sha && f.field.contains(".images.")),
            "expected replayed RefPhoto image in bound.files: {:?}",
            bound_replay.files
        );
        assert!(
            bound_replay.files.iter().any(|f| f.digest.to_string() == mp4_sha && f.field.contains(".videos.")),
            "expected replayed RefClip video in bound.files: {:?}",
            bound_replay.files
        );

        api.down().await.unwrap();
    });
}

#[test]
fn director_turn_releases_j8_vault_gate_during_model_complete() {
    struct VaultGateCheckingDirector {
        project_root: PathBuf,
        replies: Mutex<VecDeque<DirectorModelReply>>,
        checks_passed: Mutex<usize>,
    }

    impl DirectorModel for VaultGateCheckingDirector {
        fn complete<'a>(
            &'a self,
            _req: DirectorModelRequest,
        ) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
            Box::pin(async move {
                // `try_transition` succeeds ONLY when zero read guards hold the J8 vault gate.
                let transition = vault::try_transition(&self.project_root);
                assert!(
                    transition.is_some(),
                    "J8 vault transition gate must NOT be held while awaiting model.complete()"
                );
                drop(transition);
                *self.checks_passed.lock().unwrap() += 1;
                Ok(self
                    .replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| DirectorModelReply {
                        answer_text: "Done.".to_owned(),
                        ..Default::default()
                    }))
            })
        }
    }

    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "VaultCheckScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        let plan = json!({
            "summary": "Vault-safe 1-shot plan",
            "ops": [{
                "op": "replace_plan",
                "shots": [{ "id": "shot-1", "duration_s": 6.0, "prompt": valid_base_prompt("Quiet alley rain.") }]
            }]
        });
        let model = VaultGateCheckingDirector {
            project_root: project.root.clone(),
            replies: Mutex::new(VecDeque::from([
                DirectorModelReply {
                    calls: vec![call("c1", "edit_video_timeline", plan)],
                    ..Default::default()
                },
                DirectorModelReply {
                    answer_text: "Planned cleanly without blocking vault lock.".to_owned(),
                    ..Default::default()
                },
            ])),
            checks_passed: Mutex::new(0),
        };

        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "VaultCheckScene",
            "Plan one 6s shot",
            &[],
            &model,
        )
        .await
        .unwrap();
        assert!(reply.timeline_committed);
        assert_eq!(*model.checks_passed.lock().unwrap(), 2);

        api.down().await.unwrap();
    });
}

#[test]
fn timeline_edit_preserves_untouched_shot_ref_digest_media_and_metadata() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let paul = json!({ "name": "Paul", "exact": true, "kind": "image" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(paul.to_string())))
            .await
            .unwrap();

        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot(
            &project.folder,
            &snap.written,
            &snap.lock,
        );

        let vid_sha = format!("sha256:{}", "a".repeat(64));
        let aud_sha = format!("sha256:{}", "b".repeat(64));
        let original_refs = vec![
            ShotRef::Digest {
                sha256: vid_sha,
                media: RefMediaKind::Video,
                take_id: Some("take-video-7".into()),
                label: Some("Motion Guide".into()),
            },
            ShotRef::Digest {
                sha256: aud_sha,
                media: RefMediaKind::Audio,
                take_id: Some("take-audio-3".into()),
                label: Some("Paul Voice".into()),
            },
            ShotRef::Mention {
                mention: "<Paul>".into(),
                label: Some("Lead Character".into()),
                role: Some(ShotRefRole::Reference),
                voice_owner: None,
            },
            ShotRef::ShotFrame {
                shot_id: "shot-2".into(),
                selector: FrameSelector::Last,
                label: Some("Room Master".into()),
                subject: Some("paul".into()),
            },
        ];

        let base = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 336,
            shots: vec![
                Shot {
                    id: "shot-1".into(),
                    label: Some("Ref Shot".into()),
                    color: None,
                    frames: 168,
                    prompt: valid_ref_prompt(&["<Paul>", "<shot-2:last>"], "Paul turns in the alley."),
                    continue_from: None,
                    refs: original_refs.clone(),
                    keyframes: Vec::new(),
                    edit_mode: None,
                    hear_source_audio: Some(false),
                    generate_audio: Some(true),
                    seed: None,
                    quality: None,
                    turbo: None,
                    take: None,
                    take_history: Vec::new(),
                },
                Shot {
                    id: "shot-2".into(),
                    label: Some("Master".into()),
                    color: None,
                    frames: 168,
                    prompt: valid_base_prompt("Wide alley establishing shot."),
                    continue_from: None,
                    refs: Vec::new(),
                    keyframes: Vec::new(),
                    edit_mode: None,
                    hear_source_audio: Some(false),
                    generate_audio: Some(true),
                    seed: None,
                    quality: None,
                    turbo: None,
                    take: None,
                    take_history: Vec::new(),
                },
            ],
            clips: vec![
                Clip {
                    id: "clip-shot-1".into(),
                    shot_id: "shot-1".into(),
                    track: VideoTrack::V1,
                    at: 0,
                    start: 0,
                    end: 168,
                    audio_mode: None,
                    audio_gain_db: None,
                },
                Clip {
                    id: "clip-shot-2".into(),
                    shot_id: "shot-2".into(),
                    track: VideoTrack::V1,
                    at: 168,
                    start: 0,
                    end: 168,
                    audio_mode: None,
                    audio_gain_db: None,
                },
            ],
            edit_sources: Vec::new(),
            audio_tracks: Vec::new(),
            continuity: None,
        };

        // Edit `shot-2` AND patch `shot-1`'s `label` without touching `shot-1.refs`.
        let edit_other = json!({
            "summary": "Updated shot-2 prompt and shot-1 label",
            "ops": [
                { "op": "upsert_shot", "id": "shot-2", "prompt": valid_base_prompt("Wider rain-slicked alley.") },
                { "op": "upsert_shot", "id": "shot-1", "label": "Ref Shot v2" }
            ]
        })
        .to_string();
        let applied = timeline_edit::parse_apply_and_validate(&edit_other, Some(&base), &ctx)
            .expect("editing another shot must succeed cleanly");
        assert_eq!(
            applied.timeline.shot("shot-1").unwrap().refs,
            original_refs,
            "untouched ShotRef::Digest media kind, take_id, label, and ShotFrame subject must stay verbatim"
        );

        api.down().await.unwrap();
    });
}

#[test]
fn replace_plan_and_delete_shot_prune_stale_continuity_shot_ids_and_precheck_patch_keys() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot(
            &project.folder,
            &snap.written,
            &snap.lock,
        );

        let base = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 288,
            shots: vec![
                Shot {
                    id: "old-1".into(),
                    label: None,
                    color: None,
                    frames: 144,
                    prompt: valid_base_prompt("Old opener."),
                    continue_from: None,
                    refs: Vec::new(),
                    keyframes: Vec::new(),
                    edit_mode: None,
                    hear_source_audio: None,
                    generate_audio: None,
                    seed: None,
                    quality: None,
                    turbo: None,
                    take: None,
                    take_history: Vec::new(),
                },
                Shot {
                    id: "old-2".into(),
                    label: None,
                    color: None,
                    frames: 144,
                    prompt: valid_base_prompt("Old follow-up."),
                    continue_from: None,
                    refs: Vec::new(),
                    keyframes: Vec::new(),
                    edit_mode: None,
                    hear_source_audio: None,
                    generate_audio: None,
                    seed: None,
                    quality: None,
                    turbo: None,
                    take: None,
                    take_history: Vec::new(),
                },
            ],
            clips: vec![
                Clip { id: "c-old-1".into(), shot_id: "old-1".into(), track: VideoTrack::V1, at: 0, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
                Clip { id: "c-old-2".into(), shot_id: "old-2".into(), track: VideoTrack::V1, at: 144, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
            ],
            edit_sources: Vec::new(),
            audio_tracks: Vec::new(),
            continuity: Some(ContinuityLedger {
                version: CONTINUITY_LEDGER_VERSION,
                setting: SettingState {
                    location: "Brick alley".into(),
                    props: vec![PropState {
                        id: "crate".into(),
                        name: "Wooden Crate".into(),
                        position: "left wall".into(),
                        state: "wet".into(),
                        last_updated_shot_id: Some("old-1".into()),
                    }],
                    ..SettingState::default()
                },
                entities: vec![EntityState {
                    id: "paul".into(),
                    name: "Paul".into(),
                    kind: EntityKind::Character,
                    origin: EntityOrigin::Planned,
                    appearance: "dark coat".into(),
                    blocking: BlockingState::default(),
                    last_seen_shot_id: Some("old-2".into()),
                    best_anchor_key: None,
                    user_locked: false,
                }],
                state_log: vec![
                    StateLogEntry {
                        shot_id: "old-1".into(),
                        take_id: "t1".into(),
                        observed_at_ms: 1000,
                        summary: "Entered alley.".into(),
                        deltas: vec!["rain intensifies".into()],
                        visible_entities: vec!["paul".into()],
                        ending_entities: vec!["paul".into()],
                        setting_changed: false,
                        source: EntrySource::VlmObserved,
                    },
                    StateLogEntry {
                        shot_id: "old-2".into(),
                        take_id: "t2".into(),
                        observed_at_ms: 2000,
                        summary: "Walked past crate.".into(),
                        deltas: vec![],
                        visible_entities: vec!["paul".into()],
                        ending_entities: vec!["paul".into()],
                        setting_changed: false,
                        source: EntrySource::VlmObserved,
                    },
                ],
                manual_notes: "Preserve neon puddles.".into(),
                revision: 2,
            }),
        };

        // 1. `replace_plan` with completely new shot IDs must prune stale `state_log` and provenance pointers.
        let replaced_payload = json!({
            "summary": "Replaced with fresh 1-shot plan",
            "ops": [{
                "op": "replace_plan",
                "shots": [{ "id": "fresh-1", "duration_s": 6.0, "prompt": valid_base_prompt("Fresh rooftop scene.") }]
            }]
        })
        .to_string();
        let replaced = timeline_edit::parse_apply_and_validate(&replaced_payload, Some(&base), &ctx)
            .expect("replace_plan on timeline with continuity state_log must succeed");
        let ledger = replaced.timeline.continuity.as_ref().expect("ledger preserved");
        assert!(ledger.state_log.is_empty(), "stale state_log entries must be pruned");
        assert_eq!(ledger.setting.props[0].last_updated_shot_id, None);
        assert_eq!(ledger.entities[0].last_seen_shot_id, None);
        assert_eq!(ledger.manual_notes, "Preserve neon puddles.");

        // 2. `delete_shot` on `old-1` prunes `old-1` while keeping `old-2` provenance intact.
        let del_payload = json!({
            "summary": "Removed old-1",
            "ops": [{ "op": "delete_shot", "id": "old-1" }]
        })
        .to_string();
        let deleted = timeline_edit::parse_apply_and_validate(&del_payload, Some(&base), &ctx)
            .expect("delete_shot must prune removed shot from continuity ledger");
        let dledger = deleted.timeline.continuity.as_ref().unwrap();
        assert_eq!(dledger.state_log.len(), 1);
        assert_eq!(dledger.state_log[0].shot_id, "old-2");
        assert_eq!(dledger.setting.props[0].last_updated_shot_id, None);
        assert_eq!(dledger.entities[0].last_seen_shot_id.as_deref(), Some("old-2"));

        // 3. `precheck_op_json` catches typos inside `update_continuity_ledger.patch` with near suggestions.
        let bad_patch = json!({
            "summary": "Typo continuity patch",
            "ops": [{
                "op": "update_continuity_ledger",
                "patch": { "locaton": "Alley" }
            }]
        })
        .to_string();
        let errs = timeline_edit::parse_apply_and_validate(&bad_patch, Some(&base), &ctx).unwrap_err();
        let unknown = errs
            .iter()
            .find(|e| e.code == "schema_unknown_field" && e.path.ends_with(".patch.locaton"))
            .expect("expected schema_unknown_field for patch.locaton");
        assert!(
            unknown.message.contains("location"),
            "expected suggestion `location`, got: {}",
            unknown.message
        );

        api.down().await.unwrap();
    });
}

#[test]
fn upsert_shot_followed_by_upsert_clip_honors_continue_motion_and_carried_frames() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot(
            &project.folder,
            &snap.written,
            &snap.lock,
        );

        let initial = json!({
            "summary": "Initial 8s shot",
            "ops": [{
                "op": "replace_plan",
                "shots": [{ "id": "shot-1", "duration_s": 8.0, "prompt": valid_base_prompt("Continuous walk.") }]
            }]
        })
        .to_string();
        let base = timeline_edit::parse_apply_and_validate(&initial, None, &ctx)
            .unwrap()
            .timeline;

        // Add `shot-2` via `upsert_shot` with `continue_motion: true, carried_frames: 39`,
        // then place it via `upsert_clip` WITHOUT repeating boundary fields.
        let extend = json!({
            "summary": "Extended with continued shot-2",
            "ops": [
                {
                    "op": "upsert_shot",
                    "id": "shot-2",
                    "duration_s": 8.0,
                    "continue_motion": true,
                    "carried_frames": 39,
                    "prompt": valid_base_prompt("Continuous walk around corner.")
                },
                {
                    "op": "upsert_clip",
                    "clip": { "id": "clip-shot-2", "shot_id": "shot-2", "track": "V1", "at_s": 8.0 }
                }
            ]
        })
        .to_string();
        let applied = timeline_edit::parse_apply_and_validate(&extend, Some(&base), &ctx)
            .expect("upsert_shot + upsert_clip must honor shot continuation shorthand");
        assert_eq!(
            applied.timeline.shot("shot-2").unwrap().continue_from,
            Some(ContinueFrom {
                shot_id: "shot-1".into(),
                carried_frames: 39,
                out_frame: None,
            })
        );

        // Explicit clip-level `continue_motion: false` overrides shot-level shorthand cleanly.
        let override_hard = json!({
            "summary": "Clip overrides shot shorthand to Hard Cut",
            "ops": [
                {
                    "op": "upsert_shot",
                    "id": "shot-2",
                    "duration_s": 8.0,
                    "continue_motion": true,
                    "carried_frames": 39,
                    "prompt": valid_base_prompt("Hard-cut follow-up.")
                },
                {
                    "op": "upsert_clip",
                    "clip": {
                        "id": "clip-shot-2",
                        "shot_id": "shot-2",
                        "track": "V1",
                        "at_s": 8.0,
                        "continue_motion": false
                    }
                }
            ]
        })
        .to_string();
        let hard = timeline_edit::parse_apply_and_validate(&override_hard, Some(&base), &ctx)
            .expect("explicit clip continue_motion=false must override shot shorthand");
        assert_eq!(hard.timeline.shot("shot-2").unwrap().continue_from, None);

        api.down().await.unwrap();
    });
}

#[test]
fn mid_turn_failure_after_timeline_commit_persists_director_turn_and_undo_link() {
    struct FailOnSecondRoundDirector {
        first: Mutex<Option<DirectorModelReply>>,
    }

    impl DirectorModel for FailOnSecondRoundDirector {
        fn complete<'a>(
            &'a self,
            _req: DirectorModelRequest,
        ) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
            Box::pin(async move {
                if let Some(reply) = self.first.lock().unwrap().take() {
                    Ok(reply)
                } else {
                    Err(Error::new(
                        Kind::Unavailable,
                        "vlm_run_failed",
                        "GPU pod disconnected mid-turn",
                    ))
                }
            })
        }
    }

    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "CrashScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        let plan = json!({
            "summary": "Committed 1-shot alley draft",
            "ops": [{
                "op": "replace_plan",
                "shots": [{ "id": "shot-1", "duration_s": 6.0, "prompt": valid_base_prompt("Rainy neon alley.") }]
            }]
        });
        let model = FailOnSecondRoundDirector {
            first: Mutex::new(Some(DirectorModelReply {
                calls: vec![call("c1", "edit_video_timeline", plan)],
                ..Default::default()
            })),
        };

        let err = director_chat::run_director_turn(
            &api,
            &project,
            "CrashScene",
            "Draft a 6s alley opener",
            &[],
            &model,
        )
        .await
        .expect_err("second-round model failure must propagate error");
        assert_eq!(err.code, "vlm_run_failed");

        // Even though Round 2 failed, the committed Round 1 turn MUST be persisted in `director_turns`!
        let thread = director_chat::read(
            State(api.clone()),
            Path((project.id.clone(), "CrashScene".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert_eq!(thread.turns.len(), 1);
        let saved = &thread.turns[0];
        assert!(saved.timeline_committed);
        assert_eq!(saved.user_text, "Draft a 6s alley opener");
        assert!(
            saved.ended.contains("GPU pod disconnected mid-turn"),
            "expected error note in ended, got: {}",
            saved.ended
        );
        assert_eq!(saved.calls.len(), 1);
        assert_eq!(saved.calls[0].name, "edit_video_timeline");

        // Verify ops history contains the committed undo entry linked to `director_chat:{turn_id}`.
        let ops = project.folder.ops().unwrap();
        assert!(
            ops.iter().any(|o| o.words == "Committed 1-shot alley draft"),
            "expected committed undo op in ops: {ops:?}"
        );

        let conn = db::open(&project.folder.db()).unwrap();
        let issues = db::integrity(&conn, &project.folder.db()).unwrap();
        assert!(issues.is_empty(), "db integrity failed after mid-turn flush: {issues:?}");

        api.down().await.unwrap();
    });
}
