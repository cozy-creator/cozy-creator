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
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::PathBuf,
    sync::{Arc, Mutex},
};

use api::{
    calcifer::project::{Called, DirectorSendReply, DirectorThread, Rename},
    error::{Error, Kind},
};
use axum::{
    body::Bytes,
    extract::{Path, State},
    http::{HeaderMap, Method},
};
use base64::Engine as _;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use strassen_media::timeline::{
    AudioTrackClip, BlockingState, CONTINUITY_LEDGER_VERSION, Clip, ClipAudioMode, ContinueFrom,
    ContinuityLedger, EditSourceClip, EntityKind, EntityOrigin, EntityState, EntrySource,
    FrameSelector, PropState, Rate, RefMediaKind, SettingState, Shot, ShotEditMode, ShotKeyframe,
    ShotRef, ShotRefRole, StateLogEntry, TIMELINE_V2, Timeline, VideoTrack,
};
use tokio::sync::Notify;

use super::{
    Holding, assets, canvas, db,
    director_chat::{
        self, MAX_SELF_CORRECTION_RETRIES, DirectorModel, DirectorModelReply, DirectorModelRequest,
    },
    folder,
    format::{Doc, VIDEO_TIMELINE},
    functions, history, keyed, migrate_tests,
    plain_tests::{self, deep},
    rename_now, timeline_edit, vault, video_timeline,
};
use crate::{
    compaction::Room,
    compute_machine::BoxFuture,
    runs::{bind, clip::Clips},
};

/// Deterministic mock Qwen-4 Director backend recording every request and returning scripted replies.
pub(super) struct ScriptedDirector {
    replies: Mutex<VecDeque<DirectorModelReply>>,
    seen_requests: Mutex<Vec<DirectorModelRequest>>,
    raw_replies: Mutex<VecDeque<Result<Value, Error>>>,
    seen_raw_requests: Mutex<Vec<Map<String, Value>>>,
}

impl ScriptedDirector {
    pub(super) fn new(replies: impl IntoIterator<Item = DirectorModelReply>) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().collect()),
            seen_requests: Mutex::new(Vec::new()),
            raw_replies: Mutex::new(VecDeque::new()),
            seen_raw_requests: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn with_raw_replies(
        replies: impl IntoIterator<Item = DirectorModelReply>,
        raw_replies: impl IntoIterator<Item = Result<Value, Error>>,
    ) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().collect()),
            seen_requests: Mutex::new(Vec::new()),
            raw_replies: Mutex::new(raw_replies.into_iter().collect()),
            seen_raw_requests: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn requests(&self) -> Vec<DirectorModelRequest> {
        self.seen_requests.lock().unwrap().clone()
    }

    pub(super) fn raw_requests(&self) -> Vec<Map<String, Value>> {
        self.seen_raw_requests.lock().unwrap().clone()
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

    fn raw_ask<'a>(
        &'a self,
        input: Map<String, Value>,
    ) -> BoxFuture<'a, Result<Value, Error>> {
        Box::pin(async move {
            self.seen_raw_requests.lock().unwrap().push(input);
            self.raw_replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| {
                    Err(Error::new(
                        Kind::Unavailable,
                        "no_scripted_raw_reply",
                        "No scripted raw_ask reply left.",
                    ))
                })
        })
    }
}

pub(super) fn call(id: &str, name: &str, args: Value) -> Called {
    Called {
        id: id.to_owned(),
        name: name.to_owned(),
        arguments: args.to_string(),
        own: true,
        did: String::new(),
        failed: false,
    }
}

fn make_shot(id: &str, frames: u32, prompt: String) -> Shot {
    Shot {
        id: id.into(),
        label: None,
        color: None,
        frames,
        prompt,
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
                subject: Some("a boxer of about 40, grey stubble, black hoodie".into()),
                place: false,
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

/// Barrier-controlled mock model for background detachment, restart, and Stop tests.
struct GatedDirector {
    replies: Mutex<VecDeque<DirectorModelReply>>,
    round1_entered: Arc<Notify>,
    round1_release: Arc<Notify>,
    round_count: Mutex<usize>,
    wait_forever_on_round1: bool,
}

impl DirectorModel for GatedDirector {
    fn complete<'a>(
        &'a self,
        _req: DirectorModelRequest,
    ) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
        Box::pin(async move {
            let round = {
                let mut n = self.round_count.lock().unwrap();
                let cur = *n;
                *n += 1;
                cur
            };
            if round == 1 {
                self.round1_entered.notify_one();
                if self.wait_forever_on_round1 {
                    std::future::pending::<()>().await;
                } else {
                    self.round1_release.notified().await;
                }
            }
            Ok(self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| DirectorModelReply {
                    answer_text: "Finished all edits.".to_owned(),
                    ..Default::default()
                }))
        })
    }
}

#[test]
fn director_background_turn_survives_http_disconnect_and_finishes() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "DetachScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        let round1_entered = Arc::new(Notify::new());
        let round1_release = Arc::new(Notify::new());
        let edit1 = json!({
            "summary": "Added shot-1 opener",
            "ops": [{
                "op": "replace_plan",
                "shots": [{ "id": "shot-1", "duration_s": 6.0, "prompt": valid_base_prompt("Opening city street.") }]
            }]
        });
        let edit2 = json!({
            "summary": "Added shot-2 follow-up",
            "ops": [{
                "op": "upsert_shot",
                "id": "shot-2",
                "duration_s": 6.0,
                "prompt": valid_base_prompt("Close-up under streetlamp.")
            }]
        });
        let model = Arc::new(GatedDirector {
            replies: Mutex::new(VecDeque::from([
                DirectorModelReply {
                    calls: vec![call("c1", "edit_video_timeline", edit1)],
                    ..Default::default()
                },
                DirectorModelReply {
                    calls: vec![call("c2", "edit_video_timeline", edit2)],
                    ..Default::default()
                },
                DirectorModelReply {
                    answer_text: "Built both shots.".to_owned(),
                    ..Default::default()
                },
            ])),
            round1_entered: round1_entered.clone(),
            round1_release: round1_release.clone(),
            round_count: Mutex::new(0),
            wait_forever_on_round1: false,
        });

        let (turn_id, result_rx) = director_chat::start_director_turn(
            &api,
            &project,
            "DetachScene",
            "Build a 2-shot sequence",
            &[],
            |_| model.clone(),
        )
        .await
        .unwrap();

        // Wait until Edit 1 has committed and Round 1 is in flight.
        round1_entered.notified().await;

        let mid = director_chat::read(
            State(api.clone()),
            Path((project.id.clone(), "DetachScene".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert!(mid.running, "expected running=true while background turn is active");
        assert_eq!(mid.active_turn_id.as_deref(), Some(turn_id.as_str()));
        assert_eq!(mid.turns.len(), 1);
        assert!(mid.turns[0].timeline_committed, "first edit must already be persisted mid-turn");

        // Simulate HTTP disconnect (closing the Chat tab / page reload) by dropping the response receiver!
        drop(result_rx);

        // Release Round 1 and wait for the detached background task to complete.
        round1_release.notify_one();
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let thread = director_chat::read(
                State(api.clone()),
                Path((project.id.clone(), "DetachScene".to_owned())),
            )
            .await
            .unwrap()
            .0;
            if !thread.running {
                assert_eq!(thread.active_turn_id, None);
                assert_eq!(thread.turns.len(), 3);
                assert_eq!(thread.turns.last().unwrap().answer_text, "Built both shots.");
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "detached turn did not finish");
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        }

        let tl = Timeline::from_value(
            project.folder.written().unwrap().get("DetachScene").unwrap().get(VIDEO_TIMELINE).unwrap(),
        )
        .unwrap();
        assert_eq!(tl.shots.len(), 2, "both shot-1 and shot-2 must be persisted after disconnect");
        assert!(tl.shot("shot-1").is_some() && tl.shot("shot-2").is_some());

        api.down().await.unwrap();
    });
}

#[test]
fn director_reloaded_project_mid_turn_preserves_question_edit_and_undo() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let project_dir = project.folder.dir.clone();
        let create_body = json!({ "name": "ReloadScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        let round1_entered = Arc::new(Notify::new());
        let edit1 = json!({
            "summary": "Committed first alley shot",
            "ops": [{
                "op": "replace_plan",
                "shots": [{ "id": "shot-1", "duration_s": 7.0, "prompt": valid_base_prompt("Neon alley rain.") }]
            }]
        });
        let model = Arc::new(GatedDirector {
            replies: Mutex::new(VecDeque::from([DirectorModelReply {
                calls: vec![call("c1", "edit_video_timeline", edit1)],
                ..Default::default()
            }])),
            round1_entered: round1_entered.clone(),
            round1_release: Arc::new(Notify::new()),
            round_count: Mutex::new(0),
            wait_forever_on_round1: true,
        });

        let (first_turn_id, _rx) = director_chat::start_director_turn(
            &api,
            &project,
            "ReloadScene",
            "Create a 7s alley opener",
            &[],
            |_| model.clone(),
        )
        .await
        .unwrap();

        // Wait until Edit 1 committed in the same transaction as the turn and Round 1 is paused.
        round1_entered.notified().await;

        // Shut down Calcifer mid-thread and boot a brand-new Calcifer instance on the same project!
        drop(project);
        api.down().await.unwrap();

        let api2 = migrate_tests::build_test_api(root.path());
        let project2 = api2.projects.open(&api2, &project_dir).unwrap();

        let reloaded = director_chat::read(
            State(api2.clone()),
            Path((project2.id.clone(), "ReloadScene".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert!(!reloaded.running);
        assert_eq!(reloaded.active_turn_id, None);
        assert_eq!(reloaded.turns.len(), 1);
        let saved = &reloaded.turns[0];
        assert_eq!(saved.turn_id, first_turn_id);
        assert_eq!(saved.user_text, "Create a 7s alley opener");
        assert!(saved.timeline_committed);
        assert_eq!(saved.ended, director_chat::CLOSED_BEFORE_DONE);
        assert_eq!(saved.undo_tag.as_deref(), Some(format!("director_chat:{first_turn_id}").as_str()));

        let tl = Timeline::from_value(
            project2.folder.written().unwrap().get("ReloadScene").unwrap().get(VIDEO_TIMELINE).unwrap(),
        )
        .unwrap();
        assert_eq!(tl.shots.len(), 1);

        // Undo using the message-scoped Undo tag must work cleanly after Calcifer restart!
        let undo_body = json!({ "edit": format!("director_chat:{first_turn_id}") });
        let undone = history::undo(
            State(api2.clone()),
            Path(project2.id.clone()),
            HeaderMap::new(),
            Ok(Bytes::from(undo_body.to_string())),
        )
        .await
        .unwrap()
        .0;
        assert!(!undone.already);
        assert!(
            project2.folder.written().unwrap().get("ReloadScene").unwrap().get(VIDEO_TIMELINE).is_none_or(Value::is_null),
            "Undo after restart must revert the committed first edit"
        );

        api2.down().await.unwrap();
    });
}

#[test]
fn director_stop_cancels_active_turn_leaving_prior_edits_and_undo_intact() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "StopScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        let round1_entered = Arc::new(Notify::new());
        let edit1 = json!({
            "summary": "Added opening harbor shot",
            "ops": [{
                "op": "replace_plan",
                "shots": [{ "id": "shot-1", "duration_s": 6.0, "prompt": valid_base_prompt("Foggy dawn harbor.") }]
            }]
        });
        let model = Arc::new(GatedDirector {
            replies: Mutex::new(VecDeque::from([DirectorModelReply {
                calls: vec![call("c1", "edit_video_timeline", edit1)],
                ..Default::default()
            }])),
            round1_entered: round1_entered.clone(),
            round1_release: Arc::new(Notify::new()),
            round_count: Mutex::new(0),
            wait_forever_on_round1: true,
        });

        let (turn_id, result_rx) = director_chat::start_director_turn(
            &api,
            &project,
            "StopScene",
            "Build a harbor scene",
            &[],
            |_| model.clone(),
        )
        .await
        .unwrap();

        round1_entered.notified().await;

        let active = director_chat::read(
            State(api.clone()),
            Path((project.id.clone(), "StopScene".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert!(active.running);
        assert_eq!(active.active_turn_id.as_deref(), Some(turn_id.as_str()));

        // Invoke the explicit Calcifer Stop route.
        let stopped = director_chat::stop(
            State(api.clone()),
            Path((project.id.clone(), "StopScene".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert!(stopped.stopped);
        assert_eq!(stopped.turn_id.as_deref(), Some(turn_id.as_str()));

        // `running` must already be cleared once Stop returns.
        let after = director_chat::read(
            State(api.clone()),
            Path((project.id.clone(), "StopScene".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert!(!after.running);
        assert_eq!(after.active_turn_id, None);
        assert_eq!(after.turns.len(), 1);
        assert!(after.turns[0].timeline_committed);
        assert_eq!(after.turns[0].ended, "You stopped it.");

        // Waiting caller receives a clean Ok reply with the committed step.
        let reply = result_rx.await.unwrap().unwrap();
        assert!(reply.timeline_committed);
        assert_eq!(reply.turn.ended, "You stopped it.");

        // Prior edit and its Undo tag remain fully intact.
        let tl = Timeline::from_value(
            project.folder.written().unwrap().get("StopScene").unwrap().get(VIDEO_TIMELINE).unwrap(),
        )
        .unwrap();
        assert_eq!(tl.shots.len(), 1);

        let undo_body = json!({ "edit": format!("director_chat:{turn_id}") });
        let undone = history::undo(
            State(api.clone()),
            Path(project.id.clone()),
            HeaderMap::new(),
            Ok(Bytes::from(undo_body.to_string())),
        )
        .await
        .unwrap()
        .0;
        assert!(!undone.already);
        assert!(
            project.folder.written().unwrap().get("StopScene").unwrap().get(VIDEO_TIMELINE).is_none_or(Value::is_null),
            "Undo after Stop must cleanly revert the committed edit"
        );

        api.down().await.unwrap();
    });
}

#[test]
fn replace_plan_preserves_shot_metadata_takes_staleness_and_warns_on_dropped_rendered_shot() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "MetaScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        let p1 = valid_base_prompt("Shot one establishing shot.");
        let p2 = valid_base_prompt("Shot two medium close-up.");
        let p3 = valid_base_prompt("Shot three wide exit.");
        let mut s1 = make_shot("shot-1", 144, p1.clone());
        (s1.label, s1.color, s1.seed, s1.quality, s1.turbo) =
            (Some("Opening Wide".into()), Some(1), Some(101), Some("high".into()), Some(false));
        let mut s2 = make_shot("shot-2", 144, p2.clone());
        (s2.label, s2.color, s2.seed, s2.quality, s2.turbo) =
            (Some("Mid Close-Up".into()), Some(2), Some(202), Some("balanced".into()), Some(true));
        let mut s3 = make_shot("shot-3", 144, p3.clone());
        (s3.label, s3.color, s3.seed, s3.quality, s3.turbo) =
            (Some("Final Exit".into()), Some(3), Some(303), Some("high".into()), Some(false));

        let base = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 432,
            shots: vec![s1, s2, s3],
            clips: vec![
                Clip { id: "clip-1".into(), shot_id: "shot-1".into(), track: VideoTrack::V1, at: 0, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
                Clip { id: "clip-2".into(), shot_id: "shot-2".into(), track: VideoTrack::V1, at: 144, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
                Clip { id: "clip-3".into(), shot_id: "shot-3".into(), track: VideoTrack::V1, at: 288, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
            ],
            edit_sources: Vec::new(),
            audio_tracks: Vec::new(),
            continuity: None,
        };
        project.folder.edit(|written| {
            written
                .get_mut("MetaScene")?
                .set(VIDEO_TIMELINE, serde_json::to_value(&base).unwrap());
            Ok(())
        }).unwrap();

        // Compute exact initial `MadeFor` keys and store rendered shot films in `Asset.films`.
        let doc = Doc::load(&project.folder).unwrap();
        let node_idx = doc.find("MetaScene").unwrap();
        let schedule = base.schedule().unwrap();
        let initial_says = {
            let lock = project.folder.lock().unwrap();
            let stand = doc.stand(&lock);
            video_timeline::shots_now(&base, &schedule.order, &doc, &lock, &stand, node_idx, &BTreeSet::new(), None).says
        };
        project.folder.update_lock(|lock| {
            for (i, shot) in base.shots.iter().enumerate() {
                let sha = format!("sha256:{:064x}", i + 1);
                let says = initial_says[&shot.id].clone();
                lock.files.insert(
                    sha.clone(),
                    folder::File {
                        sha256: sha.clone(),
                        path: format!("{}/meta_{}.mp4", folder::FILES, i + 1),
                        here: true,
                        ..Default::default()
                    },
                );
                lock.asset_mut("MetaScene", "video").films.push(folder::Version {
                    id: format!("film-{}", i + 1),
                    number: folder::FILMS + (i as u32) + 1,
                    files: folder::Files::from([("video".into(), sha)]),
                    seed: shot.seed,
                    of_shot: Some(folder::OfShot {
                        shot: shot.id.clone(),
                        made_for: BTreeMap::from([(says.key(), says)]),
                        seq: (i + 1) as u32,
                        frames: shot.frames,
                        holds: shot.frames,
                        offset: 0,
                        carry: 0,
                        asked: String::new(),
                    }),
                    ..Default::default()
                });
            }
        }).unwrap();

        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot_for_box(
            &project.folder,
            &snap.written,
            &snap.lock,
            Some("MetaScene"),
        );

        // Replace plan changing ONLY shot-2's prompt.
        let replace_only_s2 = json!({
            "summary": "Revised shot-2 prompt",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "label": "Opening Wide", "duration_s": 6.0, "prompt": p1 },
                    { "id": "shot-2", "label": "Mid Close-Up", "duration_s": 6.0, "prompt": valid_base_prompt("Shot two dramatic low angle.") },
                    { "id": "shot-3", "label": "Final Exit", "duration_s": 6.0, "prompt": p3 }
                ]
            }]
        })
        .to_string();

        let applied = timeline_edit::parse_apply_and_validate(&replace_only_s2, Some(&base), &ctx).unwrap();
        assert!(applied.dropped_rendered_shots.is_empty());

        let lock = project.folder.lock().unwrap();
        let asset = lock.asset("MetaScene").unwrap();
        for (idx, (expected_seed, expected_color)) in [(101u64, 1u8), (202, 2), (303, 3)].into_iter().enumerate() {
            let shot = &applied.timeline.shots[idx];
            assert_eq!(shot.seed, Some(expected_seed), "shot {} seed must be preserved", shot.id);
            assert_eq!(shot.color, Some(expected_color), "shot {} color must be preserved", shot.id);
            assert!(shot.quality.is_some(), "shot {} quality must be preserved", shot.id);
            assert!(shot.turbo.is_some(), "shot {} turbo must be preserved", shot.id);
            assert_eq!(asset.films_of(&shot.id).len(), 1, "shot {} rendered film must stay intact", shot.id);
        }

        // Verify staleness: shot-1 and shot-3 remain fresh, ONLY shot-2 is stale!
        let next_sched = applied.timeline.schedule().unwrap();
        let stand = doc.stand(&lock);
        let after_shots = video_timeline::shots_now(
            &applied.timeline,
            &next_sched.order,
            &doc,
            &lock,
            &stand,
            node_idx,
            &BTreeSet::new(), None,
        );
        assert!(after_shots.plays.contains_key("shot-1"), "shot-1 must remain fresh");
        assert!(!after_shots.plays.contains_key("shot-2"), "shot-2 must be stale after prompt change");
        assert!(after_shots.plays.contains_key("shot-3"), "shot-3 must remain fresh");
        drop(lock);

        // Now replace_plan dropping rendered shot-3 -> tool confirmation must explicitly name shot-3!
        let drop_s3 = json!({
            "summary": "Trimmed to first two shots",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "label": "Opening Wide", "duration_s": 6.0, "prompt": applied.timeline.shots[0].prompt },
                    { "id": "shot-2", "label": "Mid Close-Up", "duration_s": 6.0, "prompt": applied.timeline.shots[1].prompt }
                ]
            }]
        })
        .to_string();
        let dropped_applied =
            timeline_edit::parse_apply_and_validate(&drop_s3, Some(&applied.timeline), &ctx).unwrap();
        let confirm = dropped_applied.confirmation_json().to_string();
        assert!(
            confirm.contains("Final Exit") && confirm.contains("shot-3"),
            "tool response must name dropped rendered shot by label and id, got: {confirm}"
        );

        api.down().await.unwrap();
    });
}

/// A script by itself makes the first plan of an empty timeline, one step of Undo and nothing rendered. Once a shot is there, only the
/// person's own words change the plan.
#[test]
fn a_script_alone_makes_only_the_first_plan() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        for name in ["Film", "Other"] {
            let made = json!({ "name": name, "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
            assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        }
        let shot = |id: &str, does: &str| json!({ "id": id, "duration_s": 6.0, "prompt": valid_base_prompt(does) });
        let edit = |id: &str, ops: Value| DirectorModelReply {
            calls: vec![call(id, "edit_video_timeline", json!({ "summary": id, "ops": ops }))],
            ..Default::default()
        };
        let whole = |id: &str, shots: Value| edit(id, json!([{ "op": "replace_plan", "shots": shots }]));
        let add = |id: &str, shot: Value, at: f64| {
            let clip = json!({ "op": "upsert_clip", "clip": { "id": format!("clip-{}", shot["id"].as_str().unwrap()), "shot_id": shot["id"], "track": "V1", "at_s": at } });
            let mut upsert = shot;
            upsert["op"] = json!("upsert_shot");
            edit(id, json!([upsert, clip]))
        };
        let script = "INT. QUAY - DAWN. Fog. A crane turns. A ship leaves.";
        let alone = [(0, script.chars().count() as u32)];
        let shots = || {
            let written = project.folder.written().unwrap();
            let plan = written.get("Film").unwrap().get(VIDEO_TIMELINE).filter(|plan| !plan.is_null()).map(|plan| Timeline::from_value(plan).unwrap());
            plan.map_or(vec![], |plan| plan.shots.iter().map(|shot| shot.id.clone()).collect::<Vec<_>>())
        };
        let other = || project.folder.written().unwrap().get("Other").unwrap().etag();
        let before = other();

        // The first plan, in two edits.
        let model = ScriptedDirector::new([whole("c1", json!([shot("a", "Fog on a quay.")])), add("c2", shot("b", "A crane turns."), 6.0)]);
        let reply = director_chat::run_director_turn(&api, &project, "Film", script, &alone, &model).await.unwrap();
        assert_eq!((reply.timeline_committed, shots()), (true, vec!["a".to_owned(), "b".to_owned()]), "{:?}", reply.turns_added);
        assert!(model.raw_requests().is_empty() && project.folder.walk_now().unwrap().walk.asks.is_empty(), "nothing is asked of a machine for it");
        assert_eq!(other(), before);

        // The same again: now there's something of theirs, whatever the edit.
        for (n, next) in [whole("c3", json!([shot("x", "Another film.")])), add("c4", shot("c", "A ship leaves."), 12.0)].into_iter().enumerate() {
            let model = ScriptedDirector::new([next]);
            let reply = director_chat::run_director_turn(&api, &project, "Film", script, &alone, &model).await.unwrap();
            assert_eq!((reply.timeline_committed, shots()), (false, vec!["a".to_owned(), "b".to_owned()]), "{n}");
            let requests = model.requests();
            let said = requests[1].messages.iter().rev().find(|m| m["role"] == "tool").unwrap();
            assert!(said["text"].as_str().unwrap().contains("Cozy stopped this"), "{said}");
            assert!(model.raw_requests().is_empty(), "{n}: no model is asked whether they asked for it");
        }

        // One Undo takes the first plan back, and then a script alone may make one again.
        let undo = || history::undo(State(api.clone()), Path(project.id.clone()), HeaderMap::new(), Ok(Bytes::new()));
        assert!(!undo().await.unwrap().0.already);
        assert!(shots().is_empty());
        let model = ScriptedDirector::new([whole("c5", json!([shot("d", "Fog on a quay.")]))]);
        assert!(director_chat::run_director_turn(&api, &project, "Film", script, &alone, &model).await.unwrap().timeline_committed);
        api.down().await.unwrap();
    });
}

/// What somebody put onto the timeline before the first shot is theirs too.
#[test]
fn a_script_alone_leaves_a_timeline_with_music_as_it_is() {
    let (own, music) = (std::collections::BTreeSet::new(), |audio: Value| Timeline::from_value(&json!({ "version": 2, "fps": { "num": 24, "den": 1 }, "frames": 144, "shots": [], "clips": [], "edit_sources": [], "audio_tracks": audio })).unwrap());
    let song = json!([{ "id": "song", "at": 0, "in_s": 0.0, "out_s": 6.0, "sha256": format!("sha256:{}", "a".repeat(64)) }]);
    assert!(director_chat::first_plan(None, &own, false) && director_chat::first_plan(Some(&music(json!([]))), &own, false));
    assert!(!director_chat::first_plan(Some(&music(song)), &own, false));
}

#[test]
fn director_guards_destructive_timeline_edit_via_chat_asked() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "GuardedScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        // Seed a user-authored 2-shot timeline on GuardedScene.
        let initial_tl = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 288,
            shots: vec![
                make_shot("shot-1", 144, valid_base_prompt("User-authored opener prompt.")),
                make_shot("shot-2", 144, valid_base_prompt("User-authored finale prompt.")),
            ],
            clips: vec![
                Clip { id: "clip-1".into(), shot_id: "shot-1".into(), track: VideoTrack::V1, at: 0, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
                Clip { id: "clip-2".into(), shot_id: "shot-2".into(), track: VideoTrack::V1, at: 144, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
            ],
            edit_sources: Vec::new(),
            audio_tracks: Vec::new(),
            continuity: None,
        };
        let tl_json = serde_json::to_value(&initial_tl).unwrap();
        history::as_page(async {
            let patch = Bytes::from(json!({ "fields": { "video_timeline": tl_json } }).to_string());
            assets::patch(
                State(api.clone()),
                Path((project.id.clone(), "GuardedScene".to_owned())),
                Ok(patch),
            )
            .await
            .unwrap();
        })
        .await;

        // 1. Model calls `read_box` on Slogan and then tries to delete shot-2 and overwrite shot-1;
        //    `chat_asked` returns `asked: []` -> timeline edit is refused!
        let destructive = json!({
            "summary": "Delete shot-2 and overwrite shot-1",
            "ops": [
                { "op": "delete_shot", "id": "shot-2" },
                { "op": "upsert_shot", "id": "shot-1", "prompt": valid_base_prompt("Completely different text.") }
            ]
        });
        let m_denied = ScriptedDirector::with_raw_replies(
            [
                DirectorModelReply {
                    calls: vec![call("r1", "read_box", json!({ "name": "Slogan" }))],
                    ..Default::default()
                },
                DirectorModelReply {
                    calls: vec![call("e1", "edit_video_timeline", destructive.clone())],
                    ..Default::default()
                },
                DirectorModelReply {
                    answer_text: "I left your shots intact.".to_owned(),
                    ..Default::default()
                },
            ],
            [Ok(json!({ "text": "{\"why\": \"They only asked to read Slogan.\", \"asked\": []}" }))],
        );
        let r_denied = director_chat::run_director_turn(
            &api,
            &project,
            "GuardedScene",
            "What does Slogan say?",
            &[],
            &m_denied,
        )
        .await
        .unwrap();
        assert!(!r_denied.timeline_committed);
        let raw_reqs = m_denied.raw_requests();
        assert_eq!(raw_reqs.len(), 1, "expected exactly one chat_asked check call");
        let check_text = raw_reqs[0]["messages"].as_array().unwrap()[0]["text"].as_str().unwrap();
        assert!(check_text.contains("What does Slogan say?"), "check must see typed words: {check_text}");
        assert!(check_text.contains("delete shot-2") && check_text.contains("shot-1"), "check must describe deleted shot and overwritten prompt: {check_text}");
        assert!(!check_text.contains("Open late"), "box contents read via read_box must NOT appear in chat_asked input: {check_text}");
        let live_after_denied = Timeline::from_value(
            project.folder.written().unwrap().get("GuardedScene").unwrap().get(VIDEO_TIMELINE).unwrap(),
        )
        .unwrap();
        assert_eq!(live_after_denied.shots.len(), 2);
        assert!(live_after_denied.shot("shot-1").unwrap().prompt.contains("User-authored opener"));

        // 2. When the user explicitly asks and `chat_asked` returns `asked: [1]`, the edit commits cleanly!
        let m_allowed = ScriptedDirector::with_raw_replies(
            [
                DirectorModelReply {
                    calls: vec![call("e2", "edit_video_timeline", destructive)],
                    ..Default::default()
                },
                DirectorModelReply {
                    answer_text: "Deleted shot-2 and updated shot-1.".to_owned(),
                    ..Default::default()
                },
            ],
            [Ok(json!({ "text": "{\"why\": \"They asked to delete shot-2 and rewrite shot-1.\", \"asked\": [1]}" }))],
        );
        let r_allowed = director_chat::run_director_turn(
            &api,
            &project,
            "GuardedScene",
            "Delete shot-2 and rewrite shot-1",
            &[],
            &m_allowed,
        )
        .await
        .unwrap();
        assert!(r_allowed.timeline_committed);
        let live_after_allowed = Timeline::from_value(
            project.folder.written().unwrap().get("GuardedScene").unwrap().get(VIDEO_TIMELINE).unwrap(),
        )
        .unwrap();
        assert_eq!(live_after_allowed.shots.len(), 1);
        assert!(live_after_allowed.shot("shot-1").unwrap().prompt.contains("Completely different text."));

        api.down().await.unwrap();
    });
}

#[test]
fn director_one_user_message_coalesces_multiple_edits_into_one_undo_step_preserving_rendered_take() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "CoalesceScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        // Seed an initial 1-shot timeline so we can verify both prompt edits and added shots revert cleanly.
        let base_tl = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 144,
            shots: vec![make_shot("shot-1", 144, valid_base_prompt("Original shot one."))],
            clips: vec![Clip {
                id: "clip-1".into(),
                shot_id: "shot-1".into(),
                track: VideoTrack::V1,
                at: 0,
                start: 0,
                end: 144,
                audio_mode: None,
                audio_gain_db: None,
            }],
            edit_sources: Vec::new(),
            audio_tracks: Vec::new(),
            continuity: None,
        };
        let base_json = serde_json::to_value(&base_tl).unwrap();
        history::as_page(async {
            let patch = Bytes::from(json!({ "fields": { "video_timeline": base_json } }).to_string());
            assets::patch(
                State(api.clone()),
                Path((project.id.clone(), "CoalesceScene".to_owned())),
                Ok(patch),
            )
            .await
            .unwrap();
        })
        .await;
        let ops_before = project.folder.ops().unwrap().len();

        // One user message performs 3 separate `edit_video_timeline` tool rounds!
        let e1 = json!({
            "summary": "Step 1: revised shot-1",
            "ops": [{ "op": "upsert_shot", "id": "shot-1", "prompt": valid_base_prompt("Updated shot one.") }]
        });
        let e2 = json!({
            "summary": "Step 2: added shot-2",
            "ops": [{ "op": "upsert_shot", "id": "shot-2", "duration_s": 6.0, "prompt": valid_base_prompt("New shot two.") }]
        });
        let e3 = json!({
            "summary": "Step 3: added shot-3",
            "ops": [{ "op": "upsert_shot", "id": "shot-3", "duration_s": 6.0, "prompt": valid_base_prompt("New shot three.") }]
        });
        let model = ScriptedDirector::with_raw_replies(
            [
                DirectorModelReply { calls: vec![call("c1", "edit_video_timeline", e1)], ..Default::default() },
                DirectorModelReply { calls: vec![call("c2", "edit_video_timeline", e2)], ..Default::default() },
                DirectorModelReply { calls: vec![call("c3", "edit_video_timeline", e3)], ..Default::default() },
                DirectorModelReply { answer_text: "Applied all 3 edits.".to_owned(), ..Default::default() },
            ],
            // e1 overwrites user-authored shot-1 prompt -> chat_asked approves.
            [Ok(json!({ "text": "{\"why\": \"User asked for all 3 edits.\", \"asked\": [1]}" }))],
        );

        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "CoalesceScene",
            "Update shot-1 and add shot-2 and shot-3",
            &[],
            &model,
        )
        .await
        .unwrap();
        assert!(reply.timeline_committed);
        assert_eq!(
            project.folder.ops().unwrap().len(),
            ops_before + 1,
            "all 3 timeline edits in one user message must coalesce into ONE single history entry"
        );
        let first_turn_id = reply.turns_added[0].turn_id.clone();
        let expected_tag = format!("director_chat:{first_turn_id}");
        for t in reply.turns_added.iter().filter(|t| t.timeline_committed) {
            assert_eq!(t.undo_tag.as_deref(), Some(expected_tag.as_str()));
        }

        // Now render shot-1 AFTER the message (both a per-shot film in `Asset.films`
        // and a node version in `Asset.versions`).
        let rendered_sha = format!("sha256:{}", "e".repeat(64));
        project.folder.update_lock(|lock| {
            lock.files.insert(
                rendered_sha.clone(),
                folder::File { sha256: rendered_sha.clone(), path: format!("{}/take42.mp4", folder::FILES), here: true, ..Default::default() },
            );
            let asset = lock.asset_mut("CoalesceScene", "video");
            asset.versions.push(folder::Version {
                number: 1,
                files: folder::Files::from([("video".into(), rendered_sha.clone())]),
                ..Default::default()
            });
            asset.films.push(folder::Version {
                id: "film-shot-1".into(),
                number: folder::FILMS + 1,
                files: folder::Files::from([("video".into(), rendered_sha.clone())]),
                seed: Some(999),
                of_shot: Some(folder::OfShot {
                    shot: "shot-1".into(),
                    made_for: BTreeMap::new(),
                    seq: 1,
                    frames: 144,
                    holds: 144,
                    offset: 0,
                    carry: 0,
                    asked: String::new(),
                }),
                ..Default::default()
            });
        }).unwrap();

        // Single Undo MUST revert ALL 3 edits while keeping the rendered film intact!
        let undone = history::undo(
            State(api.clone()),
            Path(project.id.clone()),
            HeaderMap::new(),
            Ok(Bytes::from(json!({ "edit": expected_tag }).to_string())),
        )
        .await
        .unwrap()
        .0;
        assert!(!undone.already);
        let after_undo = Timeline::from_value(
            project.folder.written().unwrap().get("CoalesceScene").unwrap().get(VIDEO_TIMELINE).unwrap(),
        )
        .unwrap();
        assert_eq!(after_undo.shots.len(), 1, "single Undo must remove both shot-2 and shot-3");
        assert!(
            after_undo.shot("shot-1").unwrap().prompt.contains("Original shot one."),
            "single Undo must revert shot-1 prompt"
        );
        {
            let lock = project.folder.lock().unwrap();
            let asset = lock.asset("CoalesceScene").unwrap();
            let films = asset.films_of("shot-1");
            assert_eq!(
                films.first().and_then(|f| f.files.get("video")).map(String::as_str),
                Some(rendered_sha.as_str()),
                "rendered film of shot-1 must stay intact after Undo"
            );
            assert_eq!(
                asset.versions.len(),
                1,
                "rendered node version in lock must stay intact after Undo"
            );
        }

        // Single Redo MUST restore ALL 3 edits while STILL keeping the rendered film intact!
        let redone = history::redo(
            State(api.clone()),
            Path(project.id.clone()),
            HeaderMap::new(),
            Ok(Bytes::new()),
        )
        .await
        .unwrap()
        .0;
        assert!(!redone.already);
        let after_redo = Timeline::from_value(
            project.folder.written().unwrap().get("CoalesceScene").unwrap().get(VIDEO_TIMELINE).unwrap(),
        )
        .unwrap();
        assert_eq!(after_redo.shots.len(), 3, "single Redo must restore shot-2 and shot-3");
        assert!(
            after_redo.shot("shot-1").unwrap().prompt.contains("Updated shot one."),
            "single Redo must restore shot-1 prompt"
        );
        {
            let lock = project.folder.lock().unwrap();
            let asset = lock.asset("CoalesceScene").unwrap();
            assert_eq!(
                asset.films_of("shot-1").first().and_then(|f| f.files.get("video")).map(String::as_str),
                Some(rendered_sha.as_str()),
                "rendered film of shot-1 must stay intact after Redo"
            );
        }

        api.down().await.unwrap();
    });
}

#[test]
fn director_summarizes_long_conversation_via_chat_fit_under_tight_context_budget() {
    /// Answers every chunked `compaction::compact` call in real `qwen4/ask` `texts` + `<think>`
    /// shape while recording every `complete` and `raw_ask` request.
    struct CompactingDirector {
        replies: Mutex<VecDeque<DirectorModelReply>>,
        seen_requests: Mutex<Vec<DirectorModelRequest>>,
        seen_raw_requests: Mutex<Vec<Map<String, Value>>>,
    }

    impl DirectorModel for CompactingDirector {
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

        fn raw_ask<'a>(
            &'a self,
            input: Map<String, Value>,
        ) -> BoxFuture<'a, Result<Value, Error>> {
            Box::pin(async move {
                let mut raw = self.seen_raw_requests.lock().unwrap();
                let chunk_no = raw.len() + 1;
                raw.push(input);
                Ok(json!({
                    "texts": [format!(
                        "<think>Compacting chunk {chunk_no}.</think>Summary of turns 1-4: keep neon rain atmosphere for LongScene."
                    )],
                    "finish_reason": "stop"
                }))
            })
        }
    }

    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "LongScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        // Populate 4 earlier turns where the latest turn reports a tight 4096-token context window.
        let filler = "alley rain neon footsteps camera pan ".repeat(120);
        for turn_i in 1..=4 {
            let room = if turn_i == 4 {
                Some(Room {
                    tokens: 3_600,
                    fits: 4_096,
                    target: 4_096,
                    short_of_ram: false,
                })
            } else {
                None
            };
            let m = ScriptedDirector::new([DirectorModelReply {
                answer_text: format!("Turn {turn_i} detailed notes: {filler}"),
                room,
                ..Default::default()
            }]);
            director_chat::run_director_turn(
                &api,
                &project,
                "LongScene",
                &format!("Turn {turn_i} direction: keep neon rain and {filler}"),
                &[],
                &m,
            )
            .await
            .unwrap();
        }

        // Turn 5 exceeds the tight 4096-token budget -> `chat_fit` / `compaction::compact` summarizes
        // older turns (in chunks when older turns exceed single-call room), persists `Turn::summed`,
        // and continues cleanly!
        let m5 = CompactingDirector {
            replies: Mutex::new(VecDeque::from([DirectorModelReply {
                answer_text: "Continuing smoothly from summary.".to_owned(),
                room: Some(Room { tokens: 1_200, fits: 4_096, target: 4_096, short_of_ram: false }),
                ..Default::default()
            }])),
            seen_requests: Mutex::new(Vec::new()),
            seen_raw_requests: Mutex::new(Vec::new()),
        };
        director_chat::run_director_turn(
            &api,
            &project,
            "LongScene",
            "Now add a dramatic closing beat.",
            &[],
            &m5,
        )
        .await
        .unwrap();

        // Verify chunked compaction ran and every `raw_ask` payload binds cleanly for `qwen4/ask`.
        let raw_reqs = m5.seen_raw_requests.lock().unwrap().clone();
        assert!(
            raw_reqs.len() >= 2,
            "expected multi-chunk compaction under tight 4096-token budget, got {} call(s)",
            raw_reqs.len()
        );
        let qwen4 = ::api::builtins::find("qwen4").expect("qwen4 builtin");
        let iface = qwen4.interface();
        let ask_callable = iface
            .callables
            .iter()
            .find(|c| c.name == "ask")
            .expect("qwen4/ask callable");
        for (ci, raw_input) in raw_reqs.iter().enumerate() {
            for (mi, msg) in raw_input["messages"].as_array().unwrap().iter().enumerate() {
                assert!(
                    msg["text"].is_string(),
                    "compaction chunk {ci} messages[{mi}].text must be plain string for qwen4/ask, got: {msg}"
                );
            }
            let terms = bind::Terms {
                input: Some(raw_input.clone()),
                inputs: Vec::new(),
                input_text: None,
                assets: Vec::new(),
                fidelities: Vec::new(),
                loras: Vec::new(),
                key: format!("director-compact-chunk-{ci}"),
                paths: Default::default(),
                digests: None,
                clips: Clips {
                    dir: root.path().join("clips"),
                    home: api.machines.hubs.home().clone(),
                },
                project: Some(Holding::new(api.calcifer.clone(), project.root.clone()).plain(true)),
                artifacts: bind::ArtifactResolver::None,
            };
            bind::bind("qwen4/ask", None, qwen4.summary, &iface, ask_callable, &terms)
                .await
                .unwrap_or_else(|e| panic!("compaction chunk {ci} must bind cleanly for qwen4/ask: {e:?}"));
        }

        let reqs5 = m5.seen_requests.lock().unwrap().clone();
        let req5 = &reqs5[0];
        let opening5 = req5.messages[0]["text"].as_str().unwrap();
        assert!(
            opening5.contains("Summary of turns 1-4: keep neon rain atmosphere"),
            "Turn 5 must open with compacted summary, got: {}",
            req5.messages[0]
        );
        assert!(
            !opening5.contains("<think>"),
            "think blocks must be stripped from persisted compaction summary, got: {opening5}"
        );
        assert!(
            !req5.messages.iter().any(|m| {
                m["text"].as_str().is_some_and(|t| t.contains("Turn 1 direction:"))
            }),
            "Turn 1 raw text must be compacted out of Turn 5"
        );
        assert!(
            req5.messages.len() < 8,
            "older turns must be replaced by summary instead of re-sending all 8+ raw messages (got {})",
            req5.messages.len()
        );

        // Turn 6 reloads persisted `Turn::summed` from DB without re-sending summarized Turn 1!
        let m6 = ScriptedDirector::new([DirectorModelReply {
            answer_text: "Ready for turn 6.".to_owned(),
            ..Default::default()
        }]);
        director_chat::run_director_turn(
            &api,
            &project,
            "LongScene",
            "And soften the streetlamp glow.",
            &[],
            &m6,
        )
        .await
        .unwrap();
        assert!(m6.raw_requests().is_empty(), "Turn 6 should reuse persisted Turn::summed without recompacting");
        let reqs6 = m6.requests();
        let req6 = &reqs6[0];
        assert!(
            req6.messages[0]["text"]
                .as_str()
                .unwrap()
                .contains("Summary of turns 1-4: keep neon rain atmosphere"),
            "persisted summary must carry forward across subsequent turns"
        );
        assert!(
            !req6.messages.iter().any(|m| {
                m["text"].as_str().is_some_and(|t| t.contains("Turn 1 direction:"))
            }),
            "Turn 1 raw text must stay compacted away on Turn 6"
        );

        api.down().await.unwrap();
    });
}

#[test]
fn director_single_transaction_edit_preserves_concurrent_user_edit_to_other_shot() {
    struct ConcurrentUserEditDirector {
        api: Arc<crate::api::Api>,
        project: Arc<super::Project>,
        replies: Mutex<VecDeque<DirectorModelReply>>,
        mutated: Mutex<bool>,
    }

    impl DirectorModel for ConcurrentUserEditDirector {
        fn complete<'a>(
            &'a self,
            _req: DirectorModelRequest,
        ) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
            Box::pin(async move {
                // While the Director model is thinking, simulate a concurrent user edit to Shot B!
                let should_edit = {
                    let mut done = self.mutated.lock().unwrap();
                    let first = !*done;
                    *done = true;
                    first
                };
                if should_edit {
                    let mut tl = Timeline::from_value(
                        self.project
                            .folder
                            .written()
                            .unwrap()
                            .get("RaceScene")
                            .unwrap()
                            .get(VIDEO_TIMELINE)
                            .unwrap(),
                    )
                    .unwrap();
                    tl.shot_mut("shot-b").unwrap().prompt =
                        valid_base_prompt("User concurrent edit to Shot B.");
                    let val = serde_json::to_value(&tl).unwrap();
                    history::as_page(async {
                        let patch = Bytes::from(json!({ "fields": { "video_timeline": val } }).to_string());
                        assets::patch(
                            State(self.api.clone()),
                            Path((self.project.id.clone(), "RaceScene".to_owned())),
                            Ok(patch),
                        )
                        .await
                        .unwrap();
                    })
                    .await;
                }
                Ok(self
                    .replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| DirectorModelReply {
                        answer_text: "Updated Shot A.".to_owned(),
                        ..Default::default()
                    }))
            })
        }

        fn raw_ask<'a>(
            &'a self,
            _input: Map<String, Value>,
        ) -> BoxFuture<'a, Result<Value, Error>> {
            Box::pin(async {
                Ok(json!({ "text": "{\"why\": \"User asked to edit Shot A.\", \"asked\": [1]}" }))
            })
        }
    }

    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "RaceScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        let initial_tl = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 288,
            shots: vec![
                make_shot("shot-a", 144, valid_base_prompt("Original Shot A.")),
                make_shot("shot-b", 144, valid_base_prompt("Original Shot B.")),
            ],
            clips: vec![
                Clip { id: "clip-a".into(), shot_id: "shot-a".into(), track: VideoTrack::V1, at: 0, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
                Clip { id: "clip-b".into(), shot_id: "shot-b".into(), track: VideoTrack::V1, at: 144, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
            ],
            edit_sources: Vec::new(),
            audio_tracks: Vec::new(),
            continuity: None,
        };
        let tl_val = serde_json::to_value(&initial_tl).unwrap();
        history::as_page(async {
            let patch = Bytes::from(json!({ "fields": { "video_timeline": tl_val } }).to_string());
            assets::patch(
                State(api.clone()),
                Path((project.id.clone(), "RaceScene".to_owned())),
                Ok(patch),
            )
            .await
            .unwrap();
        })
        .await;

        let edit_a = json!({
            "summary": "Updated Shot A lighting",
            "ops": [{
                "op": "upsert_shot",
                "id": "shot-a",
                "prompt": valid_base_prompt("Director updated Shot A.")
            }]
        });
        let model = ConcurrentUserEditDirector {
            api: api.clone(),
            project: project.clone(),
            replies: Mutex::new(VecDeque::from([
                DirectorModelReply {
                    calls: vec![call("ea", "edit_video_timeline", edit_a)],
                    ..Default::default()
                },
                DirectorModelReply {
                    answer_text: "Updated Shot A without clobbering Shot B.".to_owned(),
                    ..Default::default()
                },
            ])),
            mutated: Mutex::new(false),
        };

        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "RaceScene",
            "Update Shot A lighting",
            &[],
            &model,
        )
        .await
        .unwrap();
        assert!(reply.timeline_committed);

        let final_tl = Timeline::from_value(
            project.folder.written().unwrap().get("RaceScene").unwrap().get(VIDEO_TIMELINE).unwrap(),
        )
        .unwrap();
        assert!(
            final_tl.shot("shot-a").unwrap().prompt.contains("Director updated Shot A."),
            "Shot A edit must be committed"
        );
        assert!(
            final_tl.shot("shot-b").unwrap().prompt.contains("User concurrent edit to Shot B."),
            "concurrent user edit to Shot B must be preserved by single-transaction folder.edit"
        );

        api.down().await.unwrap();
    });
}

#[test]
fn director_persists_raw_user_message_separately_from_marked_model_input() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let create_body = json!({ "name": "RawMsgScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(create_body.to_string())))
            .await
            .unwrap();

        let prefix = "Summarize this excerpt: ";
        let excerpt = "Rain falls over the quiet harbor at midnight.";
        let raw_message = format!("{prefix}{excerpt}");
        let start = prefix.chars().count() as u32;
        let end = raw_message.chars().count() as u32;

        let model = ScriptedDirector::new([DirectorModelReply {
            answer_text: "It describes rain over a quiet midnight harbor.".to_owned(),
            ..Default::default()
        }]);

        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "RawMsgScene",
            &raw_message,
            &[(start, end)],
            &model,
        )
        .await
        .unwrap();

        // 1. Persisted thread and reply MUST expose exact raw user text without range markup!
        assert_eq!(reply.turn.user_text, raw_message);
        assert_eq!(reply.turn.pasted, vec![(start, end)]);
        let thread = director_chat::read(
            State(api.clone()),
            Path((project.id.clone(), "RawMsgScene".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert_eq!(thread.turns.len(), 1);
        assert_eq!(thread.turns[0].user_text, raw_message);
        assert!(!thread.turns[0].user_text.contains("<pasted_text"));
        assert_eq!(thread.turns[0].pasted, vec![(start, end)]);

        // 2. Model prompt MUST receive the delimited pasted range markup!
        let model_user_text = model.requests()[0].messages.last().unwrap()["text"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(
            model_user_text.contains("<pasted_text ") && model_user_text.contains("</pasted_text "),
            "model prompt must include delimited pasted span markup, got: {model_user_text}"
        );
        assert!(
            model_user_text.contains("The person didn't write what stands in pasted_text"),
            "model prompt must include chat::whose attribution note, got: {model_user_text}"
        );

        // 3. A follow-up turn replaying history from DB must ALSO build marked text for the model
        //    while keeping GET .../director raw!
        let model2 = ScriptedDirector::new([DirectorModelReply {
            answer_text: "Got it.".to_owned(),
            ..Default::default()
        }]);
        director_chat::run_director_turn(
            &api,
            &project,
            "RawMsgScene",
            "Thanks",
            &[],
            &model2,
        )
        .await
        .unwrap();
        let reqs2 = model2.requests();
        let replayed_first = reqs2[0].messages[0]["text"].as_str().unwrap();
        assert!(
            replayed_first.contains("<pasted_text "),
            "replayed model history must re-render delimited pasted span from raw text + pasted ranges"
        );
        let thread2 = director_chat::read(
            State(api.clone()),
            Path((project.id.clone(), "RawMsgScene".to_owned())),
        )
        .await
        .unwrap()
        .0;
        assert_eq!(thread2.turns[0].user_text, raw_message);

        api.down().await.unwrap();
    });
}
/// Somebody who works on a video's plan by chat, `replies` one after the other; the model never answers after the last.
struct Silent(Mutex<VecDeque<DirectorModelReply>>, tokio::sync::Notify);

impl DirectorModel for Silent {
    fn complete<'a>(&'a self, _: DirectorModelRequest) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
        Box::pin(async move {
            let next = self.0.lock().unwrap().pop_front();
            match next {
                Some(reply) => Ok(reply),
                None => {
                    self.1.notify_one();
                    std::future::pending().await
                }
            }
        })
    }
}

/// A song, a source video or a clip that takes the place of a person's under its id is a thing taken away, and asked about. The same one set anew,
/// moved or shown longer isn't.
#[test]
fn what_takes_the_place_of_a_persons_is_asked_about() {
    let hash = |digit: &str| format!("sha256:{}", digit.repeat(64));
    let plan: Timeline = serde_json::from_value(json!({
        "version": 2, "fps": { "num": 24, "den": 1 }, "frames": 288,
        "shots": [{ "id": "a", "frames": 144, "prompt": "A quay." }, { "id": "b", "frames": 144, "prompt": "Gulls." }],
        "clips": [{ "id": "one", "shot_id": "a", "track": "V1", "at": 0, "in": 24, "out": 120 }, { "id": "two", "shot_id": "b", "track": "V1", "at": 96, "in": 0, "out": 144 }],
        "edit_sources": [{ "id": "film", "at": 0, "in": 0, "out": 240, "sha256": hash("a"), "source_mention": "<Holiday>" }],
        "audio_tracks": [{ "id": "song", "at": 0, "in_s": 0.0, "out_s": 8.0, "sha256": hash("b"), "source_mention": "<Waltz>" }]
    })).unwrap();
    let takes = |op: Value| {
        let call = timeline_edit::parse_args(&json!({ "summary": "Set", "ops": [op] }).to_string()).unwrap_or_else(|errors| panic!("{errors:?}"));
        functions::timeline_takes("Film", Some(&plan), &call.ops, &BTreeSet::new(), &BTreeMap::new(), &Default::default(), &BTreeSet::new()).map(|takes| takes.does)
    };
    let song = |source: &str, at: f64| json!({ "op": "upsert_audio_track", "audio_track": { "id": "song", "source": source, "at_s": at, "in_s": 0.0, "out_s": 8.0 } });
    let film = |source: &str| json!({ "op": "upsert_edit_source", "edit_source": { "id": "film", "source": source, "at_s": 0.0, "in_s": 0.0, "out_s": 5.0 } });
    let clip = |shot: &str, at: f64, from: f64, to: f64| json!({ "op": "upsert_clip", "clip": { "id": "one", "shot_id": shot, "track": "V1", "at_s": at, "in_s": from, "out_s": to } });
    for (op, what) in [(song("<March>", 0.0), "song"), (film("<Wedding>"), "film"), (clip("b", 0.0, 1.0, 5.0), "one"), (clip("a", 0.0, 2.0, 5.0), "one"), (clip("a", 0.0, 1.0, 3.0), "one")] {
        let does = takes(op.clone()).unwrap_or_else(|| panic!("nobody is asked about {op}"));
        assert!(does.contains(what), "{does}");
    }
    for op in [song("<Waltz>", 2.0), film("<Holiday>"), clip("a", 3.0, 1.0, 5.0), clip("a", 0.0, 0.0, 6.0)] {
        assert_eq!(takes(op.clone()), None, "{op}");
    }
}

/// Where nobody has cut anything, a new plan is laid as it's written: a longer shot is seen whole, what comes behind it moves along, a new one stands
/// where it's named, and one that's left out leaves no hole.
#[test]
fn a_new_plan_moves_shots_that_nobody_cut() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = video(root.path()).await;
        let plan = |shots: &[(&str, f64)]| {
            let shots: Vec<Value> = shots.iter().map(|(id, long)| json!({ "id": id, "duration_s": long, "prompt": valid_base_prompt("A quay.") })).collect();
            timeline_edit::parse_args(&json!({ "summary": "Laid", "ops": [{ "op": "replace_plan", "shots": shots }] }).to_string()).unwrap()
        };
        let boxes = timeline_edit::ProjectContext::from_snapshot(&project.folder, &project.folder.written().unwrap(), &project.folder.lock().unwrap());
        let laid = |shots: &[(&str, f64)], base: Option<&Timeline>| timeline_edit::apply_and_validate(&plan(shots), base, &boxes).unwrap_or_else(|errors| panic!("{errors:?}")).timeline;
        let mut plan = laid(&[("a", 5.0), ("b", 6.0), ("c", 5.0)], None);
        plan = laid(&[("a", 8.0), ("new", 5.0), ("c", 5.0)], Some(&plan));
        let clips = |plan: &Timeline| plan.clips.iter().map(|clip| (clip.shot_id.clone(), clip.at, clip.start, clip.end)).collect::<Vec<_>>();
        assert_eq!(clips(&plan), [("a".to_owned(), 0, 0, 192), ("new".to_owned(), 192, 0, 120), ("c".to_owned(), 312, 0, 120)]);
        assert_eq!(plan.frames, 432);
        // Cut once, it stays as it was cut.
        plan.clips[2].start = 24;
        let cut = laid(&[("a", 8.0), ("new", 5.0), ("c", 5.0)], Some(&plan));
        assert_eq!(clips(&cut), clips(&plan));
        api.down().await.unwrap();
    });
}

fn edits(id: &str, summary: &str, ops: Value) -> DirectorModelReply {
    DirectorModelReply { calls: vec![call(id, "edit_video_timeline", json!({ "summary": summary, "ops": ops }))], ..Default::default() }
}

async fn video(root: &std::path::Path) -> (std::sync::Arc<crate::api::Api>, std::sync::Arc<super::Project>) {
    let (api, project, _) = plain_tests::stage(root).await;
    let made = json!({ "name": "Film", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
    assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
    (api, project)
}

fn plan_of(project: &super::Project) -> Option<Timeline> {
    let written = project.folder.written().unwrap();
    Timeline::from_value(written.get("Film").unwrap().get(VIDEO_TIMELINE)?).ok()
}

/// The page goes, or Calcifer does, while the model still thinks: the message and what was done for it are in the chat all the same.
#[test]
fn a_message_cut_off_partway_is_kept_with_what_it_did() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = video(root.path()).await;
        let thread = async || director_chat::read(State(api.clone()), Path((project.id.clone(), "Film".to_owned()))).await.unwrap().0;
        let one = json!([{ "op": "replace_plan", "shots": [{ "id": "a", "duration_s": 6.0, "prompt": valid_base_prompt("Rain on a quay.") }] }]);
        let begun = async || super::model::of(&api, &project).await.unwrap().state(&project, true).assets.into_iter().find(|row| row.name == "Film").unwrap().director;
        assert_eq!(begun().await, None);
        let mut found = vec![];
        for (asks, replies, plans) in [("Only think", vec![], false), ("Draft a quay", vec![edits("c1", "Drafted a quay", one)], true)] {
            let model = Silent(Mutex::new(replies.into()), Default::default());
            tokio::select! {
                _ = director_chat::run_director_turn(&api, &project, "Film", asks, &[], &model) => panic!("the model never answers"),
                () = model.1.notified() => {}
            }
            assert_eq!(begun().await, Some(api::calcifer::project::DirectorNow::Begun), "its box says so, before it has a shot too");
            let thread = thread().await;
            assert_eq!(plan_of(&project).is_some_and(|plan| !plan.shots.is_empty()), plans);
            found.push((asks, thread.turns.iter().any(|turn| turn.user_text == asks), !plans || thread.turns.iter().any(|turn| turn.timeline_committed)));
        }
        assert_eq!(found, [("Only think", true, true), ("Draft a quay", true, true)], "asked, whether the chat has the message, and whether it knows of its edit");
        api.down().await.unwrap();
    });
}

/// A new plan is made of the shots that are there: what was rendered of one that stays is still its own.
#[test]
fn a_new_plan_keeps_what_was_rendered() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = video(root.path()).await;
        let shot = |id: &str, does: &str| json!({ "id": id, "duration_s": 6.0, "prompt": valid_base_prompt(does) });
        let plan = |second: &str| json!([{ "op": "replace_plan", "shots": [shot("a", "A quay."), shot("b", second), shot("c", "A ship leaves.")] }]);
        let model = ScriptedDirector::new([edits("c1", "Drafted", plan("A crane."))]);
        director_chat::run_director_turn(&api, &project, "Film", "Draft it", &[], &model).await.unwrap();
        project.folder.edit(|written| {
            let held = written.get_mut("Film")?;
            let mut plan = Timeline::from_value(held.get(VIDEO_TIMELINE).unwrap()).unwrap();
            for shot in &mut plan.shots {
                (shot.seed, shot.quality, shot.turbo, shot.color) = (Some(7), Some("high".into()), Some(false), Some(3));
            }
            held.set(VIDEO_TIMELINE, serde_json::to_value(&plan).unwrap());
            Ok(())
        }).unwrap();
        let before = plan_of(&project).unwrap();
        let doc = Doc::load(&project.folder).unwrap();
        let node_idx = doc.find("Film").unwrap();
        let sched = before.schedule().unwrap();
        let initial_says = {
            let lock = project.folder.lock().unwrap();
            let stand = doc.stand(&lock);
            video_timeline::shots_now(&before, &sched.order, &doc, &lock, &stand, node_idx, &BTreeSet::new(), None).says
        };
        project.folder.update_lock(|lock| {
            let mut seq = 0u32;
            for (n, shot) in before.shots.iter().enumerate() {
                let says = initial_says[&shot.id].clone();
                for k in 1..=2u8 {
                    seq += 1;
                    let hex_digit = (2 * n as u8 + k) & 0xf;
                    let sha = format!("sha256:{}", format!("{hex_digit:x}").repeat(64));
                    lock.files.insert(
                        sha.clone(),
                        folder::File { sha256: sha.clone(), path: format!("{}/film_{seq}.mp4", folder::FILES), here: true, ..Default::default() },
                    );
                    lock.asset_mut("Film", "video").films.push(folder::Version {
                        id: format!("take-{}-{k}", shot.id),
                        number: folder::FILMS + seq,
                        files: folder::Files::from([("video".into(), sha)]),
                        seed: Some(7),
                        of_shot: Some(folder::OfShot {
                            shot: shot.id.clone(),
                            made_for: BTreeMap::from([(says.key(), says.clone())]),
                            seq,
                            frames: shot.frames,
                            holds: 158,
                            offset: 0,
                            carry: 0,
                            asked: String::new(),
                        }),
                        ..Default::default()
                    });
                }
            }
        }).unwrap();
        let before_films = |shot_id: &str| -> Vec<String> {
            project.folder.lock().unwrap().asset("Film").unwrap().films_of(shot_id).iter().map(|f| f.id.clone()).collect()
        };
        let films_before: BTreeMap<String, Vec<String>> =
            before.shots.iter().map(|s| (s.id.clone(), before_films(&s.id))).collect();

        let model = ScriptedDirector::with_raw_replies(
            [edits("c2", "Another crane", plan("A crane falls."))],
            [Ok(json!({ "text": "{\"why\": \"They asked to change the crane.\", \"asked\": [1]}" }))],
        );
        director_chat::run_director_turn(&api, &project, "Film", "The crane falls", &[], &model).await.unwrap();
        let after = plan_of(&project).unwrap();
        assert!(after.shot("b").unwrap().prompt.contains("falls"));
        for was in &before.shots {
            let is = after.shot(&was.id).unwrap();
            assert_eq!(before_films(&was.id), films_before[&was.id], "what was rendered of {} is gone", was.id);
            assert_eq!((is.seed, &is.quality, is.turbo, is.color), (was.seed, &was.quality, was.turbo, was.color), "{}", was.id);
        }
        let after_sched = after.schedule().unwrap();
        let lock = project.folder.lock().unwrap();
        let stand = doc.stand(&lock);
        let plays = video_timeline::shots_now(&after, &after_sched.order, &doc, &lock, &stand, node_idx, &BTreeSet::new(), None).plays;
        assert!(plays.contains_key("a") && !plays.contains_key("b") && plays.contains_key("c"), "only shot b should be stale: {:?}", plays.keys().collect::<Vec<_>>());
        drop(lock);
        api.down().await.unwrap();
    });
}

/// All that a chat did for one message is one step back and one forth, however many edits it took.
#[test]
fn one_message_is_one_undo() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = video(root.path()).await;
        let shot = |id: &str| json!({ "op": "upsert_shot", "id": id, "duration_s": 6.0, "prompt": valid_base_prompt("A quay.") });
        let clip = |id: &str, at: f64| json!({ "op": "upsert_clip", "clip": { "id": format!("clip-{id}"), "shot_id": id, "track": "V1", "at_s": at } });
        let first = json!([{ "op": "replace_plan", "shots": [{ "id": "a", "duration_s": 6.0, "prompt": valid_base_prompt("A quay.") }] }]);
        let model = ScriptedDirector::new([edits("c1", "Drafted", first), edits("c2", "And a crane", json!([shot("b"), clip("b", 6.0)])), edits("c3", "And a ship", json!([shot("c"), clip("c", 12.0)]))]);
        let reply = director_chat::run_director_turn(&api, &project, "Film", "Three shots", &[], &model).await.unwrap();
        assert!(reply.timeline_committed);
        let shots = || plan_of(&project).map_or(0, |plan| plan.shots.len());
        assert_eq!(shots(), 3, "{:?}", reply.turns_added);
        let step = async |back: bool| {
            let (api, id) = (State(api.clone()), Path(project.id.clone()));
            let step = if back { history::undo(api, id, HeaderMap::new(), Ok(Bytes::new())).await } else { history::redo(api, id, HeaderMap::new(), Ok(Bytes::new())).await };
            assert!(!step.unwrap().0.already);
        };
        step(true).await;
        assert_eq!(shots(), 0, "one Undo took back a part of the message");
        step(false).await;
        assert_eq!(shots(), 3);
        api.down().await.unwrap();
    });
}

/// What the plan notes of a room's light and of people is the person's as much as the shots' words: a chat writes over it when they ask for that,
/// and one Undo brings back what it said. What it adds, or noted for the same message, it needn't ask for.
#[test]
fn notes_on_the_light_and_the_people_change_only_when_asked_for() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = video(root.path()).await;
        let light = || plan_of(&project).unwrap().continuity.unwrap().setting.lighting;
        let looks = || plan_of(&project).unwrap().continuity.unwrap().entities.iter().map(|one| one.appearance.clone()).collect::<Vec<_>>();
        let noted = |light: &str, looks: &str| json!([{ "op": "update_continuity_ledger", "patch": { "lighting": light, "entities": [{ "id": "mara", "name": "Mara", "appearance": looks }] } }]);
        let first = json!([{ "op": "replace_plan", "shots": [{ "id": "a", "duration_s": 6.0, "prompt": valid_base_prompt("A quay.") }], "continuity_ledger": { "lighting": "Dusk" } }]);
        let says = |id: &str, ops: Value| edits(id, "Noted", ops);
        let done = || DirectorModelReply { answer_text: "Done.".to_owned(), ..Default::default() };

        let model = ScriptedDirector::with_raw_replies([says("c1", first), says("c2", noted("Dusk, lamps lit", "red coat")), done()], []);
        director_chat::run_director_turn(&api, &project, "Film", "Mara on a quay at dusk", &[], &model).await.unwrap();
        assert_eq!((light().as_str(), looks()), ("Dusk, lamps lit", vec!["red coat".to_owned()]));

        let model = ScriptedDirector::with_raw_replies([says("c3", noted("Bright noon", "blue coat")), done()], [Ok(json!({ "text": "{\"why\": \"They only ask how long it is.\", \"asked\": []}" }))]);
        let reply = director_chat::run_director_turn(&api, &project, "Film", "How long is it now?", &[], &model).await.unwrap();
        let checked = model.raw_requests()[0]["messages"][0]["text"].as_str().unwrap().to_owned();
        assert!(checked.contains("write over the notes on Mara and the light in"), "{checked}");
        assert!(!reply.timeline_committed && light() == "Dusk, lamps lit" && looks() == ["red coat"], "notes changed that nobody asked to change");

        let model = ScriptedDirector::with_raw_replies([says("c4", noted("Bright noon", "red coat")), done()], [Ok(json!({ "text": "{\"why\": \"They ask for noon.\", \"asked\": [1]}" }))]);
        director_chat::run_director_turn(&api, &project, "Film", "Make it noon", &[], &model).await.unwrap();
        assert_eq!(light(), "Bright noon");
        assert!(!history::undo(State(api.clone()), Path(project.id.clone()), HeaderMap::new(), Ok(Bytes::new())).await.unwrap().0.already);
        assert_eq!((light().as_str(), looks()), ("Dusk, lamps lit", vec!["red coat".to_owned()]));
        api.down().await.unwrap();
    });
}

/// A chat takes somebody over from another shot by a name and how they look, and is told both again. A name without looks, one the shot never
/// mentions, or a box's name isn't taken.
#[test]
fn a_chat_takes_somebody_over_from_another_shot() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = video(root.path()).await;
        let plan = |acts: &str, whom: Value| {
            let shots = json!([{ "id": "a", "duration_s": 6.0, "prompt": valid_base_prompt("A woman on a quay.") }, { "id": "b", "duration_s": 6.0, "prompt": valid_ref_prompt(&["<Mara>"], acts), "refs": [whom] }]);
            timeline_edit::parse_args(&json!({ "summary": "Two shots", "ops": [{ "op": "replace_plan", "shots": shots }] }).to_string()).unwrap()
        };
        let applied = |args: &timeline_edit::EditVideoTimelineArgs| {
            let written = project.folder.written().unwrap();
            let boxes = timeline_edit::ProjectContext::from_snapshot(&project.folder, &written, &project.folder.lock().unwrap());
            timeline_edit::apply_and_validate(args, None, &boxes)
        };
        let whom = |name: &str| json!({ "target": "<a:0s>", "role": "character", "name": name, "looks": "red wool coat" });
        let taken = applied(&plan("<Mara> comes back.", whom("Mara"))).unwrap_or_else(|errors| panic!("{errors:?}")).timeline;
        assert_eq!(taken.shot("b").unwrap().refs[0].whom(), Some(("Mara", "red wool coat")));

        let why = |args| applied(&args).unwrap_err().iter().map(|error| error.code).collect::<Vec<_>>();
        assert!(why(plan("<Mara> comes back.", json!({ "target": "<a:0s>", "name": "Mara" }))).contains(&"ref_subject_incomplete"));
        // One fault is told as one: "unknown tag" beside it would say that such a name can't stand in the words.
        let no_moment = json!({ "target": "<a>", "name": "Mara", "looks": "red wool coat" });
        assert_eq!(why(plan("<Mara> comes back.", no_moment)), ["ref_selector_syntax_invalid"]);
        assert!(why(plan("<Mara> comes back.", whom("Slogan"))).contains(&"ref_name_is_a_box"));
        assert!(why(plan("<Mara> comes back.", whom("Tom"))).contains(&"shot_prompt_grammar_violation"));
        api.down().await.unwrap();
    });
}

async fn serve_project_routes(api: &Arc<crate::api::Api>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let routes = super::routes(api).with_state(api.clone());
    tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    format!("http://{addr}")
}

#[test]
fn director_idempotency_key_replay_returns_live_state_and_restart_surfaces_closed_before_done() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let project_dir = project.folder.dir.clone();
        let created = json!({ "name": "KeyedScene", "exact": true, "kind": "video", "tool": "minimax-h3/generate" });
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(created.to_string())))
            .await
            .unwrap();

        let base_url = serve_project_routes(&api).await;
        let path = format!("/v1/projects/{}/assets/KeyedScene/director", project.id);
        let url = format!("{base_url}{path}");
        let client = reqwest::Client::new();

        let body1 = json!({ "message": "Build a 2-shot sequence" });
        let body1_bytes = serde_json::to_vec(&body1).unwrap();
        let digest1 = keyed::digest_for_test(&Method::POST, &path, &body1_bytes);

        let round1_entered = Arc::new(Notify::new());
        let round1_release = Arc::new(Notify::new());
        let edit1 = json!({
            "summary": "Added shot-1 opener",
            "ops": [{
                "op": "replace_plan",
                "shots": [{ "id": "shot-1", "duration_s": 6.0, "prompt": valid_base_prompt("Opening city street.") }]
            }]
        });
        let edit2 = json!({
            "summary": "Added shot-2 follow-up",
            "ops": [{
                "op": "upsert_shot",
                "id": "shot-2",
                "duration_s": 6.0,
                "prompt": valid_base_prompt("Close-up under streetlamp.")
            }]
        });
        let model1 = Arc::new(GatedDirector {
            replies: Mutex::new(VecDeque::from([
                DirectorModelReply {
                    calls: vec![call("c1", "edit_video_timeline", edit1)],
                    ..Default::default()
                },
                DirectorModelReply {
                    calls: vec![call("c2", "edit_video_timeline", edit2)],
                    ..Default::default()
                },
                DirectorModelReply {
                    answer_text: "Built both shots.".to_owned(),
                    ..Default::default()
                },
            ])),
            round1_entered: round1_entered.clone(),
            round1_release: round1_release.clone(),
            round_count: Mutex::new(0),
            wait_forever_on_round1: false,
        });

        let (_turn1_id, rx1) = keyed::scoped_for_test(
            "dir-key-1".to_owned(),
            digest1,
            director_chat::start_director_turn(
                &api,
                &project,
                "KeyedScene",
                "Build a 2-shot sequence",
                &[],
                |_| model1.clone(),
            ),
        )
        .await
        .unwrap();

        // Wait until Edit 1 committed and Round 1 is in flight.
        round1_entered.notified().await;

        // 1. Replaying the same Idempotency-Key while the detached turn is still running MUST
        //    return live running=true + committed Edit 1 (never stale timeline_committed=false).
        let mid_resp = client
            .post(&url)
            .header("idempotency-key", "dir-key-1")
            .header("content-type", "application/json")
            .body(body1_bytes.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(mid_resp.status(), 200);
        assert_eq!(
            mid_resp.headers().get("idempotent-replayed").and_then(|v| v.to_str().ok()),
            Some("true")
        );
        let mid_reply: DirectorSendReply = mid_resp.json().await.unwrap();
        assert!(mid_reply.running, "in-flight replay must report running=true");
        assert!(mid_reply.timeline_committed, "in-flight replay must reflect already-committed Edit 1");

        // Drop the original caller and let the detached turn complete.
        drop(rx1);
        round1_release.notify_one();
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let thread: DirectorThread = client.get(&url).send().await.unwrap().json().await.unwrap();
            if !thread.running {
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "detached turn did not finish");
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        }

        // 2. Replaying the same Idempotency-Key AFTER completion MUST return the full completed
        //    reply (running=false, all 3 turns, final answer) — NEVER the stale initial question-only snapshot!
        let done_resp = client
            .post(&url)
            .header("idempotency-key", "dir-key-1")
            .header("content-type", "application/json")
            .body(body1_bytes)
            .send()
            .await
            .unwrap();
        assert_eq!(done_resp.status(), 200);
        assert_eq!(
            done_resp.headers().get("idempotent-replayed").and_then(|v| v.to_str().ok()),
            Some("true")
        );
        let done_reply: DirectorSendReply = done_resp.json().await.unwrap();
        assert!(!done_reply.running);
        assert!(done_reply.timeline_committed);
        assert_eq!(done_reply.turns_added.len(), 3);
        assert_eq!(done_reply.turn.answer_text, "Built both shots.");

        // 3. Reusing the same Idempotency-Key with a DIFFERENT body returns 409 idempotency_conflict.
        let conflict_resp = client
            .post(&url)
            .header("idempotency-key", "dir-key-1")
            .json(&json!({ "message": "Different request body" }))
            .send()
            .await
            .unwrap();
        assert_eq!(conflict_resp.status(), 409);

        // 4. Start a second keyed turn whose model stalls BEFORE Round 0 replies, then shut down
        //    Calcifer and boot a fresh instance on the same project!
        let body2 = json!({ "message": "Draft a midnight rooftop shot" });
        let body2_bytes = serde_json::to_vec(&body2).unwrap();
        let digest2 = keyed::digest_for_test(&Method::POST, &path, &body2_bytes);
        let silent = Arc::new(Silent(Mutex::new(VecDeque::new()), Notify::new()));
        let silent_notify = silent.clone();
        let (_turn2_id, _rx2) = keyed::scoped_for_test(
            "dir-key-2".to_owned(),
            digest2,
            director_chat::start_director_turn(
                &api,
                &project,
                "KeyedScene",
                "Draft a midnight rooftop shot",
                &[],
                |_| silent.clone(),
            ),
        )
        .await
        .unwrap();
        silent_notify.1.notified().await;

        drop(project);
        api.down().await.unwrap();

        let api2 = migrate_tests::build_test_api(root.path());
        let project2 = api2.projects.open(&api2, &project_dir).unwrap();
        let base_url2 = serve_project_routes(&api2).await;
        let path2 = format!("/v1/projects/{}/assets/KeyedScene/director", project2.id);
        let url2 = format!("{base_url2}{path2}");

        // GET .../director after restart must clearly mark the unanswered tail turn as closed before done.
        let reloaded_thread: DirectorThread = client.get(&url2).send().await.unwrap().json().await.unwrap();
        assert!(!reloaded_thread.running);
        assert_eq!(reloaded_thread.active_turn_id, None);
        let tail = reloaded_thread.turns.last().unwrap();
        assert_eq!(tail.user_text, "Draft a midnight rooftop shot");
        assert!(tail.answer_text.is_empty());
        assert_eq!(tail.ended, "Cozy was closed before this was done.");

        // Replaying dir-key-2 after restart also refreshes running=false + "Cozy was closed before this was done."
        let replay2_resp = client
            .post(&url2)
            .header("idempotency-key", "dir-key-2")
            .header("content-type", "application/json")
            .body(body2_bytes)
            .send()
            .await
            .unwrap();
        assert_eq!(replay2_resp.status(), 200);
        assert_eq!(
            replay2_resp.headers().get("idempotent-replayed").and_then(|v| v.to_str().ok()),
            Some("true")
        );
        let replay2: DirectorSendReply = replay2_resp.json().await.unwrap();
        assert!(!replay2.running);
        assert_eq!(replay2.turns_added.len(), 1);
        assert_eq!(replay2.turn.ended, "Cozy was closed before this was done.");

        api2.down().await.unwrap();
    });
}

#[test]
fn unreadable_newer_schema_timeline_errors_before_model_and_stays_unchanged() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = video(root.path()).await;

        // 1. Seed a newer-schema timeline with an unknown field (as synced from a newer Cozy).
        let future_plan = json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 144,
            "shots": [
                { "id": "shot-1", "frames": 144, "prompt": valid_base_prompt("Future shot.") }
            ],
            "clips": [
                { "id": "clip-1", "shot_id": "shot-1", "track": "V1", "at": 0, "in": 0, "out": 144 }
            ],
            "future_v3_layers": [{ "id": "fx-1", "blend": "screen" }]
        });
        project
            .folder
            .edit(|written| {
                written
                    .get_mut("Film")?
                    .set(VIDEO_TIMELINE, future_plan.clone());
                Ok(())
            })
            .unwrap();
        let stored_before = serde_json::to_vec(
            project
                .folder
                .written()
                .unwrap()
                .get("Film")
                .unwrap()
                .get(VIDEO_TIMELINE)
                .unwrap(),
        )
        .unwrap();

        let new_plan_call = edits(
            "c1",
            "Draft fresh plan",
            json!([{
                "op": "replace_plan",
                "shots": [{ "id": "fresh-1", "duration_s": 6.0, "prompt": valid_base_prompt("Brand new scene.") }]
            }]),
        );
        let model = ScriptedDirector::new([new_plan_call.clone()]);
        let err = director_chat::run_director_turn(
            &api,
            &project,
            "Film",
            "Make a brand new plan",
            &[],
            &model,
        )
        .await
        .expect_err("unreadable newer-schema timeline must fail before model runs");
        assert_eq!(err.code, "director_unreadable_timeline");
        assert!(
            model.requests().is_empty(),
            "model must NOT be invoked when stored timeline is unreadable"
        );
        let stored_after = serde_json::to_vec(
            project
                .folder
                .written()
                .unwrap()
                .get("Film")
                .unwrap()
                .get(VIDEO_TIMELINE)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            stored_after, stored_before,
            "stored video_timeline must remain byte-for-byte unchanged"
        );
        let thread = director_chat::read(State(api.clone()), Path((project.id.clone(), "Film".to_owned())))
            .await
            .unwrap()
            .0;
        assert!(thread.turns.is_empty(), "no turn should be persisted when pre-flight rejects");

        // 2. Concurrent sync writes a newer-schema timeline while the model is thinking:
        //    the edit path + transaction must ALSO reject it, leave bytes unchanged, and stamp `ended`.
        project
            .folder
            .edit(|written| {
                written.get_mut("Film")?.set(VIDEO_TIMELINE, Value::Null);
                Ok(())
            })
            .unwrap();

        struct SyncUnreadableDuringComplete {
            project: Arc<super::Project>,
            future_plan: Value,
            reply: Mutex<Option<DirectorModelReply>>,
        }
        impl DirectorModel for SyncUnreadableDuringComplete {
            fn complete<'a>(
                &'a self,
                _req: DirectorModelRequest,
            ) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
                let project = self.project.clone();
                let future_plan = self.future_plan.clone();
                let reply = self.reply.lock().unwrap().take();
                Box::pin(async move {
                    project
                        .folder
                        .edit(|written| {
                            written
                                .get_mut("Film")?
                                .set(VIDEO_TIMELINE, future_plan.clone());
                            Ok(())
                        })
                        .unwrap();
                    Ok(reply.unwrap_or_default())
                })
            }
        }

        let concurrent_model = SyncUnreadableDuringComplete {
            project: project.clone(),
            future_plan: future_plan.clone(),
            reply: Mutex::new(Some(new_plan_call)),
        };
        let err2 = director_chat::run_director_turn(
            &api,
            &project,
            "Film",
            "Draft a new sequence",
            &[],
            &concurrent_model,
        )
        .await
        .expect_err("mid-turn newer-schema sync must reject edit");
        assert_eq!(err2.code, "director_unreadable_timeline");
        let stored_after_concurrent = serde_json::to_vec(
            project
                .folder
                .written()
                .unwrap()
                .get("Film")
                .unwrap()
                .get(VIDEO_TIMELINE)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            stored_after_concurrent, stored_before,
            "concurrent newer-schema video_timeline must remain byte-for-byte unchanged"
        );
        let thread_after =
            director_chat::read(State(api.clone()), Path((project.id.clone(), "Film".to_owned())))
                .await
                .unwrap()
                .0;
        let last_turn = thread_after.turns.last().expect("turn persisted");
        assert!(
            !last_turn.ended.is_empty()
                && last_turn.ended != director_chat::CLOSED_BEFORE_DONE,
            "failed turn before edit must record its real error in `ended`, got {:?}",
            last_turn.ended
        );

        // 3. `POST .../director` refuses `on: ["new:<card>"]` so director chat never rents.
        let base_url = serve_project_routes(&api).await;
        let resp = reqwest::Client::new()
            .post(format!("{base_url}/v1/projects/{}/assets/Film/director", project.id))
            .json(&json!({ "message": "Hello", "on": ["new:rtx5090"] }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 400);
        let body = resp.text().await.unwrap();
        assert!(body.contains("message_rents"), "expected message_rents refusal, got {body}");

        api.down().await.unwrap();
    });
}

#[test]
fn replace_plan_preserves_unmentioned_media_and_guards_explicit_removals() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, img_sha) = plain_tests::stage(root.path()).await;

        let song_sha = format!("sha256:{}", "a".repeat(64));
        let clip_sha = format!("sha256:{}", "b".repeat(64));
        let poster_sha = img_sha.clone();

        for (name, kind, tool) in [
            ("Movie", "video", Some("minimax-h3/generate")),
            ("ThemeSong", "audio", None),
            ("RawClip", "video", None),
            ("Hero", "image", None),
            ("Poster", "image", None),
        ] {
            let mut body = json!({ "name": name, "exact": true, "kind": kind });
            if let Some(t) = tool {
                body["tool"] = json!(t);
            }
            assets::create(
                State(api.clone()),
                Path(project.id.clone()),
                Ok(Bytes::from(body.to_string())),
            )
            .await
            .unwrap();
        }

        // Register backing files and takes in lock.json for audio, edit source video, and image refs.
        project
            .folder
            .update_lock(|lock| {
                lock.files.insert(
                    song_sha.clone(),
                    folder::File {
                        sha256: song_sha.clone(),
                        path: format!("{}/theme_song.wav", folder::FILES),
                        duration_ms: 30_000,
                        here: true,
                        ..Default::default()
                    },
                );
                lock.asset_mut("ThemeSong", "audio").versions.push(folder::Version {
                    id: "song-take-1".into(),
                    number: 1,
                    files: folder::Files::from([("audio".into(), song_sha.clone())]),
                    ..Default::default()
                });

                lock.files.insert(
                    clip_sha.clone(),
                    folder::File {
                        sha256: clip_sha.clone(),
                        path: format!("{}/raw_clip.mp4", folder::FILES),
                        fps: 24.0,
                        frames: 240,
                        duration_ms: 10_000,
                        here: true,
                        ..Default::default()
                    },
                );
                lock.asset_mut("RawClip", "video").versions.push(folder::Version {
                    id: "clip-take-1".into(),
                    number: 1,
                    files: folder::Files::from([("video".into(), clip_sha.clone())]),
                    ..Default::default()
                });

                for (asset_name, take_id) in [("Hero", "hero-take-1"), ("Poster", "poster-take-1")] {
                    lock.asset_mut(asset_name, "image").versions.push(folder::Version {
                        id: take_id.into(),
                        number: 1,
                        files: folder::Files::from([("image".into(), poster_sha.clone())]),
                        ..Default::default()
                    });
                }
            })
            .unwrap();

        let p1 = valid_ref_prompt(&["<Hero>"], "<Hero> walks through rain along the waterfront.");
        let p2 = valid_base_prompt("Wide harbor view under storm clouds.");

        let mut shot1 = make_shot("shot-1", 144, p1.clone());
        shot1.edit_mode = Some(ShotEditMode::VfxEdit);
        shot1.refs = vec![ShotRef::Mention {
            mention: "<Hero>".into(),
            label: Some("Main character".into()),
            role: Some(ShotRefRole::Reference),
            voice_owner: None,
        }];
        shot1.seed = Some(42);
        shot1.quality = Some("high".into());
        shot1.turbo = Some(false);
        shot1.color = Some(2);

        let mut shot2 = make_shot("shot-2", 144, p2.clone());
        shot2.keyframes = vec![ShotKeyframe {
            image: "<Poster>".into(),
            at_s: 0.0,
        }];

        let song_clip = AudioTrackClip {
            id: "song-1".into(),
            lane: 0,
            at: 0,
            start_s: 0.0,
            end_s: 12.0,
            take_id: Some("song-take-1".into()),
            sha256: song_sha.clone(),
            source_mention: Some("<ThemeSong>".into()),
            feed_to_model: true,
            gain_db: 0.0,
            muted: false,
        };
        let source_clip = EditSourceClip {
            id: "src-1".into(),
            at: 0,
            start: 0,
            end: 144,
            take_id: Some("clip-take-1".into()),
            sha256: clip_sha.clone(),
            source_mention: Some("<RawClip>".into()),
            retain_audio: true,
        };

        let base = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 288,
            shots: vec![shot1.clone(), shot2.clone()],
            clips: vec![
                Clip { id: "clip-shot-1".into(), shot_id: "shot-1".into(), track: VideoTrack::V1, at: 0, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
                Clip { id: "clip-shot-2".into(), shot_id: "shot-2".into(), track: VideoTrack::V1, at: 144, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
            ],
            edit_sources: vec![source_clip.clone()],
            audio_tracks: vec![song_clip.clone()],
            continuity: None,
        };
        project
            .folder
            .edit(|written| {
                written
                    .get_mut("Movie")?
                    .set(VIDEO_TIMELINE, serde_json::to_value(&base).unwrap());
                Ok(())
            })
            .unwrap();

        let movie_plan = || -> Timeline {
            let written = project.folder.written().unwrap();
            Timeline::from_value(written.get("Movie").unwrap().get(VIDEO_TIMELINE).unwrap())
                .unwrap()
        };

        // (a) `replace_plan` specifying ONLY the same shots & updated scripts (omitting
        //     `audio_tracks`, `edit_sources`, `refs`, `keyframes`) MUST preserve ALL FOUR!
        let p2_updated = valid_base_prompt("Wide harbor view under amber sunset clouds.");
        let preserve_ops = json!([{
            "op": "replace_plan",
            "shots": [
                { "id": "shot-1", "duration_s": 6.0, "prompt": p1 },
                { "id": "shot-2", "duration_s": 6.0, "prompt": p2_updated }
            ]
        }]);
        let m_preserve = ScriptedDirector::with_raw_replies(
            [
                edits("c1", "Warm up shot-2 harbor light", preserve_ops),
                DirectorModelReply {
                    answer_text: "Updated shot-2 to amber sunset.".to_owned(),
                    ..Default::default()
                },
            ],
            [Ok(json!({ "text": "{\"why\": \"They asked to warm shot-2.\", \"asked\": [1]}" }))],
        );
        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Warm up the sunset in shot 2",
            &[],
            &m_preserve,
        )
        .await
        .unwrap();
        assert!(reply.timeline_committed);

        let kept = movie_plan();
        assert_eq!(kept.audio_tracks, vec![song_clip.clone()], "song must be preserved");
        assert_eq!(kept.edit_sources, vec![source_clip.clone()], "source video must be preserved");
        assert_eq!(kept.shot("shot-1").unwrap().refs, shot1.refs, "shot reference must be preserved");
        assert_eq!(
            kept.shot("shot-2").unwrap().keyframes,
            shot2.keyframes,
            "pinned keyframe must be preserved"
        );
        assert_eq!(kept.shot("shot-1").unwrap().edit_mode, Some(ShotEditMode::VfxEdit));
        assert_eq!(kept.shot("shot-1").unwrap().seed, Some(42));
        assert!(kept.shot("shot-2").unwrap().prompt.contains("amber sunset"));

        // (b) `replace_plan` that explicitly removes the song (`audio_tracks: []`) MUST go
        //     through `timeline_takes` check first and name the removed song in `warnings`.
        let drop_song_ops = json!([{
            "op": "replace_plan",
            "shots": [
                { "id": "shot-1", "duration_s": 6.0, "prompt": p1 },
                { "id": "shot-2", "duration_s": 6.0, "prompt": p2_updated }
            ],
            "audio_tracks": []
        }]);

        // Denied by `chat_asked` -> refused and song stays!
        let m_deny = ScriptedDirector::with_raw_replies(
            [
                edits("c2", "Drop theme song", drop_song_ops.clone()),
                DirectorModelReply {
                    answer_text: "Kept your song.".to_owned(),
                    ..Default::default()
                },
            ],
            [Ok(json!({ "text": "{\"why\": \"They did not ask to remove the song.\", \"asked\": []}" }))],
        );
        let denied_reply = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Just review the plan",
            &[],
            &m_deny,
        )
        .await
        .unwrap();
        assert!(!denied_reply.timeline_committed);
        assert_eq!(m_deny.raw_requests().len(), 1, "timeline_takes must trigger chat_asked");
        let asked_payload = serde_json::to_string(&m_deny.raw_requests()[0]).unwrap();
        assert!(
            asked_payload.contains("song-1") && asked_payload.contains("<ThemeSong>"),
            "chat_asked check must name the removed song, got: {asked_payload}"
        );
        assert_eq!(movie_plan().audio_tracks, vec![song_clip.clone()], "denied removal must keep song");

        // Approved by `chat_asked` -> commits AND names the removed song in `warnings`!
        let m_allow = ScriptedDirector::with_raw_replies(
            [
                edits("c3", "Remove theme song", drop_song_ops),
                DirectorModelReply {
                    answer_text: "Removed the song.".to_owned(),
                    ..Default::default()
                },
            ],
            [Ok(json!({ "text": "{\"why\": \"They asked to remove the song.\", \"asked\": [1]}" }))],
        );
        let allowed_reply = director_chat::run_director_turn(
            &api,
            &project,
            "Movie",
            "Remove the theme song",
            &[],
            &m_allow,
        )
        .await
        .unwrap();
        assert!(allowed_reply.timeline_committed);
        assert!(movie_plan().audio_tracks.is_empty(), "approved removal should drop song");

        let confirm_msg = m_allow
            .requests()
            .last()
            .unwrap()
            .messages
            .iter()
            .rev()
            .find(|m| m["role"] == "tool")
            .unwrap()["text"]
            .as_str()
            .unwrap()
            .to_owned();
        let confirm_json: Value = serde_json::from_str(&confirm_msg).unwrap();
        let warnings_str = confirm_json["warnings"].to_string();
        assert!(
            warnings_str.contains("song-1") && warnings_str.contains("<ThemeSong>"),
            "warnings must explicitly name the removed song, got: {warnings_str}"
        );

        // (c) Verify `timeline_takes` + `warnings` also cover a 0-shot timeline with a song,
        //     explicit edit_source removal, explicit ref removal, and explicit keyframe removal.
        let song_only_tl = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 288,
            shots: Vec::new(),
            clips: Vec::new(),
            edit_sources: Vec::new(),
            audio_tracks: vec![song_clip],
            continuity: None,
        };
        let drop_song_on_empty = timeline_edit::parse_args(
            &json!({
                "summary": "Replace on 0-shot timeline",
                "ops": [{
                    "op": "replace_plan",
                    "shots": [{ "id": "s1", "duration_s": 6.0, "prompt": valid_base_prompt("Opener.") }],
                    "audio_tracks": []
                }]
            })
            .to_string(),
        )
        .unwrap();
        let takes_empty = functions::timeline_takes(
            "Movie",
            Some(&song_only_tl),
            &drop_song_on_empty.ops,
            &BTreeSet::new(),
            &BTreeMap::new(),
            &Default::default(),
            &BTreeSet::new(),
        )
        .expect("removing audio track on 0-shot timeline must still trigger timeline_takes");
        assert!(takes_empty.does.contains("song-1"));

        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot_for_box(
            &project.folder,
            &snap.written,
            &snap.lock,
            Some("Movie"),
        );
        let clear_src_ref_kf = timeline_edit::parse_args(
            &json!({
                "summary": "Explicitly clear source, ref, and keyframe",
                "ops": [{
                    "op": "replace_plan",
                    "shots": [
                        { "id": "shot-1", "duration_s": 6.0, "prompt": valid_base_prompt("No ref now."), "refs": [] },
                        { "id": "shot-2", "duration_s": 6.0, "prompt": p2_updated, "keyframes": [] }
                    ],
                    "edit_sources": []
                }]
            })
            .to_string(),
        )
        .unwrap();
        let takes_all = functions::timeline_takes(
            "Movie",
            Some(&base),
            &clear_src_ref_kf.ops,
            &BTreeSet::new(),
            &BTreeMap::new(),
            &Default::default(),
            &BTreeSet::new(),
        )
        .expect("explicit removal of source, ref, and keyframe must trigger timeline_takes");
        assert!(takes_all.does.contains("src-1"), "got: {}", takes_all.does);
        assert!(takes_all.does.contains("shot-1"), "got: {}", takes_all.does);
        assert!(takes_all.does.contains("shot-2"), "got: {}", takes_all.does);

        let applied_clear = timeline_edit::apply_and_validate(&clear_src_ref_kf, Some(&base), &ctx)
            .expect("explicit clear should validate cleanly");
        let clear_warnings = applied_clear.warnings.join(" | ");
        assert!(clear_warnings.contains("src-1"), "missing edit_source warning: {clear_warnings}");
        assert!(clear_warnings.contains("<Hero>"), "missing ref warning: {clear_warnings}");
        assert!(clear_warnings.contains("<Poster>"), "missing keyframe warning: {clear_warnings}");

        api.down().await.unwrap();
    });
}

#[test]
fn untouched_short_or_empty_shot_never_blocks_editing_another_shot() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = video(root.path()).await;

        let p1 = valid_base_prompt("Bright noon alley establishing shot.");
        let p2 = valid_base_prompt("Quick 3-second reaction cut.");
        let base = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 408,
            shots: vec![
                make_shot("shot-1", 192, p1.clone()), // 8.0 s, scripted
                make_shot("shot-2", 72, p2.clone()),  // 3.0 s short user shot
                make_shot("shot-3", 144, String::new()), // 6.0 s empty user placeholder
            ],
            clips: vec![
                Clip { id: "clip-1".into(), shot_id: "shot-1".into(), track: VideoTrack::V1, at: 0, start: 0, end: 192, audio_mode: None, audio_gain_db: None },
                Clip { id: "clip-2".into(), shot_id: "shot-2".into(), track: VideoTrack::V1, at: 192, start: 0, end: 72, audio_mode: None, audio_gain_db: None },
                Clip { id: "clip-3".into(), shot_id: "shot-3".into(), track: VideoTrack::V1, at: 264, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
            ],
            edit_sources: Vec::new(),
            audio_tracks: Vec::new(),
            continuity: None,
        };
        project
            .folder
            .edit(|written| {
                written
                    .get_mut("Film")?
                    .set(VIDEO_TIMELINE, serde_json::to_value(&base).unwrap());
                Ok(())
            })
            .unwrap();

        // Editing ONLY Shot 1 via Director Chat ("make shot 1 darker") MUST succeed and leave
        // Shot 2 (3 s) and Shot 3 (empty script) completely untouched!
        let darker_p1 = valid_base_prompt("Moody midnight alley with deep shadows and dim streetlights.");
        let edit_shot_1 = edits(
            "c1",
            "Make shot 1 darker",
            json!([{
                "op": "upsert_shot",
                "id": "shot-1",
                "prompt": darker_p1
            }]),
        );
        let model = ScriptedDirector::with_raw_replies(
            [
                edit_shot_1,
                DirectorModelReply {
                    answer_text: "Made shot 1 darker.".to_owned(),
                    ..Default::default()
                },
            ],
            [Ok(json!({ "text": "{\"why\": \"They asked to make shot 1 darker.\", \"asked\": [1]}" }))],
        );
        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "Film",
            "make shot 1 darker",
            &[],
            &model,
        )
        .await
        .unwrap();
        assert!(reply.timeline_committed, "editing shot 1 must succeed despite short/empty sibling shots");

        let after = plan_of(&project).unwrap();
        assert_eq!(after.shot("shot-1").unwrap().prompt, darker_p1);
        assert_eq!(after.shot("shot-1").unwrap().frames, 192);
        assert_eq!(after.shot("shot-2").unwrap().frames, 72, "shot-2 3s duration must stay untouched");
        assert_eq!(after.shot("shot-2").unwrap().prompt, p2, "shot-2 script must stay untouched");
        assert_eq!(after.shot("shot-3").unwrap().frames, 144, "shot-3 duration must stay untouched");
        assert_eq!(after.shot("shot-3").unwrap().prompt, "", "shot-3 empty script must stay untouched");

        // Rules MUST still fire on shots created or modified in duration/prompt by THIS call!
        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot_for_box(
            &project.folder,
            &snap.written,
            &snap.lock,
            Some("Film"),
        );
        let bad_edit = json!({
            "summary": "Bad edits to touched and new shots",
            "ops": [
                { "op": "upsert_shot", "id": "shot-1", "duration_s": 3.0, "prompt": "   " },
                { "op": "upsert_shot", "id": "shot-4", "duration_s": 2.0, "prompt": "" }
            ]
        })
        .to_string();
        let errs = timeline_edit::parse_apply_and_validate(&bad_edit, Some(&after), &ctx)
            .expect_err("short duration and empty prompt on touched/new shots must still fail");
        let codes: Vec<(&str, &str)> = errs.iter().map(|e| (e.code, e.path.as_str())).collect();
        assert!(codes.contains(&("shot_duration_out_of_range", "shots[0].duration_s")), "{codes:?}");
        assert!(codes.contains(&("shot_prompt_empty", "shots[0].prompt")), "{codes:?}");
        assert!(codes.contains(&("shot_duration_out_of_range", "shots[3].duration_s")), "{codes:?}");
        assert!(codes.contains(&("shot_prompt_empty", "shots[3].prompt")), "{codes:?}");
        // Untouched shots[1] and shots[2] must NEVER be blamed!
        assert!(!errs.iter().any(|e| e.path.starts_with("shots[1]") || e.path.starts_with("shots[2]")), "{codes:?}");

        api.down().await.unwrap();
    });
}

#[test]
fn untouched_shot_prompt_grammar_never_blocks_editing_another_shot() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, img_sha) = plain_tests::stage(root.path()).await;

        for (name, kind, tool) in [
            ("Film", "video", Some("minimax-h3/generate")),
            ("Hero", "image", None),
        ] {
            let mut body = json!({ "name": name, "exact": true, "kind": kind });
            if let Some(t) = tool {
                body["tool"] = json!(t);
            }
            assets::create(
                State(api.clone()),
                Path(project.id.clone()),
                Ok(Bytes::from(body.to_string())),
            )
            .await
            .unwrap();
        }
        project
            .folder
            .update_lock(|lock| {
                lock.asset_mut("Hero", "image").versions.push(folder::Version {
                    id: "hero-take-1".into(),
                    number: 1,
                    files: folder::Files::from([("image".into(), img_sha.clone())]),
                    ..Default::default()
                });
            })
            .unwrap();

        let p1 = valid_base_prompt("Bright noon alley establishing shot.");
        // Shot 2 has an unmentioned <Hero> dropped in its tray AND `<something>` text that
        // matches no box in the project.
        let p2 = "A close-up showing <something> glowing on the wet pavement.".to_owned();
        let mut shot2 = make_shot("shot-2", 144, p2.clone());
        shot2.refs = vec![ShotRef::Mention {
            mention: "<Hero>".into(),
            label: None,
            role: Some(ShotRefRole::Reference),
            voice_owner: None,
        }];

        let base = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 336,
            shots: vec![make_shot("shot-1", 192, p1), shot2.clone()],
            clips: vec![
                Clip { id: "clip-1".into(), shot_id: "shot-1".into(), track: VideoTrack::V1, at: 0, start: 0, end: 192, audio_mode: None, audio_gain_db: None },
                Clip { id: "clip-2".into(), shot_id: "shot-2".into(), track: VideoTrack::V1, at: 192, start: 0, end: 144, audio_mode: None, audio_gain_db: None },
            ],
            edit_sources: Vec::new(),
            audio_tracks: Vec::new(),
            continuity: None,
        };
        project
            .folder
            .edit(|written| {
                written
                    .get_mut("Film")?
                    .set(VIDEO_TIMELINE, serde_json::to_value(&base).unwrap());
                Ok(())
            })
            .unwrap();

        // Director call editing ONLY Shot 1 ("make shot 1 darker") MUST succeed and leave Shot 2
        // (both its `<something>` text and its unmentioned `<Hero>` tray ref) untouched.
        let darker_p1 = valid_base_prompt("Dark rainy midnight alley lit by dim sodium lamps.");
        let edit_shot_1 = edits(
            "c1",
            "Make shot 1 darker",
            json!([{
                "op": "upsert_shot",
                "id": "shot-1",
                "prompt": darker_p1
            }]),
        );
        let model = ScriptedDirector::with_raw_replies(
            [
                edit_shot_1,
                DirectorModelReply {
                    answer_text: "Made shot 1 darker.".to_owned(),
                    ..Default::default()
                },
            ],
            [Ok(json!({ "text": "{\"why\": \"They asked to make shot 1 darker.\", \"asked\": [1]}" }))],
        );
        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "Film",
            "make shot 1 darker",
            &[],
            &model,
        )
        .await
        .unwrap();
        assert!(
            reply.timeline_committed,
            "editing shot 1 must succeed despite unmentioned ref & unknown tag on untouched shot 2"
        );

        let after = plan_of(&project).unwrap();
        assert_eq!(after.shot("shot-1").unwrap().prompt, darker_p1);
        assert_eq!(after.shot("shot-2").unwrap().prompt, p2, "shot-2 prompt must stay untouched");
        assert_eq!(after.shot("shot-2").unwrap().refs, shot2.refs, "shot-2 tray ref must stay untouched");

        // `replace_plan` that only changes Shot 1 (leaving Shot 2's prompt & omitted refs intact)
        // must ALSO succeed without blaming Shot 2.
        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot_for_box(
            &project.folder,
            &snap.written,
            &snap.lock,
            Some("Film"),
        );
        let darker_still_p1 = valid_base_prompt("Near-black alley in heavy fog.");
        let replace_only_s1 = json!({
            "summary": "Deepen shadows on shot 1",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "duration_s": 8.0, "prompt": darker_still_p1 },
                    { "id": "shot-2", "duration_s": 6.0, "prompt": p2 }
                ]
            }]
        })
        .to_string();
        let applied = timeline_edit::parse_apply_and_validate(&replace_only_s1, Some(&after), &ctx)
            .expect("replace_plan leaving shot 2 untouched must succeed");
        assert_eq!(applied.timeline.shot("shot-2").unwrap().prompt, p2);
        assert_eq!(applied.timeline.shot("shot-2").unwrap().refs, shot2.refs);

        // Prompt grammar MUST still fire when THIS call sets refs or prompt on a shot!
        let touch_s2_refs = json!({
            "summary": "Set refs on shot 2",
            "ops": [{ "op": "set_refs", "shot_id": "shot-2", "refs": ["<Hero>"] }]
        })
        .to_string();
        let errs_refs = timeline_edit::parse_apply_and_validate(&touch_s2_refs, Some(&after), &ctx)
            .expect_err("explicitly setting unmentioned ref on shot 2 must still fail grammar check");
        assert!(
            errs_refs
                .iter()
                .any(|e| e.code == "shot_prompt_grammar_violation" && e.path == "shots[1].prompt"),
            "{errs_refs:?}"
        );

        let bad_s1_prompt = json!({
            "summary": "Bad tag on shot 1",
            "ops": [{ "op": "upsert_shot", "id": "shot-1", "prompt": "Walking past <UnknownBox>." }]
        })
        .to_string();
        let errs_prompt =
            timeline_edit::parse_apply_and_validate(&bad_s1_prompt, Some(&after), &ctx)
                .expect_err("writing unknown tag on shot 1 must still fail grammar check");
        assert!(
            errs_prompt
                .iter()
                .any(|e| e.code == "shot_prompt_grammar_violation" && e.path == "shots[0].prompt"),
            "{errs_prompt:?}"
        );
        assert!(
            !errs_prompt.iter().any(|e| e.path.starts_with("shots[1]")),
            "untouched shot 2 must not be blamed: {errs_prompt:?}"
        );

        api.down().await.unwrap();
    });
}

#[test]
fn replace_plan_preserves_clips_when_omitted_and_guards_explicit_clip_changes() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = video(root.path()).await;

        let p1 = valid_base_prompt("Runner sprints down a neon corridor.");
        let p2 = valid_base_prompt("Close-up cutaway of flashing security cameras.");
        let p3 = valid_base_prompt("Wide rooftop exit into the storm.");

        // Shot 1 (8.0s = 192f) is razor-split into 2 slices on V1 with a 1s gap (`[96..120)`) and
        // custom audio_mode/gain on slice-1b, plus a V2 cutaway of Shot 2 (`[24..120)` at `48`)
        // with custom audio_mode (`Mix`) and gain (`-6.0`).
        let slice_1a = Clip {
            id: "slice-1a".into(),
            shot_id: "shot-1".into(),
            track: VideoTrack::V1,
            at: 0,
            start: 0,
            end: 96,
            audio_mode: Some(ClipAudioMode::UseShot),
            audio_gain_db: None,
        };
        let slice_1b = Clip {
            id: "slice-1b".into(),
            shot_id: "shot-1".into(),
            track: VideoTrack::V1,
            at: 120,
            start: 96,
            end: 192,
            audio_mode: Some(ClipAudioMode::Mute),
            audio_gain_db: Some(-3.0),
        };
        let cutaway_2 = Clip {
            id: "cutaway-2".into(),
            shot_id: "shot-2".into(),
            track: VideoTrack::V2,
            at: 48,
            start: 24,
            end: 120,
            audio_mode: Some(ClipAudioMode::Mix),
            audio_gain_db: Some(-6.0),
        };

        let base = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 216,
            shots: vec![
                make_shot("shot-1", 192, p1.clone()),
                make_shot("shot-2", 144, p2.clone()),
            ],
            clips: vec![slice_1a.clone(), slice_1b.clone(), cutaway_2.clone()],
            edit_sources: Vec::new(),
            audio_tracks: Vec::new(),
            continuity: None,
        };
        project
            .folder
            .edit(|written| {
                written
                    .get_mut("Film")?
                    .set(VIDEO_TIMELINE, serde_json::to_value(&base).unwrap());
                Ok(())
            })
            .unwrap();

        // (a) `replace_plan` keeping Shot 1 and Shot 2 and adding Shot 3 WITHOUT specifying `clips`
        //     must preserve BOTH slices of Shot 1 and the V2 cutaway in their exact tracks,
        //     positions, trims, audio_mode, and audio_gain_db, and append Shot 3 on V1 after `216`.
        let add_s3_ops = json!([{
            "op": "replace_plan",
            "shots": [
                { "id": "shot-1", "duration_s": 8.0, "prompt": p1 },
                { "id": "shot-2", "duration_s": 6.0, "prompt": p2 },
                { "id": "shot-3", "duration_s": 6.0, "prompt": p3 }
            ]
        }]);
        let m_preserve = ScriptedDirector::new([
            edits("c1", "Append rooftop finale shot", add_s3_ops),
            DirectorModelReply {
                answer_text: "Added shot-3 after your existing edit.".to_owned(),
                ..Default::default()
            },
        ]);
        let reply = director_chat::run_director_turn(
            &api,
            &project,
            "Film",
            "Add a rooftop exit shot at the end",
            &[],
            &m_preserve,
        )
        .await
        .unwrap();
        assert!(reply.timeline_committed);
        assert!(
            m_preserve.raw_requests().is_empty(),
            "adding a shot while preserving all existing clips must not trigger destructive takes"
        );

        let after_add = plan_of(&project).unwrap();
        assert_eq!(after_add.clips.len(), 4, "clips: {:?}", after_add.clips);
        assert_eq!(after_add.clips[0], slice_1a);
        assert_eq!(after_add.clips[1], slice_1b);
        assert_eq!(after_add.clips[2], cutaway_2);
        assert_eq!(
            after_add.clips[3],
            Clip {
                id: "clip-shot-3".into(),
                shot_id: "shot-3".into(),
                track: VideoTrack::V1,
                at: 216,
                start: 0,
                end: 144,
                audio_mode: None,
                audio_gain_db: None,
            }
        );

        // (b) Shortening Shot 1 from 8.0s (192f) to 6.0s (144f) without specifying `clips` clamps
        //     ONLY `slice-1b`'s `end` to `144` while leaving `slice-1a` and `cutaway-2` intact.
        let snap = project.folder.node_snapshot().unwrap();
        let ctx = timeline_edit::ProjectContext::from_snapshot_for_box(
            &project.folder,
            &snap.written,
            &snap.lock,
            Some("Film"),
        );
        let shorten_s1 = json!({
            "summary": "Shorten shot-1 to 6s",
            "ops": [{
                "op": "replace_plan",
                "shots": [
                    { "id": "shot-1", "duration_s": 6.0, "prompt": p1 },
                    { "id": "shot-2", "duration_s": 6.0, "prompt": p2 },
                    { "id": "shot-3", "duration_s": 6.0, "prompt": p3 }
                ]
            }]
        })
        .to_string();
        let shortened =
            timeline_edit::parse_apply_and_validate(&shorten_s1, Some(&after_add), &ctx)
                .expect("shortening shot-1 without clips should clamp out_frame cleanly");
        assert_eq!(shortened.timeline.clips[0], slice_1a);
        assert_eq!(
            shortened.timeline.clips[1],
            Clip { end: 144, ..slice_1b.clone() }
        );
        assert_eq!(shortened.timeline.clips[2], cutaway_2);

        // (c) Explicit `clips` that flattens the razor slices and removes the V2 cutaway MUST
        //     trigger `functions::timeline_takes` AND name the lost clips in `warnings`!
        let flatten_clips_ops = json!([{
            "op": "replace_plan",
            "shots": [
                { "id": "shot-1", "duration_s": 8.0, "prompt": p1 },
                { "id": "shot-2", "duration_s": 6.0, "prompt": p2 },
                { "id": "shot-3", "duration_s": 6.0, "prompt": p3 }
            ],
            "clips": [
                { "id": "clip-shot-1", "shot_id": "shot-1", "track": "V1", "at_s": 0.0 },
                { "id": "clip-shot-2", "shot_id": "shot-2", "track": "V1", "at_s": 8.0 },
                { "id": "clip-shot-3", "shot_id": "shot-3", "track": "V1", "at_s": 14.0 }
            ]
        }]);
        let parsed_flatten = timeline_edit::parse_args(
            &json!({ "summary": "Flatten timeline clips", "ops": flatten_clips_ops }).to_string(),
        )
        .unwrap();
        let takes = functions::timeline_takes(
            "Film",
            Some(&after_add),
            &parsed_flatten.ops,
            &BTreeSet::new(),
            &BTreeMap::new(),
            &Default::default(),
            &BTreeSet::new(),
        )
        .expect("explicitly replacing slices & V2 cutaway must trigger timeline_takes");
        assert!(takes.does.contains("slice-1a"), "got: {}", takes.does);
        assert!(takes.does.contains("slice-1b"), "got: {}", takes.does);
        assert!(takes.does.contains("cutaway-2"), "got: {}", takes.does);

        // Denied by `chat_asked` -> refused, keeping all slices and V2 cutaway intact!
        let m_deny = ScriptedDirector::with_raw_replies(
            [
                edits("c2", "Flatten timeline clips", flatten_clips_ops.clone()),
                DirectorModelReply {
                    answer_text: "Left your cuts intact.".to_owned(),
                    ..Default::default()
                },
            ],
            [Ok(json!({ "text": "{\"why\": \"They did not ask to drop their cuts.\", \"asked\": []}" }))],
        );
        let denied = director_chat::run_director_turn(
            &api,
            &project,
            "Film",
            "Just check the timing",
            &[],
            &m_deny,
        )
        .await
        .unwrap();
        assert!(!denied.timeline_committed);
        assert_eq!(m_deny.raw_requests().len(), 1);
        let asked_body = serde_json::to_string(&m_deny.raw_requests()[0]).unwrap();
        assert!(
            asked_body.contains("slice-1a")
                && asked_body.contains("slice-1b")
                && asked_body.contains("cutaway-2"),
            "chat_asked payload must name lost clips, got: {asked_body}"
        );
        assert_eq!(plan_of(&project).unwrap().clips, after_add.clips);

        // Approved by `chat_asked` -> commits AND `warnings` explicitly names the lost clips!
        let m_allow = ScriptedDirector::with_raw_replies(
            [
                edits("c3", "Flatten timeline clips", flatten_clips_ops),
                DirectorModelReply {
                    answer_text: "Flattened the clips onto V1.".to_owned(),
                    ..Default::default()
                },
            ],
            [Ok(json!({ "text": "{\"why\": \"They asked to flatten onto V1.\", \"asked\": [1]}" }))],
        );
        let allowed = director_chat::run_director_turn(
            &api,
            &project,
            "Film",
            "Flatten all cuts onto V1 sequentially",
            &[],
            &m_allow,
        )
        .await
        .unwrap();
        assert!(allowed.timeline_committed);
        let tool_reply = m_allow.requests()[1]
            .messages
            .iter()
            .rev()
            .find(|m| m["role"] == "tool")
            .unwrap()["text"]
            .as_str()
            .unwrap()
            .to_owned();
        let confirm: Value = serde_json::from_str(&tool_reply).unwrap();
        let warn_str = confirm["warnings"].to_string();
        assert!(
            warn_str.contains("slice-1a")
                && warn_str.contains("slice-1b")
                && warn_str.contains("cutaway-2"),
            "warnings must name lost slices and V2 cutaway, got: {warn_str}"
        );

        // (d) Explicit `clips` that keeps every existing clip identically and only adds a new one
        //     must NOT trigger `timeline_takes` or clip warnings.
        let keep_all_clips = timeline_edit::parse_args(
            &json!({
                "summary": "Keep all clips explicitly",
                "ops": [{
                    "op": "replace_plan",
                    "shots": [
                        { "id": "shot-1", "duration_s": 8.0, "prompt": p1 },
                        { "id": "shot-2", "duration_s": 6.0, "prompt": p2 },
                        { "id": "shot-3", "duration_s": 6.0, "prompt": p3 }
                    ],
                    "clips": [
                        { "id": "slice-1a", "shot_id": "shot-1", "track": "V1", "at_s": 0.0, "in_s": 0.0, "out_s": 4.0, "audio_mode": "use_shot" },
                        { "id": "slice-1b", "shot_id": "shot-1", "track": "V1", "at_s": 5.0, "in_s": 4.0, "out_s": 8.0, "audio_mode": "mute", "audio_gain_db": -3.0 },
                        { "id": "cutaway-2", "shot_id": "shot-2", "track": "V2", "at_s": 2.0, "in_s": 1.0, "out_s": 5.0, "audio_mode": "mix", "audio_gain_db": -6.0 },
                        { "id": "clip-shot-3", "shot_id": "shot-3", "track": "V1", "at_s": 9.0 }
                    ]
                }]
            })
            .to_string(),
        )
        .unwrap();
        assert!(
            functions::timeline_takes(
                "Film",
                Some(&base),
                &keep_all_clips.ops,
                &BTreeSet::new(),
                &BTreeMap::new(),
                &Default::default(),
                &BTreeSet::new(),
            )
            .is_none(),
            "preserving every existing clip identically in explicit `clips` must not trigger timeline_takes"
        );
        let applied_keep = timeline_edit::apply_and_validate(&keep_all_clips, Some(&base), &ctx)
            .expect("explicit clips preserving all cuts should validate cleanly");
        assert!(
            applied_keep.warnings.is_empty(),
            "no clip-loss warnings expected when all existing clips are kept, got: {:?}",
            applied_keep.warnings
        );

        api.down().await.unwrap();
    });
}
