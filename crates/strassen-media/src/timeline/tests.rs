//! Targeted invariant tests for `video_timeline` v2 schema, v1 -> v2 upgrade,
//! DAG topological wave sorting, 5-tier cycle breaking, H3 pickup rounding-down math,
//! and double-audio suppression (`cl-1845` §6.1).
use serde_json::json;

use super::*;

fn sha(ch: char) -> String {
    format!("sha256:{}", ch.to_string().repeat(64))
}

fn fps24() -> Rate {
    Rate { num: 24, den: 1 }
}

fn shot(id: &str, frames: u32, prompt: &str) -> Shot {
    Shot {
        id: id.into(),
        label: None,
        color: None,
        frames,
        prompt: prompt.into(),
        continue_from: None,
        refs: vec![],
        keyframes: vec![],
        edit_mode: None,
        hear_source_audio: None,
        generate_audio: None,
        seed: None,
        quality: None,
        turbo: None,
        take: None,
        take_history: vec![],
        prompt_edited_by: None,
        synced_ledger_rev: 0,
        approved_take_id: None,
    }
}

fn clip(id: &str, shot_id: &str, track: VideoTrack, at: u32, start: u32, end: u32) -> Clip {
    Clip {
        id: id.into(),
        shot_id: shot_id.into(),
        track,
        at,
        start,
        end,
        audio_mode: None,
        audio_gain_db: None,
    }
}

#[test]
fn v1_to_v2_upgrade_covers_source_multi_span_segments_and_long_splits() {
    let v1 = json!({
        "version": 1,
        "fps": { "num": 24, "den": 1 },
        "frames": 720,
        "source": { "at": 0, "in": 0, "out": 240, "sha256": sha('a') },
        "generate": [
            { "id": "edit_1", "start": 120, "end": 240, "cut": true, "prompt": "Fog" },
            { "id": "gen_1", "start": 240, "end": 480, "cut": true, "prompt": "Walk" },
            { "id": "gen_2", "start": 480, "end": 720, "cut": false, "prompt": "Continue" }
        ]
    });
    let v2 = Timeline::from_value(&v1).expect("v1 upgrades cleanly");
    assert_eq!(v2.version, TIMELINE_V2);
    assert_eq!(v2.edit_sources.len(), 1);
    assert_eq!(v2.shots.len(), 3);
    assert_eq!(v2.shots[0].edit_mode, Some(ShotEditMode::VfxEdit));
    assert_eq!(v2.shots[1].continue_from, None);
    assert_eq!(
        v2.shots[2].continue_from,
        Some(ContinueFrom {
            shot_id: "gen_1".into(),
            carried_frames: 22,
            out_frame: None
        })
    );
    v2.validate().expect("upgraded v2 is valid");

    // Legacy >362-frame undivided v1 span splits cleanly along H3 cadence.
    let v1_long = json!({
        "version": 1,
        "fps": { "num": 24, "den": 1 },
        "frames": 1440,
        "generate": [
            { "id": "long", "start": 0, "end": 1440, "cut": true, "prompt": "A minute walk" }
        ]
    });
    let v2_long = Timeline::from_value(&v1_long).expect("long v1 upgrades");
    assert_eq!(v2_long.shots.len(), 5);
    assert!(v2_long.shots.iter().all(|s| s.frames <= MAX_SHOT_FRAMES_H3));
    assert_eq!(v2_long.shots[0].continue_from, None);
    for i in 1..5 {
        assert_eq!(
            v2_long.shots[i].continue_from.as_ref().map(|c| c.shot_id.as_str()),
            Some(v2_long.shots[i - 1].id.as_str())
        );
    }
    v2_long.validate().expect("split long v1 validates as v2");

    // Legacy >362-frame v1 span over `source` chunks into <=362-frame edit shots cleanly.
    let v1_long_edit = json!({
        "version": 1,
        "fps": { "num": 24, "den": 1 },
        "frames": 720,
        "source": { "at": 0, "in": 0, "out": 720, "sha256": sha('b') },
        "generate": [
            { "id": "edit_long", "start": 0, "end": 720, "cut": true, "prompt": "Replace outfit" }
        ]
    });
    let v2_long_edit = Timeline::from_value(&v1_long_edit).expect("long edit v1 upgrades");
    assert_eq!(v2_long_edit.shots.len(), 2);
    assert_eq!(
        v2_long_edit.shots.iter().map(|s| s.frames).collect::<Vec<_>>(),
        vec![362, 358]
    );
    assert!(v2_long_edit.shots.iter().all(|s| s.edit_mode == Some(ShotEditMode::VfxEdit)));
    assert!(v2_long_edit.shots.iter().all(|s| s.continue_from.is_none()));
    v2_long_edit.validate().expect("chunked long edit v1 validates as v2");

    // Malformed v1 draft (overlapping spans) is still refused.
    let bad = json!({
        "version": 1,
        "fps": { "num": 24, "den": 1 },
        "frames": 240,
        "generate": [
            { "id": "a", "start": 0, "end": 140, "cut": true, "prompt": "A" },
            { "id": "b", "start": 100, "end": 240, "cut": true, "prompt": "B" }
        ]
    });
    assert!(Timeline::from_value(&bad).is_err());
}

#[test]
fn validation_catches_all_structural_invariants_with_exact_codes() {
    let mut tl = Timeline {
        version: 2,
        fps: fps24(),
        frames: 600,
        shots: vec![
            shot("s1", 363, "too long"),
            Shot {
                continue_from: Some(ContinueFrom {
                    shot_id: "s1".into(),
                    carried_frames: 24, // invalid carried_frames
                    out_frame: None,
                }),
                keyframes: (0..17)
                    .map(|i| ShotKeyframe {
                        image: sha('b'),
                        at_s: f64::from(i) / 24.0,
                    })
                    .collect(),
                ..shot("s2", 120, "bad")
            },
            Shot {
                keyframes: vec![
                    ShotKeyframe { image: sha('c'), at_s: 1.0 },
                    ShotKeyframe { image: sha('d'), at_s: 1.01 }, // quantizes to same frame 24
                ],
                ..shot("s3", 120, "dup kf and bare <s1>")
            },
        ],
        clips: vec![
            clip("c1", "s2", VideoTrack::V1, 0, 0, 120),
            clip("c2", "s3", VideoTrack::V1, 60, 0, 120), // overlaps V1 and crosses edit source
        ],
        edit_sources: vec![EditSourceClip {
            id: "es1".into(),
            at: 100,
            start: 0,
            end: 200,
            take_id: None,
            sha256: sha('e'),
            source_mention: None,
            retain_audio: true,
        }],
        audio_tracks: vec![],
        continuity: None,
    };

    let codes: Vec<&str> = tl.validate_detailed().iter().map(|i| i.code).collect();
    assert!(codes.contains(&"shot_frames_out_of_range"), "{codes:?}");
    assert!(codes.contains(&"invalid_carried_frames"), "{codes:?}");
    assert!(codes.contains(&"too_many_keyframes"), "{codes:?}");
    assert!(codes.contains(&"duplicate_keyframe_frame"), "{codes:?}");
    assert!(codes.contains(&"overlapping_clips"), "{codes:?}");
    assert!(codes.contains(&"clip_crosses_edit_source"), "{codes:?}");
    assert!(codes.contains(&"shot_ref_needs_frame_selector"), "{codes:?}");

    // Continued shot exceeding `362 - carried_frames` (340 for 22 carried).
    tl.shots = vec![
        shot("a", 240, "A"),
        Shot {
            continue_from: Some(ContinueFrom {
                shot_id: "a".into(),
                carried_frames: 22,
                out_frame: None,
            }),
            ..shot("b", 341, "B")
        },
    ];
    tl.clips.clear();
    tl.edit_sources.clear();
    let issues = tl.validate_detailed();
    assert!(
        issues.iter().any(|i| i.code == "continued_shot_too_long"),
        "{issues:?}"
    );
}

#[test]
fn dag_topological_wave_sort_renders_forward_referenced_master_before_opening_closeup() {
    let mut cu_open = shot(
        "cu_open",
        120,
        "Close-up matching lighting of <master:2.0s>",
    );
    cu_open.refs.push(ShotRef::ShotFrame {
        shot_id: "master".into(),
        selector: FrameSelector::Seconds { at_s: 2.0 },
        label: Some("Room lighting".into()),
        subject: None,
    });
    cu_open.keyframes.push(ShotKeyframe {
        image: "<master:last>".into(),
        at_s: 4.95,
    });

    let master = shot("master", 360, "Wide diner establishing shot");

    let mut broll_rain = shot("broll_rain", 120, "Neon reflections on wet asphalt");
    broll_rain.refs.push(ShotRef::ShotFrame {
        shot_id: "master".into(),
        selector: FrameSelector::Frame { frame: 24 },
        label: None,
        subject: None,
    });

    let tl = Timeline {
        version: 2,
        fps: fps24(),
        frames: 600,
        shots: vec![cu_open, master, broll_rain],
        clips: vec![
            clip("c1", "cu_open", VideoTrack::V1, 0, 0, 120),
            clip("c2", "master", VideoTrack::V1, 120, 0, 240),
            clip("c3", "master", VideoTrack::V1, 360, 240, 360),
            clip("c4", "broll_rain", VideoTrack::V2, 240, 0, 120),
        ],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };

    tl.validate().expect("forward-ref DAG is valid");
    let sched = tl.schedule().expect("schedule succeeds");
    assert_eq!(
        sched.waves,
        vec![
            vec!["master".to_owned()],
            vec!["cu_open".to_owned(), "broll_rain".to_owned()],
        ]
    );
    assert_eq!(sched.order, vec!["master", "cu_open", "broll_rain"]);
    assert_eq!(
        tl.downstream_closure("master"),
        BTreeSet::from(["master".into(), "cu_open".into(), "broll_rain".into()])
    );
    assert_eq!(
        tl.downstream_closure("cu_open"),
        BTreeSet::from(["cu_open".into()])
    );
}

#[test]
fn cycle_detection_and_all_five_tiers_of_deterministic_cycle_breaking() {
    // Self-loop
    let mut self_loop = Timeline {
        version: 2,
        fps: fps24(),
        frames: 120,
        shots: vec![shot("s1", 120, "Look at <s1:last>")],
        clips: vec![clip("c1", "s1", VideoTrack::V1, 0, 0, 120)],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };
    let err = self_loop.schedule().unwrap_err();
    assert_eq!(err.cycle_shots, vec!["s1", "s1"]);
    assert_eq!(err.participating_edges.len(), 1);
    let broken = self_loop.break_cycles(None);
    assert_eq!(broken.len(), 1);
    assert!(self_loop.schedule().is_ok());

    // Tier 1: severed continue_motion seam (shots separated after drag-reorder) beats intact KeyframeRef.
    let mut tier1 = Timeline {
        version: 2,
        fps: fps24(),
        frames: 360,
        shots: vec![
            Shot {
                keyframes: vec![ShotKeyframe {
                    image: "<s2:last>".into(),
                    at_s: 0.0,
                }],
                ..shot("s1", 120, "Shot 1")
            },
            Shot {
                continue_from: Some(ContinueFrom {
                    shot_id: "s1".into(),
                    carried_frames: 22,
                    out_frame: None,
                }),
                ..shot("s2", 120, "Shot 2")
            },
            shot("s3", 120, "Spacer"),
        ],
        // s1 at [0..120), s3 at [120..240), s2 at [240..360) -> s1 -> s2 is NO LONGER adjoining!
        clips: vec![
            clip("c1", "s1", VideoTrack::V1, 0, 0, 120),
            clip("c3", "s3", VideoTrack::V1, 120, 0, 120),
            clip("c2", "s2", VideoTrack::V1, 240, 0, 120),
        ],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };
    let b1 = tier1.break_cycles(None);
    assert_eq!(b1.len(), 1);
    assert_eq!((b1[0].from_shot.as_str(), b1[0].to_shot.as_str()), ("s1", "s2"));
    assert!(tier1.shot("s2").unwrap().continue_from.is_none());
    assert_eq!(tier1.shot("s1").unwrap().keyframes.len(), 1);
    assert!(tier1.schedule().is_ok());

    // Tier 2: newly introduced edge vs `prior` breaks before pre-existing intact continue_motion.
    let prior = Timeline {
        version: 2,
        fps: fps24(),
        frames: 240,
        shots: vec![
            shot("s1", 120, "Shot 1"),
            Shot {
                continue_from: Some(ContinueFrom {
                    shot_id: "s1".into(),
                    carried_frames: 22,
                    out_frame: None,
                }),
                ..shot("s2", 120, "Shot 2")
            },
        ],
        clips: vec![
            clip("c1", "s1", VideoTrack::V1, 0, 0, 120),
            clip("c2", "s2", VideoTrack::V1, 120, 0, 120),
        ],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };
    let mut tier2 = prior.clone();
    // User just pinned `<s2:last>` as a keyframe on `s1`, closing `s1 -> s2 -> s1`.
    tier2.shots[0].keyframes.push(ShotKeyframe {
        image: "<s2:last>".into(),
        at_s: 0.0,
    });
    let b2 = tier2.break_cycles(Some(&prior));
    assert_eq!(b2.len(), 1);
    assert_eq!((b2[0].from_shot.as_str(), b2[0].to_shot.as_str()), ("s2", "s1"));
    assert!(tier2.shot("s2").unwrap().continue_from.is_some());
    assert!(tier2.shot("s1").unwrap().keyframes.is_empty());

    // Tier 3: without `prior`, intact ContinueMotion beats KeyframeRef (converts to hard cut).
    let mut tier3 = prior.clone();
    tier3.shots[0].keyframes.push(ShotKeyframe {
        image: "<s2:last>".into(),
        at_s: 0.0,
    });
    let b3 = tier3.break_cycles(None);
    assert_eq!(b3.len(), 1);
    assert_eq!((b3[0].from_shot.as_str(), b3[0].to_shot.as_str()), ("s1", "s2"));
    assert!(tier3.shot("s2").unwrap().continue_from.is_none());
    assert_eq!(tier3.shot("s1").unwrap().keyframes.len(), 1);

    // Tier 4: TrayRef beats PromptRef beats KeyframeRef.
    let mut tier4 = Timeline {
        version: 2,
        fps: fps24(),
        frames: 360,
        shots: vec![
            Shot {
                keyframes: vec![ShotKeyframe {
                    image: "<s3:last>".into(),
                    at_s: 0.0,
                }],
                ..shot("s1", 120, "Shot 1")
            },
            Shot {
                refs: vec![ShotRef::ShotFrame {
                    shot_id: "s1".into(),
                    selector: FrameSelector::Last,
                    label: None,
                    subject: None,
                }],
                ..shot("s2", 120, "Shot 2")
            },
            shot("s3", 120, "Shot 3 referencing <s2:last>"),
        ],
        clips: vec![
            clip("c1", "s1", VideoTrack::V1, 0, 0, 120),
            clip("c2", "s2", VideoTrack::V1, 120, 0, 120),
            clip("c3", "s3", VideoTrack::V1, 240, 0, 120),
        ],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };
    let b4 = tier4.break_cycles(None);
    assert_eq!(b4.len(), 1);
    assert_eq!((b4[0].from_shot.as_str(), b4[0].to_shot.as_str()), ("s1", "s2"));
    assert!(tier4.shot("s2").unwrap().refs.is_empty());

    // Tier 5: equal-strength PromptRef cycle breaks latest editorial target (`s2` at 120 > `s1` at 0).
    let mut tier5 = Timeline {
        version: 2,
        fps: fps24(),
        frames: 240,
        shots: vec![
            shot("s1", 120, "Look at <s2:last>"),
            shot("s2", 120, "Look at <s1:last>"),
        ],
        clips: vec![
            clip("c1", "s1", VideoTrack::V1, 0, 0, 120),
            clip("c2", "s2", VideoTrack::V1, 120, 0, 120),
        ],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };
    let b5 = tier5.break_cycles(None);
    assert_eq!(b5.len(), 1);
    assert_eq!((b5[0].from_shot.as_str(), b5[0].to_shot.as_str()), ("s1", "s2"));
    assert!(tier5.schedule().is_ok());
}

#[test]
fn h3_frame_plan_guards_short_shots_and_pickup_rounding_down_across_every_frame_count() {
    // Mirrors `crates/models/minimax-h3/src/plugin_video_req.rs:1178` (`pickup_sample_frames`).
    let pickup_sample_frames = |duration_s: f64, carry: u32| -> u32 {
        let chunks = (duration_s * 24.0 / 17.0).round() as u32;
        let most = (362 - carry) / 17;
        carry + chunks.min(most) * 17
    };

    // Standalone: every `F in 1..=362` produces `wire_duration_s >= 0.5 && <= 15.0` and aligns >= F.
    for f in 1..=362 {
        let plan = ShotFramePlan::for_standalone(f, &H3_DEFAULT_GOES).unwrap();
        let dur_s = plan.wire_duration_s(24).unwrap();
        assert!((dur_s.round() as u32) >= 1 && (dur_s.round() as u32) <= 15, "F={f} dur={dur_s}");
        let raw_frames = (dur_s * 24.0).round() as u32;
        let h3_aligned = H3_DEFAULT_GOES.grid.align_clamped(raw_frames);
        assert_eq!(h3_aligned, plan.total_model_frames, "F={f}");
        assert!(h3_aligned >= f, "F={f} aligned={h3_aligned}");
    }

    // Continued: every `C in {22, 39, 56}` and `F in 1..=(362 - C)` never rounds down!
    // Specifically verify the notorious `F = 240` (10.0s -> 14*17 = 238 < 240 bug) produces 255 new frames!
    let p240 = ShotFramePlan::for_continued(240, 22, &H3_DEFAULT_GOES).unwrap();
    assert_eq!(p240.new_model_frames, 255);
    assert_eq!(p240.total_model_frames, 277);
    assert!((p240.wire_duration_s(24).unwrap() - 255.0 / 24.0).abs() < 1e-9);

    for carry in VALID_CARRIED_FRAMES {
        for f in 1..=(362 - carry) {
            let plan = ShotFramePlan::for_continued(f, carry, &H3_DEFAULT_GOES).unwrap();
            let dur_s = plan.wire_duration_s(24).unwrap();
            assert!(
                (5.0..=15.0).contains(&dur_s),
                "carry={carry} F={f} dur_s={dur_s} must satisfy GenerateInput 5.0..=15.0"
            );
            let sampled = pickup_sample_frames(dur_s, carry);
            assert_eq!(sampled, plan.total_model_frames, "carry={carry} F={f}");
            let new_frames = sampled - carry;
            assert_eq!(new_frames, plan.new_model_frames, "carry={carry} F={f}");
            assert!(
                new_frames >= f && new_frames >= 119 && sampled >= 124 && sampled <= 362,
                "carry={carry} F={f} sampled={sampled} new={new_frames}"
            );
        }
    }
}

#[test]
fn duplicate_shot_ids_and_edit_shot_constraints_are_validated_without_panicking() {
    // Exact duplicate shot IDs must report `duplicate_shot_id` cleanly without panicking in `schedule()`.
    let exact_dup = Timeline {
        version: 2,
        fps: fps24(),
        frames: 240,
        shots: vec![shot("s1", 120, "First"), shot("s1", 120, "Duplicate")],
        clips: vec![clip("c1", "s1", VideoTrack::V1, 0, 0, 120)],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };
    let exact_codes: Vec<&str> = exact_dup.validate_detailed().iter().map(|i| i.code).collect();
    assert!(exact_codes.contains(&"duplicate_shot_id"), "{exact_codes:?}");
    let _ = exact_dup.schedule();

    // Case / separator-colliding shot IDs must also report `duplicate_shot_id` cleanly without panicking.
    let case_dup = Timeline {
        version: 2,
        fps: fps24(),
        frames: 240,
        shots: vec![
            shot("Hero_Shot", 120, "First"),
            Shot {
                continue_from: Some(ContinueFrom {
                    shot_id: "Hero_Shot".into(),
                    carried_frames: 22,
                    out_frame: None,
                }),
                ..shot("hero-shot", 120, "Colliding")
            },
        ],
        clips: vec![clip("c1", "Hero_Shot", VideoTrack::V1, 0, 0, 120)],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };
    let case_codes: Vec<&str> = case_dup.validate_detailed().iter().map(|i| i.code).collect();
    assert!(case_codes.contains(&"duplicate_shot_id"), "{case_codes:?}");
    let _ = case_dup.schedule();

    // Edit shot with keyframes and sliced V1 clip `[10, 110)` on a 120-frame edit shot must both be rejected.
    let bad_edit = Timeline {
        version: 2,
        fps: fps24(),
        frames: 240,
        shots: vec![Shot {
            edit_mode: Some(ShotEditMode::VfxEdit),
            keyframes: vec![ShotKeyframe {
                image: sha('a'),
                at_s: 1.0,
            }],
            ..shot("ed1", 120, "Swap jacket")
        }],
        clips: vec![clip("c1", "ed1", VideoTrack::V1, 0, 10, 110)],
        edit_sources: vec![EditSourceClip {
            id: "es1".into(),
            at: 0,
            start: 0,
            end: 240,
            take_id: None,
            sha256: sha('e'),
            source_mention: None,
            retain_audio: true,
        }],
        audio_tracks: vec![],
        continuity: None,
    };
    let edit_codes: Vec<&str> = bad_edit.validate_detailed().iter().map(|i| i.code).collect();
    assert!(
        edit_codes.contains(&"edit_shot_cannot_use_keyframes"),
        "{edit_codes:?}"
    );
    assert!(
        edit_codes.contains(&"edit_shot_clip_not_full_shot"),
        "{edit_codes:?}"
    );
}

#[test]
fn assembly_plan_suppresses_double_audio_only_when_unmuted_audio_track_overlaps_copy_through_shot() {
    let mut s_copy = shot("s_copy", 120, "Lipsync copy-through");
    s_copy.hear_source_audio = Some(true);
    s_copy.generate_audio = Some(false);

    let mut s_gen = shot("s_gen", 120, "Generates own voice over music");
    s_gen.hear_source_audio = Some(true);
    s_gen.generate_audio = Some(true);

    let tl = Timeline {
        version: 2,
        fps: fps24(),
        frames: 240,
        shots: vec![s_copy, s_gen],
        clips: vec![
            clip("c1", "s_copy", VideoTrack::V1, 0, 0, 120),
            clip("c2", "s_gen", VideoTrack::V1, 120, 0, 120),
        ],
        edit_sources: vec![],
        audio_tracks: vec![AudioTrackClip {
            id: "song".into(),
            lane: 0,
            at: 0,
            start_s: 0.0,
            end_s: 10.0,
            take_id: None,
            sha256: sha('f'),
            source_mention: Some("<Song>".into()),
            feed_to_model: true,
            gain_db: 0.0,
            muted: false,
        }],
        continuity: None,
    };
    let plan = tl.compile_assembly(&H3_DEFAULT_GOES).unwrap();
    // [0..120) suppressed to Silence because s_copy has hear_source_audio=true && generate_audio=false.
    // [120..240) kept as Shot("s_gen") because generate_audio=true.
    assert_eq!(plan.bed_audio.len(), 2);
    assert_eq!(plan.bed_audio[0].source, AudioPieceSource::Silence);
    assert_eq!(plan.bed_audio[0].len(), 120);
    assert_eq!(
        plan.bed_audio[1].source,
        AudioPieceSource::Shot { shot_id: "s_gen".into() }
    );
    assert_eq!(plan.audio_lanes.len(), 1);

    // When AudioTrackClip is muted (guide/click track), do NOT suppress shot audio.
    let mut tl_muted = tl;
    tl_muted.audio_tracks[0].muted = true;
    let plan_muted = tl_muted.compile_assembly(&H3_DEFAULT_GOES).unwrap();
    assert_eq!(
        plan_muted.bed_audio[0].source,
        AudioPieceSource::Shot { shot_id: "s_copy".into() }
    );
    assert!(plan_muted.audio_lanes.is_empty());
}

#[test]
fn assembly_plan_double_audio_suppression_matches_h3_generate_and_edit_defaults() {
    // 1. Generate shot with default `hear_source_audio: None` (auto-enabled by `prepare_shot_inputs`)
    //    and `generate_audio: Some(false)` MUST be suppressed under an unmuted `feed_to_model` track.
    let mut gen_default_hear_copy = shot("gen_copy", 120, "Lipsync with default hear_source_audio");
    gen_default_hear_copy.hear_source_audio = None;
    gen_default_hear_copy.generate_audio = Some(false);

    // 2. Generate shot with explicit `hear_source_audio: Some(false)` + `generate_audio: Some(false)`
    //    opted out of hearing source audio -> NOT suppressed.
    let mut gen_opt_out_hear = shot("gen_no_hear", 120, "Explicitly ignores audio track");
    gen_opt_out_hear.hear_source_audio = Some(false);
    gen_opt_out_hear.generate_audio = Some(false);

    // 3. Generate shot with defaults (`hear_source_audio: None`, `generate_audio: None` -> true)
    //    synthesizes its own audio -> NOT suppressed.
    let gen_defaults = shot("gen_default", 120, "Default generate shot");

    // 4. Edit shot over `retain_audio: false` source with defaults (`hear_source_audio: None`,
    //    `generate_audio: None` -> EditInput defaults to `hear_source_audio=true, generate_audio=false`)
    //    copies the sliced audio track verbatim -> MUST be suppressed.
    let mut edit_defaults = shot("edit_default", 120, "Default edit shot over silent plate");
    edit_defaults.edit_mode = Some(ShotEditMode::VfxEdit);

    // 5. Edit shot over `retain_audio: false` source with `generate_audio: Some(true)`
    //    synthesizes new audio -> NOT suppressed.
    let mut edit_gen_audio = shot("edit_gen", 120, "Edit shot synthesizing new audio");
    edit_gen_audio.edit_mode = Some(ShotEditMode::VfxEdit);
    edit_gen_audio.generate_audio = Some(true);

    // 6. Edit shot over `retain_audio: false` source with `hear_source_audio: Some(false)`
    //    opted out of hearing source audio -> NOT suppressed.
    let mut edit_opt_out_hear = shot("edit_no_hear", 120, "Edit shot opting out of source audio");
    edit_opt_out_hear.edit_mode = Some(ShotEditMode::VfxEdit);
    edit_opt_out_hear.hear_source_audio = Some(false);

    let tl = Timeline {
        version: 2,
        fps: fps24(),
        frames: 720,
        shots: vec![
            gen_default_hear_copy,
            gen_opt_out_hear,
            gen_defaults,
            edit_defaults,
            edit_gen_audio,
            edit_opt_out_hear,
        ],
        clips: vec![
            clip("c1", "gen_copy", VideoTrack::V1, 0, 0, 120),
            clip("c2", "gen_no_hear", VideoTrack::V1, 120, 0, 120),
            clip("c3", "gen_default", VideoTrack::V1, 240, 0, 120),
            clip("c4", "edit_default", VideoTrack::V1, 360, 0, 120),
            clip("c5", "edit_gen", VideoTrack::V1, 480, 0, 120),
            clip("c6", "edit_no_hear", VideoTrack::V1, 600, 0, 120),
        ],
        edit_sources: vec![EditSourceClip {
            id: "es1".into(),
            at: 360,
            start: 0,
            end: 360,
            take_id: None,
            sha256: sha('e'),
            source_mention: None,
            retain_audio: false,
        }],
        audio_tracks: vec![AudioTrackClip {
            id: "song".into(),
            lane: 0,
            at: 0,
            start_s: 0.0,
            end_s: 30.0,
            take_id: None,
            sha256: sha('f'),
            source_mention: Some("<Song>".into()),
            feed_to_model: true,
            gain_db: 0.0,
            muted: false,
        }],
        continuity: None,
    };
    let plan = tl.compile_assembly(&H3_DEFAULT_GOES).unwrap();
    let sources: Vec<AudioPieceSource> = plan.bed_audio.iter().map(|p| p.source.clone()).collect();
    assert_eq!(
        sources,
        vec![
            AudioPieceSource::Silence,
            AudioPieceSource::Shot { shot_id: "gen_no_hear".into() },
            AudioPieceSource::Shot { shot_id: "gen_default".into() },
            AudioPieceSource::Silence,
            AudioPieceSource::Shot { shot_id: "edit_gen".into() },
            AudioPieceSource::Shot { shot_id: "edit_no_hear".into() },
        ]
    );

    // Muting the `feed_to_model` audio track disables suppression for both default-hear generate and default edit shots.
    let mut tl_muted = tl;
    tl_muted.audio_tracks[0].muted = true;
    let plan_muted = tl_muted.compile_assembly(&H3_DEFAULT_GOES).unwrap();
    let muted_sources: Vec<AudioPieceSource> =
        plan_muted.bed_audio.iter().map(|p| p.source.clone()).collect();
    assert_eq!(
        muted_sources,
        vec![
            AudioPieceSource::Shot { shot_id: "gen_copy".into() },
            AudioPieceSource::Shot { shot_id: "gen_no_hear".into() },
            AudioPieceSource::Shot { shot_id: "gen_default".into() },
            AudioPieceSource::Shot { shot_id: "edit_default".into() },
            AudioPieceSource::Shot { shot_id: "edit_gen".into() },
            AudioPieceSource::Shot { shot_id: "edit_no_hear".into() },
        ]
    );
}

#[test]
fn continuity_ledger_validation_non_clobber_merge_and_propagation() {
    let mut ledger = ContinuityLedger::default();
    assert_eq!(ledger.version, CONTINUITY_LEDGER_VERSION);

    // User sets initial setting, locks lighting + prop:red_lamp + manual_notes.
    let user_init = ContinuityPatch {
        setting_patch: Some(SettingPatch {
            location: Some("Warm brick coffee bar, rainy night".into()),
            lighting: Some("Warm tungsten pendant overhead; cool blue rain outside".into()),
            props_upsert: vec![PropState {
                id: "red_lamp".into(),
                name: "Red table lamp".into(),
                position: "left end of oak counter".into(),
                state: "lit upright".into(),
                last_updated_shot_id: Some("seg1".into()),
            }],
            lock_fields: vec!["lighting".into(), "prop:red_lamp".into()],
            ..Default::default()
        }),
        entity_upserts: vec![
            EntityState {
                id: "paul".into(),
                name: "Paul".into(),
                kind: EntityKind::Character,
                origin: EntityOrigin::UserReferenced { mention: "<Paul>".into() },
                appearance: "dark wool coat".into(),
                blocking: BlockingState {
                    position: "near doorway".into(),
                    screen_side: Some(ScreenSide::Right),
                    facing: "facing screen-left".into(),
                },
                last_seen_shot_id: Some("seg1".into()),
                best_anchor_key: None,
                user_locked: true,
            },
            EntityState {
                id: "bartender".into(),
                name: "Bartender".into(),
                kind: EntityKind::Character,
                origin: EntityOrigin::InventedInShot {
                    shot_id: "seg1".into(),
                    take_id: "tk_1".into(),
                },
                appearance: "olive canvas apron, short beard".into(),
                blocking: BlockingState {
                    position: "behind espresso counter".into(),
                    screen_side: Some(ScreenSide::Left),
                    facing: "facing screen-right".into(),
                },
                last_seen_shot_id: Some("seg1".into()),
                best_anchor_key: Some("bartender".into()),
                user_locked: false,
            },
        ],
        state_delta: Some(StateLogEntry {
            shot_id: "seg1".into(),
            take_id: "tk_1".into(),
            observed_at_ms: 1000,
            summary: "Establishing bar layout and bartender.".into(),
            deltas: vec!["Red lamp lit upright on left counter.".into()],
            visible_entities: vec!["paul".into(), "bartender".into()],
            ending_entities: vec!["paul".into()],
            setting_changed: false,
            source: EntrySource::UserEdited,
        }),
        manual_notes: Some("Keep rain streaks on rear glass door.".into()),
        ..Default::default()
    };
    let r1 = ledger.apply_patch(user_init, EntrySource::UserEdited);
    assert!(r1.changed);
    assert_eq!(r1.revision, 1);
    assert!(r1.skipped_locked_fields.is_empty());

    // AI attempts to overwrite user-locked lighting, prop:red_lamp, locked entity paul,
    // UserEdited state_log seg1, and manual_notes, while legitimately updating unlocked room_geometry,
    // bartender appearance, and appending seg2 state_log.
    let ai_patch = ContinuityPatch {
        setting_patch: Some(SettingPatch {
            room_geometry: Some("Counter left wall; oak tables center-right".into()),
            lighting: Some("Harsh neon daylight".into()),
            props_upsert: vec![PropState {
                id: "red_lamp".into(),
                name: "Red table lamp".into(),
                position: "floor".into(),
                state: "shattered".into(),
                last_updated_shot_id: Some("seg2".into()),
            }],
            ..Default::default()
        }),
        entity_upserts: vec![
            EntityState {
                id: "paul".into(),
                name: "Paul".into(),
                kind: EntityKind::Character,
                origin: EntityOrigin::Planned,
                appearance: "neon tracksuit".into(),
                blocking: BlockingState::default(),
                last_seen_shot_id: Some("seg2".into()),
                best_anchor_key: None,
                user_locked: false,
            },
            EntityState {
                id: "bartender".into(),
                name: "Bartender".into(),
                kind: EntityKind::Character,
                origin: EntityOrigin::InventedInShot {
                    shot_id: "seg1".into(),
                    take_id: "tk_1".into(),
                },
                appearance: "olive apron with espresso stain, short beard".into(),
                blocking: BlockingState {
                    position: "wiping bar".into(),
                    screen_side: Some(ScreenSide::Left),
                    facing: "facing center".into(),
                },
                last_seen_shot_id: Some("seg2".into()),
                best_anchor_key: Some("bartender".into()),
                user_locked: false,
            },
        ],
        state_delta: Some(StateLogEntry {
            shot_id: "seg1".into(),
            take_id: "tk_1b".into(),
            observed_at_ms: 2000,
            summary: "AI tried to replace user-edited seg1 log.".into(),
            deltas: vec![],
            visible_entities: vec![],
            ending_entities: vec![],
            setting_changed: false,
            source: EntrySource::VlmObserved,
        }),
        manual_notes: Some("AI overwrite attempt".into()),
        ..Default::default()
    };
    let r2 = ledger.apply_patch(ai_patch, EntrySource::VlmObserved);
    assert!(r2.changed);
    assert_eq!(r2.revision, 2);
    assert!(r2.skipped_locked_fields.contains(&"lighting".to_owned()));
    assert!(r2.skipped_locked_fields.contains(&"prop:red_lamp".to_owned()));
    assert!(r2.skipped_locked_fields.contains(&"entity:paul".to_owned()));
    assert!(r2.skipped_locked_fields.contains(&"state_log:seg1".to_owned()));
    assert!(r2.skipped_locked_fields.contains(&"manual_notes".to_owned()));
    // Locked values stay untouched; unlocked values updated cleanly.
    assert_eq!(ledger.setting.lighting, "Warm tungsten pendant overhead; cool blue rain outside");
    assert_eq!(ledger.setting.room_geometry, "Counter left wall; oak tables center-right");
    assert_eq!(ledger.manual_notes, "Keep rain streaks on rear glass door.");
    assert_eq!(ledger.entities[0].appearance, "dark wool coat");
    assert_eq!(ledger.entities[1].appearance, "olive apron with espresso stain, short beard");

    // Validate inside a full timeline, including downstream sync candidates & shot rename propagation.
    let mut seg0 = shot("seg0", 120, "Upstream intro");
    seg0.synced_ledger_rev = 0;
    let mut seg1 = shot("seg1", 120, "Master bar");
    seg1.continue_from = Some(ContinueFrom {
        shot_id: "seg0".into(),
        carried_frames: 22,
        out_frame: None,
    });
    let mut seg2 = shot("seg2", 120, "Close-up of action");
    seg2.continue_from = Some(ContinueFrom {
        shot_id: "seg1".into(),
        carried_frames: 22,
        out_frame: None,
    });
    seg2.prompt_edited_by = Some(AuthorKind::Ai);
    seg2.synced_ledger_rev = 1;
    let mut seg3 = shot("seg3", 120, "User hand-crafted finale");
    seg3.prompt_edited_by = Some(AuthorKind::User);
    seg3.synced_ledger_rev = 1;
    seg3.refs.push(ShotRef::ShotAnchor(ShotAnchor {
        key: "bartender".into(),
        from_shot: "seg1".into(),
        take_id: None,
        at: AnchorTime::Seconds { at_s: 3.5 },
        mode: AnchorMode::SubjectCutout { subject: "bartender".into() },
        role: AnchorRole::ReturnsSubject,
        description: "olive canvas apron, short beard".into(),
        resolved_sha256: None,
        resolved_from_video_sha256: None,
        added_by: AnchorAuthor::Qwen4,
    }));
    let mut seg_unrelated = shot("seg_unrelated", 120, "Unrelated cutaway");
    seg_unrelated.synced_ledger_rev = 0;

    let mut tl = Timeline {
        version: 2,
        fps: fps24(),
        frames: 600,
        shots: vec![seg0, seg1, seg2, seg3, seg_unrelated],
        clips: vec![
            clip("c0", "seg0", VideoTrack::V1, 0, 0, 120),
            clip("c1", "seg1", VideoTrack::V1, 120, 0, 120),
            clip("c2", "seg2", VideoTrack::V1, 240, 0, 120),
            clip("c3", "seg3", VideoTrack::V1, 360, 0, 120),
            clip("c4", "seg_unrelated", VideoTrack::V1, 480, 0, 120),
        ],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: Some(ledger),
    };
    tl.validate().expect("timeline with ContinuityLedger + ShotAnchor validates");

    // Round-trip JSON serde
    let raw = serde_json::to_value(&tl).expect("serialize timeline");
    let decoded = Timeline::from_value(&raw).expect("round-trip deserialize timeline");
    assert_eq!(decoded, tl);

    // Downstream sync candidates include ONLY DAG dependents of seg1 (excluding upstream seg0 and unrelated shots)
    // and distinguish AI-drafted vs user-edited shots.
    let candidates = tl.continuity.as_ref().unwrap().downstream_sync_candidates(&tl, "seg1");
    let cand_ids: Vec<&str> = candidates.iter().map(|c| c.shot_id.as_str()).collect();
    assert_eq!(cand_ids, vec!["seg2", "seg3"]);
    assert!(!candidates.iter().find(|c| c.shot_id == "seg2").unwrap().requires_user_review);
    assert!(candidates.iter().find(|c| c.shot_id == "seg3").unwrap().requires_user_review);

    // Shot rename propagates into ShotAnchor.from_shot AND ContinuityLedger entries.
    tl.rename_shot("seg1", "master_bar").expect("rename succeeds");
    assert!(matches!(
        &tl.shot("seg3").unwrap().refs[0],
        ShotRef::ShotAnchor(a) if a.from_shot == "master_bar"
    ));
    let cl = tl.continuity.as_ref().unwrap();
    assert_eq!(cl.state_log[0].shot_id, "master_bar");
    assert_eq!(cl.setting.props[0].last_updated_shot_id.as_deref(), Some("master_bar"));
    assert!(cl.prompt_context_summary(&["master_bar".into()]).contains("ContinuityLedger v1"));

    // Deleting a shot prunes its state_log and provenance entries so the timeline remains valid.
    tl.delete_shot("master_bar").expect("delete succeeds");
    tl.validate().expect("timeline remains valid after deleting shot with state_log");
    let cl_after = tl.continuity.as_ref().unwrap();
    assert!(cl_after.state_log.is_empty());
    assert_eq!(cl_after.setting.props[0].last_updated_shot_id, None);
    // `paul` was last seen in deleted `master_bar` -> pruned; `bartender` was last seen in surviving `seg2` -> kept.
    assert_eq!(cl_after.entities[0].last_seen_shot_id, None);
    assert_eq!(cl_after.entities[1].last_seen_shot_id.as_deref(), Some("seg2"));
}

#[test]
fn shot_anchor_validation_staleness_inline_cutout_dag_and_audio_diagnostics() {
    // Inline `#cutout:` parsing
    let p_sec = parse_inline_frame_mention("seg1:7.2s#cutout:bartender").unwrap();
    assert_eq!(p_sec.name, "seg1");
    assert_eq!(p_sec.selector, Some(FrameSelector::Seconds { at_s: 7.2 }));
    assert_eq!(p_sec.cutout_subject, Some("bartender"));
    assert!(!p_sec.auto_time);

    let p_auto = parse_inline_frame_mention("seg1:auto#cutout:bartender").unwrap();
    assert_eq!(p_auto.name, "seg1");
    assert_eq!(p_auto.selector, None);
    assert_eq!(p_auto.cutout_subject, Some("bartender"));
    assert!(p_auto.auto_time);

    // Staleness check
    let mut anchor = ShotAnchor {
        key: "bar_layout".into(),
        from_shot: "seg1".into(),
        take_id: None,
        at: AnchorTime::Last,
        mode: AnchorMode::Frame,
        role: AnchorRole::WorldState,
        description: "Coffee bar layout".into(),
        resolved_sha256: None,
        resolved_from_video_sha256: None,
        added_by: AnchorAuthor::User,
    };
    assert!(anchor.is_stale(&sha('1')));
    anchor.resolved_sha256 = Some(sha('a'));
    anchor.resolved_from_video_sha256 = Some(sha('1'));
    assert!(!anchor.is_stale(&sha('1')));
    assert!(anchor.is_stale(&sha('2')), "re-rendered upstream video invalidates cached anchor");

    // Validation refuses `Auto` time on `AnchorMode::Frame`, accepts `Auto` on `SubjectCutout`.
    let mut bad_frame_auto = anchor.clone();
    bad_frame_auto.at = AnchorTime::Auto { from_s: None, until_s: None };
    let mut tl = Timeline {
        version: 2,
        fps: fps24(),
        frames: 240,
        shots: vec![
            shot("seg1", 120, "Master"),
            Shot {
                refs: vec![ShotRef::ShotAnchor(bad_frame_auto)],
                ..shot("seg2", 120, "Dependent")
            },
        ],
        clips: vec![
            clip("c1", "seg1", VideoTrack::V1, 0, 0, 120),
            clip("c2", "seg2", VideoTrack::V1, 120, 0, 120),
        ],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };
    let codes: Vec<&str> = tl.validate_detailed().iter().map(|i| i.code).collect();
    assert!(codes.contains(&"auto_time_not_allowed_for_frame"), "{codes:?}");

    // Cycle via ShotAnchor is rejected & broken cleanly, and upstream_closure tracks ShotAnchor edges.
    tl.shots[1].refs = vec![ShotRef::ShotAnchor(anchor)];
    assert_eq!(tl.upstream_closure("seg2"), vec!["seg1".to_owned()]);
    tl.shots[0].refs.push(ShotRef::ShotAnchor(ShotAnchor {
        key: "loop_back".into(),
        from_shot: "seg2".into(),
        take_id: None,
        at: AnchorTime::Last,
        mode: AnchorMode::Frame,
        role: AnchorRole::WorldState,
        description: String::new(),
        resolved_sha256: None,
        resolved_from_video_sha256: None,
        added_by: AnchorAuthor::Qwen4,
    }));
    assert!(tl.schedule().is_err());
    let broken = tl.break_cycles(None);
    assert_eq!(broken.len(), 1);
    assert!(tl.schedule().is_ok());

    // Pure-Rust AudioDiagnostics detects silence, clipping, and speech energy spans.
    let sr = 16_000u32;
    let mut pcm = vec![0.0f32; sr as usize * 3];
    // 0..1s: silence; 1..2s: -12 dB sine wave (speech energy); 2..3s: clipped signal
    for i in sr as usize..sr as usize * 2 {
        pcm[i] = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin();
    }
    for s in pcm.iter_mut().take(sr as usize * 3).skip(sr as usize * 2) {
        *s = 1.0;
    }
    let diag = compute_audio_diagnostics_from_pcm(&pcm, &pcm, sr, 3.0);
    assert!(diag.has_audio);
    assert_eq!(diag.av_duration_delta_ms, 0);
    assert_eq!(diag.clipping_samples, sr as u64);
    assert!(!diag.silence_spans_s.is_empty());
    assert!(!diag.speech_energy_spans_s.is_empty());
}

#[test]
fn inline_auto_cutout_mention_validates_in_shot_ref_and_watch_crop_enforces_bounds() {
    let mut s2 = shot("seg2", 120, "Follow-up shot");
    s2.refs.push(ShotRef::Mention {
        mention: "<seg1:auto#cutout:bartender>".into(),
        label: None,
        role: None,
        voice_owner: None,
    });
    let tl = Timeline {
        version: 2,
        fps: fps24(),
        frames: 240,
        shots: vec![shot("seg1", 120, "Master"), s2],
        clips: vec![
            clip("c1", "seg1", VideoTrack::V1, 0, 0, 120),
            clip("c2", "seg2", VideoTrack::V1, 120, 0, 120),
        ],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: None,
    };
    tl.validate()
        .expect("<seg1:auto#cutout:bartender> in ShotRef::Mention must validate cleanly");
    let sched = tl.schedule().expect("acyclic schedule");
    assert_eq!(sched.waves, vec![vec!["seg1".to_owned()], vec!["seg2".to_owned()]]);

    // WatchFrameCrop enforces x + width <= 1000 and y + height <= 1000.
    assert!(WatchFrameCrop { x: 200, y: 100, width: 800, height: 900 }.validate().is_ok());
    assert!(WatchFrameCrop { x: 600, y: 0, width: 500, height: 200 }.validate().is_err());
    assert!(WatchFrameCrop { x: 0, y: 700, width: 200, height: 350 }.validate().is_err());
}

#[test]
fn legacy_v1_divided_timeline_with_in_picture_and_place_in_picture_deserializes() {
    let legacy_v1 = serde_json::json!({
        "version": 1,
        "fps": { "num": 24, "den": 1 },
        "frames": 480,
        "generate": [{
            "id": "span_1",
            "start": 0,
            "end": 480,
            "prompt": "Long shot across the rainy coffee bar.",
            "cut": true,
            "same": {
                "look": "35mm film grain",
                "people": ["bartender"],
                "place": "brick coffee bar",
                "light": "warm tungsten",
                "camera": "slow push-in",
                "sound": "rain and espresso steam",
                "music": ""
            },
            "segments": [
                {
                    "start": 0,
                    "end": 240,
                    "prompt": "Opening wide across the bar.",
                    "ends": "Bartender turns toward the counter.",
                    "in_picture": ["bartender"],
                    "place_in_picture": true
                },
                {
                    "start": 240,
                    "end": 480,
                    "prompt": "Bartender slides an espresso cup over.",
                    "ends": "Steam rises in close-up.",
                    "in_picture": ["bartender", "espresso cup"],
                    "place_in_picture": false
                }
            ]
        }]
    });
    let upgraded = Timeline::from_value(&legacy_v1)
        .expect("legacy v1 divided timeline with retired in_picture/place_in_picture must deserialize cleanly");
    assert_eq!(upgraded.version, TIMELINE_V2);
    assert_eq!(upgraded.shots.len(), 2);
    upgraded.validate().expect("upgraded legacy v1 timeline validates");

    // Direct `Segment` deserialization (used by `video_timeline::divided`) also succeeds.
    let segs: Vec<Segment> = serde_json::from_value(legacy_v1["generate"][0]["segments"].clone())
        .expect("Segment must ignore retired in_picture / place_in_picture fields");
    assert_eq!(segs.len(), 2);
    assert_eq!(segs[0].prompt, "Opening wide across the bar.");
    assert_eq!(segs[1].ends, "Steam rises in close-up.");
}
