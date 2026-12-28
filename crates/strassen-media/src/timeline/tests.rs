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
fn v1_to_v2_upgrade_preserves_all_same_and_divided_segment_fields() {
    let v1 = json!({
        "version": 1,
        "fps": { "num": 24, "den": 1 },
        "frames": 480,
        "generate": [
            {
                "id": "long_shot",
                "start": 0,
                "end": 480,
                "cut": true,
                "prompt": "Original rough summary",
                "same": {
                    "look": "35mm Kodak Portra film grain",
                    "people": [
                        "Maya: tall woman in a red trench coat",
                        "Koji: silver-haired violinist",
                        "stray cat: ginger tabby with notched ear"
                    ],
                    "place": "Rain-slicked Kyoto alleyway at dusk",
                    "light": "Warm sodium streetlamps reflecting off wet cobblestones",
                    "camera": "Handheld 50mm anamorphic tracking shot",
                    "sound": "Steady rain, distant tram bells, footsteps on stone",
                    "music": "Solo cello arpeggio in D minor"
                },
                "segments": [
                    {
                        "start": 0,
                        "end": 240,
                        "prompt": "Maya opens her umbrella and glances over her shoulder.",
                        "ends": "Maya pauses beneath the lantern archway.",
                        "in_picture": ["Maya"],
                        "place_in_picture": true
                    },
                    {
                        "start": 240,
                        "end": 480,
                        "prompt": "Koji steps out from the doorway holding a violin case.",
                        "ends": "Both stand face to face as rain pours down.",
                        "in_picture": ["Maya", "Koji"],
                        "place_in_picture": false
                    }
                ]
            }
        ]
    });

    let v2 = Timeline::from_value(&v1).expect("v1 divided shot upgrades losslessly");
    assert_eq!(v2.version, TIMELINE_V2);
    assert_eq!(v2.shots.len(), 2);
    v2.validate().expect("upgraded v2 validates cleanly");

    let s0 = &v2.shots[0].prompt;
    let s1 = &v2.shots[1].prompt;
    let all = format!("{s0}\n---\n{s1}");

    // Every `same` field must be preserved in the upgraded v2 plan.
    for expected in [
        "35mm Kodak Portra film grain",
        "Maya: tall woman in a red trench coat",
        "Koji: silver-haired violinist",
        "stray cat: ginger tabby with notched ear",
        "Rain-slicked Kyoto alleyway at dusk",
        "Warm sodium streetlamps reflecting off wet cobblestones",
        "Handheld 50mm anamorphic tracking shot",
        "overall_soundscape: Steady rain, distant tram bells, footsteps on stone.",
        "non_diegetic_music: Solo cello arpeggio in D minor.",
    ] {
        assert!(all.contains(expected), "missing `{expected}` in upgraded v2 prompts:\n{all}");
    }

    // Segment 1 prompt, ends, in_picture, and place_in_picture=true.
    assert!(s0.contains("Maya opens her umbrella and glances over her shoulder."), "{s0}");
    assert!(s0.contains("Maya pauses beneath the lantern archway."), "{s0}");
    assert!(s0.contains("In frame at end: Maya; place in picture."), "{s0}");

    // Segment 2 continuation lead-in from segment 1's `ends`, plus its own prompt, ends,
    // in_picture, and place_in_picture=false.
    assert!(
        s1.contains("The same take goes on without a cut. Maya pauses beneath the lantern archway."),
        "{s1}"
    );
    assert!(s1.contains("Koji steps out from the doorway holding a violin case."), "{s1}");
    assert!(s1.contains("Both stand face to face as rain pours down."), "{s1}");
    assert!(s1.contains("In frame at end: Maya, Koji; place out of picture."), "{s1}");
    assert!(s1.contains("Koji: silver-haired violinist"), "{s1}");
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
        place: false,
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
        place: false,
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
                    place: false,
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
fn continuity_ledger_defaults_to_v1_rejects_unknown_origin_fields_and_prunes_deleted_shots() {
    let default_ledger = ContinuityLedger::default();
    assert_eq!(default_ledger.version, CONTINUITY_LEDGER_VERSION);

    let from_empty: ContinuityLedger = serde_json::from_str("{}").expect("empty JSON defaults cleanly");
    assert_eq!(from_empty.version, CONTINUITY_LEDGER_VERSION);

    let bad_origin = serde_json::from_str::<EntityOrigin>(
        r#"{"kind":"user_referenced","mention":"<Paul>","unexpected":"boom"}"#,
    );
    assert!(bad_origin.is_err(), "EntityOrigin struct variants must enforce deny_unknown_fields");
    let bad_invented = serde_json::from_str::<EntityOrigin>(
        r#"{"kind":"invented_in_shot","shot_id":"s1","take_id":"t1","unexpected":"boom"}"#,
    );
    assert!(bad_invented.is_err(), "EntityOrigin::InventedInShot must enforce deny_unknown_fields");

    let mut ledger = ContinuityLedger {
        version: CONTINUITY_LEDGER_VERSION,
        setting: SettingState {
            props: vec![
                PropState {
                    id: "mug".into(),
                    name: "Ceramic Mug".into(),
                    position: "counter".into(),
                    state: "steaming".into(),
                    last_updated_shot_id: Some("old-shot".into()),
                },
                PropState {
                    id: "lamp".into(),
                    name: "Desk Lamp".into(),
                    position: "corner".into(),
                    state: "lit".into(),
                    last_updated_shot_id: Some("kept-shot".into()),
                },
            ],
            ..SettingState::default()
        },
        entities: vec![
            EntityState {
                id: "paul".into(),
                name: "Paul".into(),
                kind: EntityKind::Character,
                origin: EntityOrigin::Planned,
                appearance: "wet coat".into(),
                blocking: BlockingState::default(),
                last_seen_shot_id: Some("old-shot".into()),
                best_anchor_key: None,
                user_locked: false,
            },
            EntityState {
                id: "john".into(),
                name: "John".into(),
                kind: EntityKind::Character,
                origin: EntityOrigin::Planned,
                appearance: "hoodie".into(),
                blocking: BlockingState::default(),
                last_seen_shot_id: Some("kept-shot".into()),
                best_anchor_key: None,
                user_locked: false,
            },
        ],
        state_log: vec![
            StateLogEntry {
                shot_id: "old-shot".into(),
                take_id: "t1".into(),
                observed_at_ms: 1000,
                summary: "Old opener".into(),
                deltas: vec![],
                visible_entities: vec!["paul".into()],
                ending_entities: vec!["paul".into()],
                setting_changed: false,
                source: EntrySource::VlmObserved,
            },
            StateLogEntry {
                shot_id: "kept-shot".into(),
                take_id: "t2".into(),
                observed_at_ms: 2000,
                summary: "Kept beat".into(),
                deltas: vec![],
                visible_entities: vec!["john".into()],
                ending_entities: vec!["john".into()],
                setting_changed: false,
                source: EntrySource::VlmObserved,
            },
        ],
        manual_notes: "Keep neon reflections.".into(),
        revision: 3,
    };

    let valid: BTreeSet<String> = [name_key("kept-shot")].into_iter().collect();
    ledger.prune_deleted_shots(&valid);

    assert_eq!(ledger.state_log.len(), 1);
    assert_eq!(ledger.state_log[0].shot_id, "kept-shot");
    assert_eq!(ledger.setting.props[0].last_updated_shot_id, None);
    assert_eq!(
        ledger.setting.props[1].last_updated_shot_id.as_deref(),
        Some("kept-shot")
    );
    assert_eq!(ledger.entities[0].last_seen_shot_id, None);
    assert_eq!(
        ledger.entities[1].last_seen_shot_id.as_deref(),
        Some("kept-shot")
    );

    let tl = Timeline {
        version: TIMELINE_V2,
        fps: fps24(),
        frames: 120,
        shots: vec![shot("kept-shot", 120, "Kept shot")],
        clips: vec![clip("c1", "kept-shot", VideoTrack::V1, 0, 0, 120)],
        edit_sources: vec![],
        audio_tracks: vec![],
        continuity: Some(ledger),
    };
    tl.validate().expect("pruned continuity ledger validates cleanly");
}
