//! End-to-end tests for one-shot, undoable project-open migration (N1) and legacy
//! `enhanced.<key>.beats` tolerance (N2) against synthetic pre-cut `project.db` fixtures.
use std::collections::BTreeSet;

use axum::{Json, body::Bytes, extract::{Path, Query, State}, http::HeaderMap};
use serde_json::{Value, json};

use super::{
    Doc, Read, binder, db, format, history, migrate, new_database, state,
    written::{Boxed, Written},
};

fn build_test_api(root: &std::path::Path) -> std::sync::Arc<crate::api::Api> {
    let home = platform::paths::Home::under(&root.join("cozy"));
    home.open().unwrap();
    std::fs::create_dir_all(home.calcifer()).unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config {
        hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(),
        ..Default::default()
    };
    let machines = crate::machines::Machines::start(calcifer.clone(), home, root, &config);
    crate::api::Api::new(calcifer, machines, "migrate-test")
}

fn synthetic_precut_written() -> Written {
    let b = |name: &str, fields: Vec<(&str, Value)>| Boxed {
        name: name.to_owned(),
        fields: fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        ..Default::default()
    };
    Written {
        head: vec![],
        boxes: vec![
            b("style", vec![("text", json!("Cinematic 35mm film grain."))]),
            b("hero", vec![
                ("tool", json!("qwen-image-2/image")),
                ("aspect_ratio", json!("16:9")),
                ("instructions", json!("<style> A fox wearing a brass compass")),
            ]),
            b("both_fields", vec![
                ("tool", json!("flux.3-klein/image")),
                ("prompt", json!("Keep this canonical prompt")),
                ("instructions", json!("Stale legacy instructions")),
            ]),
            b("empty_prompt_recovers", vec![
                ("tool", json!("flux-2/image")),
                ("prompt", json!("")),
                ("instructions", json!("Recovered prompt with <hero>")),
            ]),
            b("shot_12s", vec![
                ("tool", json!("minimax-h3/generate")),
                ("aspect_ratio", json!("16:9")),
                ("summary", json!("<style>\n<hero> crosses the lantern bridge.")),
                ("beats", json!([
                    {"duration": 5, "description": "<hero> steps onto the wet planks."},
                    {"duration": 7, "description": "Camera pushes in on <hero> under the glowing fog."}
                ])),
                ("soundscape", json!("Rain on wood and distant harbor bells.")),
                ("music", json!("Warm analog synth pad.")),
                // N2: stored pre-#5100 `enhanced.<key>.beats` must not block project open.
                ("enhanced", json!({
                    "minimax-h3/generate": {
                        "prompt": "Enhanced summary draft",
                        "beats": ["Enhanced beat 1", "Enhanced beat 2"],
                        "active": true
                    }
                })),
            ]),
            b("shot_20s", vec![
                ("tool", json!("minimax-h3/generate")),
                ("aspect_ratio", json!("16:9")),
                ("summary", json!("Long chase sequence with <hero>.")),
                ("beats", json!([
                    {"duration": 12, "description": "Opening sprint across rooftops."},
                    {"duration": 8, "description": "Final leap onto the moving train."}
                ])),
                ("soundscape", json!("Sirens and howling wind.")),
            ]),
            b("shot_obj_refs", vec![
                ("tool", json!("minimax-h3/generate")),
                ("summary", json!({
                    "text": "Object form summary",
                    "references": [{"key": "hero", "type": "image", "file": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}]
                })),
                ("beats", json!([{
                    "duration": 6,
                    "description": {
                        "text": "Object beat description",
                        "references": [{"key": "prop", "type": "image", "file": "sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"}]
                    }
                }])),
            ]),
            b("already_clean", vec![
                ("tool", json!("qwen-image-2/image")),
                ("prompt", json!("Untouched modern prompt")),
            ]),
        ],
    }
}

fn bind_box(doc: &Doc, lock: &super::folder::Lock, name: &str, pkg: &str, fn_name: &str) -> Result<binder::Bound, api::error::Error> {
    let i = doc.find(name).unwrap();
    let stand = doc.stand(lock);
    let builtin = api::builtins::find(pkg).unwrap();
    let callable = builtin.interface().callables.into_iter().find(|c| c.name == fn_name).unwrap();
    let fields = doc.inputs_of(i);
    let call = binder::Call {
        name, tool: &doc.target(i), package: builtin.package, title: &builtin.title(),
        callable: &callable, fields: &fields, reserved: &[], doc, own: Some(i), lock,
        stand: &stand, gone: &BTreeSet::new(), pickup: None, inline: &[], enhanced: None,
    };
    binder::bind(&call)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn precut_project_opens_migrates_in_one_undoable_entry_and_binds_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let dir = tmp.path().join("precut_project");
    std::fs::create_dir(&dir).unwrap();

    let mut precut = synthetic_precut_written();
    precut.in_stored_order();
    new_database(&dir, "project-precut-test", "precut_project", precut.clone()).unwrap();

    let project = api.projects.open(&api, &dir).unwrap();
    let id = project.id.clone();

    let Json(proj_state) = state(State(api.clone()), Path(id.clone()), Query(Read { assets: true })).await.unwrap();
    assert!(
        proj_state.warnings.iter().any(|w| {
            w.message.contains("shot_20s") && w.message.contains("20s") && w.message.contains("5s") && w.message.contains("15s")
        }),
        "expected overflow warning for shot_20s, got: {:?}",
        proj_state.warnings
    );

    assert!(
        proj_state.warnings.iter().any(|w| {
            w.message.contains("both_fields") && w.message.contains("instructions")
        }),
        "expected conflict preservation warning for both_fields, got: {:?}",
        proj_state.warnings
    );

    let migrated = project.folder.written().unwrap();
    for b in &migrated.boxes {
        for key in ["instructions", "summary", "beats", "soundscape", "music"] {
            assert!(b.get(key).is_none(), "migrated box {} must not retain `{key}`", b.name);
        }
    }
    assert_eq!(migrated.get("hero").unwrap().get("prompt"), Some(&json!("<style> A fox wearing a brass compass")));
    assert_eq!(
        migrated.get("both_fields").unwrap().get("prompt"),
        Some(&json!("Keep this canonical prompt\n\nStale legacy instructions"))
    );
    assert_eq!(migrated.get("empty_prompt_recovers").unwrap().get("prompt"), Some(&json!("Recovered prompt with <hero>")));
    assert_eq!(migrated.get("already_clean").unwrap().get("prompt"), Some(&json!("Untouched modern prompt")));

    let shot12 = migrated.get("shot_12s").unwrap();
    assert_eq!(shot12.get("duration_s"), Some(&json!(12)));
    let p12 = shot12.get("prompt").unwrap().as_str().unwrap();
    assert!(p12.contains("summary:\n<style>\n<hero> crosses the lantern bridge."), "{p12}");
    assert!(p12.contains("detailed_description:\n[Shot 1] At 00:00.000, <hero> steps onto the wet planks.\n[Shot 2] At 00:05.000, Camera pushes in on <hero> under the glowing fog."), "{p12}");
    assert!(p12.contains("overall_soundscape:\nRain on wood and distant harbor bells."), "{p12}");
    assert!(p12.contains("non_diegetic_music:\nWarm analog synth pad."), "{p12}");

    let shot20 = migrated.get("shot_20s").unwrap();
    assert_eq!(shot20.get("duration_s"), Some(&json!(15)));
    let p20 = shot20.get("prompt").unwrap().as_str().unwrap();
    assert!(p20.contains("[Shot 1] At 00:00.000, Opening sprint across rooftops."), "{p20}");
    assert!(p20.contains("[Shot 2] At 00:12.000, Final leap onto the moving train."), "{p20}");
    assert!(p20.contains("overall_soundscape:\nSirens and howling wind."), "{p20}");
    assert!(!p20.contains("non_diegetic_music"), "{p20}");

    let shot_obj = migrated.get("shot_obj_refs").unwrap();
    assert_eq!(shot_obj.get("duration_s"), Some(&json!(6)));
    let obj_prompt = shot_obj.get("prompt").unwrap().as_object().unwrap();
    assert!(obj_prompt["text"].as_str().unwrap().contains("[Shot 1] At 00:00.000, Object beat description"));
    assert_eq!(obj_prompt["references"].as_array().unwrap().len(), 2);

    // Migrated boxes bind cleanly against real built-in callables.
    let doc = Doc::load(&project.folder).unwrap();
    let lock = project.folder.lock().unwrap();
    assert!(bind_box(&doc, &lock, "hero", "qwen-image-2", "image").unwrap().payload["prompt"]["text"].as_str().unwrap().contains("brass compass"));
    assert_eq!(bind_box(&doc, &lock, "shot_12s", "minimax-h3", "generate").unwrap().payload["duration_s"].as_f64(), Some(12.0));
    assert_eq!(bind_box(&doc, &lock, "shot_20s", "minimax-h3", "generate").unwrap().payload["duration_s"].as_f64(), Some(15.0));
    assert!(project.folder.integrity().unwrap().is_empty());

    // Exactly ONE undoable history entry; re-running on_open is a strict zero-op.
    let ops = project.folder.ops().unwrap();
    assert_eq!(ops.len(), 1);
    assert!(ops[0].words.starts_with("Migrated legacy prompt fields on "));
    let seq_migrated = project.folder.seq();
    assert!(migrate::on_open(&project.folder).unwrap().is_empty());
    assert_eq!(project.folder.seq(), seq_migrated);

    // Undo restores exact pre-migration state, stays undone on reopen, and binder refuses retired keys.
    let Json(undone) = history::undo(State(api.clone()), Path(id.clone()), HeaderMap::new(), Ok(Bytes::new())).await.unwrap();
    assert!(!undone.already && undone.entries.len() == 1 && undone.redo.is_some());
    assert!(project.folder.integrity().unwrap().is_empty());
    let restored = project.folder.written().unwrap();
    for orig in &precut.boxes {
        assert_eq!(
            format::canonical(&Value::Object(restored.get(&orig.name).unwrap().map())),
            format::canonical(&Value::Object(orig.map())),
            "undo mismatch on {}",
            orig.name
        );
    }
    let seq_undone = project.folder.seq();
    assert!(migrate::on_open(&project.folder).unwrap().is_empty());
    assert_eq!(project.folder.seq(), seq_undone);
    let undone_doc = Doc::load(&project.folder).unwrap();
    assert_eq!(bind_box(&undone_doc, &lock, "hero", "qwen-image-2", "image").unwrap_err().code, "option_retired");
    assert_eq!(bind_box(&undone_doc, &lock, "shot_12s", "minimax-h3", "generate").unwrap_err().code, "option_retired");

    // Redo re-applies exact migrated state cleanly.
    let Json(redone) = history::redo(State(api.clone()), Path(id.clone()), HeaderMap::new(), Ok(Bytes::new())).await.unwrap();
    assert!(!redone.already && redone.entries.len() == 1);
    assert!(project.folder.integrity().unwrap().is_empty());
    let reapplied = project.folder.written().unwrap();
    for b in &migrated.boxes {
        assert_eq!(
            format::canonical(&Value::Object(reapplied.get(&b.name).unwrap().map())),
            format::canonical(&Value::Object(b.map())),
            "redo mismatch on {}",
            b.name
        );
    }
    let redone_doc = Doc::load(&project.folder).unwrap();
    assert!(bind_box(&redone_doc, &lock, "hero", "qwen-image-2", "image").is_ok());
    assert!(bind_box(&redone_doc, &lock, "shot_12s", "minimax-h3", "generate").is_ok());

    drop(project);
    api.calcifer.close();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn clean_project_open_is_strict_zero_op() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let dir = tmp.path().join("clean_starter");
    std::fs::create_dir(&dir).unwrap();
    new_database(&dir, "project-clean-test", "clean_starter", format::starter()).unwrap();

    let seq_before = db::seq_at(&dir.join(db::DB)).unwrap();
    let project = api.projects.open(&api, &dir).unwrap();
    assert_eq!(project.folder.seq(), seq_before);
    assert!(project.folder.ops().unwrap().is_empty());

    drop(project);
    api.calcifer.close();
}

#[test]
fn existing_prompt_preserves_legacy_text_and_deduplicates_identical() {
    let b = |name: &str, fields: Vec<(&str, Value)>| Boxed {
        name: name.to_owned(),
        fields: fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        ..Default::default()
    };
    let ref_a = json!({"key": "hero", "type": "image", "file": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"});
    let ref_b = json!({"key": "prop", "type": "image", "file": "sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"});
    let written = Written {
        head: vec![],
        boxes: vec![
            b("conflict_obj_refs", vec![
                ("tool", json!("minimax-h3-image/generate")),
                ("prompt", json!({"text": "Canonical draft", "references": [ref_a.clone()]})),
                ("instructions", json!({"text": "Legacy notes", "references": [ref_a.clone(), ref_b.clone()]})),
            ]),
            b("duplicate_text", vec![
                ("tool", json!("p-h3-image/generate")),
                ("prompt", json!("Exact same prompt")),
                ("instructions", json!("Exact same prompt  ")),
            ]),
            b("h3_summary_and_instructions", vec![
                ("tool", json!("minimax-h3/generate")),
                ("summary", json!("A fox runs across the bridge.")),
                ("instructions", json!("Keep the camera low and steady.")),
                ("beats", json!([{"duration": 6, "description": "Wide tracking shot."}])),
            ]),
            b("h3_existing_prompt_and_beats", vec![
                ("tool", json!("minimax-h3/generate")),
                ("prompt", json!("New user H3 prompt")),
                ("summary", json!("Old H3 summary")),
                ("beats", json!([{"duration": 8, "description": "Old beat action"}])),
                ("soundscape", json!("Rain on cobblestone")),
                ("music", json!("Sparse cello")),
            ]),
        ],
    };

    let outcome = migrate::migrate_written(&written);
    assert_eq!(outcome.migrated_names.len(), 4);

    let obj = outcome.after.get("conflict_obj_refs").unwrap();
    assert!(obj.get("instructions").is_none());
    let obj_prompt = obj.get("prompt").unwrap().as_object().unwrap();
    assert_eq!(obj_prompt["text"], json!("Canonical draft\n\nLegacy notes"));
    assert_eq!(obj_prompt["references"].as_array().unwrap().len(), 2);
    assert!(outcome.warnings.iter().any(|w| w.contains("conflict_obj_refs") && w.contains("instructions")));

    let dup = outcome.after.get("duplicate_text").unwrap();
    assert!(dup.get("instructions").is_none());
    assert_eq!(dup.get("prompt"), Some(&json!("Exact same prompt")));
    assert!(!outcome.warnings.iter().any(|w| w.contains("duplicate_text")));

    let h3_lead = outcome.after.get("h3_summary_and_instructions").unwrap();
    assert!(h3_lead.get("summary").is_none() && h3_lead.get("instructions").is_none() && h3_lead.get("beats").is_none());
    let h3_lead_prompt = h3_lead.get("prompt").unwrap().as_str().unwrap();
    assert!(h3_lead_prompt.contains("A fox runs across the bridge."), "{h3_lead_prompt}");
    assert!(h3_lead_prompt.contains("Keep the camera low and steady."), "{h3_lead_prompt}");
    assert!(h3_lead_prompt.contains("[Shot 1] At 00:00.000, Wide tracking shot."), "{h3_lead_prompt}");
    assert!(outcome.warnings.iter().any(|w| w.contains("h3_summary_and_instructions")));

    let h3_both = outcome.after.get("h3_existing_prompt_and_beats").unwrap();
    for key in ["summary", "beats", "soundscape", "music", "instructions"] {
        assert!(h3_both.get(key).is_none(), "retired key `{key}` must be removed");
    }
    assert_eq!(h3_both.get("duration_s"), Some(&json!(8)));
    let h3_both_prompt = h3_both.get("prompt").unwrap().as_str().unwrap();
    assert!(h3_both_prompt.starts_with("New user H3 prompt\n\n"), "{h3_both_prompt}");
    assert!(h3_both_prompt.contains("Old H3 summary"), "{h3_both_prompt}");
    assert!(h3_both_prompt.contains("[Shot 1] At 00:00.000, Old beat action"), "{h3_both_prompt}");
    assert!(h3_both_prompt.contains("overall_soundscape:\nRain on cobblestone"), "{h3_both_prompt}");
    assert!(h3_both_prompt.contains("non_diegetic_music:\nSparse cello"), "{h3_both_prompt}");
    assert!(outcome.warnings.iter().any(|w| w.contains("h3_existing_prompt_and_beats")));
}

#[test]
fn third_party_hub_and_non_prompt_tools_keep_instructions_untouched() {
    let b = |name: &str, tool: &str, fields: Vec<(&str, Value)>| {
        let mut all = vec![("tool".to_owned(), json!(tool))];
        all.extend(fields.into_iter().map(|(k, v)| (k.to_owned(), v)));
        Boxed { name: name.to_owned(), fields: all, ..Default::default() }
    };
    let untouched = Written {
        head: vec![],
        boxes: vec![
            b("custom_local", "./local_script.py", vec![("summary", json!("s")), ("instructions", json!("i"))]),
            b("hub_3seg", "acme/custom-agent/run", vec![("instructions", json!("Keep third-party instructions"))]),
            b("hub_versioned", "acme/custom-agent/run@1.2.0", vec![("instructions", json!("Versioned Hub tool"))]),
            b("hub_fork_name", "acme/flux-2/image", vec![("instructions", json!("Third-party org fork"))]),
            b("hub_2seg", "alice/story-writer", vec![("instructions", json!("Two-segment Hub tool"))]),
            b("hub_h3_fields", "acme/beat-planner/plan", vec![("summary", json!("Keep")), ("beats", json!([{"duration": 5, "description": "Keep"}]))]),
            b("builtin_non_prompt", "birefnet/remove_background", vec![("instructions", json!("Not a prompt tool"))]),
            b("cozy_edit", "cozy/edit", vec![("instructions", json!("Internal edit tool"))]),
        ],
    };
    assert!(!migrate::has_legacy_fields(&untouched));
    let outcome = migrate::migrate_written(&untouched);
    assert!(outcome.migrated_names.is_empty());
    assert_eq!(outcome.after, untouched);

    let first_party = Written {
        head: vec![],
        boxes: vec![
            b("mh3_img", "minimax-h3-image/generate", vec![("instructions", json!("First-party H3 image"))]),
            b("ph3_img", "p-h3-image/generate", vec![("instructions", json!("First-party P-H3 image"))]),
            b("auto_box", "cozy/auto", vec![("instructions", json!("Auto router box"))]),
            Boxed { name: "toolless".into(), fields: vec![("instructions".into(), json!("Toolless box"))], ..Default::default() },
        ],
    };
    assert!(migrate::has_legacy_fields(&first_party));
    let migrated = migrate::migrate_written(&first_party);
    assert_eq!(migrated.migrated_names, vec!["mh3_img", "ph3_img", "auto_box", "toolless"]);
    for name in ["mh3_img", "ph3_img", "auto_box", "toolless"] {
        let box_after = migrated.after.get(name).unwrap();
        assert!(box_after.get("instructions").is_none());
        assert!(box_after.get("prompt").and_then(Value::as_str).is_some_and(|s| !s.is_empty()));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_is_not_permanent_after_subsequent_edit_or_new_legacy_box() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let dir = tmp.path().join("undo_reopen_project");
    std::fs::create_dir(&dir).unwrap();

    let mut precut = Written {
        head: vec![],
        boxes: vec![
            Boxed {
                name: "style".into(),
                fields: vec![("text".into(), json!("Film grain"))],
                ..Default::default()
            },
            Boxed {
                name: "hero".into(),
                fields: vec![
                    ("tool".into(), json!("qwen-image-2/image")),
                    ("instructions".into(), json!("<style> A fox with a lantern")),
                ],
                ..Default::default()
            },
        ],
    };
    precut.in_stored_order();
    new_database(&dir, "project-undo-reopen-test", "undo_reopen_project", precut).unwrap();

    let project = api.projects.open(&api, &dir).unwrap();
    let id = project.id.clone();
    assert_eq!(project.folder.written().unwrap().get("hero").unwrap().get("prompt"), Some(&json!("<style> A fox with a lantern")));

    // Undo migration: legacy fields return and immediate on_open respects Undo while Redo is live.
    let Json(undone) = history::undo(State(api.clone()), Path(id.clone()), HeaderMap::new(), Ok(Bytes::new())).await.unwrap();
    assert!(!undone.already && undone.redo.is_some());
    assert!(project.folder.written().unwrap().get("hero").unwrap().get("instructions").is_some());
    let seq_undone = project.folder.seq();
    assert!(migrate::on_open(&project.folder).unwrap().is_empty());
    assert_eq!(project.folder.seq(), seq_undone);

    // Record a subsequent standing edit (superseding Redo, as any user edit after Undo does).
    tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    let entries = project.folder.act(|| {
        let before = project.folder.written()?;
        let mut after = before.clone();
        after.boxes[0].set("text", json!("Warm 35mm film grain"));
        let entries = history::prepare_system_entry(
            &project.folder,
            "Set text on style".to_owned(),
            "user-edit",
            &before,
            &after,
        )?;
        project.folder.replace_written(after)?;
        Ok(entries)
    }).unwrap();
    history::committed(&project.folder, entries);

    // Redo is now cleared, so on_open must NOT leave the project permanently stuck unmigrated.
    assert!(history::redo(State(api.clone()), Path(id.clone()), HeaderMap::new(), Ok(Bytes::new())).await.is_err());
    migrate::on_open(&project.folder).unwrap();
    let remigrated = project.folder.written().unwrap();
    assert_eq!(remigrated.get("style").unwrap().get("text"), Some(&json!("Warm 35mm film grain")));
    assert!(remigrated.get("hero").unwrap().get("instructions").is_none());
    assert_eq!(remigrated.get("hero").unwrap().get("prompt"), Some(&json!("<style> A fox with a lantern")));

    // If a newly arrived legacy box appears after an earlier standing migration (e.g. via sync/import),
    // on_open migrates it cleanly as well.
    project.folder.act(|| {
        let mut next = project.folder.written()?;
        next.boxes.push(Boxed {
            name: "synced_box".into(),
            fields: vec![
                ("tool".into(), json!("flux-2/image")),
                ("instructions".into(), json!("Synced legacy prompt")),
            ],
            ..Default::default()
        });
        project.folder.replace_written(next)
    }).unwrap();
    migrate::on_open(&project.folder).unwrap();
    let after_sync = project.folder.written().unwrap();
    assert!(after_sync.get("synced_box").unwrap().get("instructions").is_none());
    assert_eq!(after_sync.get("synced_box").unwrap().get("prompt"), Some(&json!("Synced legacy prompt")));

    drop(project);
    api.calcifer.close();
}
