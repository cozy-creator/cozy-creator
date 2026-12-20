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

    let migrated = project.folder.written().unwrap();
    for b in &migrated.boxes {
        for key in ["instructions", "summary", "beats", "soundscape", "music"] {
            assert!(b.get(key).is_none(), "migrated box {} must not retain `{key}`", b.name);
        }
    }
    assert_eq!(migrated.get("hero").unwrap().get("prompt"), Some(&json!("<style> A fox wearing a brass compass")));
    assert_eq!(migrated.get("both_fields").unwrap().get("prompt"), Some(&json!("Keep this canonical prompt")));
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
    assert!(project.folder.meta(migrate::MIGRATION_META_KEY).unwrap().is_none());

    drop(project);
    api.calcifer.close();
}

#[test]
fn custom_local_python_tool_is_untouched_by_migration() {
    let written = Written {
        head: vec![],
        boxes: vec![Boxed {
            name: "custom".into(),
            fields: vec![
                ("tool".into(), json!("./local_script.py")),
                ("summary".into(), json!("custom summary")),
                ("instructions".into(), json!("custom instructions")),
            ],
            ..Default::default()
        }],
    };
    assert!(!migrate::has_legacy_fields(&written));
    assert!(migrate::migrate_written(&written).migrated_names.is_empty());
}
