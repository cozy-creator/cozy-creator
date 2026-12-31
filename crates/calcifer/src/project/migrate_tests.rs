//! End-to-end tests for one-shot, undoable project-open migration (N1) and legacy
//! `enhanced.<key>.beats` tolerance (N2) against synthetic pre-cut `project.db` fixtures.
use std::collections::BTreeSet;

use api::error::{Error, Kind};
use axum::{Json, body::Bytes, extract::{Path, Query, State}, http::HeaderMap};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use super::{
    Doc, Read, binder, db, format, history, identify, made_new, migrate, new_database, new_database_with, state,
    folder::{Ask, Folder, Pending, Tried, Version},
    written::{Boxed, Written},
};

pub(super) fn build_test_api(root: &std::path::Path) -> std::sync::Arc<crate::api::Api> {
    build_test_api_updated_from(root, None)
}

/// `build_test_api`, whose cozy finds its releases at `download_url`.
pub(super) fn build_test_api_updated_from(root: &std::path::Path, download_url: Option<url::Url>) -> std::sync::Arc<crate::api::Api> {
    // A Hub of its own, where nothing answers, and the same one when its folder is opened again: what a test says of a model
    // (`fit::weighs`) is kept by Hub, for all tests at once.
    let of = Sha256::digest(root.as_os_str().as_encoded_bytes());
    build_test_api_with(root, &format!("http://127.{}.{}.{}:9", of[0], of[1], of[2]), download_url)
}

/// `build_test_api_updated_from`, whose Hub is at `hub`.
pub(super) fn build_test_api_with(root: &std::path::Path, hub: &str, download_url: Option<url::Url>) -> std::sync::Arc<crate::api::Api> {
    let home = platform::paths::Home::under(&root.join("cozy"));
    home.open().unwrap();
    std::fs::create_dir_all(home.calcifer()).unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config {
        hub_url: api::config::Origin::parse(hub).unwrap(),
        machine: api::config::MachineConfig { root: Some(root.join("engine")), visible_devices: Some(String::new()), ..Default::default() },
        download_url,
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
    let mut lock = super::folder::Lock::clone(&project.folder.lock().unwrap());
    let picture = format!("sha256:{}", "a".repeat(64));
    lock.files.insert(picture.clone(), super::folder::File { sha256: picture.clone(), path: "files/a.png".into(), here: true, ..Default::default() });
    lock.asset_mut("hero", "image").versions.push(super::folder::Version { number: 1, files: super::folder::Files::from([("image".into(), picture)]), ..Default::default() });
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

/// A new project's database is one whole file from the moment it has its name: its code and key are in it, as the index has them. One
/// that couldn't be finished leaves its folder as it was.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_project_is_whole_when_it_is_named() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let dir = tmp.path().join("night_film");
    std::fs::create_dir(&dir).unwrap();
    let files = || std::fs::read_dir(&dir).unwrap().map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect::<Vec<_>>();

    let failed = new_database_with(&dir, format::starter(), |_, _| Err(Error::new(Kind::Conflict, "project_code_conflict", "taken")));
    assert_eq!(failed.unwrap_err().code, "project_code_conflict");
    assert_eq!(files(), [""; 0]);
    // Nor when it can't be named; one that was there before stays.
    std::fs::create_dir(dir.join(db::DB)).unwrap();
    assert_eq!(new_database_with(&dir, format::starter(), |_, _| Ok(())).unwrap_err().code, "project_exists");
    assert_eq!(files(), [db::DB]);
    std::fs::remove_dir(dir.join(db::DB)).unwrap();
    // One that's there only once this one is made, as its drive comes back, stays too.
    let appears = |_: &mut rusqlite::Connection, _: &std::path::Path| { std::fs::write(dir.join(db::DB), "another").unwrap(); Ok(()) };
    assert_eq!(new_database_with(&dir, format::starter(), appears).unwrap_err().code, "project_exists");
    assert_eq!((files(), std::fs::read(dir.join(db::DB)).unwrap()), (vec![db::DB.to_owned()], b"another".to_vec()));
    std::fs::remove_file(dir.join(db::DB)).unwrap();
    let left = dir.join("project.db.new");
    std::fs::write(&left, "left").unwrap();
    assert_eq!(new_database_with(&dir, format::starter(), |_, _| Ok(())).unwrap_err().code, "project_db_exists");
    assert_eq!(std::fs::read(&left).unwrap(), b"left");
    std::fs::remove_file(left).unwrap();

    let made = made_new(&api, &dir, "night_film", true).unwrap();
    assert!(files().iter().all(|name| !name.contains(".new")), "{:?}", files());
    let held = || {
        let conn = db::reader(&dir.join(db::DB)).unwrap();
        (db::identity(&conn), db::meta(&conn, "code"), db::keys(&conn))
    };
    let (identity, code, keys) = held();
    let (id, name) = identity.clone().unwrap();
    let known = api.calcifer.store().known_project(&id).unwrap().unwrap();
    assert_eq!((name.as_str(), code.as_deref(), keys.as_slice()), ("night_film", Some(known.code.as_str()), &["NF".to_owned()][..]));
    let opened = identify(&api, &made).unwrap();
    assert_eq!((opened.id, Some(opened.code), vec![opened.key]), (id.clone(), code.clone(), keys.clone()));
    assert_eq!(held(), (identity.clone(), code.clone(), keys.clone()));
    // Another is never made over it, and the index has the one that's there: also when that can't be read just then.
    assert_eq!(made_new(&api, &dir, "night_film", false).unwrap_err().code, "project_exists");
    assert_eq!(held(), (identity.clone(), code.clone(), keys.clone()));
    let before = api.calcifer.store().known_projects().unwrap();
    std::fs::rename(dir.join(db::DB), dir.join("aside")).unwrap();
    std::fs::write(dir.join(db::DB), "unreadable").unwrap();
    assert_eq!(made_new(&api, &dir, "night_film", false).unwrap_err().code, "project_exists");
    std::fs::rename(dir.join("aside"), dir.join(db::DB)).unwrap();
    assert_eq!((held(), api.calcifer.store().known_projects().unwrap()), ((identity, code, keys), before));
    let known = || api.calcifer.store().known_projects().unwrap().into_iter().map(|known| known.id).collect::<Vec<_>>();
    assert_eq!(known(), [id.clone()]);
    // One that's there after all, whatever failed as it was made, stays in the index.
    super::not_made(&api, &made, &id, None);
    assert_eq!(known(), [id.clone()]);
    // Nor where it can't be told whether one is there: it says so by the folder's name.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let shut = tmp.path().join("holiday film");
        std::fs::create_dir(&shut).unwrap();
        let mode = |mode| std::fs::set_permissions(&shut, std::fs::Permissions::from_mode(mode)).unwrap();
        mode(0o000);
        // Root looks into it all the same.
        if std::fs::read_dir(&shut).is_err() {
            let asked = json!({ "path": shut, "unencrypted": true }).to_string();
            let refused = super::open(axum::extract::State(api.clone()), Default::default(), None, Ok(asked.into())).await.map(drop).map_err(|refused| refused.0).unwrap_err();
            assert!(refused.code == "project_io" && refused.message.contains("the folder holiday film, so it made no project there"), "{refused:?}");
        }
        mode(0o700);
        assert!(std::fs::read_dir(&shut).unwrap().next().is_none() && known() == [id]);
    }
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
            b("removed_model", "krea-2/image", vec![("instructions", json!("A model that left the catalog"))]),
            Boxed { name: "toolless".into(), fields: vec![("instructions".into(), json!("Toolless box"))], ..Default::default() },
        ],
    };
    assert!(migrate::has_legacy_fields(&first_party));
    let migrated = migrate::migrate_written(&first_party);
    assert_eq!(migrated.migrated_names, vec!["mh3_img", "ph3_img", "auto_box", "removed_model", "toolless"]);
    for name in ["mh3_img", "ph3_img", "auto_box", "removed_model", "toolless"] {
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

/// A saved box of a model that left the catalog, first changed to one that's offered while the project stays open: its words
/// and its `strength` go to the render, also in a project a build without that model had stamped current.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_removed_models_box_keeps_its_words_and_denoise_for_the_next_model() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    for (n, head) in [vec![], vec![("request_vocab".to_owned(), json!(2))]].into_iter().enumerate() {
        let dir = tmp.path().join(format!("removed-{n}"));
        std::fs::create_dir(&dir).unwrap();
        let legacy = |name: &str, tool: &str| vocab_box(name, vec![("tool", json!(tool)), ("instructions", json!("A kelp forest")), ("image", json!(VOCAB_FILE)), ("strength", json!(0.6))]);
        let saved = Written { head, boxes: vec![legacy("kelp", "anima/image"), legacy("barn", "_/stable-diffusion-xl/image@0.13.2"), legacy("own", "acme/anima/image"), legacy("face", "face-identity/swap_face"),
            vocab_box("big", vec![("tool", json!("upscale-models/upscale_image")), ("image", json!(VOCAB_FILE)), ("resolution", json!("1080p"))])] };
        new_database(&dir, &format!("project-removed-{n}"), "removed", saved.clone()).unwrap();
        let project = api.projects.open(&api, &dir).unwrap();
        let written = project.folder.written().unwrap();
        for name in ["kelp", "barn"] {
            let held = written.get(name).unwrap();
            assert_eq!((held.get("prompt"), held.get("denoise")), (Some(&json!("A kelp forest")), Some(&json!(0.6))), "{name}");
            assert!(held.get("instructions").is_none() && held.get("strength").is_none(), "{name}");
        }
        for name in ["own", "face"] {
            assert_eq!(written.get(name).unwrap().get("strength"), Some(&json!(0.6)), "{name}");
        }
        for name in ["own", "big"] {
            assert_eq!(written.get(name), saved.get(name), "{name}");
        }

        project.folder.edit(|written| {
            let to = |tool: &str| serde_json::Map::from_iter([("tool".to_owned(), json!(tool))]);
            written.set("kelp", &to("p-h3-image/upscale"))?;
            written.set("barn", &to("qwen-image-2/image"))
        }).unwrap();
        migrate::on_open(&project.folder).unwrap();
        let (doc, lock) = (Doc::load(&project.folder).unwrap(), project.folder.lock().unwrap());
        assert_eq!(bind_box(&doc, &lock, "kelp", "p-h3-image", "upscale").unwrap().payload["denoise"], json!(0.6));
        assert!(bind_box(&doc, &lock, "barn", "qwen-image-2", "image").unwrap().payload["prompt"].to_string().contains("A kelp forest"));
    }
    api.calcifer.close();
}

fn vocab_box(name: &str, fields: Vec<(&str, Value)>) -> Boxed {
    Boxed { name: name.to_owned(), fields: fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(), ..Default::default() }
}

const VOCAB_FILE: &str = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn legacy_database(dir: &std::path::Path, written: Written) {
    let path = dir.join(db::DB);
    db::create(&path, &db::Stored { written: written.into(), ..Default::default() }, &[], &[]).unwrap();
    db::set_identity(&mut db::open(&path).unwrap(), &path, "project-vocab", "vocab", None).unwrap();
}

/// xs-282: Diffusers' words leave saved boxes, each box running as it did. MiniMax H3's declared `strength` (its own,
/// an explicit null, or the one `defaults` gave it through the makes map) becomes `denoise`; aliases Calcifer never read go,
/// said. One undoable entry.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn diffusers_words_leave_boxes_running_as_they_did() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let dir = tmp.path().join("vocab_boxes");
    std::fs::create_dir(&dir).unwrap();
    let h3_up = "minimax-h3/upscale";
    let mut saved = Written {
        head: vec![("defaults".into(), json!({"video": {"strength": 0.75}, "image": {"num_inference_steps": 12}}))],
        boxes: vec![
            vocab_box("lighthouse", vec![
                ("tool", json!("flux.3-klein/generate")),
                ("prompt", json!("A lighthouse at dusk")),
                ("num_inference_steps", json!(30)),
                ("guidance_scale", json!(6.5)),
            ]),
            vocab_box("both", vec![("tool", json!("flux.3-klein/generate")), ("steps", json!(20)), ("num_inference_steps", json!(40))]),
            vocab_box("firstframe", vec![("tool", json!("minimax-h3/generate")), ("init_image", json!(VOCAB_FILE))]),
            vocab_box("cello", vec![
                ("tool", json!(h3_up)),
                ("video", json!(VOCAB_FILE)),
                ("prompt", json!("A cello in a sunlit hall")),
                ("strength", json!(0.8)),
                ("denoise", json!(0.9)),
            ]),
            vocab_box("inherits", vec![("tool", json!(h3_up)), ("video", json!(VOCAB_FILE)), ("prompt", json!("A harp"))]),
            vocab_box("cleared", vec![("tool", json!(h3_up)), ("video", json!(VOCAB_FILE)), ("prompt", json!("A violin")), ("strength", Value::Null)]),
            vocab_box("own_denoise", vec![("tool", json!(h3_up)), ("video", json!(VOCAB_FILE)), ("prompt", json!("A drum")), ("denoise", json!(0.85))]),
            vocab_box("canvas", vec![("tool", json!("flux.3-klein/image")), ("num_inference_steps", json!(12))]),
            vocab_box("custom", vec![("tool", json!("acme/thing/run")), ("guidance_scale", json!(2.0))]),
            vocab_box("clean", vec![("tool", json!("flux.3-klein/generate")), ("steps", json!(25))]),
        ],
    };
    saved.in_stored_order();
    legacy_database(&dir, saved.clone());
    let folder = Folder::open(&dir, &api.machines.home).unwrap();
    folder.update_lock(|lock| {
        lock.makes.insert(h3_up.into(), "video".into());
        lock.makes.insert("flux.3-klein/generate".into(), "image".into());
    }).unwrap();
    drop(folder);

    let project = api.projects.open(&api, &dir).unwrap();
    let id = project.id.clone();
    let Json(opened) = state(State(api.clone()), Path(id.clone()), Query(Read { assets: true })).await.unwrap();
    for (name, said) in [
        ("lighthouse", "never read its `num_inference_steps` (30)"),
        ("lighthouse", "never read its `guidance_scale` (6.5)"),
        ("both", "never read its `num_inference_steps` (40)"),
        ("cello", "its `denoise` (0.9) was never read"),
        ("inherits", "its `strength` from `defaults` (0.75)"),
    ] {
        assert!(opened.warnings.iter().any(|w| w.message.contains(name) && w.message.contains(said)), "{name}: {said}: {:?}", opened.warnings);
    }

    let migrated = project.folder.written().unwrap();
    let field = |name: &str, key: &str| migrated.get(name).unwrap().get(key).cloned();
    for (name, key) in [
        ("lighthouse", "num_inference_steps"), ("lighthouse", "guidance_scale"), ("lighthouse", "steps"), ("both", "num_inference_steps"),
        ("firstframe", "init_image"), ("firstframe", "first_frame"), ("cello", "strength"), ("cleared", "strength"),
    ]
    {
        assert!(field(name, key).is_none(), "{name} holds `{key}`");
    }
    assert_eq!(field("both", "steps"), Some(json!(20)));
    assert_eq!(field("cello", "denoise"), Some(json!(0.8)));
    assert_eq!(field("inherits", "denoise"), Some(json!(0.75)));
    assert_eq!(field("cleared", "denoise"), Some(Value::Null));
    // The old binder never read this box's denoise. Its inherited strength ran.
    assert_eq!(field("own_denoise", "denoise"), Some(json!(0.75)));
    let as_saved = |written: &Written, name: &str| format::canonical(&Value::Object(written.get(name).unwrap().map()));
    for name in ["canvas", "custom", "clean"] {
        let (mut now, mut was) = (as_saved(&migrated, name), as_saved(&saved, name));
        // It names its model since (cl-1912).
        if name == "canvas" { assert_eq!((now["tool"].take(), was["tool"].take()), (json!("flux.3-klein"), json!("flux.3-klein/image"))) }
        assert_eq!(now, was, "{name}");
    }

    // The bound requests run with what ran before: `defaults` still give `strength`, which minimax-h3/upscale no longer reads.
    let doc = Doc::load(&project.folder).unwrap();
    let lock = project.folder.lock().unwrap();
    let denoise = |name: &str| bind_box(&doc, &lock, name, "minimax-h3", "upscale").unwrap().payload.get("denoise").cloned();
    assert_eq!(
        (denoise("cello"), denoise("inherits"), denoise("cleared"), denoise("own_denoise")),
        (Some(json!(0.8)), Some(json!(0.75)), None, Some(json!(0.75)))
    );
    assert!(bind_box(&doc, &lock, "lighthouse", "flux.3-klein", "generate").unwrap().payload.get("steps").is_none());
    assert!(project.folder.integrity().unwrap().is_empty());
    let ops = project.folder.ops().unwrap();
    assert_eq!(ops.len(), 1);
    assert!(ops[0].words.starts_with("Renamed request fields on "), "{}", ops[0].words);
    let seq = project.folder.seq();
    assert!(migrate::on_open(&project.folder).unwrap().is_empty());
    assert_eq!(project.folder.seq(), seq);

    // Undo puts the boxes back as saved, and they stay so on open.
    let Json(undone) = history::undo(State(api.clone()), Path(id.clone()), HeaderMap::new(), Ok(Bytes::new())).await.unwrap();
    assert!(!undone.already && undone.entries.len() == 1);
    let restored = project.folder.written().unwrap();
    for held in &saved.boxes {
        assert_eq!(as_saved(&restored, &held.name), as_saved(&saved, &held.name), "undo mismatch on {}", held.name);
    }
    let seq = project.folder.seq();
    assert!(migrate::on_open(&project.folder).unwrap().is_empty());
    assert_eq!(project.folder.seq(), seq);

    let Json(redone) = history::redo(State(api.clone()), Path(id), HeaderMap::new(), Ok(Bytes::new())).await.unwrap();
    assert!(!redone.already);
    assert_eq!(project.folder.written().unwrap().get("cleared").unwrap().get("denoise"), Some(&Value::Null));

    drop(project);
    api.calcifer.close();
}

/// xs-282: takes (listed, set aside, pending) keep what ran under Cozy's names and are restamped to their box's new key where
/// made from the box as it stood. A queued render's frozen snapshot, with no pending version, migrates on its own and is
/// repointed, its id and prompt kept, apart from the newer draft.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn takes_and_queued_renders_keep_what_ran() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let dir = tmp.path().join("vocab_takes");
    std::fs::create_dir(&dir).unwrap();
    let draft = |strength: f64| Written {
        head: vec![],
        boxes: vec![vocab_box("cello", vec![
            ("tool", json!("minimax-h3/upscale")),
            ("video", json!(VOCAB_FILE)),
            ("prompt", json!("A cello in a sunlit hall")),
            ("strength", json!(strength)),
        ])],
    };
    let mut newer = draft(0.85);
    newer.in_stored_order();
    legacy_database(&dir, newer);
    let folder = Folder::open(&dir, &api.machines.home).unwrap();
    let key_of = |folder: &Folder| {
        let (doc, lock) = (Doc::load(folder).unwrap(), folder.lock().unwrap());
        doc.stand(&lock)[doc.find("cello").unwrap()].inputs.clone().unwrap()
    };
    let old_key = key_of(&folder);
    let fields = |value: Value| Some(value.as_object().unwrap().clone());
    let files = || std::collections::BTreeMap::from([("video".to_owned(), VOCAB_FILE.to_owned())]);
    let (asked_digest, asked_json) = draft(0.75).snapshot();
    let frozen_key = |snapshot: &Written| Doc::asked(&folder, snapshot).unwrap().stand(&folder.lock().unwrap())[0].inputs.clone().unwrap();
    let queued_key = frozen_key(&draft(0.75));
    folder.act(|| {
        folder.keep_snapshot(&asked_digest, &asked_json)?;
        folder.update_walk(|walk| walk.walk.asks.push(Ask { id: "ask-1".into(), digest: asked_digest.clone(), ..Default::default() }))
    }).unwrap();
    folder.update_lock(|lock| {
        let held = lock.asset_mut("cello", "video");
        held.list(Version {
            id: "take-1".into(),
            number: 1,
            inputs: old_key.clone(),
            files: files(),
            fields: fields(json!({"prompt": "A cello in a sunlit hall", "strength": 0.85})),
            ..Default::default()
        });
        held.discarded.push(Version {
            id: "take-2".into(),
            number: 2,
            inputs: "0123456789abcdef".into(),
            files: files(),
            tool: Some("_/minimax-h3/upscale@0.17.0".into()),
            fields: fields(json!({"prompt": "A cello", "strength": 0.75, "denoise": 0.9})),
            ..Default::default()
        });
        held.discarded.push(Version {
            id: "take-4".into(), number: 4, inputs: queued_key.clone(), files: files(),
            fields: fields(json!({"strength": 0.75})), ..Default::default()
        });
        held.numbered = 4;
        held.tried = Some(Tried { inputs: old_key.clone(), seed: 5 });
        held.failed = Some(super::folder::Failed {
            inputs: Some(old_key.clone()), run: None,
            error: api::error::Error::new(api::error::Kind::Unavailable, "test", "interrupted"),
        });
        let version = Version {
            id: "take-3".into(),
            number: 3,
            inputs: old_key.clone(),
            fields: fields(json!({"prompt": "A cello in a sunlit hall", "strength": 0.85})),
            ..Default::default()
        };
        lock.pending.insert("take-3".into(), Pending {
            kind: "video".into(),
            job: String::new(),
            ask: String::new(),
            asset: "cello".into(),
            version,
            run: 0,
            take: None,
            words: None,
            target: Default::default(),
            stopped: false,
            box_id: String::new(),
        });
    }).unwrap();

    // A missing second snapshot must leave the first ask and the migration retryable.
    folder.update_walk(|walk| walk.walk.asks.push(Ask { id: "ask-2".into(), digest: "gone".into(), ..Default::default() })).unwrap();
    let seq = folder.seq();
    assert_eq!(migrate::on_open(&folder).unwrap_err().code, "ask_snapshot_missing");
    assert_eq!(folder.seq(), seq);
    assert_eq!(folder.walk_now().unwrap().walk.asks[0].digest, asked_digest);
    assert_eq!(key_of(&folder), old_key);
    let unready = Doc::load(&folder).unwrap();
    let refusal = bind_box(&unready, &folder.lock().unwrap(), "cello", "minimax-h3", "upscale").err().unwrap();
    assert_eq!(refusal.code, "request_migration_pending");
    folder.edit(|written| written.set("cello", &serde_json::Map::from_iter([("description".into(), json!("test"))])).map(drop)).unwrap();
    folder.update_walk(|walk| walk.walk.asks[1].digest.clone_from(&asked_digest)).unwrap();
    migrate::on_open(&folder).unwrap();

    let new_key = key_of(&folder);
    assert_ne!(new_key, old_key);
    let lock = folder.lock().unwrap();
    let held = lock.asset("cello").unwrap();
    let listed = held.versions[0].fields.as_ref().unwrap();
    assert_eq!((held.versions[0].inputs.as_str(), listed.get("denoise"), listed.get("strength")), (new_key.as_str(), Some(&json!(0.85)), None));
    // Set aside, made from another key: its fields are what ran, its key stays.
    let aside = &held.discarded[0];
    assert_eq!((aside.inputs.as_str(), aside.fields.as_ref().unwrap().get("denoise")), ("0123456789abcdef", Some(&json!(0.75))));
    assert!(aside.warnings.iter().any(|w| w.contains("`denoise` (0.9) was not read")), "{:?}", aside.warnings);
    assert_eq!(held.tried.as_ref().unwrap().inputs, new_key);
    assert_eq!(held.failed.as_ref().unwrap().inputs.as_ref(), Some(&new_key));
    let pending = &lock.pending["take-3"].version;
    assert_eq!((pending.inputs.as_str(), pending.fields.as_ref().unwrap().get("denoise")), (new_key.as_str(), Some(&json!(0.85))));

    // The queued render goes by its own migrated snapshot; the newer draft migrated apart.
    let walk = folder.walk_now().unwrap();
    let ask = &walk.walk.asks[0];
    assert_eq!(ask.id, "ask-1");
    assert_eq!(walk.walk.asks[1].digest, ask.digest);
    assert_ne!(ask.digest, asked_digest);
    let frozen = folder.asked(ask).unwrap();
    assert_ne!(frozen_key(&frozen), queued_key);
    assert_eq!(held.discarded[1].inputs, frozen_key(&frozen));
    assert_eq!(frozen.snapshot().0, ask.digest);
    let cello = frozen.get("cello").unwrap();
    assert_eq!((cello.get("denoise"), cello.get("strength")), (Some(&json!(0.75)), None));
    assert_eq!(cello.get("prompt"), Some(&json!("A cello in a sunlit hall")));
    assert_eq!(folder.written().unwrap().get("cello").unwrap().get("denoise"), Some(&json!(0.85)));

    let seq = folder.seq();
    assert!(migrate::on_open(&folder).unwrap().is_empty());
    assert_eq!(folder.seq(), seq);
    drop(folder);
    api.calcifer.close();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fresh_and_untouched_projects_open_without_writing_or_reinterpreting_new_fields() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    for legacy in [true, false] {
        let dir = tmp.path().join(legacy.to_string());
        std::fs::create_dir(&dir).unwrap();
        let mut saved = Written {
            head: vec![],
            boxes: vec![vocab_box("violin", vec![("tool", json!("minimax-h3/upscale")), ("video", json!(VOCAB_FILE)), ("prompt", json!("A violin"))])],
        };
        if legacy {
            legacy_database(&dir, saved);
        } else {
            saved.boxes[0].fields.push(("denoise".to_owned(), json!(0.8)));
            new_database(&dir, "project-fresh", "fresh", saved).unwrap();
        }
        let folder = Folder::open(&dir, &api.machines.home).unwrap();
        let seq = folder.seq();
        assert!(migrate::on_open(&folder).unwrap().is_empty());
        assert_eq!(folder.seq(), seq);
        if legacy {
            folder.edit(|written| written.set("violin", &serde_json::Map::from_iter([("denoise".into(), json!(0.8))])).map(drop)).unwrap();
        }
        let seq = folder.seq();
        assert!(migrate::on_open(&folder).unwrap().is_empty());
        assert_eq!(folder.seq(), seq);
        assert_eq!(folder.written().unwrap().get("violin").unwrap().get("denoise"), Some(&json!(0.8)));
    }
    api.calcifer.close();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shared_defaults_never_replace_new_takes_or_reactivate_ignored_denoise() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let h3_up = "minimax-h3/upscale";
    // A project saved before the first package lookup has no makes map yet.
    let first = tmp.path().join("never-run");
    std::fs::create_dir(&first).unwrap();
    legacy_database(&first, Written { head: vec![("defaults".into(), json!({"video":{"strength":0.75}}))],
        boxes: vec![vocab_box("new", vec![("tool", json!(h3_up)), ("video", json!(VOCAB_FILE)), ("prompt", json!("A flute")), ("denoise", json!(0.75))])] });
    let unseen = Folder::open(&first, &api.machines.home).unwrap();
    migrate::on_open(&unseen).unwrap();
    assert!(unseen.written().unwrap().current_vocab());
    assert_eq!(unseen.written().unwrap().get("new").unwrap().get("denoise"), Some(&json!(0.75)));
    for (n, defaults, expected) in [
        (1, json!({"strength": 0.72, "denoise": 0.9, "width": 512, "metadata": "keep"}), Some(json!(0.72))),
        (2, json!({"denoise": 0.9}), None),
        (3, json!({}), None),
        (4, json!({"strength": 0.75}), Some(json!(0.75))),
    ] {
        let dir = tmp.path().join(n.to_string());
        std::fs::create_dir(&dir).unwrap();
        let mut saved = Written {
            head: vec![("defaults".into(), json!({"video": defaults}))],
            boxes: vec![
                vocab_box("piano", vec![("tool", json!(h3_up)), ("video", json!(VOCAB_FILE)), ("prompt", json!("A piano")), ("denoise", json!(0.85))]),
                vocab_box("violin", vec![("tool", json!(h3_up)), ("video", json!(VOCAB_FILE)), ("prompt", json!("A violin"))]),
                vocab_box("other", vec![("tool", json!("acme/thing/run"))]),
            ],
        };
        saved.in_stored_order();
        legacy_database(&dir, saved.clone());
        let folder = Folder::open(&dir, &api.machines.home).unwrap();
        folder.update_lock(|lock| {
            for tool in [h3_up, "acme/thing/run"] {
                lock.makes.insert(tool.into(), "video".into());
            }
        }).unwrap();
        let capture = |folder: &Folder, number: u32| {
            let doc = Doc::load(folder).unwrap();
            let i = doc.find("piano").unwrap();
            let inputs = doc.stand(&folder.lock().unwrap())[i].inputs.clone().unwrap();
            let version = Version {
                id: format!("take-{number}"), number, inputs: inputs.clone(), tool: Some(h3_up.into()),
                files: std::collections::BTreeMap::from([("video".into(), VOCAB_FILE.into())]),
                // Legacy versions captured every inherited field, even one the binder ignored.
                fields: Some(if number == 1 { doc.assets[i].inputs.clone() } else { doc.authoring_fields(i) }), ..Default::default()
            };
            folder.update_lock(|lock| lock.asset_mut("piano", "video").list(version)).unwrap();
            inputs
        };
        let old = capture(&folder, 1);
        // A different historic take named an ignored 0.8. A real 0.8 after the upgrade must render afresh.
        let mut historical = saved.clone();
        historical.boxes[0].set("denoise", if n == 4 { Value::Null } else { json!(0.8) });
        let past = Doc::asked(&folder, &historical).unwrap();
        let past_key = past.stand(&folder.lock().unwrap())[0].inputs.clone().unwrap();
        folder.update_lock(|lock| lock.asset_mut("piano", "video").discarded.push(Version {
            id: "past".into(), number: 3, inputs: past_key.clone(), tool: Some(h3_up.into()),
            fields: Some(past.assets[0].inputs.clone()), ..Default::default()
        })).unwrap();
        migrate::on_open(&folder).unwrap();
        let doc = Doc::load(&folder).unwrap();
        let lock = folder.lock().unwrap();
        for name in ["piano", "violin"] {
            assert_eq!(bind_box(&doc, &lock, name, "minimax-h3", "upscale").unwrap().payload.get("denoise"), expected.as_ref());
        }
        assert_eq!(doc.inputs_of(doc.find("other").unwrap()), *defaults.as_object().unwrap());
        let first = &lock.asset("piano").unwrap().versions[0];
        assert_eq!(first.fields.as_ref().unwrap().get("denoise"), expected.as_ref());
        assert_ne!(first.inputs, old);
        assert_eq!(first.inputs, doc.stand(&lock)[doc.find("piano").unwrap()].inputs.clone().unwrap());
        folder.edit(|written| written.set("piano", &serde_json::Map::from_iter([("denoise".into(), json!(0.8))])).map(drop)).unwrap();
        let new = capture(&folder, 2);
        assert_eq!(lock.asset("piano").unwrap().discarded[0].inputs, past_key);
        assert_ne!(new, past_key);
        historical.stamp_vocab();
        let replay = Doc::asked(&folder, &historical).unwrap();
        assert_eq!(replay.assets[0].inputs, past.assets[0].inputs);
        assert_ne!(replay.stand(&lock)[0].inputs.as_ref(), Some(&past_key));
        assert_ne!(first.inputs, new);
        let seq = folder.seq();
        drop(folder);
        let folder = Folder::open(&dir, &api.machines.home).unwrap();
        assert!(migrate::on_open(&folder).unwrap().is_empty());
        assert_eq!(folder.seq(), seq);
        let lock = folder.lock().unwrap();
        let last = &lock.asset("piano").unwrap().versions[1];
        assert_eq!(last.inputs, new);
        let fields = last.fields.as_ref().unwrap();
        assert_eq!(fields.get("denoise"), Some(&json!(0.8)));
        assert!(!fields.contains_key("strength"));
        assert_eq!(fields.get("width"), defaults.get("width"));
        assert_eq!(fields.get("metadata"), defaults.get("metadata"));
        assert_eq!(folder.written().unwrap().get("piano").unwrap().get("denoise"), Some(&json!(0.8)));
        assert!(folder.integrity().unwrap().is_empty());
    }
    api.calcifer.close();
}

/// xs-282 step 2: re-noising an existing picture or latent is `denoise`; `strength` is a LoRA's weight. A project already on
/// step 1 renames each declared `strength` (its own, or the one `defaults` gave it), drops one an upscale never read, and leaves
/// LoRA weights and step-1 `guidance` as they are.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn renoise_strength_becomes_denoise_running_as_it_did() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let dir = tmp.path().join("vocab_denoise");
    std::fs::create_dir(&dir).unwrap();
    let lora = json!([{"ref": "acme/grain", "strength": 0.8}]);
    let mut saved = Written {
        head: vec![("defaults".into(), json!({"video": {"strength": 0.75}})), ("request_vocab".into(), json!(1))],
        boxes: vec![
            vocab_box("remake", vec![("tool", json!("minimax-h3/regenerate_shot")), ("video", json!(VOCAB_FILE)), ("prompt", json!("A barn")), ("seed", json!(7)), ("strength", json!(0.72))]),
            vocab_box("both", vec![("tool", json!("minimax-h3/upscale")), ("video", json!(VOCAB_FILE)), ("prompt", json!("A mill")), ("strength", json!(0.78)), ("denoise", json!(0.88))]),
            vocab_box("inherits", vec![("tool", json!("minimax-h3/upscale")), ("video", json!(VOCAB_FILE)), ("prompt", json!("A fox"))]),
            vocab_box("upscale", vec![("tool", json!("flux.3-klein/upscale")), ("image", json!(VOCAB_FILE)), ("strength", json!(0.3))]),
            vocab_box("custom", vec![("tool", json!("acme/custom/run")), ("strength", json!(0.9)), ("lora", lora.clone())]),
            vocab_box("cello", vec![("tool", json!("flux.3-klein/generate")), ("prompt", json!("A cello")), ("guidance", json!(4.0))]),
        ],
    };
    saved.in_stored_order();
    legacy_database(&dir, saved.clone());
    let folder = Folder::open(&dir, &api.machines.home).unwrap();
    folder.update_lock(|lock| {
        for tool in ["minimax-h3/regenerate_shot", "minimax-h3/upscale"] {
            lock.makes.insert(tool.into(), "video".into());
        }
        lock.makes.insert("flux.3-klein/upscale".into(), "image".into());
    }).unwrap();
    // Before the step, a renamed field's box waits for it; a step-1 box binds as it did.
    let (doc, lock) = (Doc::load(&folder).unwrap(), folder.lock().unwrap());
    assert_eq!(bind_box(&doc, &lock, "remake", "minimax-h3", "regenerate_shot").unwrap_err().code, "request_migration_pending");
    assert_eq!(bind_box(&doc, &lock, "cello", "flux.3-klein", "generate").unwrap().payload.get("guidance"), Some(&json!(4.0)));
    let old_key = doc.stand(&lock)[doc.find("remake").unwrap()].inputs.clone().unwrap();
    folder.update_lock(|lock| lock.asset_mut("remake", "video").list(Version {
        id: "barn-1".into(), number: 1, inputs: old_key.clone(),
        files: std::collections::BTreeMap::from([("video".into(), VOCAB_FILE.into())]),
        fields: Some(json!({"prompt": "A barn", "strength": 0.72}).as_object().unwrap().clone()), ..Default::default()
    })).unwrap();

    let said = migrate::on_open(&folder).unwrap();
    for (name, words) in [
        ("both", "its `denoise` (0.88) was never read"),
        ("inherits", "its `strength` from `defaults` (0.75)"),
        ("upscale", "never read its `strength` (0.3)"),
    ] {
        assert!(said.iter().any(|w| w.contains(name) && w.contains(words)), "{name}: {words}: {said:?}");
    }
    let migrated = folder.written().unwrap();
    assert!(migrated.current_vocab());
    let field = |name: &str, key: &str| migrated.get(name).unwrap().get(key).cloned();
    assert_eq!(
        (field("remake", "denoise"), field("both", "denoise"), field("inherits", "denoise")),
        (Some(json!(0.72)), Some(json!(0.78)), Some(json!(0.75)))
    );
    for name in ["remake", "both", "inherits", "upscale"] {
        assert!(field(name, "strength").is_none(), "{name} holds `strength`");
    }
    assert!(field("upscale", "denoise").is_none());
    assert_eq!((field("custom", "strength"), field("custom", "lora")), (Some(json!(0.9)), Some(lora)));
    assert_eq!(field("cello", "guidance"), Some(json!(4.0)));

    let (doc, lock) = (Doc::load(&folder).unwrap(), folder.lock().unwrap());
    let denoise = |name: &str, pkg: &str, function: &str| bind_box(&doc, &lock, name, pkg, function).unwrap().payload.get("denoise").cloned();
    assert_eq!(
        (denoise("remake", "minimax-h3", "regenerate_shot"), denoise("both", "minimax-h3", "upscale"), denoise("inherits", "minimax-h3", "upscale")),
        (Some(json!(0.72)), Some(json!(0.78)), Some(json!(0.75)))
    );
    assert_eq!(bind_box(&doc, &lock, "cello", "flux.3-klein", "generate").unwrap().payload.get("guidance"), Some(&json!(4.0)));
    let take = &lock.asset("remake").unwrap().versions[0];
    assert_eq!(take.inputs, doc.stand(&lock)[doc.find("remake").unwrap()].inputs.clone().unwrap());
    assert_ne!(take.inputs, old_key);
    let fields = take.fields.as_ref().unwrap();
    assert_eq!((fields.get("denoise"), fields.get("strength")), (Some(&json!(0.72)), None));
    assert_eq!(folder.ops().unwrap().len(), 1);
    let seq = folder.seq();
    assert!(migrate::on_open(&folder).unwrap().is_empty());
    assert_eq!(folder.seq(), seq);
    assert!(folder.integrity().unwrap().is_empty());
    drop(folder);
    api.calcifer.close();
}

/// xs-282 step 3: H3 had one `audio` for some hours of 2026-12-25, and two switches since (cr-611). A box and a take that hold it go on
/// sounding as they did, a silent one silent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn h3s_audio_becomes_its_two_switches() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let dir = tmp.path().join("vocab_audio");
    std::fs::create_dir(&dir).unwrap();
    let (generate, edit) = ("minimax-h3/generate", "minimax-h3/edit");
    let h3 = |name: &str, tool: &str, fields: Vec<(&str, Value)>| vocab_box(name, [vec![("tool", json!(tool)), ("prompt", json!("A barn")), ("plate", json!(VOCAB_FILE))], fields].concat());
    let mut saved = Written {
        head: vec![("request_vocab".into(), json!(2))],
        boxes: vec![
            h3("silent", generate, vec![("audio", json!("mute"))]),
            h3("made", edit, vec![("audio", json!("generate"))]),
            h3("kept", generate, vec![("audio", json!("original"))]),
            h3("since", edit, vec![("audio", json!("mute")), ("generate_audio", json!(true))]),
            h3("unset", generate, vec![]),
            vocab_box("custom", vec![("tool", json!("acme/custom/run")), ("audio", json!("mute"))]),
        ],
    };
    saved.in_stored_order();
    legacy_database(&dir, saved.clone());
    let folder = Folder::open(&dir, &api.machines.home).unwrap();
    let take = |number: u32, fields: Value| Version {
        id: format!("barn-{number}"), number, files: std::collections::BTreeMap::from([("video".into(), VOCAB_FILE.into())]),
        fields: Some(fields.as_object().unwrap().clone()), ..Default::default()
    };
    folder.update_lock(|lock| {
        lock.asset_mut("silent", "video").list(take(1, json!({"prompt": "A barn", "audio": "mute"})));
        // Made since the switches: `audio` was ignored, and it sounds.
        lock.asset_mut("silent", "video").list(take(2, json!({"prompt": "A barn", "audio": "mute", "generate_audio": true})));
    }).unwrap();

    migrate::on_open(&folder).unwrap();
    let migrated = folder.written().unwrap();
    let held = |name: &str| ["audio", "hear_source_audio", "generate_audio"].map(|field| migrated.get(name).unwrap().get(field).cloned());
    let switches = |hears: bool, makes: bool| [None, Some(json!(hears)), Some(json!(makes))];
    assert_eq!(held("silent"), switches(false, false));
    assert_eq!(held("made"), switches(false, true));
    assert_eq!(held("kept"), switches(true, false));
    assert_eq!(held("since"), [None, None, Some(json!(true))], "what was set since stays, and what it showed beside it");
    assert_eq!(held("unset"), [None, None, None]);
    assert_eq!(held("custom")[0], Some(json!("mute")));
    let (doc, lock) = (Doc::load(&folder).unwrap(), folder.lock().unwrap());
    let takes = lock.asset("silent").unwrap().versions.iter().map(|take| Value::Object(take.fields.clone().unwrap())).collect::<Vec<_>>();
    assert!(takes.contains(&json!({"prompt": "A barn", "hear_source_audio": false, "generate_audio": false})), "{takes:?}");
    assert!(takes.contains(&json!({"prompt": "A barn", "generate_audio": true})), "{takes:?}");
    let bound = bind_box(&doc, &lock, "silent", "minimax-h3", "generate").unwrap();
    assert_eq!((&bound.payload["hear_source_audio"], &bound.payload["generate_audio"]), (&json!(false), &json!(false)));
    assert!(migrate::on_open(&folder).unwrap().is_empty() && folder.written().unwrap() == migrated);
    api.calcifer.close();
}

/// xs-222: H3's `quality: draft` is `fast` since. A project that has it opens, and its boxes, defaults, takes and queued renders ask for the
/// same under the new name.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn h3s_draft_quality_becomes_fast() {
    let tmp = tempfile::tempdir().unwrap();
    let api = build_test_api(tmp.path());
    let dir = tmp.path().join("vocab_quality");
    std::fs::create_dir(&dir).unwrap();
    let held = |name: &str, tool: &str, quality: Option<Value>| {
        vocab_box(name, [("tool", json!(tool)), ("prompt", json!("A barn"))].into_iter().chain(quality.map(|quality| ("quality", quality))).collect())
    };
    let generate = "minimax-h3/generate";
    let mut saved = Written {
        head: vec![("defaults".into(), json!({"video": {"quality": "draft"}})), ("request_vocab".into(), json!(3))],
        boxes: vec![
            held("quick", "_/minimax-h3/generate@0.17.0", Some(json!("draft"))),
            held("inherits", generate, None),
            held("cleared", generate, Some(Value::Null)),
            held("full", generate, Some(json!("full"))),
            held("custom", "acme/custom/run", Some(json!("draft"))),
        ],
    };
    saved.in_stored_order();
    legacy_database(&dir, saved.clone());
    let folder = Folder::open(&dir, &api.machines.home).unwrap();
    let key_of = |name: &str| {
        let (doc, lock) = (Doc::load(&folder).unwrap(), folder.lock().unwrap());
        doc.stand(&lock)[doc.find(name).unwrap()].inputs.clone().unwrap()
    };
    folder.update_lock(|lock| drop(lock.makes.insert(generate.into(), "video".into()))).unwrap();
    let old_key = key_of("inherits");
    let (digest, snapshot) = saved.snapshot();
    folder.act(|| {
        folder.keep_snapshot(&digest, &snapshot)?;
        folder.update_walk(|walk| walk.walk.asks.push(Ask { id: "ask-1".into(), digest: digest.clone(), ..Default::default() }))
    }).unwrap();
    folder.update_lock(|lock| {
        lock.asset_mut("inherits", "video").list(Version {
            id: "barn-1".into(), number: 1, inputs: old_key.clone(), files: std::collections::BTreeMap::from([("video".into(), VOCAB_FILE.into())]),
            fields: Some(serde_json::Map::from_iter([("quality".into(), json!("draft"))])), ..Default::default()
        });
    }).unwrap();

    migrate::on_open(&folder).unwrap();
    let (migrated, lock) = (folder.written().unwrap(), folder.lock().unwrap());
    let queued = folder.asked(&folder.walk_now().unwrap().walk.asks[0]).unwrap();
    for written in [&migrated, &queued] {
        let qualities = ["quick", "inherits", "cleared", "full", "custom"].map(|name| written.get(name).unwrap().get("quality").cloned());
        assert_eq!(qualities, [Some(json!("fast")), None, Some(Value::Null), Some(json!("full")), Some(json!("draft"))]);
        assert_eq!(written.head[0], ("defaults".into(), json!({"video": {"quality": "fast"}})));
    }
    // The take is still its box's newest: neither is asked for again.
    let take = &lock.asset("inherits").unwrap().versions[0];
    assert_eq!((&take.fields.as_ref().unwrap()["quality"], &take.inputs), (&json!("fast"), &key_of("inherits")));
    assert_ne!(take.inputs, old_key);
    assert!(migrate::on_open(&folder).unwrap().is_empty() && folder.written().unwrap() == migrated);
    folder.edit(|written| written.added("later", generate, &serde_json::Map::from_iter([("prompt".into(), json!("A mill"))])).map(drop)).unwrap();
    let doc = Doc::load(&folder).unwrap();
    for name in ["quick", "inherits", "later"] {
        let bound = bind_box(&doc, &lock, name, "minimax-h3", "generate").unwrap();
        assert_eq!((&bound.payload["quality"], bound.warnings.len()), (&json!("fast"), 0), "{name}: {:?}", bound.warnings);
    }

    // The default alone is renamed too: where there is no box yet, and in the render that waits of a box whose tool is only known once it's sent.
    for boxes in [vec![], vec![held("waits", generate, None)]] {
        let dir = tmp.path().join(format!("vocab_default_{}", boxes.len()));
        std::fs::create_dir(&dir).unwrap();
        let mut saved = Written { boxes, ..saved.clone() };
        saved.in_stored_order();
        let (digest, snapshot) = saved.snapshot();
        let asked = !saved.boxes.is_empty();
        let now = Written { head: if asked { vec![("request_vocab".into(), json!(3))] } else { saved.head.clone() }, ..saved.clone() };
        legacy_database(&dir, now);
        let folder = Folder::open(&dir, &api.machines.home).unwrap();
        if asked {
            folder.act(|| {
                folder.keep_snapshot(&digest, &snapshot)?;
                folder.update_walk(|walk| walk.walk.asks.push(Ask { id: "ask-1".into(), digest: digest.clone(), ..Default::default() }))
            }).unwrap();
        }
        migrate::on_open(&folder).unwrap();
        let renamed = if asked { folder.asked(&folder.walk_now().unwrap().walk.asks[0]).unwrap() } else { folder.written().unwrap() };
        assert_eq!(renamed.head[0], ("defaults".into(), json!({"video": {"quality": "fast"}})), "{} boxes", renamed.boxes.len());
    }
    api.calcifer.close();
}
