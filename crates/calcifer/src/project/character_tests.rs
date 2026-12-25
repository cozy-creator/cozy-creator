//! Regression for paid takes that outlive a tab, edited sources, and project cleanup.
use super::{Doc, RunStatus, Runs, Terms, Walk, audit_tests, chat_tests, folder, kept_files, plain_tests, planned, purge};
use serde_json::{Value, json};

fn draft(raw: &str) -> Value {
    json!({
        "raws":["<Performer.1>"],"rawPins":[{"sha256":raw}],
        "looks":[{"id":"default","name":"Default","prompt":"","takes":[]}]
    })
}

fn render(which: &str) -> Runs {
    serde_json::from_value(json!({"names":["Actor"],"character_look":which,"on":["rental"],"takes":[chat_tests::id_of(6)]})).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn character_take_survives_source_edit_and_stale_patch() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, raw) = plain_tests::stage(root.path()).await;
    let folder = &project.folder;
    chat_tests::make(&api, &project, json!({"name":"Actor","kind":"image","exact":true,"fields":{"character":draft(&raw)}})).await;
    let plan = planned(&api, &project.id, render("default"), &Terms::default()).await.map_err(|r| r.0).unwrap();
    let index = plan.doc.find("Actor").unwrap();
    assert_eq!(plan.doc.target(index), "_/character/prepare");
    let fields = plan.doc.inputs_of(index);
    assert_eq!(fields["images"], json!([raw]));
    assert!(!fields.contains_key("character"));
    let request = plan.ask.takes[0].clone();
    let key = request.key.clone();
    folder.update_walk(|walk| {
        walk.pending.insert(key.clone(), folder::Pending {
            kind:"image".into(), job:key.clone(), ask:plan.ask.id.clone(), asset:"Actor".into(),
            version:folder::Version { id:key.clone(), number:1, fields:Some(fields), ..Default::default() },
            run:42, take:Some(Box::new(request)), words:None, target:folder::Target::default(), stopped:false,
        });
    }).unwrap();
    // The sources change while the job is running. The version must still land with what it saw.
    let mut current = draft(&raw);
    current["raws"] = json!([]);
    current["rawPins"] = json!([]);
    let patch = || folder.edit(|w| w.set("Actor", json!({"character":current}).as_object().unwrap()).map(drop)).unwrap();
    patch();
    let mut run = audit_tests::sample_run(RunStatus::Completed, None);
    run.result = Some(json!({"description":"Blue coat"}));
    for role in ["body","face"] {
        let path = root.path().join(format!("{role}.png"));
        std::fs::write(&path, role).unwrap();
        run.output.push(api::calcifer::OutputItem {
            path:Some(path),
            ..serde_json::from_value(json!({"id":format!("42/{role}"),"name":role,"index":0,"rev":1,"length":role.len(),"media_type":"image/png","status":"completed"})).unwrap()
        });
    }
    Walk::new(&api, &project).land(&key, &run).unwrap();
    patch(); // This older tab did not know the take had landed.
    let mut written = folder.written().unwrap();
    let mut c = written.get("Actor").unwrap().get("character").unwrap().clone();
    let t = &c["looks"][0]["takes"][0];
    assert_eq!(t["sources"], json!([raw]));
    assert_eq!(t["id"], key);
    assert_eq!(t["description"], "Blue coat");
    assert_eq!(c["looks"][0]["approved"], key);
    assert_eq!(c["raws"], json!([]));
    let lock = folder.lock().unwrap();
    let sheet = &lock.asset("Actor").unwrap().versions[0].files;
    assert_eq!(t["face"], sheet["face"]);
    assert_eq!(t["body"], sheet["body"]);
    let mut forged = c.clone();
    forged["looks"][0]["takes"][0]["face"] = json!(raw);
    assert!(written.set("Actor",json!({"character":forged}).as_object().unwrap()).is_err());
    let mut unknown = c.clone();
    unknown["looks"][0]["approved"] = json!("not-a-take");
    assert!(written.set("Actor",json!({"character":unknown}).as_object().unwrap()).is_err());
    c["looks"][0]["description"] = json!("My description");
    written.set("Actor",json!({"character":c}).as_object().unwrap()).unwrap();
    let mut next = lock.asset("Actor").unwrap().versions[0].clone();
    next.id = chat_tests::id_of(7);
    super::character::attach(&mut written,"Actor","default",&next).unwrap();
    c = written.get("Actor").unwrap().get("character").unwrap().clone();
    assert_eq!(c["looks"][0]["approved"],key);
    assert_eq!(c["looks"][0]["description"],"My description");
    c["looks"][0]["approved"] = json!(next.id);
    written.set("Actor",json!({"character":c}).as_object().unwrap()).unwrap();
    c = written.get("Actor").unwrap().get("character").unwrap().clone();
    assert!(c["looks"][0].get("description").is_none());
    c["looks"].as_array_mut().unwrap().push(json!({"id":"winter","name":"Winter","takes":[],"sourceLookId":"default","prompt":"Coat"}));
    written.set("Actor",json!({"character":c}).as_object().unwrap()).unwrap();
    super::character::snapshot(&mut written,&lock,&render("winter"),"winter").unwrap();
    let edit = written.get("Actor").unwrap().map();
    assert_eq!(edit["face"],sheet["face"]);
    assert_eq!(edit["body"],sheet["body"]);
    assert!(!edit.contains_key("images"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn character_and_raw_cleanup_survive_delete_and_undo() {
    for raw_first in [true,false] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, raw) = plain_tests::stage(root.path()).await;
        let folder = &project.folder;
        chat_tests::make(&api,&project,json!({"name":"Actor","kind":"image","exact":true,"fields":{"character":draft(&raw)}})).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(),project.id);
        let routes = super::routes(&api).with_state(api.clone());
        let server = tokio::spawn(async move {axum::serve(listener,routes).await.unwrap()});
        let http = reqwest::Client::new();
        let patch = http.patch(format!("{at}/assets/Actor")).json(&json!({"tool":"qwen-image-2/image","fields":{}})).send().await.unwrap();
        assert!(!patch.status().is_success());
        let (first,last) = if raw_first { ("Performer","Actor") } else { ("Actor","Performer") };
        let delete = |name:&str| http.delete(format!("{at}/assets/{name}")).send();
        assert!(delete(first).await.unwrap().status().is_success());
        assert!(http.post(format!("{at}/history/undo")).send().await.unwrap().status().is_success());
        assert!(folder.written().unwrap().get(first).is_some());
        for (name,keep) in [(first,true),(last,false)] {
            assert!(delete(name).await.unwrap().status().is_success());
            purge::purge(folder,super::now_ms()+purge::window_ms()+1,&[]).unwrap();
            let lock = folder.lock().unwrap();
            assert_eq!(lock.files.contains_key(&raw),keep);
            assert_eq!(kept_files(&Doc::load(folder).unwrap(),&lock).contains(&raw),keep);
        }
        server.abort();
    }
}

/// Seed a Character with completed Default takes (v1 approved, v2 unapproved) and a Winter Look
/// derived from Default v1 (with v3 inheriting Default v1's face) plus a failed v4 on Winter.
async fn stage_character_with_looks(
    root: &std::path::Path,
    winter_explicit_from_take: bool,
) -> (std::sync::Arc<crate::api::Api>, std::sync::Arc<super::Project>, String, [String; 4], [String; 2]) {
    let (api, project, raw) = plain_tests::stage(root).await;
    let folder = &project.folder;
    chat_tests::make(&api, &project, json!({"name":"Actor","kind":"image","exact":true,"fields":{"character":draft(&raw)}})).await;

    let keep = |name: &str, bytes: &[u8]| -> (String, String) {
        let p = root.join(name);
        std::fs::write(&p, bytes).unwrap();
        let sha = folder.keep(&p).unwrap();
        let ext = std::path::Path::new(name).extension().unwrap().to_str().unwrap();
        let path = format!("{}/{}.{ext}", folder::FILES, folder::hex_of(&sha));
        (sha, path)
    };
    let (face1, face1_path) = keep("face1.png", b"face-sheet-one");
    let (body1, body1_path) = keep("body1.webp", b"body-sheet-one");
    let (face2, face2_path) = keep("face2.png", b"face-sheet-two");
    let (body2, body2_path) = keep("body2.webp", b"body-sheet-two");
    let (body_winter, body_winter_path) = keep("body-winter.webp", b"body-sheet-winter");

    let ids = [chat_tests::id_of(11), chat_tests::id_of(12), chat_tests::id_of(13), chat_tests::id_of(14)];
    let v1 = folder::Version {
        id: ids[0].clone(),
        number: 1,
        run: Some(101),
        fields: Some(serde_json::Map::from_iter([
            ("character_look".into(), json!("default")),
            ("images".into(), json!([raw.clone()])),
        ])),
        files: folder::Files::from([("body".into(), body1.clone()), ("face".into(), face1.clone())]),
        metadata: folder::Metadata::from([("body".into(), serde_json::Map::from_iter([("description".into(), json!("Default v1"))]))]),
        ..Default::default()
    };
    let v2 = folder::Version {
        id: ids[1].clone(),
        number: 2,
        run: Some(102),
        fields: Some(serde_json::Map::from_iter([
            ("character_look".into(), json!("default")),
            ("images".into(), json!([raw.clone()])),
        ])),
        files: folder::Files::from([("body".into(), body2.clone()), ("face".into(), face2.clone())]),
        metadata: folder::Metadata::from([("body".into(), serde_json::Map::from_iter([("description".into(), json!("Default v2"))]))]),
        ..Default::default()
    };
    let v3 = folder::Version {
        id: ids[2].clone(),
        number: 3,
        run: Some(103),
        fields: Some(serde_json::Map::from_iter([
            ("character_look".into(), json!("winter")),
            ("face".into(), json!(face1.clone())),
            ("body".into(), json!(body1.clone())),
            ("instruction".into(), json!("Warm wool coat")),
        ])),
        files: folder::Files::from([("image".into(), body_winter.clone())]),
        ..Default::default()
    };
    let v4_failed = folder::Version {
        id: ids[3].clone(),
        number: 4,
        run: Some(104),
        fields: Some(serde_json::Map::from_iter([("character_look".into(), json!("winter"))])),
        failure: Some(api::error::Error::new(api::error::Kind::Unavailable, "run_failed", "Worker disconnected")),
        ..Default::default()
    };
    folder.update_lock(|lock| {
        for (sha, path) in [
            (&face1, &face1_path),
            (&body1, &body1_path),
            (&face2, &face2_path),
            (&body2, &body2_path),
            (&body_winter, &body_winter_path),
        ] {
            lock.files.insert(sha.clone(), folder::File { sha256: sha.clone(), path: path.clone(), here: true, ..Default::default() });
        }
        let held = lock.asset_mut("Actor", "image");
        held.list(v1.clone());
        held.list(v2.clone());
        held.list(v3.clone());
        held.list(v4_failed.clone());
    }).unwrap();
    folder.edit(|written| {
        super::character::attach(written, "Actor", "default", &v1)?;
        super::character::attach(written, "Actor", "default", &v2)?;
        let mut c = written.get("Actor").unwrap().get("character").unwrap().clone();
        c["looks"][0]["description"] = json!("Custom default caption");
        let mut winter = json!({"id":"winter","name":"Winter","takes":[],"sourceLookId":"default","prompt":"Warm wool coat"});
        if winter_explicit_from_take {
            winter["fromTakeId"] = json!(ids[0]);
        }
        c["looks"].as_array_mut().unwrap().push(winter);
        written.set("Actor", json!({"character": c}).as_object().unwrap())?;
        super::character::attach(written, "Actor", "winter", &v3)
    }).unwrap();
    (api, project, raw, ids, [face1, face2])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn character_discard_non_approved_take_undo_and_redo_are_atomic() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _raw, ids, [face1, face2]) = stage_character_with_looks(root.path(), true).await;
    let folder = &project.folder;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    let http = reqwest::Client::new();

    // Verify VersionPrefix exposes character_look and resolved face (including inherited face on Winter v3).
    let state: api::calcifer::project::State = http.get(&at).send().await.unwrap().json().await.unwrap();
    let actor = state.assets.iter().find(|a| a.name == "Actor").unwrap();
    assert_eq!(actor.prefixes.len(), 4);
    assert_eq!(actor.prefixes[0].character_look.as_deref(), Some("default"));
    assert_eq!(actor.prefixes[0].face.as_ref().map(|f| f.sha256.as_str()), Some(face1.as_str()));
    assert_eq!(actor.prefixes[1].character_look.as_deref(), Some("default"));
    assert_eq!(actor.prefixes[1].face.as_ref().map(|f| f.sha256.as_str()), Some(face2.as_str()));
    assert_eq!(actor.prefixes[2].character_look.as_deref(), Some("winter"));
    assert_eq!(actor.prefixes[2].face.as_ref().map(|f| f.sha256.as_str()), Some(face1.as_str()));
    assert_eq!(actor.prefixes[3].character_look.as_deref(), Some("winter"));
    assert!(actor.prefixes[3].failure.is_some());
    assert!(actor.prefixes[3].face.is_none());

    // 1. Discard non-approved Default v2.
    let resp = http.delete(format!("{at}/assets/Actor/versions/2")).send().await.unwrap();
    assert!(resp.status().is_success(), "discard v2 failed: {}", resp.text().await.unwrap());
    {
        let lock = folder.lock().unwrap();
        let held = lock.asset("Actor").unwrap();
        assert!(held.version(2).is_none());
        assert!(held.discarded.iter().any(|v| v.number == 2));
        let c = folder.written().unwrap().get("Actor").unwrap().get("character").unwrap().clone();
        let takes = c["looks"][0]["takes"].as_array().unwrap();
        assert_eq!(takes.len(), 1);
        assert_eq!(takes[0]["id"], ids[0]);
        assert_eq!(c["looks"][0]["approved"], ids[0]);
        assert_eq!(c["looks"][0]["description"], "Custom default caption");
    }

    // 2. Undo restores BOTH lock version 2 AND Default Look's takes list atomically.
    let undo = http.post(format!("{at}/history/undo")).send().await.unwrap();
    assert!(undo.status().is_success(), "undo failed: {}", undo.text().await.unwrap());
    {
        let lock = folder.lock().unwrap();
        let held = lock.asset("Actor").unwrap();
        assert!(held.version(2).is_some());
        assert!(held.discarded.is_empty());
        let c = folder.written().unwrap().get("Actor").unwrap().get("character").unwrap().clone();
        let takes = c["looks"][0]["takes"].as_array().unwrap();
        assert_eq!(takes.len(), 2);
        assert_eq!(takes[1]["id"], ids[1]);
        assert_eq!(c["looks"][0]["approved"], ids[0]);
    }

    // 3. Redo discards BOTH lock version 2 AND Default Look's takes entry again.
    let redo = http.post(format!("{at}/history/redo")).send().await.unwrap();
    assert!(redo.status().is_success(), "redo failed: {}", redo.text().await.unwrap());
    {
        let lock = folder.lock().unwrap();
        let held = lock.asset("Actor").unwrap();
        assert!(held.version(2).is_none());
        assert!(held.discarded.iter().any(|v| v.number == 2));
        let c = folder.written().unwrap().get("Actor").unwrap().get("character").unwrap().clone();
        let takes = c["looks"][0]["takes"].as_array().unwrap();
        assert_eq!(takes.len(), 1);
        assert_eq!(takes[0]["id"], ids[0]);
    }
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn character_discard_approved_take_clears_approval_and_undo_restores() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _raw, ids, _faces) = stage_character_with_looks(root.path(), true).await;
    let folder = &project.folder;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    let http = reqwest::Client::new();

    // Discard Winter's only (approved) take v3: no other Look depends on Winter.
    let resp = http.delete(format!("{at}/assets/Actor/versions/3")).send().await.unwrap();
    assert!(resp.status().is_success(), "discard v3 failed: {}", resp.text().await.unwrap());
    let moved: api::calcifer::project::VersionMoved = resp.json().await.unwrap();
    assert!(moved.approved);
    {
        let lock = folder.lock().unwrap();
        assert!(lock.asset("Actor").unwrap().version(3).is_none());
        let c = folder.written().unwrap().get("Actor").unwrap().get("character").unwrap().clone();
        let winter = &c["looks"][1];
        assert!(winter["takes"].as_array().unwrap().is_empty());
        assert!(winter.get("approved").is_none());
        assert!(winter.get("description").is_none());
    }

    // Undo restores Winter's take v3 and its approval atomically.
    let undo = http.post(format!("{at}/history/undo")).send().await.unwrap();
    assert!(undo.status().is_success(), "undo failed: {}", undo.text().await.unwrap());
    {
        let lock = folder.lock().unwrap();
        assert!(lock.asset("Actor").unwrap().version(3).is_some());
        let c = folder.written().unwrap().get("Actor").unwrap().get("character").unwrap().clone();
        let winter = &c["looks"][1];
        assert_eq!(winter["takes"].as_array().unwrap().len(), 1);
        assert_eq!(winter["takes"][0]["id"], ids[2]);
        assert_eq!(winter["approved"], ids[2]);
    }
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn character_discard_refuses_take_referenced_by_another_look_and_preserves_patch_guard() {
    for explicit_from_take in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _raw, ids, _faces) = stage_character_with_looks(root.path(), explicit_from_take).await;
        let folder = &project.folder;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
        let routes = super::routes(&api).with_state(api.clone());
        let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        let http = reqwest::Client::new();

        // Default v1 is referenced by Winter (explicitly via fromTakeId or implicitly via sourceLookId + approved).
        let resp = http.delete(format!("{at}/assets/Actor/versions/1")).send().await.unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["kind"], "validation");
        let msg = body["error"]["message"].as_str().unwrap_or_default();
        assert!(msg.contains("Winter"), "expected dependent Look name in error, got: {msg}");

        // Neither lock nor character was modified.
        assert!(folder.lock().unwrap().asset("Actor").unwrap().version(1).is_some());
        let c = folder.written().unwrap().get("Actor").unwrap().get("character").unwrap().clone();
        assert_eq!(c["looks"][0]["takes"].as_array().unwrap().len(), 2);
        assert_eq!(c["looks"][0]["approved"], ids[0]);

        // Direct client PATCH attempting to drop v1 (removing non-tail take) or alter a sheet must still be rejected.
        let mut drop_first = c.clone();
        drop_first["looks"][0]["takes"] = json!([c["looks"][0]["takes"][1].clone()]);
        drop_first["looks"][0]["approved"] = json!(ids[1]);
        let patch_drop = http.patch(format!("{at}/assets/Actor")).json(&json!({"fields":{"character": drop_first}})).send().await.unwrap();
        assert_eq!(patch_drop.status(), reqwest::StatusCode::BAD_REQUEST);

        let mut forged = c.clone();
        forged["looks"][0]["takes"][1]["body"] = forged["looks"][0]["takes"][0]["body"].clone();
        let patch_forge = http.patch(format!("{at}/assets/Actor")).json(&json!({"fields":{"character": forged}})).send().await.unwrap();
        assert_eq!(patch_forge.status(), reqwest::StatusCode::BAD_REQUEST);

        server.abort();
    }
}
