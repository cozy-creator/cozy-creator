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
            run:42, take:Some(Box::new(request)), words:None, target:folder::Target::default(), stopped:false, box_id:String::new(),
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
            purge::purge(folder,super::now_ms()+purge::window_ms()+1).unwrap();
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

/// The page shows it under the take (cl-1827).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_the_function_says_of_a_characters_sheets_is_in_their_row() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, ..) = stage_character_with_looks(root.path(), true).await;
    let run: api::calcifer::Run = serde_json::from_value(json!({
        "id": "run-1", "number": 101, "name": "", "kind": "call", "target": "_/character/prepare", "hub": "", "machine": "rental", "status": "completed", "cancel_requested": false,
        "output": [], "created_at_ms": 1, "adjustments": [
            {"field": "photos", "kind": "warn", "reason": "The face is small.", "source": "handler"},
            {"field": "steps", "kind": "clamp", "requested": "90", "applied": "50", "reason": "At most 50.", "source": "policy"}
        ]
    })).unwrap();
    project.folder.update_lock(|lock| {
        let said = super::said_by(&run).iter().map(|said| format!("Actor: {said}")).collect();
        lock.asset_mut("Actor", "image").versions[0].warnings = said;
    }).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    let state: api::calcifer::project::State = reqwest::get(&at).await.unwrap().json().await.unwrap();
    let actor = state.assets.iter().find(|asset| asset.name == "Actor").unwrap();
    let said: Vec<_> = actor.prefixes.iter().map(|take| take.said.as_slice()).collect();
    assert_eq!(said, [&["The face is small.".to_owned()][..], &[], &[], &[]]);
    server.abort();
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
async fn a_look_goes_when_it_is_said_to_and_comes_back_with_undo() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, ..) = stage_character_with_looks(root.path(), true).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    let http = reqwest::Client::new();
    let held = || project.folder.written().unwrap().get("Actor").unwrap().get("character").unwrap().clone();
    let looks = || held()["looks"].as_array().unwrap().iter().map(|look| look["name"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
    let was = held();
    let saves = async |character: &Value| http.patch(format!("{at}/assets/Actor")).json(&json!({"fields": {"character": character}})).send().await.unwrap().status();

    let mut missing = was.clone();
    missing["looks"].as_array_mut().unwrap().pop();
    assert_eq!(saves(&missing).await, reqwest::StatusCode::BAD_REQUEST, "an older tab's list");
    let mut default = was.clone();
    default["looks"][0]["deleted"] = json!(true);
    assert_eq!(saves(&default).await, reqwest::StatusCode::BAD_REQUEST);
    let mut parent = was.clone();
    parent["looks"].as_array_mut().unwrap().push(json!({"id": "scarf", "name": "Scarf", "takes": [], "sourceLookId": "winter", "prompt": ""}));
    parent["looks"][1]["deleted"] = json!(true);
    assert_eq!(saves(&parent).await, reqwest::StatusCode::BAD_REQUEST, "another is made from it");
    assert_eq!(held(), was);

    let mut gone = was.clone();
    gone["looks"][1]["deleted"] = json!(true);
    assert!(saves(&gone).await.is_success());
    assert_eq!(looks(), ["Default"]);
    assert!(http.post(format!("{at}/history/undo")).send().await.unwrap().status().is_success());
    assert_eq!(held(), was, "with its takes");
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn character_unpinned_raw_resolves_live_selected_take_and_pinned_stays_locked() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, raw1) = plain_tests::stage(root.path()).await;
    let folder = &project.folder;

    // Seed a second photo take on Performer so we can switch between take 1 and take 2.
    let raw2_path = root.path().join("face2.png");
    std::fs::write(&raw2_path, b"second face").unwrap();
    let raw2 = folder.keep(&raw2_path).unwrap();
    let raw2_rel = format!("{}/{}.png", folder::FILES, folder::hex_of(&raw2));

    // Character with unpinned `<Performer>` (rawPins: [null]) and another with pinned `<Performer.1>`.
    let unpinned_char = json!({
        "raws": ["<Performer>"],
        "rawPins": [null],
        "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]
    });
    let pinless_char = json!({
        "raws": ["<Performer>"],
        "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]
    });
    let pinned_char = json!({
        "raws": ["<Performer.1>"],
        "rawPins": [{"sha256": raw1, "takeId": "perf-v1"}],
        "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]
    });
    folder.update_lock(|lock| {
        lock.asset_mut("Performer", "image").versions[0].id = "perf-v1".into();
        lock.files.insert(raw2.clone(), folder::File { sha256: raw2.clone(), path: raw2_rel, here: true, ..Default::default() });
    }).unwrap();
    chat_tests::make(&api, &project, json!({"name": "Actor", "kind": "image", "exact": true, "fields": {"character": unpinned_char}})).await;
    chat_tests::make(&api, &project, json!({"name": "PinlessActor", "kind": "image", "exact": true, "fields": {"character": pinless_char}})).await;
    chat_tests::make(&api, &project, json!({"name": "PinnedActor", "kind": "image", "exact": true, "fields": {"character": pinned_char}})).await;

    let run_for = |name: &str| -> Runs {
        serde_json::from_value(json!({"names": [name], "character_look": "default", "on": ["rental"], "takes": [chat_tests::id_of(20)]})).unwrap()
    };

    // 1. Initially Performer only has take 1 -> both unpinned and pinned resolve raw1.
    {
        let lock = folder.lock().unwrap();
        let mut snap = folder.written().unwrap();
        super::character::snapshot(&mut snap, &lock, &run_for("Actor"), "default").unwrap();
        assert_eq!(snap.get("Actor").unwrap().get("images"), Some(&json!([raw1])));

        let mut snap2 = folder.written().unwrap();
        super::character::snapshot(&mut snap2, &lock, &run_for("PinlessActor"), "default").unwrap();
        assert_eq!(snap2.get("PinlessActor").unwrap().get("images"), Some(&json!([raw1])));

        let doc = Doc::load(folder).unwrap();
        let stand = doc.stand(&lock);
        let actor_idx = doc.find("Actor").unwrap();
        let reads = doc.reads_of(actor_idx, &stand[actor_idx].reads);
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].name, "Performer");
        assert_eq!(reads[0].version, None);
        assert_eq!(reads[0].at, vec!["character.raws.0"]);
        assert!(reads[0].key.is_some());
    }

    // 2. Performer adds take 2 (unpinned -> latest succeeded is take 2).
    //    Unpinned `<Performer>` dynamically picks up raw2; pinned `<Performer.1>` stays on raw1.
    folder.update_lock(|lock| {
        lock.asset_mut("Performer", "image").versions.push(folder::Version {
            id: "perf-v2".into(),
            number: 2,
            files: folder::Files::from([("image".into(), raw2.clone())]),
            ..Default::default()
        });
    }).unwrap();
    {
        let lock = folder.lock().unwrap();
        let mut snap = folder.written().unwrap();
        super::character::snapshot(&mut snap, &lock, &run_for("Actor"), "default").unwrap();
        assert_eq!(snap.get("Actor").unwrap().get("images"), Some(&json!([raw2])));

        let mut snap_pinned = folder.written().unwrap();
        super::character::snapshot(&mut snap_pinned, &lock, &run_for("PinnedActor"), "default").unwrap();
        assert_eq!(snap_pinned.get("PinnedActor").unwrap().get("images"), Some(&json!([raw1])));
    }

    // 3. Explicitly selecting take 1 then take 2 on Performer updates unpinned `<Performer>` dynamically,
    //    even if a legacy/stale rawPins entry holds raw1!
    folder.edit(|written| {
        written.selected_version("Performer", 1, Some("perf-v1"), &raw1)?;
        let mut stale = written.get("Actor").unwrap().get("character").unwrap().clone();
        stale["rawPins"] = json!([{"sha256": raw1, "takeId": "perf-v1"}]);
        written.set("Actor", json!({"character": stale}).as_object().unwrap()).map(drop)
    }).unwrap();
    {
        let lock = folder.lock().unwrap();
        let mut snap = folder.written().unwrap();
        super::character::snapshot(&mut snap, &lock, &run_for("Actor"), "default").unwrap();
        assert_eq!(snap.get("Actor").unwrap().get("images"), Some(&json!([raw1])));
    }
    folder.edit(|written| written.selected_version("Performer", 2, Some("perf-v2"), &raw2)).unwrap();
    {
        let lock = folder.lock().unwrap();
        let mut snap = folder.written().unwrap();
        super::character::snapshot(&mut snap, &lock, &run_for("Actor"), "default").unwrap();
        assert_eq!(snap.get("Actor").unwrap().get("images"), Some(&json!([raw2])));

        // Pinned `<Performer.1>` remains locked to take 1 even after Performer selects take 2.
        let mut snap_pinned = folder.written().unwrap();
        super::character::snapshot(&mut snap_pinned, &lock, &run_for("PinnedActor"), "default").unwrap();
        assert_eq!(snap_pinned.get("PinnedActor").unwrap().get("images"), Some(&json!([raw1])));
    }

    // 4. Deleting Performer causes unpinned `<Performer>` to fail cleanly (never falling back to
    //    the stale rawPin), while pinned `<Performer.1>` with its rawPin still resolves raw1.
    {
        let lock = folder.lock().unwrap();
        let mut snap = folder.written().unwrap();
        snap.removed("Performer").unwrap();
        let err = super::character::snapshot(&mut snap, &lock, &run_for("Actor"), "default").unwrap_err();
        assert_eq!(err.kind, api::error::Kind::Validation);
        assert!(err.message.contains("<Performer>"), "expected missing ref name in error, got: {}", err.message);

        let mut snap_pinned = folder.written().unwrap();
        snap_pinned.removed("Performer").unwrap();
        super::character::snapshot(&mut snap_pinned, &lock, &run_for("PinnedActor"), "default").unwrap();
        assert_eq!(snap_pinned.get("PinnedActor").unwrap().get("images"), Some(&json!([raw1])));
    }

    // 5. Unpinned `<EmptyPhoto>` pointing to a node with no saved photo fails cleanly.
    chat_tests::make(&api, &project, json!({"name": "EmptyPhoto", "kind": "image", "exact": true})).await;
    let empty_char = json!({
        "raws": ["<EmptyPhoto>"],
        "rawPins": [null],
        "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]
    });
    chat_tests::make(&api, &project, json!({"name": "EmptyActor", "kind": "image", "exact": true, "fields": {"character": empty_char}})).await;
    {
        let lock = folder.lock().unwrap();
        let mut snap = folder.written().unwrap();
        let err = super::character::snapshot(&mut snap, &lock, &run_for("EmptyActor"), "default").unwrap_err();
        assert_eq!(err.kind, api::error::Kind::Validation);
        assert!(err.message.contains("<EmptyPhoto>"), "expected ref name in error, got: {}", err.message);
    }

    // 6. Box declaration order independence: a Character declared before its unpinned source still resolves reads.
    let early_char = json!({
        "raws": ["<LaterPhoto>"],
        "rawPins": [null],
        "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]
    });
    chat_tests::make(&api, &project, json!({"name": "EarlyActor", "kind": "image", "exact": true, "fields": {"character": early_char}})).await;
    chat_tests::make(&api, &project, json!({"name": "LaterPhoto", "kind": "image", "exact": true})).await;
    folder.update_lock(|lock| {
        lock.asset_mut("LaterPhoto", "image").versions.push(folder::Version {
            id: "later-v1".into(),
            number: 1,
            files: folder::Files::from([("image".into(), raw2.clone())]),
            ..Default::default()
        });
    }).unwrap();
    {
        let lock = folder.lock().unwrap();
        let doc = Doc::load(folder).unwrap();
        let stand = doc.stand(&lock);
        let early_idx = doc.find("EarlyActor").unwrap();
        let reads = doc.reads_of(early_idx, &stand[early_idx].reads);
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].name, "LaterPhoto");
        assert!(reads[0].key.is_some());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn character_unpinned_raw_rename_copy_and_purge_retention() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, raw1) = plain_tests::stage(root.path()).await;
    let folder = &project.folder;

    let keep_png = |name: &str, bytes: &[u8]| -> (String, String) {
        let p = root.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        let sha = folder.keep(&p).unwrap();
        let rel = format!("{}/{}.png", folder::FILES, folder::hex_of(&sha));
        (sha, rel)
    };
    let (raw2, raw2_rel) = keep_png("take2.png", b"live-take-two");
    let (raw_temp, raw_temp_rel) = keep_png("temp.png", b"ephemeral-unrendered");
    let (face, face_rel) = keep_png("face.png", b"sheet-face");
    let (body, body_rel) = keep_png("body.png", b"sheet-body");

    chat_tests::make(&api, &project, json!({"name": "TempPhoto", "kind": "image", "exact": true})).await;
    folder.update_lock(|lock| {
        for (sha, path) in [(&raw2, &raw2_rel), (&raw_temp, &raw_temp_rel), (&face, &face_rel), (&body, &body_rel)] {
            lock.files.insert(sha.clone(), folder::File { sha256: sha.clone(), path: path.clone(), here: true, ..Default::default() });
        }
        let perf = lock.asset_mut("Performer", "image");
        perf.versions[0].id = "perf-v1".into();
        perf.versions.push(folder::Version {
            id: "perf-v2".into(),
            number: 2,
            files: folder::Files::from([("image".into(), raw2.clone())]),
            ..Default::default()
        });
        lock.asset_mut("TempPhoto", "image").versions.push(folder::Version {
            id: "temp-v1".into(),
            number: 1,
            files: folder::Files::from([("image".into(), raw_temp.clone())]),
            ..Default::default()
        });
    }).unwrap();

    // Character declared with mixed unpinned + pinned refs and a completed take recording raw2 in sources.
    let mixed = json!({
        "raws": ["<Performer>", "<Performer.1>", "<TempPhoto>"],
        "rawPins": [null, {"sha256": raw1, "takeId": "perf-v1"}, null],
        "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]
    });
    chat_tests::make(&api, &project, json!({"name": "Actor", "kind": "image", "exact": true, "fields": {"character": mixed}})).await;
    let take_id = chat_tests::id_of(30);
    let landed = folder::Version {
        id: take_id.clone(),
        number: 1,
        run: Some(301),
        fields: Some(serde_json::Map::from_iter([
            ("character_look".into(), json!("default")),
            ("images".into(), json!([raw2.clone(), raw1.clone()])),
        ])),
        files: folder::Files::from([("body".into(), body.clone()), ("face".into(), face.clone())]),
        ..Default::default()
    };
    folder.update_lock(|lock| {
        lock.asset_mut("Actor", "image").list(landed.clone());
    }).unwrap();
    folder.edit(|written| super::character::attach(written, "Actor", "default", &landed)).unwrap();

    // 1. Rename Performer -> Hero rewrites BOTH `<Performer>` and `<Performer.1>` in character.raws.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    let http = reqwest::Client::new();

    let rename_resp = http.post(format!("{at}/rename")).json(&json!({"from": "Performer", "to": "Hero"})).send().await.unwrap();
    assert!(rename_resp.status().is_success(), "rename failed: {}", rename_resp.text().await.unwrap());
    {
        let written = folder.written().unwrap();
        let c = written.get("Actor").unwrap().get("character").unwrap();
        assert_eq!(c["raws"], json!(["<Hero>", "<Hero.1>", "<TempPhoto>"]));
        assert_eq!(c["rawPins"][0], Value::Null);
        assert_eq!(c["rawPins"][1]["takeId"], json!("perf-v1"));
        assert_eq!(c["rawPins"][2], Value::Null);
        assert_eq!(c["looks"][0]["takes"][0]["sources"], json!([raw2, raw1]));
    }

    // 2. Copy Actor + Hero together remaps both unpinned `<Hero>` and pinned `<Hero.1>` + takeId.
    let copy_resp = http.post(format!("{at}/copies"))
        .json(&json!({"boxes": [{"from": "Actor"}, {"from": "Hero"}]}))
        .send().await.unwrap();
    assert!(copy_resp.status().is_success(), "copy failed: {}", copy_resp.text().await.unwrap());
    let copied: api::calcifer::project::Copied = copy_resp.json().await.unwrap();
    let (actor_copy, hero_copy) = (&copied.made[0].name, &copied.made[1].name);
    {
        let written = folder.written().unwrap();
        let lock = folder.lock().unwrap();
        let hero_copy_v1 = &lock.asset(hero_copy).unwrap().versions[0].id;
        let c = written.get(actor_copy).unwrap().get("character").unwrap();
        assert_eq!(c["raws"], json!([format!("<{hero_copy}>"), format!("<{hero_copy}.1>"), "<TempPhoto>"]));
        assert_eq!(c["rawPins"][0], Value::Null);
        assert_eq!(c["rawPins"][1]["takeId"], json!(hero_copy_v1));
        assert_eq!(c["rawPins"][2], Value::Null);
        assert_eq!(c["looks"][0]["takes"][0]["sources"], json!([raw2, raw1]));
    }

    // 3. Delete Hero, Hero_2, and TempPhoto and purge past undo window:
    //    - raw1 (pinned via rawPins[1] & take.sources) and raw2 (take.sources) stay retained!
    //    - raw_temp (only referenced via unpinned `<TempPhoto>`, never rendered) IS purged!
    for name in ["Hero", hero_copy.as_str(), "TempPhoto"] {
        assert!(http.delete(format!("{at}/assets/{name}")).send().await.unwrap().status().is_success());
    }
    purge::purge(folder, super::now_ms() + purge::window_ms() + 1).unwrap();
    {
        let lock = folder.lock().unwrap();
        let kept = kept_files(&Doc::load(folder).unwrap(), &lock);
        assert!(lock.files.contains_key(&raw1) && kept.contains(&raw1));
        assert!(lock.files.contains_key(&raw2) && kept.contains(&raw2));
        assert!(!lock.files.contains_key(&raw_temp) && !kept.contains(&raw_temp));
    }

    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn character_pinned_raw_pin_stays_authoritative_across_name_reuse() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, sha_a) = plain_tests::stage(root.path()).await;
    let folder = &project.folder;

    let keep_file = |name: &str, bytes: &[u8]| -> (String, String) {
        let p = root.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        let sha = folder.keep(&p).unwrap();
        let ext = std::path::Path::new(name).extension().unwrap().to_str().unwrap();
        let rel = format!("{}/{}.{ext}", folder::FILES, folder::hex_of(&sha));
        (sha, rel)
    };
    let (sha_b, sha_b_rel) = keep_file("replacement.png", b"replacement-photo-bytes");
    let (video_sha, video_rel) = keep_file("replacement.mp4", b"replacement-video-bytes");

    folder.update_lock(|lock| {
        lock.asset_mut("Performer", "image").versions[0].id = "orig-v1".into();
        lock.files.insert(sha_b.clone(), folder::File { sha256: sha_b.clone(), path: sha_b_rel, here: true, ..Default::default() });
        lock.files.insert(video_sha.clone(), folder::File { sha256: video_sha.clone(), path: video_rel, here: true, ..Default::default() });
    }).unwrap();

    let pinned_char = json!({
        "raws": ["<Performer.1>"],
        "rawPins": [{"sha256": sha_a, "takeId": "orig-v1"}],
        "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]
    });
    let pinless_char = json!({
        "raws": ["<Performer.1>"],
        "rawPins": [null],
        "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]
    });
    chat_tests::make(&api, &project, json!({"name": "PinnedActor", "kind": "image", "exact": true, "fields": {"character": pinned_char}})).await;
    chat_tests::make(&api, &project, json!({"name": "PinlessActor", "kind": "image", "exact": true, "fields": {"character": pinless_char}})).await;

    let run_for = |name: &str| -> Runs {
        serde_json::from_value(json!({"names": [name], "character_look": "default", "on": ["rental"], "takes": [chat_tests::id_of(40)]})).unwrap()
    };

    // 1. Delete Performer and reuse the name for a new IMAGE box with a different photo (sha_b).
    //    PinnedActor must stay locked to its saved rawPin (sha_a), while PinlessActor follows live take 1 (sha_b).
    folder.edit(|written| {
        written.removed("Performer")?;
        written.added("Performer", "", json!({"node_kind": "image"}).as_object().unwrap()).map(drop)
    }).unwrap();
    folder.update_lock(|lock| {
        let held = lock.asset_mut("Performer", "image");
        held.versions = vec![folder::Version {
            id: "replacement-img-v1".into(),
            number: 1,
            files: folder::Files::from([("image".into(), sha_b.clone())]),
            ..Default::default()
        }];
    }).unwrap();
    {
        let lock = folder.lock().unwrap();
        let mut snap = folder.written().unwrap();
        super::character::snapshot(&mut snap, &lock, &run_for("PinnedActor"), "default").unwrap();
        assert_eq!(snap.get("PinnedActor").unwrap().get("images"), Some(&json!([sha_a])));

        let mut snap_pinless = folder.written().unwrap();
        super::character::snapshot(&mut snap_pinless, &lock, &run_for("PinlessActor"), "default").unwrap();
        assert_eq!(snap_pinless.get("PinlessActor").unwrap().get("images"), Some(&json!([sha_b])));
    }

    // 2. Replace Performer again with a VIDEO box reusing the same name.
    //    PinnedActor must STILL succeed with sha_a (never fail because of the video replacement),
    //    while PinlessActor fails cleanly because live take 1 is not an image.
    folder.edit(|written| {
        written.removed("Performer")?;
        written.added("Performer", "", json!({"node_kind": "video"}).as_object().unwrap()).map(drop)
    }).unwrap();
    folder.update_lock(|lock| {
        lock.assets.remove(&super::graph::name_key("Performer"));
        let held = lock.asset_mut("Performer", "video");
        held.versions = vec![folder::Version {
            id: "replacement-vid-v1".into(),
            number: 1,
            files: folder::Files::from([("video".into(), video_sha.clone())]),
            ..Default::default()
        }];
    }).unwrap();
    {
        let lock = folder.lock().unwrap();
        let mut snap = folder.written().unwrap();
        super::character::snapshot(&mut snap, &lock, &run_for("PinnedActor"), "default").unwrap();
        assert_eq!(snap.get("PinnedActor").unwrap().get("images"), Some(&json!([sha_a])));

        let mut snap_pinless = folder.written().unwrap();
        let err = super::character::snapshot(&mut snap_pinless, &lock, &run_for("PinlessActor"), "default").unwrap_err();
        assert_eq!(err.kind, api::error::Kind::Validation);
        assert!(err.message.contains("<Performer.1>"), "expected ref name in error, got: {}", err.message);
    }
}
