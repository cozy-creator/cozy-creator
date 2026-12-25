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
