//! Real asset handlers and native project storage; no provider, model or browser is needed.
use super::*;
use super::super::{db, made_new};
use serde_json::json;

#[test]
fn typed_blank_media_persists_and_tool_removal_keeps_its_words() {
    let root = tempfile::tempdir().unwrap();
    let home_dir = root.path().join("home");
    std::fs::create_dir_all(&home_dir).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "project::assets::tests::typed_nodes_fixture", "--nocapture"])
        .env("COZY_TYPED_NODE_ROOT", root.path())
        .env("HOME", &home_dir)
        .env("USERPROFILE", &home_dir)
        .env("LOCALAPPDATA", &home_dir)
        .output().unwrap();
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

async fn make(api: &Arc<Api>, id: &str, value: Value) -> String {
    let (status, Json(made)) = create(State(api.clone()), Path(id.to_owned()), Ok(Bytes::from(value.to_string()))).await.unwrap();
    assert_eq!(status, StatusCode::CREATED);
    made.name
}

async fn edit(api: &Arc<Api>, id: &str, name: &str, value: Value) {
    let _ = patch(State(api.clone()), Path((id.to_owned(), name.to_owned())), Ok(Bytes::from(value.to_string()))).await.unwrap();
}

#[test]
fn unavailable_tool_recovers_only_prompt_words_and_known_tools_keep_their_schema() {
    let held = Boxed { fields: vec![
        ("description".into(), json!("Leave this metadata alone.")),
        ("negative_prompt".into(), json!("Do not copy this.")),
        ("aspect_ratio".into(), json!("16:9")),
        ("prompt".into(), json!("A street at dawn.")),
    ], ..Default::default() };
    assert_eq!(prompt_field(None, Some(&held)).as_deref(), Some("prompt"));
    assert_eq!(prompt_field(None, None).as_deref(), Some("prompt"));
    assert_eq!(prompt_field(Some(tool::edit().fields), Some(&held)), None);
    let custom = tool::ToolField { field: "story".into(), ty: FieldType::Prompt, ..Default::default() };
    assert_eq!(prompt_field(Some(vec![custom]), Some(&held)).as_deref(), Some("story"));
    let mut no_prompt = held;
    no_prompt.set("prompt", Value::Null);
    assert!(prompt_field(None, Some(&no_prompt)).is_none());
}

#[test]
fn rename_updates_saved_and_pending_authoring_references() {
    let fields: Map<String, Value> = serde_json::from_value(json!({
        "prompt":"Use <image.5> and <image>",
        "tracks":[{"description":"Keep <image.5:2-8> beside <self.2>","duration":12}],
        "models":{"model":{"ref":"author/image-model@1"}}
    })).unwrap();
    let version = folder::Version { number: 7, fields: Some(fields.clone()), ..Default::default() };
    let mut lock = folder::Lock::default();
    lock.asset_mut("video", "video").versions.push(version.clone());
    lock.asset_mut("video", "video").discarded.push(folder::Version { number: 8, ..version.clone() });
    lock.pending.insert("pending".into(), folder::Pending {
        kind: "video".into(), job: "pending".into(), ask: "ask".into(), asset: "video".into(),
        version, run: 0, take: None, words: None, target: folder::Target::default(), stopped: false, box_id: String::new(),
    });
    super::super::renamed(&mut lock, "image", "renamed_image");
    let held = lock.asset("video").unwrap();
    for version in held.on_record().chain(lock.pending.values().map(|pending| &pending.version)) {
        let updated = version.fields.as_ref().unwrap();
        assert_eq!(updated["prompt"], json!("Use <renamed_image.5> and <renamed_image>"));
        assert_eq!(updated["tracks"][0]["description"], json!("Keep <renamed_image.5:2-8> beside <self.2>"));
        assert_eq!(updated["models"], fields["models"]);
    }
    assert_eq!(held.versions[0].number, 7);
    assert_eq!(held.discarded[0].number, 8);
    super::super::renamed(&mut lock, "renamed_image", "image");
    for version in lock.asset("video").unwrap().on_record().chain(lock.pending.values().map(|pending| &pending.version)) {
        assert_eq!(version.fields.as_ref(), Some(&fields), "undoing the rename restores snapshot references");
    }
}

#[test]
fn copy_and_rename_preserve_edit_mention_prefix_and_suffix() {
    let mut written = Written {
        head: vec![],
        boxes: vec![
            Boxed { id: "a".into(), name: "hero".into(), fields: vec![], at: None },
            Boxed {
                id: "b".into(),
                name: "shot".into(),
                fields: vec![("prompt".into(), json!("Relight <edit:hero.2:0-24> using <hero>"))],
                at: None,
            },
        ],
    };
    let copies: BTreeMap<String, String> = BTreeMap::from([("hero".into(), "hero_2".into()), ("shot".into(), "shot_2".into())]);
    let renamed = |inner: &str| {
        mention(inner).and_then(|read| {
            Some(format!("{}{}{}", read.written_prefix(), copies.get(&name_key(read.name))?, read.suffix(inner)))
        })
    };
    written.copied("shot", "shot_2", &renamed).unwrap();
    assert_eq!(
        written.get("shot_2").unwrap().get("prompt"),
        Some(&json!("Relight <edit:hero_2.2:0-24> using <hero_2>"))
    );
}

#[test]
fn rename_then_recreate_name_does_not_inherit_lock_state() {
    let mut lock = folder::Lock::default();
    let version = folder::Version {
        number: 1,
        files: folder::Files::from([("image".to_owned(), "sha256:abc".to_owned())]),
        ..Default::default()
    };
    lock.asset_mut("image_3", "image").versions.push(version);
    super::super::renamed(&mut lock, "image_3", "person_1");
    // Simulate an active walk retaining ("image_3", "person_1") in lock.walk.renames.
    lock.called("image_3", "person_1");
    assert_eq!(
        format::free_of(|name| name_key(name) == name_key("person_1"), &lock, "image_3"),
        "image_3",
        "renamed-away name must be free for a new box"
    );
    assert!(lock.has_stale_claim("image_3"));
    lock.claim("image_3");
    assert!(lock.asset("image_3").is_none(), "newly claimed image_3 must not alias person_1's lock asset");
    assert_eq!(lock.asset("person_1").unwrap().versions.len(), 1, "person_1 keeps its versions intact");

    // Non-versioned remnant (failed/tried/numbered) left under image_3 must also be cleared on claim.
    let remnant = lock.asset_mut("image_3", "image");
    remnant.failed = Some(folder::Failed {
        inputs: Some("in1".into()),
        error: Error::new(Kind::Unavailable, "render_failed", "old failure"),
        run: Some(3),
    });
    remnant.tried = Some(folder::Tried { inputs: "in1".into(), seed: 42 });
    remnant.numbered = 2;
    assert!(lock.has_stale_claim("image_3"));
    lock.claim("image_3");
    assert!(lock.asset("image_3").is_none(), "claim clears stale non-versioned remnants");
}

#[test]
fn typed_nodes_fixture() {
    let Some(root) = std::env::var_os("COZY_TYPED_NODE_ROOT").map(std::path::PathBuf::from) else { return };
    // This fixture dispatches a real render walk. Use Calcifer's worker
    // stack size for the nested dev-mode futures (serve::runtime, cl-1069).
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_stack_size(32 << 20)
        .enable_all().build().unwrap().block_on(typed_nodes(root));
}

async fn typed_nodes(root: std::path::PathBuf) {
    let home = platform::paths::Home::under(&root.join("cozy"));
    home.open().unwrap();
    std::fs::create_dir_all(home.calcifer()).unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config { hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(), ..Default::default() };
    let machines = crate::machines::Machines::start(calcifer.clone(), home, &root, &config);
    let api = crate::api::Api::new(calcifer, machines, "typed-node-fixture");
    let directory = root.join("native-project");
    std::fs::create_dir(&directory).unwrap();
    made_new(&api, &directory, "Typed nodes", false).unwrap();
    let project = api.projects.open(&api, &directory).unwrap();
    let id = project.id.clone();

    for kind in ["image", "video", "audio"] {
        let name = make(&api, &id, json!({"name":kind,"exact":true,"kind":kind,"fields":{}})).await;
        let Json(read) = read(State(api.clone()), Path((id.clone(), name.clone())), Query(Asked { call: false })).await.unwrap();
        assert_eq!(read.asset.kind, kind);
        assert_eq!(read.asset.fields.get(format::NODE_KIND), Some(&json!(kind)));
        assert!(!read.asset.fields.contains_key(format::TEXT));
        let written = project.folder.written().unwrap();
        let held = written.get(&name).unwrap();
        assert!(held.get(format::TEXT).is_none());
        assert!(held.get("tool").is_none());
    }
    make(&api, &id, json!({"name":"note","kind":"text","fields":{"text":"Some words."}})).await;
    let name = make(&api, &id, json!({"name":"edit","tool":"cozy/edit","kind":"image","fields":{"node_kind":"image","fps":24}})).await;
    let doc = Doc::load(&project.folder).unwrap();
    let i = doc.find(&name).unwrap();
    assert_eq!(doc.assets[i].kind, "video");
    assert_eq!(doc.assets[i].node_kind.as_deref(), Some("video"));
    assert!(doc.tool(i) == Some(Tool::Cut));
    assert!(!doc.inputs_of(i).contains_key(format::NODE_KIND));
    assert!(!doc.assets[i].own.contains(format::NODE_KIND));
    assert_eq!(doc.flat_fields(i).get(format::NODE_KIND), Some(&json!("video")));
    edit(&api, &id, "edit", json!({"fields":{"node_kind":"image"}})).await;
    assert_eq!(project.folder.written().unwrap().get("edit").unwrap().get(format::NODE_KIND), Some(&json!("video")));
    edit(&api, &id, "edit", json!({"tool":"","fields":{}})).await;
    assert_eq!(project.folder.written().unwrap().get("edit").unwrap().get(format::NODE_KIND), Some(&json!("video")));
    edit(&api, &id, "edit", json!({"tool":"cozy/edit","fields":{}})).await;
    assert_eq!(project.folder.written().unwrap().get("edit").unwrap().get("tracks"), Some(&json!([{"clips":[]}])));
    let note = doc.find("note").unwrap();
    assert_eq!(doc.assets[note].kind, "text");
    assert_eq!(doc.assets[note].text.as_deref(), Some("Some words."));

    let name = make(&api, &id, json!({"name":"picture","tool":"fixture/image","kind":"image","fields":{"prompt":"Keep these words.","steps":17}})).await;
    let stable_id = project.folder.written().unwrap().get(&name).unwrap().id.clone();
    let doc = Doc::load(&project.folder).unwrap();
    let i = doc.find(&name).unwrap();
    assert!(!doc.inputs_of(i).contains_key(format::NODE_KIND));
    assert!(!doc.assets[i].own.contains(format::NODE_KIND));
    edit(&api, &id, &name, json!({"tool":"","fields":{}})).await;
    let written = project.folder.written().unwrap();
    let held = written.get(&name).unwrap();
    assert_eq!(held.id, stable_id);
    assert_eq!(held.get(format::NODE_KIND), Some(&json!("image")));
    assert_eq!(held.get("prompt"), Some(&json!("Keep these words.")));
    assert!(held.get("steps").is_none());
    assert!(held.get(format::TEXT).is_none());
    let doc = Doc::load(&project.folder).unwrap();
    let i = doc.find(&name).unwrap();
    assert_eq!(doc.assets[i].kind, "image");
    assert!(doc.assets[i].text.is_none());

    // Current projects without this hint retain their old inference until an explicit edit.
    edit(&api, &id, &name, json!({"tool":"fixture/image","fields":{"node_kind":"image","prompt":"Still image words."}})).await;
    edit(&api, &id, &name, json!({"fields":{"node_kind":null}})).await;
    assert!(project.folder.written().unwrap().get(&name).unwrap().get(format::NODE_KIND).is_none());
    let doc = Doc::load(&project.folder).unwrap();
    assert_eq!(doc.assets[doc.find(&name).unwrap()].kind, "image");
    assert!(project.folder.written().unwrap().get(&name).unwrap().get(format::NODE_KIND).is_none(), "reading must not rewrite a current project");
    edit(&api, &id, &name, json!({"tool":"","fields":{}})).await;
    assert_eq!(project.folder.written().unwrap().get(&name).unwrap().get(format::NODE_KIND), Some(&json!("image")));
    assert!(project.folder.written().unwrap().get(&name).unwrap().get(format::TEXT).is_none());

    make(&api, &id, json!({"name":"known_video","tool":"fixture/video","kind":"video","fields":{}})).await;
    make(&api, &id, json!({"name":"known_text","tool":"fixture/text","kind":"text","fields":{}})).await;
    edit(&api, &id, "note", json!({"tool":"fixture/text","fields":{}})).await;
    let doc = Doc::load(&project.folder).unwrap();
    let note = &doc.assets[doc.find("note").unwrap()];
    assert_eq!(note.kind, "text");
    assert_eq!(note.node_kind.as_deref(), Some("text"));
    assert_eq!(note.tool.as_deref(), Some("fixture/text"));
    assert_eq!(note.inputs.get("prompt"), Some(&json!("Some words.")));
    for (name, value) in [
        ("image", json!({"tool":"fixture/video","fields":{}})),
        ("image", json!({"tool":"fixture/video","fields":{"node_kind":"image"}})),
        ("image", json!({"tool":"fixture/text","fields":{}})),
        ("video", json!({"tool":"fixture/text","fields":{}})),
        ("audio", json!({"tool":"fixture/text","fields":{}})),
        ("note", json!({"tool":"fixture/video","fields":{}})),
        ("image", json!({"tool":"cozy/edit","fields":{}})),
        ("audio", json!({"tool":"cozy/edit","fields":{}})),
    ] {
        let before = project.folder.written().unwrap();
        let seq = project.folder.seq();
        let refusal = patch(State(api.clone()), Path((id.clone(), name.to_owned())), Ok(Bytes::from(value.to_string()))).await.err().unwrap();
        assert_eq!(refusal.0.code, "asset_tool_kind");
        assert_eq!(project.folder.written().unwrap(), before, "a rejected model must not change type, tool or words");
        assert_eq!(project.folder.seq(), seq);
    }
    edit(&api, &id, "note", json!({"tool":"","fields":{}})).await;
    let doc = Doc::load(&project.folder).unwrap();
    let note = &doc.assets[doc.find("note").unwrap()];
    assert_eq!(note.kind, "text");
    assert_eq!(note.text.as_deref(), Some("Some words."));
    // A model without cached output metadata still cannot implicitly change the container.
    edit(&api, &id, "image", json!({"tool":"uncached/model","fields":{}})).await;
    let doc = Doc::load(&project.folder).unwrap();
    let image = &doc.assets[doc.find("image").unwrap()];
    assert_eq!(image.kind, "image");
    assert_eq!(image.node_kind.as_deref(), Some("image"));
    // Explicit API conversion is distinct from ordinary model assignment.
    make(&api, &id, json!({"name":"convertible","kind":"image","fields":{}})).await;
    edit(&api, &id, "convertible", json!({"tool":"fixture/video","fields":{"node_kind":"video"}})).await;
    let doc = Doc::load(&project.folder).unwrap();
    assert_eq!(doc.assets[doc.find("convertible").unwrap()].kind, "video");
    make(&api, &id, json!({"name":"convert_edit","tool":"cozy/edit","kind":"video","fields":{}})).await;
    edit(&api, &id, "convert_edit", json!({"tool":"fixture/video","fields":{"node_kind":"video"}})).await;
    let doc = Doc::load(&project.folder).unwrap();
    let converted = &doc.assets[doc.find("convert_edit").unwrap()];
    assert_eq!(converted.node_kind.as_deref(), Some("video"));
    assert_eq!(converted.tool.as_deref(), Some("fixture/video"));

    let before = project.folder.seq();
    let refused = create(State(api.clone()), Path(id.clone()), Ok(Bytes::from(json!({"name":"bad","kind":"image","fields":{"node_kind":"unknown"}}).to_string()))).await.err().unwrap();
    assert_eq!(refused.0.code, "node_kind");
    assert_eq!(project.folder.seq(), before);
    let conn = db::open(&directory.join(db::DB)).unwrap();
    let stored = db::load(&conn, &directory.join(db::DB)).unwrap();
    assert_eq!(stored.written.get("video").unwrap().get(format::NODE_KIND), Some(&json!("video")));
    assert_eq!(stored.written.get("edit").unwrap().get(format::NODE_KIND), Some(&json!("video")));
    assert_eq!(stored.written.get("picture").unwrap().id, stable_id);

    // A real imported file is v1 immediately. New results keep its approval,
    // even when the two versions have identical bytes.
    use base64::Engine as _;
    use sha2::{Digest as _, Sha256};
    let directory = root.join("version-project");
    std::fs::create_dir(&directory).unwrap();
    made_new(&api, &directory, "Version selection", false).unwrap();
    let series = api.projects.open(&api, &directory).unwrap();
    let bytes = base64::engine::general_purpose::STANDARD.decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==").unwrap();
    let path = root.join("original.png");
    std::fs::write(&path, &bytes).unwrap();
    let hash = format!("sha256:{}", hex::encode(Sha256::digest(&bytes)));
    let kept = series.folder.take_held(&path, &hash).unwrap();
    let original = super::super::element(&series, &series.id, "Hei", None, None, kept, true, BTreeMap::new(), &BTreeMap::new()).unwrap();
    let doc = Doc::load(&series.folder).unwrap();
    let at = doc.find(&original.name).unwrap();
    let lock = series.folder.lock().unwrap();
    assert_eq!(lock.asset(&original.name).unwrap().versions.len(), 1);
    assert_eq!(doc.stand(&lock)[at].version(), Some(1));
    assert!(!doc.inputs_of(at).contains_key(format::SELECTED_VERSION));
    assert!(!doc.assets[at].own.contains(format::SELECTED_VERSION));
    drop(lock);
    let landing = super::super::Walk::new(&api, &series);
    let original_fields = serde_json::from_value(json!({
        "prompt":"The original prompt",
        "duration_s":12,
        "models":{"model":{"ref":"author/model@1"}}
    })).unwrap();
    landing.record(None, &original.name, "image", folder::Version {
        files: folder::Files::from([("image".to_owned(), hash.clone())]),
        fields: Some(original_fields),
        tool: Some("fixture/image".to_owned()), ..Default::default()
    }, "version", false, |_, _, _| {}).unwrap();
    let doc = Doc::load(&series.folder).unwrap();
    assert_eq!(doc.stand(&series.folder.lock().unwrap())[at].version(), Some(1));
    series.folder.update_lock(|lock| assert_eq!(lock.number(&original.name, "image"), 3)).unwrap();
    landing.record_free(&original.name, "image", folder::Version {
        number: 3, files: folder::Files::from([("image".to_owned(), hash.clone())]), ..Default::default()
    }, "version", false).unwrap();
    assert_eq!(Doc::load(&series.folder).unwrap().stand(&series.folder.lock().unwrap())[at].version(), Some(1));
    landing.record(None, &original.name, "image", folder::Version {
        files: folder::Files::from([("image".to_owned(), hash.clone())]), ..Default::default()
    }, "version", true, |_, _, _| {}).unwrap();
    assert_eq!(Doc::load(&series.folder).unwrap().stand(&series.folder.lock().unwrap())[at].version(), Some(4));
    let _ = super::super::unpin(State(api.clone()), Path(series.id.clone()), Ok(Bytes::from(json!({"name":original.name}).to_string()))).await.unwrap();
    let unpinned = series.folder.written().unwrap();
    assert!(unpinned.get(&original.name).unwrap().get("approved").is_none());
    assert!(unpinned.get(&original.name).unwrap().get(format::SELECTED_VERSION).is_none());
    let Json(selected) = super::super::approve(State(api.clone()), Path(series.id.clone()), Ok(Bytes::from(json!({"name":original.name,"version":"1"}).to_string()))).await.unwrap();
    assert_eq!(selected.number, 1);
    let doc = Doc::load(&series.folder).unwrap();
    let lock = series.folder.lock().unwrap();
    assert_eq!(doc.stand(&lock)[at].version(), Some(1));
    assert_eq!(doc.version_files(at, 2, &lock).unwrap().get("image"), Some(&hash));
    drop(lock);
    let conn = db::open(&directory.join(db::DB)).unwrap();
    let stored = db::load(&conn, &directory.join(db::DB)).unwrap();
    assert_eq!(stored.written.get(&original.name).unwrap().get(format::SELECTED_VERSION), Some(&json!(1)));
    let Json(joined) = join(State(api.clone()), Path((series.id.clone(), original.name.clone())), Ok(Bytes::from(json!({"source":hash}).to_string()))).await.unwrap();
    assert_eq!(joined.stands, Some(1), "joining another version preserves the approved reference");

    let first = make(&api, &series.id, json!({"name":"first-output","kind":"image","fields":{}})).await;
    landing.record(None, &first, "image", folder::Version {
        files: folder::Files::from([("image".to_owned(), hash.clone())]), ..Default::default()
    }, "version", false, |_, _, _| {}).unwrap();
    // A box's first take is its state, not approved (cl-908).
    let first_doc = Doc::load(&series.folder).unwrap();
    assert_eq!(first_doc.stand(&series.folder.lock().unwrap())[first_doc.find(&first).unwrap()].version(), Some(1));
    assert!(first_doc.assets[first_doc.find(&first).unwrap()].pin.is_none());

    // A current image remains renderable, while a reader's completed selected
    // input is independent of another generation of that image.
    edit(&api, &series.id, &original.name, json!({"tool":"fixture/image","fields":{"prompt":"edit the current image"}})).await;
    let Json(history) = read(State(api.clone()), Path((series.id.clone(), original.name.clone())), Query(Asked { call: false })).await.unwrap();
    let original_request = history.versions.iter().find(|version| version.number == 2).unwrap().fields.as_ref().unwrap();
    assert_eq!(original_request.get("prompt"), Some(&json!("The original prompt")));
    assert_eq!(original_request.get("duration_s"), Some(&json!(12)));
    let conn = db::open(&directory.join(db::DB)).unwrap();
    let stored = db::load(&conn, &directory.join(db::DB)).unwrap();
    assert_eq!(stored.lock.asset(&original.name).unwrap().version(2).unwrap().fields.as_ref(), Some(original_request));
    assert!(history.versions.iter().find(|version| version.number == 1).unwrap().fields.is_none(), "an import has no historical authoring request");
    let source_prompt = format!("Keep <{}.1> exactly", original.name);
    edit(&api, &series.id, &original.name, json!({"fields":{"prompt":source_prompt}})).await;
    let doc = Doc::load(&series.folder).unwrap();
    let lock = series.folder.lock().unwrap();
    let source_at = doc.find(&original.name).unwrap();
    let authored = doc.authoring_fields(source_at);
    let callable: api::interface::Callable = serde_json::from_value(json!({
        "name":"image", "request":{"fields":[{"name":"prompt","type":{"prompt":["image"]}}]}
    })).unwrap();
    let bound = super::super::binder::bind(&super::super::binder::Call {
        name: &original.name, tool: "fixture/image", package: "fixture", title: "Fixture", callable: &callable,
        fields: &authored, reserved: &[], doc: &doc, own: Some(source_at), lock: &lock,
        stand: &doc.stand(&lock), gone: &BTreeSet::new(), pickup: None, inline: &[],
        enhanced: doc.enhanced_in_force(source_at, &doc.stand(&lock)),
    }).unwrap();
    assert_eq!(authored.get("prompt"), Some(&json!(source_prompt)));
    assert_eq!(bound.payload["prompt"]["text"], json!(source_prompt));
    assert!(bound.payload["prompt"]["references"].is_array(), "binding genuinely produces a structured Prompt");
    drop(lock);
    let hint = make(&api, &series.id, json!({"name":"source_hint","kind":"text","fields":{"text":"reference notes"}})).await;
    landing.record(None, &original.name, "image", folder::Version {
        files: folder::Files::from([("image".to_owned(), hash.clone())]),
        fields: Some(serde_json::from_value(json!({"prompt":format!("Use <{hint}>"),"notes":[{"description":format!("Keep <{hint}>")}]})).unwrap()),
        ..Default::default()
    }, "version", false, |_, _, _| {}).unwrap();
    let snapshot_number = series.folder.lock().unwrap().asset(&original.name).unwrap().versions.last().unwrap().number;
    super::super::rename_now(&series, &series.id, api::calcifer::project::Rename { from: hint, to: "renamed_hint".into() }).unwrap();
    let Json(history) = read(State(api.clone()), Path((series.id.clone(), original.name.clone())), Query(Asked { call: false })).await.unwrap();
    let renamed_fields = history.versions.iter().find(|version| version.number == snapshot_number).unwrap().fields.as_ref().unwrap();
    assert_eq!(renamed_fields["prompt"], json!("Use <renamed_hint>"));
    assert_eq!(renamed_fields["notes"][0]["description"], json!("Keep <renamed_hint>"), "a history-only reference follows a node with no versions of its own");
    let reader = make(&api, &series.id, json!({"name":"reader","tool":"fixture/video","kind":"video","fields":{"prompt":format!("<{}>", original.name)}})).await;
    {
        use super::super::{AskedText, Graph, Named, Now, Turn, walker};
        let lock = series.folder.lock().unwrap();
        let mut reading = AskedText::new(Doc::load(&series.folder).unwrap());
        let mut graph = Graph::default();
        let background = folder::Ask { id: "background-image".into(), ..Default::default() };
        let jobs = graph.add(&background.id, &mut Now { reading: &mut reading, lock: &lock }, &walker::Asked {
            takes: vec![Named { key: "image-next".into(), asset: original.name.clone(), approve: true, reads: BTreeSet::new() }]
        });
        graph.go(jobs[0]);
        let video = folder::Ask { id: "named-video".into(), ..Default::default() };
        let jobs = graph.add(&video.id, &mut Now { reading: &mut reading, lock: &lock }, &walker::Asked {
            takes: vec![Named { key: "video-next".into(), asset: reader.clone(), approve: true, reads: BTreeSet::new() }]
        });
        assert!(graph.jobs[jobs[0]].needs.is_empty(), "a selected image does not wait for a background generation");
        assert_eq!(graph.turn(jobs[0], &mut Now { reading: &mut reading, lock: &lock }), Turn::Go);
        // Canceled between its turn and its quote, it doesn't wait for another turn, and its render is over.
        graph.go(jobs[0]);
        assert_eq!(graph.cancel(|name, _| name == reader), (vec![], jobs.clone()));
        assert!(!graph.put_back(jobs[0]));
        assert!(!graph.ready(usize::MAX).contains(&jobs[0]) && !graph.owes(&video.id));
    }

    // Landing a same-byte replacement must not even change the frozen version number.
    let (digest, json) = series.folder.written().unwrap().snapshot();
    series.folder.keep_snapshot(&digest, &json).unwrap();
    let snapshot = folder::Ask { id: "selected-snapshot".into(), digest, ..Default::default() };
    series.folder.update_walk(|walk| walk.walk.asks.push(snapshot.clone())).unwrap();
    let frozen_version = || {
        let walk = series.folder.walk_now().unwrap();
        let ask = walk.walk.asks.iter().find(|ask| ask.id == snapshot.id).unwrap();
        let doc = Doc::asked(&series.folder, &series.folder.asked(ask).unwrap()).unwrap();
        doc.stand(&series.folder.lock().unwrap())[doc.find(&original.name).unwrap()].version()
    };
    let walk = super::super::Walk::new(&api, &series);
    walk.select_asked(&snapshot.id, &original.name, 2, &hash).unwrap();
    assert_eq!(frozen_version(), Some(1));
    series.folder.update_walk(|walk| { let left: Vec<_> = walk.walk.asks.iter().filter(|ask| ask.id != snapshot.id).cloned().collect(); walk.walk.asks = left.into(); }).unwrap();

    let empty = make(&api, &series.id, json!({"name":"unfinished","tool":"fixture/image","kind":"image","fields":{"prompt":"its first image"}})).await;
    let waiting = make(&api, &series.id, json!({"name":"waiting","tool":"fixture/video","kind":"video","fields":{"prompt":format!("<{}>", empty)}})).await;
    // Only named boxes render (cl-1192). A reader alone cannot summon
    // an unfinished dependency. Verify its turn with the real project graph.
    {
        use super::super::{AskedText, Graph, Named, Now, Turn, walker};
        let lock = series.folder.lock().unwrap();
        let doc = Doc::load(&series.folder).unwrap();
        let missing = doc.find(&empty).unwrap();
        let mut reading = AskedText::new(doc);
        let mut now = Now { reading: &mut reading, lock: &lock };
        let mut graph = Graph::default();
        let jobs = graph.add("reader-only", &mut now, &walker::Asked {
            takes: vec![Named { key: "reader-only".into(), asset: waiting.clone(), approve: false, reads: BTreeSet::new() }],
        });
        assert_eq!(jobs.len(), 1);
        assert!(graph.jobs[jobs[0]].needs.is_empty());
        assert_eq!(graph.turn(jobs[0], &mut now), Turn::Unread { read: missing });
    }
    // Explicitly requesting the unfinished source makes its reader wait.
    let names = [&original.name, &reader, &empty, &waiting];
    let (_, Json(asked)) = super::super::runs(State(api.clone()), Path(series.id.clone()), Ok(Bytes::from(json!({"names":names,"on":["local"]}).to_string()))).await.unwrap();
    assert_eq!(asked.added, 4);
    let reader_job = asked.board.jobs.iter().find(|job| job.asset == reader).unwrap();
    assert!(reader_job.needs.is_empty(), "{reader_job:?}");
    let waiting_job = asked.board.jobs.iter().find(|job| job.asset == waiting).unwrap();
    assert_eq!(waiting_job.needs, vec![empty], "{waiting_job:?}");

    // Renaming a box with non-versioned lock state (failed/tried/numbered) and recreating its old name
    // must move the lock state to the renamed box and leave the recreated box completely fresh.
    let reused = make(&api, &series.id, json!({"name":"image_3","exact":true,"tool":"fixture/image","kind":"image","fields":{"prompt":"old prompt"}})).await;
    series.folder.update_lock(|lock| {
        let held = lock.asset_mut(&reused, "image");
        held.failed = Some(folder::Failed {
            inputs: Some("deadbeef".into()),
            error: Error::new(Kind::Unavailable, "render_failed", "old failure"),
            run: Some(9),
        });
        held.tried = Some(folder::Tried { inputs: "deadbeef".into(), seed: 777 });
        held.numbered = 1;
    }).unwrap();
    super::super::rename_now(&series, &series.id, api::calcifer::project::Rename { from: reused, to: "person_1".into() }).unwrap();
    let fresh = make(&api, &series.id, json!({"name":"image_3","exact":true,"tool":"fixture/image","kind":"image","fields":{}})).await;
    assert_eq!(fresh, "image_3");
    let lock = series.folder.lock().unwrap();
    assert!(lock.asset("image_3").is_none(), "fresh image_3 must not inherit old lock state");
    assert_eq!(lock.asset("person_1").and_then(|held| held.failed.as_ref()).map(|f| f.error.message.as_str()), Some("old failure"));
    assert_eq!(lock.asset("person_1").and_then(|held| held.tried.as_ref()).map(|t| t.seed), Some(777));
    drop(lock);
    let Json(fresh_read) = read(State(api.clone()), Path((series.id.clone(), "image_3".into())), Query(Asked { call: false })).await.unwrap();
    let Json(person_read) = read(State(api.clone()), Path((series.id.clone(), "person_1".into())), Query(Asked { call: false })).await.unwrap();
    assert!(fresh_read.asset.failure.is_none());
    assert!(fresh_read.versions.is_empty());
    assert!(fresh_read.asset.fields.get("prompt").is_none());
    assert_eq!(person_read.asset.fields.get("prompt"), Some(&json!("old prompt")));
    api.down().await.unwrap();
}

#[test]
fn patched_typed_splices_dot_containing_enhanced_model_key() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join(db::DB);
    db::create(&db_path, &db::Stored::default(), &[], &[]).unwrap();
    db::set_identity(&mut db::open(&db_path).unwrap(), &db_path, "test-enh", "Test Enh", None).unwrap();
    let folder = folder::Folder::at(dir.path());
    folder
        .act(|| {
            folder.edit(|written| {
                written
                    .added(
                        "shot",
                        "flux.3-klein/image",
                        &Map::from_iter([
                            ("prompt".to_owned(), json!("a fox")),
                            (
                                "enhanced".to_owned(),
                                json!({
                                    "flux.3-klein/image": {
                                        "prompt": "a red fox in snow"
                                    }
                                }),
                            ),
                        ]),
                    )
                    .map(drop)
            })
        })
        .unwrap();

    let heads = folder.reading_document(|_, heads| heads).unwrap();
    let ready = PatchReady {
        validated_tool: None,
        incoming: None,
        start: None,
        words: Words::default(),
    };
    let patch_req = AssetPatch {
        fields: Map::new(),
        tool: None,
        made_on: BTreeMap::new(), after: None,
        typed: Some(api::calcifer::project::Typed {
            heads,
            fields: BTreeMap::from([
                (
                    "enhanced.flux.3-klein/image.prompt".to_owned(),
                    vec![api::calcifer::project::Splice {
                        at: 2,
                        delete: 3,
                        insert: "silver".into(),
                    }],
                ),
                (
                    "enhanced.flux.3-klein/image.negative_prompt".to_owned(),
                    vec![api::calcifer::project::Splice {
                        at: 0,
                        delete: 0,
                        insert: "blurry, watermark".into(),
                    }],
                ),
            ]),
            to: BTreeMap::new(),
        }),
    };
    patched(&folder, "shot", &patch_req, &ready).unwrap();

    let written = folder.written().unwrap();
    let enhanced = written.get("shot").unwrap().get("enhanced").unwrap();
    assert_eq!(enhanced["flux.3-klein/image"]["prompt"], json!("a silver fox in snow"));
    assert_eq!(enhanced["flux.3-klein/image"]["negative_prompt"], json!("blurry, watermark"));
}

/// Words typed on an older project end in the row they were typed in, wherever it is now, beside what another wrote in it, and a second try
/// of the same edit adds nothing. If the row is gone, that's said, and nothing is written.
#[test]
fn typed_words_follow_their_row() {
    let row = |prompt: &str| json!({"prompt": prompt, "duration": 4});
    let typed = |rows: Value, seen: Value| {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join(db::DB);
        db::create(&db_path, &db::Stored::default(), &[], &[]).unwrap();
        db::set_identity(&mut db::open(&db_path).unwrap(), &db_path, "test-row", "Test", None).unwrap();
        let folder = folder::Folder::at(dir.path());
        let shots = |rows: Value| Map::from_iter([("shots".to_owned(), rows)]);
        folder.act(|| folder.edit(|written| written.added("shot", "a/b", &shots(json!([row("a fox"), row("it rains"), row("the end")]))).map(drop))).unwrap();
        let heads = folder.reading_document(|_, heads| heads).unwrap();
        folder.act(|| folder.edit(|written| written.set("shot", &shots(rows.clone())).map(drop))).unwrap();
        let ready = PatchReady { validated_tool: None, incoming: None, start: None, words: Words::default() };
        let path = "shots.1.prompt".to_owned();
        let asked = AssetPatch {
            fields: Map::new(),
            tool: None,
            made_on: BTreeMap::new(), after: None,
            typed: Some(api::calcifer::project::Typed {
                heads,
                fields: BTreeMap::from([(path.clone(), vec![api::calcifer::project::Splice { at: 8, delete: 0, insert: " hard".into() }])]),
                to: BTreeMap::from([(path, "it rains hard".to_owned())]),
            }),
        };
        for _ in 0..2 {
            let refused = patched(&folder, "shot", &asked, &ready).map(drop).map_err(|error| error.code.to_string()).err();
            assert_eq!(refused.as_deref(), seen.is_null().then_some("words_moved"));
            let held = folder.written().unwrap().get("shot").unwrap().get("shots").cloned().unwrap();
            assert_eq!(held, if seen.is_null() { rows.clone() } else { seen.clone() });
        }
    };
    typed(json!([row("a fox"), row("new"), row("it rains"), row("the end")]), json!([row("a fox"), row("new"), row("it rains hard"), row("the end")]));
    typed(json!([row("it rains"), row("the end")]), json!([row("it rains hard"), row("the end")]));
    typed(json!([row("new"), row("a fox"), row("it rains"), row("the end")]), json!([row("new"), row("a fox"), row("it rains hard"), row("the end")]));
    // Automerge's `parents` panics in a debug build for an item with none left after it.
    for left in [json!([row("a fox"), row("the end")]), json!([row("a fox")]), json!([])] {
        typed(left, Value::Null);
    }
}


fn sha_of(seed: char) -> String {
    format!("sha256:{}", std::iter::repeat_n(seed, 64).collect::<String>())
}

fn copy_project(root: &std::path::Path) -> (Arc<Api>, Arc<Project>) {
    let api = super::super::migrate_tests::build_test_api(root);
    let dir = root.join("copy-project");
    std::fs::create_dir(&dir).unwrap();
    made_new(&api, &dir, "Copy bindings", false).unwrap();
    let project = api.projects.open(&api, &dir).unwrap();
    (api, project)
}

async fn copy_boxes(api: &Arc<Api>, id: &str, names: &[&str]) -> Vec<String> {
    let body = json!({ "boxes": names.iter().map(|from| json!({"from": from})).collect::<Vec<_>>() });
    let (status, Json(copied)) = copy(State(api.clone()), Path(id.to_owned()), Ok(Bytes::from(body.to_string()))).await.unwrap();
    assert_eq!(status, StatusCode::CREATED);
    copied.made.into_iter().map(|m| m.name).collect()
}

fn seed_file(dir: &std::path::Path, lock: &mut folder::Lock, sha: &str, ext: &str, frames: u64) {
    let hex = folder::hex_of(sha);
    let path = format!("{}/{hex}.{ext}", folder::FILES);
    std::fs::create_dir_all(dir.join(folder::FILES)).unwrap();
    std::fs::write(dir.join(&path), b"stub").unwrap();
    lock.files.insert(sha.to_owned(), folder::File {
        sha256: sha.to_owned(),
        path,
        here: true,
        frames,
        ..Default::default()
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copy_remaps_character_and_raw_pins_for_copied_sources_only() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = copy_project(root.path());
    let folder = &project.folder;
    let (photo_sha, ext_sha) = (sha_of('1'), sha_of('2'));
    let (face1, body1, face2, body2, win_body) = (sha_of('a'), sha_of('b'), sha_of('c'), sha_of('d'), sha_of('e'));
    make(&api, &project.id, json!({"name": "Photo", "exact": true, "kind": "image", "fields": {}})).await;
    make(&api, &project.id, json!({"name": "ExternalPhoto", "exact": true, "kind": "image", "fields": {}})).await;
    make(&api, &project.id, json!({"name": "Actor", "exact": true, "kind": "image", "fields": {}})).await;
    folder.update_lock(|lock| {
        for sha in [&photo_sha, &ext_sha, &face1, &body1, &face2, &body2, &win_body] {
            seed_file(&folder.dir, lock, sha, "png", 0);
        }
        // Two versions with identical bytes prove exact ID remapping (never nearby-take matching).
        lock.asset_mut("Photo", "image").versions = vec![
            folder::Version { id: "photo-v1".into(), number: 1, files: folder::Files::from([("image".into(), photo_sha.clone())]), ..Default::default() },
            folder::Version { id: "photo-v2".into(), number: 2, files: folder::Files::from([("image".into(), photo_sha.clone())]), ..Default::default() },
        ];
        lock.asset_mut("ExternalPhoto", "image").versions = vec![
            folder::Version { id: "ext-v1".into(), number: 1, files: folder::Files::from([("image".into(), ext_sha.clone())]), ..Default::default() },
        ];
        lock.asset_mut("Actor", "image").versions = vec![
            folder::Version { id: "actor-def-1".into(), number: 1, files: folder::Files::from([("face".into(), face1.clone()), ("body".into(), body1.clone())]), ..Default::default() },
            folder::Version { id: "actor-def-2".into(), number: 2, files: folder::Files::from([("face".into(), face2.clone()), ("body".into(), body2.clone())]), ..Default::default() },
            folder::Version { id: "actor-win-1".into(), number: 3, files: folder::Files::from([("image".into(), win_body.clone())]), ..Default::default() },
        ];
    }).unwrap();
    let character = json!({
        "raws": ["<Photo.1>", "<ExternalPhoto.1>"],
        "rawPins": [
            {"sha256": photo_sha, "takeId": "photo-v1"},
            {"sha256": ext_sha, "takeId": "ext-v1"}
        ],
        "looks": [
            {
                "id": "default", "name": "Default", "prompt": "", "approved": "actor-def-2",
                "takes": [
                    {"id": "actor-def-1", "face": face1, "body": body1, "description": "first", "prompt": ""},
                    {"id": "actor-def-2", "face": face2, "body": body2, "description": "second", "prompt": ""}
                ]
            },
            {
                "id": "look-winter", "name": "Winter", "sourceLookId": "default", "fromTakeId": "actor-def-1",
                "prompt": "Wool coat", "approved": "actor-win-1",
                "takes": [
                    {"id": "actor-win-1", "face": face1, "body": win_body, "description": "Wool coat", "prompt": "Wool coat"}
                ]
            }
        ]
    });
    folder.edit(|written| {
        let held = written.get_mut("Actor")?;
        held.set("approved", json!(folder::prefix_of(&body2)));
        held.set(format::SELECTED_VERSION, json!(2));
        held.set(format::SELECTED_VERSION_ID, json!("actor-def-2"));
        held.set("character", character.clone());
        Ok(())
    }).unwrap();

    // Copying Actor alone remaps its own takes/looks/selected_version_id and leaves external rawPins untouched.
    let [solo] = copy_boxes(&api, &project.id, &["Actor"]).await.try_into().unwrap();
    let written = folder.written().unwrap();
    let lock = folder.lock().unwrap();
    let solo_versions = &lock.asset(&solo).unwrap().versions;
    let (d1, d2, w1) = (&solo_versions[0].id, &solo_versions[1].id, &solo_versions[2].id);
    assert_ne!(d1, "actor-def-1");
    assert_ne!(d2, "actor-def-2");
    assert_ne!(w1, "actor-win-1");
    let held = written.get(&solo).unwrap();
    assert_eq!(held.get(format::SELECTED_VERSION_ID), Some(&json!(d2)));
    let c = held.get("character").unwrap();
    assert_eq!(c["looks"][0]["id"], json!("default"));
    assert_eq!(c["looks"][0]["approved"], json!(d2));
    assert_eq!(c["looks"][0]["takes"][0]["id"], json!(d1));
    assert_eq!(c["looks"][0]["takes"][1]["id"], json!(d2));
    assert_eq!(c["looks"][0]["takes"][0]["face"], json!(face1));
    assert_eq!(c["looks"][0]["takes"][0]["body"], json!(body1));
    assert_eq!(c["looks"][1]["id"], json!("look-winter"));
    assert_eq!(c["looks"][1]["sourceLookId"], json!("default"));
    assert_eq!(c["looks"][1]["fromTakeId"], json!(d1));
    assert_eq!(c["looks"][1]["approved"], json!(w1));
    assert_eq!(c["looks"][1]["takes"][0]["id"], json!(w1));
    assert_eq!(c["raws"], json!(["<Photo.1>", "<ExternalPhoto.1>"]));
    assert_eq!(c["rawPins"][0]["takeId"], json!("photo-v1"));
    assert_eq!(c["rawPins"][1]["takeId"], json!("ext-v1"));
    // Original Actor retains its own take IDs untouched.
    assert_eq!(written.get("Actor").unwrap().get("character"), Some(&character));
    // Derived Look snapshot and Look resolution work directly on the copy.
    let mut snap = written.clone();
    let runs: api::calcifer::project::Runs = serde_json::from_value(json!({"names": [&solo], "character_look": "look-winter", "on": ["local"]})).unwrap();
    super::super::character::snapshot(&mut snap, &lock, &runs, "look-winter").unwrap();
    assert_eq!(snap.get(&solo).unwrap().get("face"), Some(&json!(face1)));
    assert_eq!(snap.get(&solo).unwrap().get("body"), Some(&json!(body1)));
    let doc = Doc::load(folder).unwrap();
    let solo_asset = &doc.assets[doc.find(&solo).unwrap()];
    assert_eq!(solo_asset.select_look(None).unwrap().take, d2.as_str());
    assert_eq!(solo_asset.select_look(mention(&format!("{solo}.Winter"))).unwrap().take, w1.as_str());
    drop((written, lock));

    // Copying Actor and Photo together in BOTH selection orders remaps Photo's raw mention and takeId.
    for order in [["Actor", "Photo"], ["Photo", "Actor"]] {
        let made = copy_boxes(&api, &project.id, &order).await;
        let (actor_copy, photo_copy) = if order[0] == "Actor" { (&made[0], &made[1]) } else { (&made[1], &made[0]) };
        let written = folder.written().unwrap();
        let lock = folder.lock().unwrap();
        let photo_versions = &lock.asset(photo_copy).unwrap().versions;
        let (p1, p2) = (&photo_versions[0].id, &photo_versions[1].id);
        assert_ne!(p1, "photo-v1");
        assert_ne!(p2, "photo-v2");
        let actor_versions = &lock.asset(actor_copy).unwrap().versions;
        let c = written.get(actor_copy).unwrap().get("character").unwrap();
        assert_eq!(c["raws"], json!([format!("<{photo_copy}.1>"), "<ExternalPhoto.1>"]), "order {order:?}");
        assert_eq!(c["rawPins"][0]["takeId"], json!(p1), "order {order:?}");
        assert_eq!(c["rawPins"][1]["takeId"], json!("ext-v1"), "order {order:?}");
        assert_eq!(c["looks"][0]["approved"], json!(actor_versions[1].id), "order {order:?}");
        assert_eq!(c["looks"][1]["fromTakeId"], json!(actor_versions[0].id), "order {order:?}");
    }
    api.down().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copy_remaps_video_timeline_take_id_only_for_copied_sources() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = copy_project(root.path());
    let folder = &project.folder;
    let (src_sha, edit_sha) = (sha_of('3'), sha_of('4'));
    make(&api, &project.id, json!({"name": "SourceClip", "exact": true, "kind": "video", "fields": {}})).await;
    make(&api, &project.id, json!({"name": "EditClip", "exact": true, "kind": "video", "fields": {}})).await;
    make(&api, &project.id, json!({"name": "BlankClip", "exact": true, "kind": "video", "fields": {}})).await;
    folder.update_lock(|lock| {
        seed_file(&folder.dir, lock, &src_sha, "mp4", 120);
        seed_file(&folder.dir, lock, &edit_sha, "mp4", 120);
        lock.asset_mut("SourceClip", "video").versions = vec![
            folder::Version { id: "src-v1".into(), number: 1, files: folder::Files::from([("video".into(), src_sha.clone())]), ..Default::default() },
            folder::Version { id: "src-v2".into(), number: 2, files: folder::Files::from([("video".into(), src_sha.clone())]), ..Default::default() },
        ];
        lock.asset_mut("EditClip", "video").versions = vec![
            folder::Version { id: "edit-v1".into(), number: 1, files: folder::Files::from([("video".into(), edit_sha.clone())]), ..Default::default() },
        ];
    }).unwrap();
    let timeline = |take_id: Option<&str>, prompt: &str| json!({
        "version": 1,
        "fps": {"num": 24, "den": 1},
        "frames": 96,
        "source": {"at": 0, "in": 0, "out": 48, "take_id": take_id, "sha256": src_sha},
        "generate": [{"id": "g1", "start": 48, "end": 96, "prompt": prompt, "cut": false}]
    });
    edit(&api, &project.id, "SourceClip", json!({"fields": {format::VIDEO_TIMELINE: timeline(Some("src-v1"), "continue")}})).await;
    edit(&api, &project.id, "EditClip", json!({"fields": {format::VIDEO_TIMELINE: timeline(Some("src-v1"), "match <SourceClip>")}})).await;
    edit(&api, &project.id, "BlankClip", json!({"fields": {format::VIDEO_TIMELINE: {
        "version": 1, "fps": {"num": 24, "den": 1}, "frames": 48, "source": null,
        "generate": [{"id": "g1", "start": 0, "end": 48, "prompt": "from scratch", "cut": true}]
    }}})).await;

    // Copying SourceClip alone remaps its self-pinned timeline take_id to its own new take.
    let [src_solo] = copy_boxes(&api, &project.id, &["SourceClip"]).await.try_into().unwrap();
    let written = folder.written().unwrap();
    let lock = folder.lock().unwrap();
    let new_src_v1 = lock.asset(&src_solo).unwrap().versions[0].id.clone();
    assert_ne!(new_src_v1, "src-v1");
    let src_tl = written.get(&src_solo).unwrap().get(format::VIDEO_TIMELINE).unwrap();
    assert_eq!(src_tl["source"]["take_id"], json!(new_src_v1));
    assert_eq!(src_tl["source"]["sha256"], json!(src_sha));
    super::super::video_timeline::check(folder, Some("video"), src_tl, None).unwrap();
    drop((written, lock));

    // Copying EditClip alone keeps its pin to the uncopied SourceClip take.
    let [edit_solo] = copy_boxes(&api, &project.id, &["EditClip"]).await.try_into().unwrap();
    let written = folder.written().unwrap();
    let edit_tl = written.get(&edit_solo).unwrap().get(format::VIDEO_TIMELINE).unwrap();
    assert_eq!(edit_tl["source"]["take_id"], json!("src-v1"));
    assert_eq!(edit_tl["generate"][0]["prompt"], json!("match <SourceClip>"));
    drop(written);

    // Copying EditClip and SourceClip together in BOTH orders remaps both take_id and prompt mention.
    for order in [["EditClip", "SourceClip"], ["SourceClip", "EditClip"]] {
        let made = copy_boxes(&api, &project.id, &order).await;
        let (edit_copy, src_copy) = if order[0] == "EditClip" { (&made[0], &made[1]) } else { (&made[1], &made[0]) };
        let written = folder.written().unwrap();
        let lock = folder.lock().unwrap();
        let copied_src_v1 = lock.asset(src_copy).unwrap().versions[0].id.clone();
        assert_ne!(copied_src_v1, "src-v1");
        let tl = written.get(edit_copy).unwrap().get(format::VIDEO_TIMELINE).unwrap();
        assert_eq!(tl["source"]["take_id"], json!(copied_src_v1), "order {order:?}");
        assert_eq!(tl["generate"][0]["prompt"], json!(format!("match <{src_copy}>")), "order {order:?}");
        super::super::video_timeline::check(folder, Some("video"), tl, None).unwrap();
    }

    // Source-less timelines copy cleanly without inventing a take_id.
    let [blank_copy] = copy_boxes(&api, &project.id, &["BlankClip"]).await.try_into().unwrap();
    assert_eq!(folder.written().unwrap().get(&blank_copy).unwrap().get(format::VIDEO_TIMELINE).unwrap()["source"], Value::Null);
    api.down().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copy_handles_old_copies_and_empty_ids_safely() {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = copy_project(root.path());
    let folder = &project.folder;
    let (photo_sha, face, body, vid_sha) = (sha_of('5'), sha_of('6'), sha_of('7'), sha_of('8'));
    for (name, kind) in [("OldPhoto", "image"), ("OldActor", "image"), ("OldVideo", "video"), ("EmptyIds", "image"), ("EmptyVideo", "video")] {
        make(&api, &project.id, json!({"name": name, "exact": true, "kind": kind, "fields": {}})).await;
    }
    folder.update_lock(|lock| {
        for sha in [&photo_sha, &face, &body] {
            seed_file(&folder.dir, lock, sha, "png", 0);
        }
        seed_file(&folder.dir, lock, &vid_sha, "mp4", 120);
        lock.asset_mut("OldPhoto", "image").versions = vec![
            folder::Version { id: "old-photo-live".into(), number: 1, files: folder::Files::from([("image".into(), photo_sha.clone())]), ..Default::default() },
        ];
        lock.asset_mut("OldActor", "image").versions = vec![
            folder::Version { id: "old-actor-live".into(), number: 1, files: folder::Files::from([("face".into(), face.clone()), ("body".into(), body.clone())]), ..Default::default() },
        ];
        lock.asset_mut("OldVideo", "video").versions = vec![
            folder::Version { id: "old-video-live".into(), number: 1, files: folder::Files::from([("video".into(), vid_sha.clone())]), ..Default::default() },
        ];
        // Legacy versions with empty IDs must never collide or match empty pins.
        lock.asset_mut("EmptyIds", "image").versions = vec![
            folder::Version { id: String::new(), number: 1, files: folder::Files::from([("image".into(), photo_sha.clone())]), ..Default::default() },
            folder::Version { id: String::new(), number: 2, files: folder::Files::from([("image".into(), photo_sha.clone())]), ..Default::default() },
        ];
        lock.asset_mut("EmptyVideo", "video").versions = vec![
            folder::Version { id: String::new(), number: 1, files: folder::Files::from([("video".into(), vid_sha.clone())]), ..Default::default() },
        ];
    }).unwrap();
    folder.edit(|written| {
        let photo = written.get_mut("OldPhoto")?;
        photo.set("approved", json!(folder::prefix_of(&photo_sha)));
        photo.set(format::SELECTED_VERSION, json!(1));
        photo.set(format::SELECTED_VERSION_ID, json!("stale-photo-orig"));

        let actor = written.get_mut("OldActor")?;
        actor.set(format::SELECTED_VERSION_ID, json!("stale-actor-orig"));
        actor.set("character", json!({
            "raws": ["<OldPhoto.1>"],
            "rawPins": [{"sha256": photo_sha, "takeId": "stale-raw-orig"}],
            "looks": [
                {"id": "default", "name": "Default", "prompt": "", "approved": "stale-actor-orig",
                 "takes": [{"id": "stale-actor-orig", "face": face, "body": body, "description": "old", "prompt": ""}]},
                {"id": "look-2", "name": "Evening", "sourceLookId": "default", "fromTakeId": "stale-actor-orig",
                 "prompt": "Jacket", "takes": []}
            ]
        }));

        let video = written.get_mut("OldVideo")?;
        video.set(format::VIDEO_TIMELINE, json!({
            "version": 1, "fps": {"num": 24, "den": 1}, "frames": 96,
            "source": {"at": 0, "in": 0, "out": 48, "take_id": "stale-video-orig", "sha256": vid_sha},
            "generate": [{"id": "g1", "start": 48, "end": 96, "prompt": "keep", "cut": false}]
        }));

        let empty = written.get_mut("EmptyIds")?;
        empty.set(format::SELECTED_VERSION_ID, json!(""));
        empty.set("character", json!({
            "raws": ["<OldPhoto.1>"],
            "rawPins": [{"sha256": photo_sha, "takeId": ""}],
            "looks": [{"id": "default", "name": "Default", "prompt": "", "approved": "",
                "takes": [{"id": "", "face": face, "body": body, "description": "", "prompt": ""}]}]
        }));

        let empty_vid = written.get_mut("EmptyVideo")?;
        empty_vid.set(format::VIDEO_TIMELINE, json!({
            "version": 1, "fps": {"num": 24, "den": 1}, "frames": 96,
            "source": {"at": 0, "in": 0, "out": 48, "take_id": "", "sha256": vid_sha},
            "generate": []
        }));
        Ok(())
    }).unwrap();

    // Copying stale pre-fix copies preserves their stale IDs without guessing nearby takes.
    let made = copy_boxes(&api, &project.id, &["OldActor", "OldPhoto", "OldVideo", "EmptyIds", "EmptyVideo"]).await;
    let [actor2, photo2, video2, empty2, empty_vid2]: [String; 5] = made.try_into().unwrap();
    let written = folder.written().unwrap();
    let lock = folder.lock().unwrap();
    let a2 = written.get(&actor2).unwrap();
    assert_eq!(a2.get(format::SELECTED_VERSION_ID), Some(&json!("stale-actor-orig")));
    let c2 = a2.get("character").unwrap();
    assert_eq!(c2["looks"][0]["approved"], json!("stale-actor-orig"));
    assert_eq!(c2["looks"][0]["takes"][0]["id"], json!("stale-actor-orig"));
    assert_eq!(c2["looks"][1]["fromTakeId"], json!("stale-actor-orig"));
    assert_eq!(c2["raws"], json!([format!("<{photo2}.1>")]));
    assert_eq!(c2["rawPins"][0]["takeId"], json!("stale-raw-orig"));
    // Old copy remains valid for Look resolution and derived Look snapshotting.
    let mut snap = written.clone();
    let runs: api::calcifer::project::Runs = serde_json::from_value(json!({"names": [&actor2], "character_look": "look-2", "on": ["local"]})).unwrap();
    super::super::character::snapshot(&mut snap, &lock, &runs, "look-2").unwrap();

    let v2_tl = written.get(&video2).unwrap().get(format::VIDEO_TIMELINE).unwrap().clone();
    assert_eq!(v2_tl["source"]["take_id"], json!("stale-video-orig"));
    // Editing spans on the copied old video keeps the existing source valid via `prior`.
    let mut edited_tl = v2_tl.clone();
    edited_tl["generate"][0]["prompt"] = json!("updated span");
    super::super::video_timeline::check(folder, Some("video"), &edited_tl, Some(&v2_tl)).unwrap();

    // Empty IDs remain empty on pins while copied lock versions receive distinct non-empty IDs.
    let empty_versions = &lock.asset(&empty2).unwrap().versions;
    assert!(!empty_versions[0].id.is_empty() && !empty_versions[1].id.is_empty());
    assert_ne!(empty_versions[0].id, empty_versions[1].id);
    let e2 = written.get(&empty2).unwrap();
    assert_eq!(e2.get(format::SELECTED_VERSION_ID), Some(&json!("")));
    assert_eq!(e2.get("character").unwrap()["looks"][0]["approved"], json!(""));
    assert_eq!(e2.get("character").unwrap()["looks"][0]["takes"][0]["id"], json!(""));
    assert_eq!(e2.get("character").unwrap()["rawPins"][0]["takeId"], json!(""));
    assert_eq!(written.get(&empty_vid2).unwrap().get(format::VIDEO_TIMELINE).unwrap()["source"]["take_id"], json!(""));
    drop((written, lock));

    // Discarding the approved version of an old copy with a stale selected_version_id still unapproves it.
    let Json(moved) = discard(State(api.clone()), Path((project.id.clone(), "OldPhoto".into(), "1".into()))).await.unwrap();
    assert_eq!(moved.stands, None);
    let old_photo = folder.written().unwrap();
    assert!(old_photo.get("OldPhoto").unwrap().get("approved").is_none());
    assert!(old_photo.get("OldPhoto").unwrap().get(format::SELECTED_VERSION_ID).is_none());
    api.down().await.unwrap();
}
