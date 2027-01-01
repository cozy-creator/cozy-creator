//! Scoped history tests (`cl-1842`): deterministic
//! canvas vs. node-local scope classification, rename invariance, isolated undo/redo stacks,
//! and per-scope retention.
use std::collections::BTreeMap;

use api::calcifer::project::{AssetMade, History, HistoryStepped, State as ProjectState};
use serde_json::{Value, json};

use super::{super::plain_tests, *};

struct Page {
    http: reqwest::Client,
    at: String,
}

impl Page {
    async fn of(api: &Arc<Api>, id: &str) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{id}", listener.local_addr().unwrap());
        let routes = super::super::routes(api).with_state(api.clone());
        tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        Self { http: reqwest::Client::new(), at }
    }

    async fn get_state(&self) -> ProjectState {
        let resp = self.http.get(&self.at).send().await.unwrap();
        assert!(resp.status().is_success(), "GET state: {}", resp.status());
        resp.json().await.unwrap()
    }

    async fn history(&self, scope: Option<&str>) -> History {
        let url = match scope {
            Some(scope) => format!("{}/history?limit=200&scope={scope}", self.at),
            None => format!("{}/history?limit=200", self.at),
        };
        let resp = self.http.get(url).send().await.unwrap();
        assert!(resp.status().is_success(), "GET history: {}", resp.status());
        resp.json().await.unwrap()
    }

    async fn post_json<T: serde::de::DeserializeOwned>(&self, path: &str, body: Value) -> T {
        let resp = self.http.post(format!("{}/{path}", self.at)).json(&body).send().await.unwrap();
        let status = resp.status();
        let text = resp.text().await.unwrap();
        assert!(status.is_success(), "POST {path} -> {status}: {text}");
        serde_json::from_str(&text).unwrap()
    }

    async fn patch_json(&self, path: &str, body: Value) {
        let resp = self.http.patch(format!("{}/{path}", self.at)).json(&body).send().await.unwrap();
        let status = resp.status();
        let text = resp.text().await.unwrap();
        assert!(status.is_success(), "PATCH {path} -> {status}: {text}");
    }

    async fn delete(&self, path: &str) {
        let resp = self.http.delete(format!("{}/{path}", self.at)).send().await.unwrap();
        let status = resp.status();
        let text = resp.text().await.unwrap();
        assert!(status.is_success(), "DELETE {path} -> {status}: {text}");
    }

    async fn step(&self, way: &str, body: Value) -> HistoryStepped {
        self.post_json(&format!("history/{way}"), body).await
    }

    async fn step_raw(&self, way: &str, body: Value) -> (reqwest::StatusCode, Value) {
        let resp = self.http.post(format!("{}/history/{way}", self.at)).json(&body).send().await.unwrap();
        let status = resp.status();
        let text = resp.text().await.unwrap();
        (status, serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text })))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pre_scope_v1_db_migrates_non_destructively_and_infers_legacy_scopes() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("legacy_project");
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join(db::DB);

    let box_a = Boxed {
        id: "box-alpha".into(),
        name: "AlphaRenamed".into(),
        fields: vec![("prompt".into(), json!("after rename"))],
        at: None,
    };
    let box_b = Boxed {
        id: "box-beta".into(),
        name: "Beta".into(),
        fields: vec![("prompt".into(), json!("beta prompt"))],
        at: None,
    };
    let written = Written { head: vec![], boxes: vec![box_a.clone(), box_b.clone()] };
    let stored = db::Stored { written: Arc::new(written), ..Default::default() };

    let by = json!(By { via: "page".into(), client: Some("tab1".into()) }).to_string();
    let mk_op = |id: u64, changes: Value| db::OpRow {
        uid: format!("legacy-{id}"),
        id,
        at_ms: 1000 + id as i64,
        by: by.clone(),
        words: format!("op {id}"),
        edits: "[]".into(),
        changes: changes.to_string(),
        undone: None,
        scope: String::new(),
    };
    let legacy_ops = vec![
        // 1. Canvas: add Alpha
        mk_op(1, json!([{ "kind": "asset", "name": "Alpha", "before": null, "after": { "id": "box-alpha", "name": "Alpha", "fields": [] } }])),
        // 2. Node Alpha (before rename!): edit prompt on Alpha
        mk_op(2, json!([{ "kind": "fields", "name": "Alpha", "fields": { "prompt": [null, "before rename"] } }])),
        // 3. Canvas: rename Alpha -> AlphaRenamed
        mk_op(3, json!([{ "kind": "renamed", "from": "Alpha", "to": "AlphaRenamed" }])),
        // 4. Node Alpha (after rename): edit prompt on AlphaRenamed
        mk_op(4, json!([{ "kind": "fields", "name": "AlphaRenamed", "fields": { "prompt": ["before rename", "after rename"] } }])),
        // 5. Canvas: move Beta on canvas
        mk_op(5, json!([{ "kind": "card", "name": "Beta", "before": null, "after": { "x": 10.0, "y": 20.0 } }])),
        // 6. Canvas: multi-node fields edit touching AlphaRenamed and Beta
        mk_op(6, json!([
            { "kind": "fields", "name": "AlphaRenamed", "fields": { "seed": [null, 1] } },
            { "kind": "fields", "name": "Beta", "fields": { "seed": [null, 2] } }
        ])),
    ];
    db::create(&db_path, &stored, &legacy_ops, &[]).unwrap();
    {
        let mut conn = db::open(&db_path).unwrap();
        db::set_identity(&mut conn, &db_path, "proj-legacy", "Legacy", None).unwrap();
    }

    // Open in Calcifer and verify legacy rows infer exact canvas vs node:<box_id> scopes.
    let api = super::super::migrate_tests::build_test_api(root.path());
    let project = api.projects.open(&api, &dir).unwrap();
    let page = Page::of(&api, &project.id).await;

    let canvas = page.history(Some(SCOPE_CANVAS)).await;
    let canvas_ids: Vec<&str> = canvas.entries.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(canvas_ids, vec!["legacy-6", "legacy-5", "legacy-3", "legacy-1"]);
    assert!(canvas.entries.iter().all(|e| e.scope == SCOPE_CANVAS));

    let alpha = page.history(Some("node:box-alpha")).await;
    let alpha_ids: Vec<&str> = alpha.entries.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(alpha_ids, vec!["legacy-4", "legacy-2"], "pre-rename and post-rename edits both map to node:box-alpha");
    assert!(alpha.entries.iter().all(|e| e.scope == "node:box-alpha"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canvas_and_node_scopes_classify_persist_and_survive_rename() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;

    // Create two nodes on canvas -> canvas scope, AssetMade carries stable id.
    let made_a: AssetMade = page
        .post_json("assets", json!({ "name": "NodeA", "tool": "", "fields": { "text": "" }, "at": { "x": 100.0, "y": 50.0, "w": 240.0 } }))
        .await;
    let made_b: AssetMade = page
        .post_json("assets", json!({ "name": "NodeB", "tool": "", "fields": { "text": "" }, "at": { "x": 450.0, "y": 50.0, "w": 240.0 } }))
        .await;
    assert!(!made_a.id.is_empty());
    assert!(!made_b.id.is_empty());

    let state = page.get_state().await;
    assert_eq!(state.assets.iter().find(|a| a.name == "NodeA").unwrap().id, made_a.id);
    assert_eq!(state.assets.iter().find(|a| a.name == "NodeB").unwrap().id, made_b.id);

    let scope_a = format!("node:{}", made_a.id);

    // Move NodeA on canvas -> canvas scope.
    page.patch_json("canvas", json!({ "cards": { "NodeA": { "x": 220.0, "y": 80.0, "w": 240.0 } } })).await;
    // Edit NodeA's text -> node:<idA> scope.
    page.patch_json("assets/NodeA", json!({ "fields": { "text": "draft 1" } })).await;
    // Rename NodeA -> FightScene -> canvas scope.
    let _: Value = page.post_json("rename", json!({ "from": "NodeA", "to": "FightScene" })).await;
    // Edit FightScene's text -> SAME node:<idA> scope!
    page.patch_json("assets/FightScene", json!({ "fields": { "text": "draft 2" } })).await;
    // Delete NodeB -> canvas scope.
    page.delete("assets/NodeB").await;

    let canvas = page.history(Some(SCOPE_CANVAS)).await;
    assert!(canvas.entries.iter().all(|e| e.scope == SCOPE_CANVAS));
    let canvas_words: Vec<&str> = canvas.entries.iter().map(|e| e.words.as_str()).collect();
    assert!(canvas_words.iter().any(|w| w.contains("Deleted NodeB")), "{canvas_words:?}");
    assert!(canvas_words.iter().any(|w| w.contains("Renamed NodeA to FightScene")), "{canvas_words:?}");
    assert!(canvas_words.iter().any(|w| w.contains("Moved NodeA")), "{canvas_words:?}");
    assert!(canvas_words.iter().any(|w| w.contains("Added NodeA")), "{canvas_words:?}");
    assert!(!canvas_words.iter().any(|w| w.contains("Set text")), "node-internal edits must never appear in canvas scope: {canvas_words:?}");

    let node_a = page.history(Some(&scope_a)).await;
    assert_eq!(node_a.entries.len(), 2, "pre-rename and post-rename internal edits share node:<idA>: {:?}", node_a.entries);
    assert!(node_a.entries.iter().all(|e| e.scope == scope_a));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canvas_and_node_undo_redo_are_strictly_isolated_with_independent_redos() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;

    let made_a: AssetMade = page
        .post_json("assets", json!({ "name": "NodeA", "tool": "", "fields": { "text": "" }, "at": { "x": 100.0, "y": 100.0, "w": 240.0 } }))
        .await;
    let made_b: AssetMade = page
        .post_json("assets", json!({ "name": "NodeB", "tool": "", "fields": { "text": "" }, "at": { "x": 500.0, "y": 100.0, "w": 240.0 } }))
        .await;
    let scope_a = format!("node:{}", made_a.id);
    let scope_b = format!("node:{}", made_b.id);

    // Canvas move on NodeA: x=100 -> x=300.
    page.patch_json("canvas", json!({ "cards": { "NodeA": { "x": 300.0, "y": 100.0, "w": 240.0 } } })).await;

    // Node-internal edits on NodeA and NodeB.
    page.patch_json("assets/NodeA", json!({ "fields": { "text": "alpha-1" } })).await;
    page.patch_json("assets/NodeA", json!({ "fields": { "text": "alpha-2" } })).await;
    page.patch_json("assets/NodeB", json!({ "fields": { "text": "beta-1" } })).await;
    page.patch_json("assets/NodeB", json!({ "fields": { "text": "beta-2" } })).await;

    let text_of = |name: &str| {
        project
            .folder
            .written()
            .unwrap()
            .get(name)
            .and_then(|b| b.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    let card_x = |name: &str| {
        project
            .folder
            .canvas()
            .unwrap()
            .get(&name_key(name))
            .map(|row| row.card.x)
            .unwrap()
    };

    // 1. Focus Undo on NodeA (even with explicit entry + scope while NodeB has newer edits):
    // reverts ONLY NodeA's "alpha-2" -> "alpha-1", leaving NodeB and Canvas untouched.
    let hist_a = page.history(Some(&scope_a)).await;
    let stepped = page
        .step("undo", json!({ "entry": hist_a.undo, "scope": scope_a }))
        .await;
    assert!(!stepped.already);
    assert!(stepped.redo.is_some());
    assert_eq!(text_of("NodeA"), "alpha-1");
    assert_eq!(text_of("NodeB"), "beta-2");
    assert_eq!(card_x("NodeA"), 300.0);

    // 2. Edit NodeB after NodeA's undo — must NOT clear NodeA's Redo stack!
    tokio::time::sleep(std::time::Duration::from_millis(3)).await;
    page.patch_json("assets/NodeB", json!({ "fields": { "text": "beta-3" } })).await;
    let hist_a_after_b = page.history(Some(&scope_a)).await;
    assert!(hist_a_after_b.redo.is_some(), "editing NodeB must not clear NodeA's Redo");
    let hist_b = page.history(Some(&scope_b)).await;
    assert_eq!(hist_b.entries.len(), 3, "NodeB tracks only its own 3 internal edits");

    // 3. Focus Redo on NodeA restores "alpha-2", leaving NodeB at "beta-3".
    let redone_a = page.step("redo", json!({ "scope": scope_a })).await;
    assert!(!redone_a.already);
    assert_eq!(text_of("NodeA"), "alpha-2");
    assert_eq!(text_of("NodeB"), "beta-3");
    assert_eq!(card_x("NodeA"), 300.0);

    // 4. Canvas free-roam Undo reverts ONLY the canvas move (300 -> 100), NEVER NodeA or NodeB text!
    let undone_canvas = page.step("undo", json!({ "scope": SCOPE_CANVAS })).await;
    assert!(!undone_canvas.already);
    assert!(undone_canvas.redo.is_some());
    assert_eq!(card_x("NodeA"), 100.0);
    assert_eq!(text_of("NodeA"), "alpha-2");
    assert_eq!(text_of("NodeB"), "beta-3");

    // 5. Edit inside NodeA after Canvas Undo — must NOT clear Canvas Redo!
    tokio::time::sleep(std::time::Duration::from_millis(3)).await;
    page.patch_json("assets/NodeA", json!({ "fields": { "text": "alpha-3" } })).await;
    let canvas_hist = page.history(Some(SCOPE_CANVAS)).await;
    assert!(canvas_hist.redo.is_some(), "editing inside NodeA must not clear Canvas Redo");

    // 6. Canvas free-roam Redo restores the canvas move (100 -> 300), leaving NodeA at "alpha-3"!
    let redone_canvas = page.step("redo", json!({ "scope": SCOPE_CANVAS })).await;
    assert!(!redone_canvas.already);
    assert_eq!(card_x("NodeA"), 300.0);
    assert_eq!(text_of("NodeA"), "alpha-3");
    assert_eq!(text_of("NodeB"), "beta-3");
}

#[test]
fn per_scope_retention_keeps_canvas_entries_when_one_node_exceeds_200_edits() {
    let written = Written {
        head: vec![],
        boxes: vec![Boxed { id: "node-a".into(), name: "NodeA".into(), fields: vec![], at: None }],
    };
    let by = By { via: "page".into(), client: Some("tab".into()) };
    let mut entries = Vec::new();

    // Record 3 canvas entries.
    for i in 0..3u32 {
        let change = Change::Card {
            name: "NodeA".into(),
            before: Some(Card { x: f64::from(i * 10), y: 0.0, w: None, collapsed: false }),
            after: Some(Card { x: f64::from((i + 1) * 10), y: 0.0, w: None, collapsed: false }),
        };
        let _ = add(&mut entries, by.clone(), vec![], None, vec![change], &written, None);
    }

    // Record 215 edits inside NodeA (> KEPT_PER_SCOPE = 200).
    for i in 0..215u32 {
        let change = Change::Fields {
            name: "NodeA".into(),
            fields: BTreeMap::from([("prompt".into(), (json!(format!("p{i}")), json!(format!("p{}", i + 1))))]),
            draft: None,
        };
        let _ = add(&mut entries, by.clone(), vec![], None, vec![change], &written, None);
    }

    let canvas_count = entries.iter().filter(|e| e.scope == SCOPE_CANVAS).count();
    let node_a_count = entries.iter().filter(|e| e.scope == "node:node-a").count();
    assert_eq!(canvas_count, 3, "heavy node-local editing must never evict canvas entries");
    assert_eq!(node_a_count, KEPT_PER_SCOPE, "overflowing node scope caps cleanly at KEPT_PER_SCOPE");
}

/// What was deleted outstays the limits, of the canvas and in all, only while its box can come back; and the last edit always stays, so that it can be undone.
#[test]
fn a_deletion_outstays_the_others_only_while_its_box_can_come_back() {
    let boxes = (0..11).map(|n| Boxed { id: format!("id-{n}"), name: format!("Box{n}"), fields: vec![], at: None }).collect();
    let written = Written { head: vec![], boxes };
    let by = By { via: "page".into(), client: None };
    let gone = |n: usize| Change::Asset { name: format!("Gone{n}"), before: Some(Boxed { id: format!("gone-{n}"), name: format!("Gone{n}"), fields: vec![], at: None }), after: None };
    let moved = || Change::Renamed { from: "a".into(), to: "b".into() };
    let typed = |n: usize| Change::Fields { name: format!("Box{n}"), fields: BTreeMap::from([("prompt".into(), (json!("a"), json!("b")))]), draft: None };
    for (over, stays) in [(false, true), (true, false)] {
        let mut entries = vec![];
        let did = |change: Change, entries: &mut Vec<Entry>| drop(add(entries, by.clone(), vec![], None, vec![change], &written, None));
        did(gone(0), &mut entries);
        if over {
            entries[0].at_ms -= super::super::purge::window_ms() + 1000;
        }
        (0..KEPT_PER_SCOPE + 30).for_each(|_| did(moved(), &mut entries));
        let there = |entries: &[Entry]| entries.iter().any(|entry| entry.changes == [gone(0)]);
        assert_eq!((there(&entries), entries.len()), (stays, KEPT_PER_SCOPE + usize::from(stays)));
        (0..11 * KEPT_PER_SCOPE).for_each(|n| did(typed(n % 11), &mut entries));
        assert_eq!((there(&entries), entries.len()), (stays, KEPT_TOTAL + usize::from(stays)));
    }
    // A take stays in reach for as long as it's off its box, however much is done after it, and no longer.
    let take = |before, after| Change::Take { name: "Box0".into(), id: "take-1".into(), number: 1, noun: "take".into(), before, after };
    for came_back in [false, true] {
        let mut entries = vec![];
        let did = |change: Change, entries: &mut Vec<Entry>| drop(add(entries, by.clone(), vec![], None, vec![change], &written, None));
        did(take(Took::Listed, Took::Discarded), &mut entries);
        entries[0].at_ms -= super::super::purge::window_ms() + 1000;
        if came_back {
            did(take(Took::Discarded, Took::Listed), &mut entries);
        }
        (0..12 * KEPT_PER_SCOPE).for_each(|n| did(typed(n % 11), &mut entries));
        assert_eq!(entries.iter().any(|entry| entry.changes == [take(Took::Listed, Took::Discarded)]), !came_back);
    }
    // As many deletions as are kept, and one more edit.
    let mut entries = vec![];
    (0..KEPT_PER_SCOPE).for_each(|n| drop(add(&mut entries, by.clone(), vec![], None, vec![gone(n)], &written, None)));
    drop(add(&mut entries, by.clone(), vec![], None, vec![moved()], &written, None));
    assert_eq!((entries.len(), &entries[KEPT_PER_SCOPE].changes[..]), (KEPT_PER_SCOPE + 1, &[moved()][..]));
}

#[test]
fn scope_classification_handles_take_metadata_inplace_asset_and_cozy_edit_merges() {
    let box_a = Boxed { id: "id-a".into(), name: "NodeA".into(), fields: vec![], at: None };
    let box_b = Boxed { id: "id-b".into(), name: "NodeB".into(), fields: vec![], at: None };
    let legacy = Boxed { id: String::new(), name: "LegacyBox".into(), fields: vec![], at: None };
    let written = Written { head: vec![], boxes: vec![box_a.clone(), box_b.clone(), legacy] };

    assert_eq!(
        scope_of(&[Change::Take { name: "NodeA".into(), id: "t1".into(), number: 1, noun: "take".into(), before: Took::Listed, after: Took::Discarded }], &written),
        "node:id-a"
    );
    assert_eq!(
        scope_of(&[Change::Metadata { name: "NodeA".into(), id: "t1".into(), number: 1, noun: "take".into(), output: "video".into(), before: Map::new(), after: Map::new() }], &written),
        "node:id-a"
    );
    assert_eq!(
        scope_of(&[Change::Asset { name: "NodeA".into(), before: Some(box_a.clone()), after: Some(box_a.clone()) }], &written),
        "node:id-a"
    );
    assert_eq!(
        scope_of(&[Change::Fields { name: "LegacyBox".into(), fields: BTreeMap::from([("prompt".into(), (Value::Null, json!("hi")))]), draft: None }], &written),
        "node_name:legacybox"
    );
    // Merge boxes (Take on A + delete B) -> canvas.
    assert_eq!(
        scope_of(&[
            Change::Take { name: "NodeA".into(), id: "t2".into(), number: 2, noun: "version".into(), before: Took::Absent, after: Took::Listed },
            Change::Asset { name: "NodeB".into(), before: Some(box_b.clone()), after: None },
        ], &written),
        SCOPE_CANVAS
    );
    // Cozy-Edit joining: single-node Fields + Fields stays node:id-a; adding a Card or second node promotes to canvas.
    let by = By { via: "page".into(), client: Some("tab".into()) };
    let mut entries = Vec::new();
    let f1 = Change::Fields { name: "NodeA".into(), fields: BTreeMap::from([("prompt".into(), (Value::Null, json!("a")))]), draft: None };
    let f2 = Change::Fields { name: "NodeA".into(), fields: BTreeMap::from([("seed".into(), (Value::Null, json!(1)))]), draft: None };
    add(&mut entries, by.clone(), vec!["e1".into()], None, vec![f1], &written, None);
    assert_eq!(entries[0].scope, "node:id-a");
    add(&mut entries, by.clone(), vec!["e1".into()], None, vec![f2], &written, None);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].scope, "node:id-a");
    let card = Change::Card { name: "NodeA".into(), before: None, after: Some(Card { x: 1.0, y: 2.0, w: None, collapsed: false }) };
    add(&mut entries, by, vec!["e1".into()], None, vec![card], &written, None);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].scope, SCOPE_CANVAS);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pre_rename_node_edits_undo_redo_across_renames_and_never_hit_reused_name() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;

    let made_a: AssetMade = page
        .post_json("assets", json!({ "name": "NodeA", "tool": "", "fields": { "text": "" }, "at": { "x": 100.0, "y": 50.0, "w": 240.0 } }))
        .await;
    let _: AssetMade = page
        .post_json("assets", json!({ "name": "Other", "tool": "", "fields": { "text": "" }, "at": { "x": 450.0, "y": 50.0, "w": 240.0 } }))
        .await;
    let scope_a = format!("node:{}", made_a.id);

    let text_of = |name: &str| {
        project
            .folder
            .written()
            .unwrap()
            .get(name)
            .and_then(|b| b.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };

    // Pre-rename edit on NodeA referencing <Other>.
    page.patch_json("assets/NodeA", json!({ "fields": { "text": "draft 1 <Other>" } })).await;
    // Rename both NodeA -> FightScene and Other -> OtherRenamed on canvas.
    let _: Value = page.post_json("rename", json!({ "from": "NodeA", "to": "FightScene" })).await;
    let _: Value = page.post_json("rename", json!({ "from": "Other", "to": "OtherRenamed" })).await;
    assert_eq!(text_of("FightScene"), "draft 1 <OtherRenamed>");

    // Create a brand-new box reusing the old name "NodeA" with matching text to prove ID isolation!
    let made_new_a: AssetMade = page
        .post_json("assets", json!({ "name": "NodeA", "tool": "", "fields": { "text": "" }, "at": { "x": 700.0, "y": 50.0, "w": 240.0 } }))
        .await;
    assert_ne!(made_new_a.id, made_a.id);
    page.patch_json("assets/NodeA", json!({ "fields": { "text": "new box untouched" } })).await;

    // Post-rename edit on FightScene.
    page.patch_json("assets/FightScene", json!({ "fields": { "text": "draft 2 <OtherRenamed>" } })).await;

    // 1. Focus Undo #1 on FightScene reverts draft 2 -> draft 1.
    let u1 = page.step("undo", json!({ "scope": scope_a })).await;
    assert!(!u1.already);
    assert!(u1.undo.is_some(), "pre-rename edit must remain undoable after rename");
    assert_eq!(text_of("FightScene"), "draft 1 <OtherRenamed>");
    assert_eq!(text_of("NodeA"), "new box untouched");

    // 2. Focus Undo #2 on FightScene undoes the PRE-RENAME draft 1 edit on FightScene, NOT the new NodeA!
    let u2 = page.step("undo", json!({ "scope": scope_a })).await;
    assert!(!u2.already);
    assert_eq!(text_of("FightScene"), "");
    assert_eq!(text_of("NodeA"), "new box untouched");

    // 3. Focus Redo #1 on FightScene restores draft 1 <OtherRenamed> on FightScene!
    let r1 = page.step("redo", json!({ "scope": scope_a })).await;
    assert!(!r1.already);
    assert_eq!(text_of("FightScene"), "draft 1 <OtherRenamed>");
    assert_eq!(text_of("NodeA"), "new box untouched");

    // 3b. Undo Focus draft 1, then undo Other -> OtherRenamed on canvas, then Redo Focus draft 1:
    // must restore <Other>, NOT a stale <OtherRenamed> mention!
    let u2_again = page.step("undo", json!({ "scope": scope_a })).await;
    assert!(!u2_again.already);
    assert_eq!(text_of("FightScene"), "");
    // Undo NodeA creation (untouched? No, NodeA was edited! So undo Other -> OtherRenamed directly by entry id).
    let canvas_hist = page.history(Some(SCOPE_CANVAS)).await;
    let rename_other_id = canvas_hist
        .entries
        .iter()
        .find(|e| e.words == "Renamed Other to OtherRenamed")
        .unwrap()
        .id
        .clone();
    let u_other = page.step("undo", json!({ "entry": rename_other_id, "scope": SCOPE_CANVAS })).await;
    assert!(!u_other.already);
    let r1_after_unrename = page.step("redo", json!({ "scope": scope_a })).await;
    assert!(!r1_after_unrename.already);
    assert_eq!(
        text_of("FightScene"),
        "draft 1 <Other>",
        "re-projecting un-rewritten entry must restore <Other> after Other's rename is undone"
    );

    // 4. Delete FightScene (idA): node:<idA> must report no undo head and NEVER touch the new NodeA!
    page.delete("assets/FightScene").await;
    let hist_deleted = page.history(Some(&scope_a)).await;
    assert_eq!(hist_deleted.undo, None, "deleted box's scope must never match a new box reusing its old name");
    assert_eq!(text_of("NodeA"), "new box untouched");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canvas_undo_refuses_created_box_with_node_edits_without_skipping_older_canvas_entry() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;

    let card_x = |name: &str| {
        project
            .folder
            .canvas()
            .unwrap()
            .get(&name_key(name))
            .map(|row| row.card.x)
    };
    let text_of = |name: &str| {
        project
            .folder
            .written()
            .unwrap()
            .get(name)
            .and_then(|b| b.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };

    // Earlier canvas history: create NodeB and move it to x=320.
    let _: AssetMade = page
        .post_json("assets", json!({ "name": "NodeB", "tool": "", "fields": { "text": "" }, "at": { "x": 100.0, "y": 50.0, "w": 240.0 } }))
        .await;
    page.patch_json("canvas", json!({ "cards": { "NodeB": { "x": 320.0, "y": 50.0, "w": 240.0 } } })).await;

    // Step 1: Create NodeA on canvas (paired Asset + Card), then edit NodeA in Focus.
    let made_a: AssetMade = page
        .post_json("assets", json!({ "name": "NodeA", "tool": "", "fields": { "text": "" }, "at": { "x": 500.0, "y": 80.0, "w": 240.0 } }))
        .await;
    let create_a_id = page.history(Some(SCOPE_CANVAS)).await.undo.unwrap();
    let scope_a = format!("node:{}", made_a.id);

    page.patch_json("assets/NodeA", json!({ "fields": { "text": "an hour of work" } })).await;
    assert_eq!(text_of("NodeA"), "an hour of work");

    // Step 2: Exit Focus — canvas undo_head MUST remain create_a_id (must NOT silently skip to NodeB's move).
    let canvas_hist = page.history(Some(SCOPE_CANVAS)).await;
    assert_eq!(
        canvas_hist.undo.as_deref(),
        Some(create_a_id.as_str()),
        "undo_head(Some(\"canvas\")) must stop on protected creation instead of skipping to older canvas move"
    );

    // Unnamed canvas Undo must return 409 Conflict with reason, leaving NodeA, its card, and NodeB untouched.
    let (status, body) = page.step_raw("undo", json!({ "scope": SCOPE_CANVAS })).await;
    assert_eq!(status, reqwest::StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["code"], "history_conflict", "{body}");
    assert!(
        body["error"]["message"].as_str().unwrap_or_default().contains("NodeA has changed since. Delete it instead."),
        "expected clear refusal message, got: {body}"
    );
    assert_eq!(text_of("NodeA"), "an hour of work");
    assert_eq!(card_x("NodeA"), Some(500.0), "paired Change::Card must not undo and orphan NodeA off-canvas");
    assert_eq!(card_x("NodeB"), Some(320.0), "older canvas move must not be silently undone");

    // Named canvas Undo (exact payload sent by Web UI) must return the same 409 Conflict refusal.
    let (status_named, body_named) = page
        .step_raw("undo", json!({ "entry": create_a_id, "scope": SCOPE_CANVAS }))
        .await;
    assert_eq!(status_named, reqwest::StatusCode::CONFLICT, "{body_named}");
    assert_eq!(body_named["error"]["code"], "history_conflict", "{body_named}");
    assert!(
        body_named["error"]["message"].as_str().unwrap_or_default().contains("NodeA has changed since. Delete it instead."),
        "{body_named}"
    );
    assert_eq!(text_of("NodeA"), "an hour of work");
    assert_eq!(card_x("NodeA"), Some(500.0));
    assert_eq!(card_x("NodeB"), Some(320.0));

    // Step 3: Moving another box on canvas still keeps NodeA safe; deleting NodeA is a reversible canvas entry.
    page.patch_json("canvas", json!({ "cards": { "NodeB": { "x": 420.0, "y": 50.0, "w": 240.0 } } })).await;
    page.delete("assets/NodeA").await;
    assert!(project.folder.written().unwrap().get("NodeA").is_none());
    let restored = page.step("undo", json!({ "scope": SCOPE_CANVAS })).await;
    assert!(!restored.already);
    assert_eq!(text_of("NodeA"), "an hour of work");

    // Converse: undoing all node-local edits inside a created box restores clean canvas creation undo.
    let made_c: AssetMade = page
        .post_json("assets", json!({ "name": "NodeC", "tool": "", "fields": { "text": "" }, "at": { "x": 700.0, "y": 80.0, "w": 240.0 } }))
        .await;
    let scope_c = format!("node:{}", made_c.id);
    page.patch_json("assets/NodeC", json!({ "fields": { "text": "temp draft" } })).await;
    let (blocked_status, _) = page.step_raw("undo", json!({ "scope": SCOPE_CANVAS })).await;
    assert_eq!(blocked_status, reqwest::StatusCode::CONFLICT);

    let _ = page.step("undo", json!({ "scope": scope_c })).await;
    let undone_c = page.step("undo", json!({ "scope": SCOPE_CANVAS })).await;
    assert!(!undone_c.already);
    assert!(project.folder.written().unwrap().get("NodeC").is_none());
    assert_eq!(card_x("NodeC"), None);
    assert_eq!(page.history(Some(&scope_a)).await.entries.len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canvas_undo_refuses_created_box_with_rendered_or_pending_take_and_no_field_edits() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;

    let card_x = |name: &str| {
        project
            .folder
            .canvas()
            .unwrap()
            .get(&name_key(name))
            .map(|row| row.card.x)
    };

    // Earlier canvas move on NodeB.
    let _: AssetMade = page
        .post_json("assets", json!({ "name": "NodeB", "tool": "", "fields": { "text": "" }, "at": { "x": 100.0, "y": 50.0, "w": 240.0 } }))
        .await;
    page.patch_json("canvas", json!({ "cards": { "NodeB": { "x": 260.0, "y": 50.0, "w": 240.0 } } })).await;

    // Create NodeA with NO subsequent field edits, then land a rendered take in lock.
    let made_a: AssetMade = page
        .post_json("assets", json!({ "name": "NodeA", "tool": "cozy/auto", "kind": "image", "at": { "x": 480.0, "y": 80.0, "w": 240.0 } }))
        .await;
    let create_a_id = page.history(Some(SCOPE_CANVAS)).await.undo.unwrap();
    let scope_a = format!("node:{}", made_a.id);
    assert!(page.history(Some(&scope_a)).await.entries.is_empty(), "precondition: zero field edits on NodeA");

    project
        .folder
        .update_lock(|lock| {
            let held = lock.asset_mut("NodeA", "image");
            held.id = made_a.id.clone();
            held.list(super::super::folder::Version {
                id: "take-rendered-1".into(),
                number: 1,
                files: BTreeMap::from([("image".into(), format!("sha256:{}", "a".repeat(64)))]),
                ..Default::default()
            });
        })
        .unwrap();

    // Canvas undo_head must stop on create_a_id and refuse both unnamed and named Canvas Undo.
    assert_eq!(page.history(Some(SCOPE_CANVAS)).await.undo.as_deref(), Some(create_a_id.as_str()));
    for payload in [
        json!({ "scope": SCOPE_CANVAS }),
        json!({ "entry": create_a_id, "scope": SCOPE_CANVAS }),
    ] {
        let (status, body) = page.step_raw("undo", payload).await;
        assert_eq!(status, reqwest::StatusCode::CONFLICT, "{body}");
        assert_eq!(body["error"]["code"], "history_conflict", "{body}");
        assert!(
            body["error"]["message"].as_str().unwrap_or_default().contains("NodeA has changed since. Delete it instead."),
            "{body}"
        );
    }
    assert!(project.folder.written().unwrap().get("NodeA").is_some());
    assert_eq!(card_x("NodeA"), Some(480.0), "paired Change::Card must stay intact");
    assert_eq!(card_x("NodeB"), Some(260.0), "must not skip past NodeA to undo NodeB's move");

    // Also test a box with ONLY a pending take in flight (zero completed versions, zero field edits).
    let made_p: AssetMade = page
        .post_json("assets", json!({ "name": "NodePending", "tool": "cozy/auto", "kind": "image", "at": { "x": 760.0, "y": 80.0, "w": 240.0 } }))
        .await;
    let create_p_id = page.history(Some(SCOPE_CANVAS)).await.undo.unwrap();
    project
        .folder
        .update_walk(|walk| {
            walk.pending.insert(
                "pending-key-1".into(),
                super::super::folder::Pending {
                    kind: "image".into(),
                    job: "pending-key-1".into(),
                    ask: "ask-1".into(),
                    asset: "NodePending".into(),
                    version: super::super::folder::Version { number: 1, ..Default::default() },
                    run: 1,
                    take: None,
                    words: None,
                    target: Default::default(),
                    stopped: false,
                    box_id: made_p.id.clone(),
                },
            );
        })
        .unwrap();
    assert_eq!(page.history(Some(SCOPE_CANVAS)).await.undo.as_deref(), Some(create_p_id.as_str()));
    let (status_p, body_p) = page.step_raw("undo", json!({ "scope": SCOPE_CANVAS })).await;
    assert_eq!(status_p, reqwest::StatusCode::CONFLICT, "{body_p}");
    assert_eq!(body_p["error"]["code"], "history_conflict", "{body_p}");
    assert!(
        body_p["error"]["message"].as_str().unwrap_or_default().contains("NodePending has changed since. Delete it instead."),
        "{body_p}"
    );
    assert!(project.folder.written().unwrap().get("NodePending").is_some());
    assert_eq!(card_x("NodePending"), Some(760.0));
}

#[test]
fn normalize_scopes_ignores_undone_box_creations_when_walking_legacy_history() {
    let old_box = Boxed { id: "id-old".into(), name: "Shot".into(), fields: vec![], at: None };
    let undone_new = Boxed { id: "id-undone-new".into(), name: "Shot".into(), fields: vec![], at: None };
    let written = Written { head: vec![], boxes: vec![old_box] };
    let by = By { via: "page".into(), client: Some("tab".into()) };
    let mut entries = vec![
        Entry {
            uid: "e1".into(),
            number: 1,
            at_ms: 1000,
            by: by.clone(),
            words: "Set text".into(),
            edits: vec![],
            changes: vec![Change::Fields {
                name: "Shot".into(),
                fields: BTreeMap::from([("text".into(), (Value::Null, json!("hi")))]),
                draft: None,
            }],
            undone: None,
            scope: String::new(),
        },
        Entry {
            uid: "e2".into(),
            number: 2,
            at_ms: 1001,
            by: by.clone(),
            words: "Added Shot".into(),
            edits: vec![],
            changes: vec![Change::Asset { name: "Shot".into(), before: None, after: Some(undone_new) }],
            undone: Some(Undone { at_ms: 1002, by, except: vec![] }),
            scope: String::new(),
        },
    ];
    normalize_scopes(&mut entries, Some(&written));
    assert_eq!(entries[1].scope, SCOPE_CANVAS);
    assert_eq!(entries[0].scope, "node:id-old", "undone creation must not overwrite id-old in legacy scope inference");
}

/// An 8x8 PNG as the page uploads one, `n` telling one from another.
fn picture(api: &Arc<Api>, project: &Project, n: u8) -> String {
    let png = hex::decode("89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc0000001149444154789c633811a58115310c2d090064a852814d951e860000000049454e44ae426082").unwrap();
    crate::runs::files::hold_in(api, &project.id, &[png, vec![n]].concat()).unwrap().to_string()
}

/// The stage with two canvas edits: a note made, and moved from 100 to 260.
async fn moved_note(root: &std::path::Path) -> (Arc<Api>, Arc<Project>, Page) {
    let (api, project, _) = plain_tests::stage(root).await;
    project.folder.update_lock(|lock| lock.asset_mut("Performer", "image").versions[0].created_at_ms = Some(1)).unwrap();
    let page = Page::of(&api, &project.id).await;
    let _: AssetMade = page.post_json("assets", json!({ "name": "Note", "tool": "", "fields": { "text": "" }, "at": { "x": 100.0, "y": 50.0, "w": 240.0 } })).await;
    page.patch_json("canvas", json!({ "cards": { "Note": { "x": 260.0, "y": 50.0, "w": 240.0 } } })).await;
    (api, project, page)
}

fn is_there(project: &Project, name: &str) -> bool { project.folder.written().unwrap().get(name).is_some() }

fn note_at(project: &Project) -> Option<f64> { project.folder.canvas().unwrap().get(&name_key("Note")).map(|row| row.card.x) }

fn takes_of(project: &Project, name: &str) -> usize { project.folder.lock().unwrap().asset(name).map_or(0, |held| held.versions.len()) }

/// A take of `name`, rendered now.
async fn renders(project: &Project, name: &str) {
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    project.folder.update_lock(|lock| {
        let files = BTreeMap::from([("image".into(), format!("sha256:{}", "a".repeat(64)))]);
        let number = lock.asset(name).map_or(1, |held| held.versions.len() as u32 + 1);
        lock.asset_mut(name, "image").list(super::super::folder::Version { id: format!("rendered-{name}"), number, created_at_ms: Some(now_ms()), files, ..Default::default() });
    }).unwrap();
}

fn canvas() -> Value { json!({ "scope": SCOPE_CANVAS }) }

/// The two edits of `moved_note` go back, one with each step.
async fn the_older_ones_go_back(project: &Project, page: &Page) {
    page.step("undo", canvas()).await;
    assert_eq!(note_at(project), Some(100.0));
    page.step("undo", canvas()).await;
    assert!(!is_there(project, "Note"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canvas_undo_takes_back_a_drop_and_a_copy_with_the_takes_they_came_with() {
    // One file, several of one drop, and a copy of a box with takes.
    for (made, by) in [(1, "drop"), (3, "drop"), (1, "copy")] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, page) = moved_note(root.path()).await;
        let names: Vec<String> = match by {
            "drop" => (0..made).map(|n| format!("photo{n}")).collect(),
            _ => vec!["Performer_2".into()],
        };
        if by == "drop" {
            for (n, name) in names.iter().enumerate() {
                let body = json!({ "source": picture(&api, &project, n as u8), "name": name, "at": { "x": 500.0, "y": 80.0, "w": 240.0 } });
                let answer = page.http.post(format!("{}/imports", page.at)).header("cozy-edit", "one-drop").json(&body).send().await.unwrap();
                assert!(answer.status().is_success(), "{}", answer.text().await.unwrap());
            }
        } else {
            let copied: api::calcifer::project::Copied = page.post_json("copies", json!({ "boxes": [{ "from": "Performer", "at": { "x": 500.0, "y": 80.0, "w": 240.0 } }] })).await;
            assert_eq!(copied.made[0].name, names[0]);
        }
        let there = || names.iter().filter(|name| is_there(&project, name) && takes_of(&project, name) == 1).count();
        assert_eq!(there(), made, "{by}");
        page.step("undo", canvas()).await;
        assert_eq!(names.iter().filter(|name| is_there(&project, name)).count(), 0, "{made} by {by}");
        page.step("redo", canvas()).await;
        assert_eq!(there(), made, "{made} by {by}, done again with its take");
        page.step("undo", canvas()).await;
        assert_eq!(names.iter().filter(|name| is_there(&project, name)).count(), 0, "{made} by {by}, twice");
        the_older_ones_go_back(&project, &page).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canvas_undo_refuses_a_dropped_box_with_a_later_take_once_and_then_goes_on() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, page) = moved_note(root.path()).await;
    let _: api::calcifer::project::Imported = page.post_json("imports", json!({ "source": picture(&api, &project, 0), "name": "photo", "at": { "x": 500.0, "y": 80.0, "w": 240.0 } })).await;
    renders(&project, "photo").await;
    let (status, body) = page.step_raw("undo", canvas()).await;
    assert_eq!((status, body["error"]["message"].as_str()), (reqwest::StatusCode::CONFLICT, Some("photo has changed since. Delete it instead.")));
    assert!(is_there(&project, "photo") && takes_of(&project, "photo") == 2 && note_at(&project) == Some(260.0));
    the_older_ones_go_back(&project, &page).await;
    assert!(is_there(&project, "photo") && takes_of(&project, "photo") == 2);
    // After something new on the canvas it's said again.
    let _: AssetMade = page.post_json("assets", json!({ "name": "Later", "tool": "", "fields": { "text": "" }, "at": { "x": 900.0, "y": 50.0, "w": 240.0 } })).await;
    page.step("undo", canvas()).await;
    assert!(!is_there(&project, "Later"));
    assert_eq!(page.step_raw("undo", canvas()).await.0, reqwest::StatusCode::CONFLICT);
}

/// As "Bring back" does (#6407): a deleted box put back by an edit of its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canvas_undo_takes_back_a_box_that_was_brought_back_unless_it_was_worked_on_since() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, page) = moved_note(root.path()).await;
    page.patch_json("assets/Performer", json!({ "fields": { "description": "an actor" } })).await;
    let held = project.folder.written().unwrap().get("Performer").unwrap().clone();
    page.delete("assets/Performer").await;
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let by = By { via: "page".into(), client: None };
    EDITING.scope(RefCell::new(Editing { by, edits: vec![], words: None, quiet: false }), async {
        super::super::assets::put_back_box(&project, &project.id, held, None).map_err(|refused| refused.0).unwrap();
    }).await;
    assert!(is_there(&project, "Performer") && takes_of(&project, "Performer") == 1);
    page.step("undo", canvas()).await;
    assert!(!is_there(&project, "Performer"));
    page.step("redo", canvas()).await;
    page.patch_json("assets/Performer", json!({ "fields": { "description": "a dancer" } })).await;
    assert_eq!(page.step_raw("undo", canvas()).await.0, reqwest::StatusCode::CONFLICT);
    assert!(is_there(&project, "Performer"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canvas_undo_keeps_a_chats_box_that_got_a_take_since() {
    for rendered in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, page) = moved_note(root.path()).await;
        let made = json!({ "name": "Sky", "exact": true, "kind": "image", "tool": "cozy/auto", "fields": { "prompt": "a red sky" } });
        as_chat("chat", "its-work".into(), async {
            let _ = super::super::assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.map_err(|refused| refused.0).unwrap();
        }).await;
        if rendered { renders(&project, "Sky").await; }
        assert_eq!(page.step_raw("undo", canvas()).await.0.is_success(), !rendered);
        assert_eq!(is_there(&project, "Sky"), rendered);
        // The chat's own Undo names its edit, and takes the box with what it made.
        if rendered {
            page.step("undo", json!({ "edit": "its-work" })).await;
            assert!(!is_there(&project, "Sky"));
        }
    }
}

/// A box added after another, which moves aside for it, and written in: its Undo is refused, and what it moved stays moved.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn redo_after_a_refused_step_leaves_the_canvas_as_it_was() {
    let root = tempfile::tempdir().unwrap();
    let (_api, project, page) = moved_note(root.path()).await;
    let at = |x: f64, y: f64| json!({ "x": x, "y": y, "w": 240.0 });
    let _: AssetMade = page.post_json("assets", json!({ "name": "Photo", "kind": "image", "tool": "cozy/auto", "at": at(260.0, 50.0), "moves": { "Note": at(260.0, -148.0) } })).await;
    page.patch_json("assets/Photo", json!({ "fields": { "prompt": "a kettle" } })).await;
    let places = || project.folder.canvas().unwrap().iter().map(|(key, row)| (key.clone(), row.card.x, row.card.y)).collect::<Vec<_>>();
    let before = places();
    assert_eq!(project.folder.canvas().unwrap()[&name_key("Note")].card.y, -148.0);
    assert_eq!(page.step_raw("undo", canvas()).await.0, reqwest::StatusCode::CONFLICT);
    for _ in 0..2 {
        page.step("undo", canvas()).await;
        page.step("undo", canvas()).await;
        assert!(!is_there(&project, "Note") && is_there(&project, "Photo"));
        page.step("redo", canvas()).await;
        page.step("redo", canvas()).await;
        assert_eq!(places(), before);
    }
}

/// A box that was only asked to render has a number and no file. Deleted and brought back at once, it lost nothing, and knows its number.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_box_that_never_had_a_file_lost_none() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    let _: AssetMade = page.post_json("assets", json!({ "name": "Boat", "exact": true, "kind": "image" })).await;
    project.folder.update_lock(|lock| drop(lock.number("Boat", "image"))).unwrap();
    page.delete("assets/Boat").await;
    let undone: HistoryStepped = page.post_json("history/undo", json!({})).await;
    assert!(undone.lost.is_empty(), "{:?}", undone.lost);
    assert_eq!(project.folder.lock().unwrap().asset("Boat").map(crate::project::folder::Asset::last_number), Some(1));
}

/// Two boxes of words, each written in once.
async fn two_notes(root: &std::path::Path) -> (Arc<Api>, Arc<Project>, Page) {
    let (api, project, _) = plain_tests::stage(root).await;
    let page = Page::of(&api, &project.id).await;
    for name in ["One", "Two"] {
        page.post_json::<Value>("assets", json!({"name": name, "exact": true, "kind": "text", "fields": {"text": "First"}})).await;
    }
    (api, project, page)
}

fn says(project: &Project, name: &str) -> String {
    project.folder.reading_boxes(|written| written.get(name).map_or("its box is gone", |held| held.get("text").unwrap().as_str().unwrap()).to_owned()).unwrap()
}

/// What can be seen can be undone: whoever asks at once for the last step back gets the one that's just there, and not the one before.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_edit_is_undone_as_soon_as_its_seen() {
    undone_as_soon_as_seen(false).await;
}

/// The same of one box alone, where no step is before it: there's something to undo.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_boxs_first_edit_is_undone_as_soon_as_its_seen() {
    undone_as_soon_as_seen(true).await;
}

async fn undone_as_soon_as_seen(in_its_box: bool) {
    let root = tempfile::tempdir().unwrap();
    let (api, project, page) = two_notes(root.path()).await;
    let page = Arc::new(page);
    let scope = in_its_box.then(|| format!("node:{}", project.folder.written().unwrap().get("One").unwrap().id));
    let last = HistoryStep { scope, ..HistoryStep::default() };
    for round in 0..200 {
        let words = format!("Round {round}");
        let (writing, writes) = (page.clone(), words.clone());
        let write = tokio::spawn(async move { writing.patch_json("assets/One", json!({"fields": {"text": writes}})).await });
        while says(&project, "One") != words { std::hint::spin_loop(); }
        let back = stepping(&api, &project, &last, By { via: "page".into(), client: None }, Way::Back, &|_| Ok(())).await;
        let back = back.unwrap_or_else(|Refusal(why)| panic!("round {round}: {} {}", why.code, why.message));
        assert_eq!((back.entries.len(), says(&project, "One").as_str(), says(&project, "Two").as_str()), (1, "First", "First"), "round {round}");
        write.await.unwrap();
    }
    api.down().await.unwrap();
}

/// A step back and an edit of another box at the same moment: the history says of each what became of it, and the step can be done again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_edit_beside_a_step_back_leaves_it_marked() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, page) = two_notes(root.path()).await;
    for round in 0..200 {
        let words = format!("Round {round}");
        page.patch_json("assets/One", json!({"fields": {"text": words}})).await;
        let edit = page.history(None).await.undo.unwrap();
        let (step, other) = (json!({"entry": edit}), json!({"fields": {"text": format!("Beside {round}")}}));
        tokio::join!(page.post_json::<Value>("history/undo", step.clone()), page.patch_json("assets/Two", other));
        assert_eq!(says(&project, "One"), "First");
        let listed = page.history(None).await.entries.into_iter().find(|entry| entry.id == edit).unwrap();
        assert!(listed.undone.is_some(), "round {round}: taken back, and the history says it stands");
        let again = page.post_json::<HistoryStepped>("history/redo", step.clone()).await;
        assert_eq!((again.entries.len(), says(&project, "One")), (1, words), "round {round}");
        page.post_json::<Value>("history/undo", step).await;
    }
    api.down().await.unwrap();
}
