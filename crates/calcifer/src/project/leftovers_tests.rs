use std::sync::Mutex;

use serde_json::{Value, json};
use sha2::Digest as _;

use super::{super::{chat_tests::make, now_ms, plain_tests}, *};

/// What a test does as a deletion of its project's begins to read the files.
type Then = Box<dyn FnOnce() + Send>;
static READS: Mutex<Vec<(String, Then)>> = Mutex::new(vec![]);

pub(super) fn reads(project: &str) {
    let then = READS.lock().unwrap().extract_if(.., |(id, _)| id == project).next();
    if let Some((_, then)) = then { then() }
}

/// `bytes` in the project, as a run of a take's made them.
fn film(project: &Project, bytes: &str) -> (String, PathBuf) {
    let made = tempfile::Builder::new().suffix(".mp4").tempfile().unwrap();
    std::fs::write(made.path(), bytes).unwrap();
    let sha256 = project.folder.keep(made.path()).unwrap();
    let at = project.folder.path(&project.folder.lock().unwrap().files[&sha256].path).unwrap();
    (sha256, at)
}

fn made_by_a_run(sha256: &str, bytes: &str) -> BTreeMap<String, Made> {
    let made = Made { key: super::super::new_key(), run: 7, at_ms: 1, digest: sha256.to_owned(), length: bytes.len() as u64, media_type: "video/mp4".into() };
    BTreeMap::from([(sha256.to_owned(), made)])
}

/// Cut's timeline has a film whose own box is long gone, and gets another one. Undo puts the first back, so it's no leftover; nor is a film that
/// was approved. Once the history no longer has the edit, it is one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_undo_brings_back_is_no_leftover() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let folder = &project.folder;
    let ((first, at), (second, _)) = (film(&project, "the first film"), film(&project, "the second film"));
    let made = made_by_a_run(&first, "the first film");
    let left = || found(&project, &made).unwrap().unwrap().into_iter().map(|(file, _)| file.sha256).collect::<Vec<_>>();
    assert_eq!(left(), [first.clone()]);

    make(&api, &project, json!({"name": "Cut", "exact": true, "kind": "video", "fields": {}})).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    let http = reqwest::Client::new();
    let shows = async |film: &str| {
        let timeline = json!({"version": 1, "fps": {"num": 24, "den": 1}, "frames": 48, "source": {"at": 0, "in": 0, "out": 48, "take_id": null, "sha256": film}, "generate": []});
        let answer = http.patch(format!("{base}/assets/Cut")).json(&json!({"fields": {"video_timeline": timeline}})).send().await.unwrap();
        assert!(answer.status().is_success(), "{}", answer.text().await.unwrap());
    };
    shows(&first).await;
    assert!(left().is_empty(), "its timeline has it");
    shows(&second).await;
    assert!(left().is_empty(), "undo puts it back");
    let undone = http.post(format!("{base}/history/undo")).send().await.unwrap();
    assert!(undone.status().is_success(), "{}", undone.text().await.unwrap());
    let source = || folder.written().unwrap().get("Cut").unwrap().get("video_timeline").map(|timeline| timeline["source"]["sha256"].clone());
    assert_eq!((source(), at.exists()), (Some(json!(first)), true));

    // A draft of a box names one.
    let (third, _) = film(&project, "the third film");
    let made = made_by_a_run(&third, "the third film");
    let left = || found(&project, &made).unwrap().map(|left| left.len());
    assert_eq!(left().unwrap(), 1);
    let draft = format!("{base}/assets/Cut/drafts/a");
    let says = json!({"number": 1, "at_ms": 1, "active": false, "tool": "fixture/video", "fields": {"video_timeline": {"source": {"sha256": third}}}});
    assert!(http.put(&draft).json(&says).send().await.unwrap().status().is_success());
    assert_eq!(left().unwrap(), 0);
    assert!(http.delete(&draft).send().await.unwrap().status().is_success());
    assert_eq!(left().unwrap(), 1);
    server.abort();

    // An edit that only a newer Cozy can read may name any.
    let newer = super::super::db::OpRow { uid: "newer".into(), id: 900, at_ms: now_ms(), by: r#"{"via": "page"}"#.into(), words: "Painted it".into(), edits: "[]".into(), changes: r#"[{"kind": "painted", "name": "Cut"}]"#.into(), undone: None, scope: String::new() };
    folder.act(|| folder.write_ops(vec![newer], vec![])).unwrap();
    assert_eq!(left().unwrap_err().code, "project_newer");

    let mut named = history::Named::default();
    named.add("approved", &Value::String(folder::hex_of(&first)[..12].to_owned()));
    assert!(named.has(&first) && !named.has(&second));
    let mut named = history::Named::default();
    named.add("prompt", &Value::String(folder::hex_of(&first)[..12].to_owned()));
    named.add("character", &json!({"looks": [{"takes": [{"face": second}]}]}));
    assert!(!named.has(&first) && named.has(&second), "only an approval names a file by its beginning");
}

/// Cut's film was changed more than 200 edits ago, all of them another box's: only Cut's own Undo, in Focus, still puts the first film back, so
/// it's no leftover. Once Cut has had as many edits of its own, none does any more.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_only_its_boxs_own_undo_brings_back_is_no_leftover() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let folder = &project.folder;
    let ((first, at), (second, _)) = (film(&project, "the first film"), film(&project, "the second film"));
    let made = made_by_a_run(&first, "the first film");
    let left = || found(&project, &made).unwrap().unwrap().len();
    make(&api, &project, json!({"name": "Cut", "exact": true, "kind": "video", "fields": {}})).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    let http = reqwest::Client::new();
    let says = async |name: &str, fields: Value| {
        let answer = http.patch(format!("{base}/assets/{name}")).json(&json!({"fields": fields})).send().await.unwrap();
        assert!(answer.status().is_success(), "{}", answer.text().await.unwrap());
    };
    let shows = |film: &str, frames: u32| json!({"video_timeline": {"version": 1, "fps": {"num": 24, "den": 1}, "frames": frames, "source": {"at": 0, "in": 0, "out": frames, "take_id": null, "sha256": film}, "generate": []}});
    says("Cut", shows(&first, 48)).await;
    says("Cut", shows(&second, 48)).await;
    for n in 0..205 {
        says("Slogan", json!({"text": format!("Open late {n}")})).await;
    }
    assert_eq!(left(), 0);
    let id = folder.written().unwrap().get("Cut").unwrap().id.clone();
    let steps = async |way: &str, scope: &str| {
        let answer = http.post(format!("{base}/history/{way}")).json(&json!({"scope": scope})).send().await.unwrap();
        assert!(answer.status().is_success(), "{}", answer.text().await.unwrap());
    };
    let source = || folder.written().unwrap().get("Cut").unwrap().get("video_timeline").map(|timeline| timeline["source"]["sha256"].clone());
    steps("undo", &format!("node:{id}")).await;
    assert_eq!((source(), at.exists()), (Some(json!(first)), true));
    steps("redo", &format!("node:{id}")).await;
    assert_eq!((source(), left()), (Some(json!(second)), 0));
    for n in 0..205 {
        says("Cut", shows(&second, 49 + n)).await;
    }
    assert_eq!(left(), 1, "no Undo reaches it");
    server.abort();
}

/// Cut had the first film, got the second, and was deleted. While it can come back, no matter how much was done since, the history names both, so neither
/// is a leftover. Deleted for good, or once its time ends, it takes both along, but not one that another box had too: that one's Undo puts it back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_films_of_a_deleted_box_go_only_once_it_is_gone_for_good() {
    for (shared, now) in [(false, true), (true, true), (false, false), (true, false)] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let folder = &project.folder;
        let ((first, past), (second, last)) = (film(&project, "the first film"), film(&project, "the second film"));
        let mut made = made_by_a_run(&first, "the first film");
        made.extend(made_by_a_run(&second, "the second film"));
        let left = || found(&project, &made).unwrap().unwrap().into_iter().map(|(file, _)| file.sha256).collect::<Vec<_>>();
        let named = |film: &str| history::named(folder).unwrap().unwrap().has(film);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
        let routes = super::super::routes(&api).with_state(api.clone());
        let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        let http = reqwest::Client::new();
        let ask = async |method: &str, path: &str, body: Value| {
            let answer = http.request(method.parse().unwrap(), format!("{base}/{path}")).json(&body).send().await.unwrap();
            let (status, said) = (answer.status(), answer.text().await.unwrap());
            assert!(status.is_success(), "{method} {path}: {said}");
            said
        };
        let shows = |film: &str| json!({"video_timeline": {"version": 1, "fps": {"num": 24, "den": 1}, "frames": 48, "source": {"at": 0, "in": 0, "out": 48, "take_id": null, "sha256": film}, "generate": []}});
        ask("POST", "assets", json!({"name": "Cut", "exact": true, "kind": "video", "fields": {}})).await;
        ask("PATCH", "assets/Cut", json!({"fields": shows(&first)})).await;
        ask("PATCH", "assets/Cut", json!({"fields": shows(&second)})).await;
        ask("PUT", "assets/Cut/drafts/a", json!({"number": 1, "at_ms": 1, "active": false, "tool": "fixture/video", "fields": shows(&first)})).await;
        if shared {
            ask("POST", "assets", json!({"name": "Other", "exact": true, "kind": "video", "fields": {}})).await;
            ask("PATCH", "assets/Other", json!({"fields": shows(&first)})).await;
            ask("PATCH", "assets/Other", json!({"fields": {"video_timeline": null}})).await;
        }
        ask("DELETE", "assets/Cut", Value::Null).await;
        for n in 0..205 {
            ask("PATCH", "canvas", json!({"cards": {"Slogan": {"x": n, "y": 0}}})).await;
        }
        assert!(named(&first) && named(&second) && left().is_empty());

        let listed: api::calcifer::project::Deleted = serde_json::from_str(&ask("GET", "deleted", Value::Null).await).unwrap();
        if now {
            ask("DELETE", &format!("deleted/{}", listed.items[0].id), Value::Null).await;
            assert_eq!((named(&first), named(&second)), (shared, false));
        }
        purge::purge(folder, now_ms() + if now { 0 } else { purge::window_ms() + 1 }, &[]).unwrap();
        assert_eq!((left(), past.exists(), last.exists()), (vec![], shared, false));
        assert_eq!(draft_takes::stored(folder, &[]).unwrap().is_empty(), now, "its drafts went with it");
        server.abort();
    }
}

/// Cut had the first film, got the second, and was deleted. An older Cozy cut the history, so nothing there names them any more: both are the deleted
/// box's still, and no leftovers, until its time is over.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deleted_boxs_films_are_no_leftovers_though_no_edit_names_them() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let folder = &project.folder;
    let ((first, _), (second, _)) = (film(&project, "the first film"), film(&project, "the second film"));
    let mut made = made_by_a_run(&first, "the first film");
    made.extend(made_by_a_run(&second, "the second film"));
    let left = || found(&project, &made).unwrap().unwrap().len();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    let shows = |film: &str| json!({"fields": {"video_timeline": {"version": 1, "fps": {"num": 24, "den": 1}, "frames": 48, "source": {"at": 0, "in": 0, "out": 48, "take_id": null, "sha256": film}, "generate": []}}});
    for (method, path, body) in [
        ("POST", "assets", json!({"name": "Cut", "exact": true, "kind": "video", "fields": {}})),
        ("PATCH", "assets/Cut", shows(&first)),
        ("PATCH", "assets/Cut", shows(&second)),
        ("DELETE", "assets/Cut", Value::Null),
    ] {
        let answer = reqwest::Client::new().request(method.parse().unwrap(), format!("{base}/{path}")).json(&body).send().await.unwrap();
        assert!(answer.status().is_success(), "{method} {path}: {}", answer.text().await.unwrap());
    }
    server.abort();
    let cut = folder.ops().unwrap().into_iter().map(|row| (row.uid, row.id)).collect();
    folder.act(|| folder.write_ops(vec![], cut)).unwrap();
    assert!(!history::named(folder).unwrap().unwrap().has(&second));
    assert_eq!(left(), 0);
    purge::purge(folder, now_ms() + purge::window_ms() + 1, &[]).unwrap();
    assert_eq!((left(), folder.lock().unwrap().files.contains_key(&first)), (0, false));
}

/// A lock that comes while the films are read waits for that, and ends it: nothing is deleted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lock_ends_a_deletion_that_still_reads() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let (sha256, at) = film(&project, "a film");
    let (runtime, dir, there) = (tokio::runtime::Handle::current(), project.root.clone(), at.clone());
    let (ended, ends) = tokio::sync::oneshot::channel();
    READS.lock().unwrap().push((project.id.clone(), Box::new(move || {
        let locks = dir.clone();
        runtime.spawn_blocking(move || {
            vault::reads_ended(&locks);
            ended.send(there.exists()).unwrap();
        });
        while !vault::lock_waiting(&dir) { std::thread::sleep(std::time::Duration::from_millis(5)); }
    })));
    let made = made_by_a_run(&sha256, "a film");
    let refused = remove(&api, &project, &made, std::slice::from_ref(&sha256)).await.err().expect("a lock waits").0;
    assert_eq!(refused.code, "project_busy");
    assert!(ends.await.unwrap() && at.exists());
    // Nothing waits any more.
    let gone = remove(&api, &project, &made, std::slice::from_ref(&sha256)).await.map_err(|refused| refused.0).unwrap();
    assert_eq!((gone.files.len(), at.exists()), (1, false));
}
