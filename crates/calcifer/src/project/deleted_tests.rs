//! What was deleted, found and brought back over the routes a page uses (cl-1860).
use std::sync::Arc;

use api::calcifer::project::{Deleted, Restored};
use serde_json::{Value, json};

use super::{
    Project, copies,
    folder::{Ask, Files, TOMBSTONE, Take, Version},
    now_ms, plain_tests, purge,
};

pub(super) struct Page {
    http: reqwest::Client,
    at: String,
    pub(super) project: Arc<Project>,
    pub(super) api: Arc<crate::api::Api>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for Page {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl Page {
    /// A project with the text Slogan, and Performer with one picture.
    pub(super) async fn open(root: &std::path::Path) -> (Self, String) {
        let (api, project, face) = plain_tests::stage(root).await;
        // Its picture has a time, as every take that lands: what a step on the canvas may take back goes by it.
        project.folder.update_lock(|lock| lock.asset_mut("Performer", "image").versions[0].created_at_ms = Some(now_ms())).unwrap();
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{}", listen.local_addr().unwrap(), project.id);
        let routes = super::routes(&api).with_state(api.clone());
        let server = tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
        (Self { http: reqwest::Client::new(), at, project, api, server }, face)
    }

    pub(super) async fn ask(&self, method: &str, path: &str, body: Value) -> String {
        let said = self.http.request(method.parse().unwrap(), format!("{}/{path}", self.at)).json(&body).send().await.unwrap();
        let (status, text) = (said.status(), said.text().await.unwrap());
        assert!(status.is_success(), "{method} {path}: {status} {text}");
        text
    }

    /// The status of an ask that may be refused, and what it says.
    async fn tried(&self, method: &str, path: &str, body: Value) -> (u16, String) {
        let said = self.http.request(method.parse().unwrap(), format!("{}/{path}", self.at)).json(&body).send().await.unwrap();
        (said.status().as_u16(), said.text().await.unwrap())
    }

    /// Whether the files of what's gone for good are off the disk now, by `file`'s; purged twice, as the second forgets the rows the first emptied.
    fn purged(&self, file: &std::path::Path) -> bool {
        for _ in 0..2 {
            purge::purge(&self.project.folder, now_ms()).unwrap();
        }
        !file.exists()
    }

    fn file(&self, sha256: &str) -> std::path::PathBuf {
        let folder = &self.project.folder;
        folder.path(&folder.lock().unwrap().files[sha256].path).unwrap()
    }

    async fn deleted(&self) -> Deleted {
        serde_json::from_str(&self.ask("GET", "deleted", Value::Null).await).unwrap()
    }

    async fn restore(&self, item: &str) -> Restored {
        serde_json::from_str(&self.ask("POST", &format!("deleted/{item}"), Value::Null).await).unwrap()
    }

    /// Its words, how many takes it has and where it sits; nothing if it isn't there.
    fn sees(&self, name: &str) -> Option<(Option<Value>, usize, Option<(f64, f64)>)> {
        let folder = &self.project.folder;
        let held = folder.written().unwrap().get(name).cloned()?;
        let takes = folder.lock().unwrap().asset(name).map_or(0, |held| held.versions.len());
        let sits = super::canvas::row(folder, name).unwrap().map(|card| (card.x, card.y));
        Some((held.get("description").cloned(), takes, sits))
    }
}

/// Somebody deletes a box and goes on working, longer than the history keeps edits. It's still listed, and comes back as it was, under a name of its
/// own if its old one is taken. That's an edit: Undo takes it back, and it's listed again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deleted_box_comes_back_whatever_was_done_since() {
    let root = tempfile::tempdir().unwrap();
    let (page, face) = Page::open(root.path()).await;
    page.ask("PATCH", "assets/Performer", json!({"fields": {"description": "a tall singer"}})).await;
    page.ask("PATCH", "canvas", json!({"cards": {"Performer": {"x": 40.0, "y": 60.0}}})).await;
    let before = page.sees("Performer");
    let id = page.project.folder.written().unwrap().get("Performer").unwrap().id.clone();
    page.ask("DELETE", "assets/Performer", Value::Null).await;
    for n in 0..210 {
        page.ask("PATCH", "canvas", json!({"cards": {"Slogan": {"x": n, "y": 0}}})).await;
    }
    assert!(!page.deleted().await.synced);
    let listed = page.deleted().await.items;
    assert_eq!(listed.len(), 1, "{listed:?}");
    assert_eq!((listed[0].name.as_str(), listed[0].takes, listed[0].file.as_ref(), listed[0].words.as_deref()), ("Performer", 1, Some(&face), Some("a tall singer")));
    assert_eq!(listed[0].gone_ms, Some(listed[0].at_ms + purge::window_ms()));

    assert_eq!(page.restore(&listed[0].id).await, Restored { name: "Performer".into(), was: None, take: None });
    assert_eq!(page.sees("Performer"), before);
    assert_eq!(page.project.folder.written().unwrap().get("Performer").unwrap().id, id);
    assert!(page.deleted().await.items.is_empty());
    page.ask("POST", "history/undo", json!({"scope": "canvas"})).await;
    assert_eq!(page.sees("Performer"), None);

    // What was done to it since it came back is not lost by a step on the canvas.
    page.restore(&page.deleted().await.items[0].id).await;
    page.ask("PATCH", "assets/Performer", json!({"fields": {"description": "a short singer"}})).await;
    assert_eq!(page.tried("POST", "history/undo", json!({"scope": "canvas"})).await.0, 409);
    page.ask("PATCH", "assets/Performer", json!({"fields": {"description": "a tall singer"}})).await;
    page.ask("DELETE", "assets/Performer", Value::Null).await;

    // Its name is another's by now.
    page.ask("POST", "assets", json!({"name": "Performer", "exact": true, "kind": "text", "fields": {"text": "Another one"}})).await;
    let listed = page.deleted().await.items;
    let back = page.restore(&listed[0].id).await;
    assert_eq!((back.name.as_str(), back.was.as_deref()), ("Performer_2", Some("Performer")));
    assert_eq!(page.sees("Performer_2").unwrap().1, 1);
}

/// A take off its box is listed and comes back on it. Deleted for good, its file goes, but not one that another box still shows.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_comes_back_and_goes_for_good_when_told() {
    let root = tempfile::tempdir().unwrap();
    let (page, face) = Page::open(root.path()).await;
    let folder = &page.project.folder;
    let file = folder.path(&folder.lock().unwrap().files[&face].path).unwrap();
    let purged = || purge::purge(folder, now_ms()).unwrap();
    page.ask("DELETE", "assets/Performer/versions/1", Value::Null).await;
    let listed = page.deleted().await.items;
    assert_eq!((listed.len(), listed[0].name.as_str(), listed[0].take, listed[0].gone_ms), (1, "Performer", Some(1), None));
    assert_eq!(page.restore(&listed[0].id).await.take, Some(1));
    assert_eq!(page.sees("Performer").unwrap().1, 1);
    assert!(page.deleted().await.items.is_empty());

    page.ask("POST", "copies", json!({"boxes": [{"from": "Performer"}]})).await;
    page.ask("DELETE", "assets/Performer/versions/1", Value::Null).await;
    page.ask("DELETE", &format!("deleted/{}", page.deleted().await.items[0].id), Value::Null).await;
    assert!(page.deleted().await.items.is_empty());
    purged();
    assert!(file.exists(), "the copy still shows it");

    for name in ["Performer", "Performer_2", "Slogan"] {
        page.ask("DELETE", &format!("assets/{name}"), Value::Null).await;
    }
    assert_eq!(page.deleted().await.items.len(), 3);
    for item in page.deleted().await.items {
        page.ask("DELETE", &format!("deleted/{}", item.id), Value::Null).await;
    }
    assert!(page.deleted().await.items.is_empty());
    purged();
    assert!(!file.exists());
    // A purge forgets the rows of what's gone, and the list doesn't show it again for that.
    purged();
    assert!(page.deleted().await.items.is_empty());
    assert!(!page.ask("GET", "history", Value::Null).await.contains("Deleted"), "Undo has nothing to bring back");
    let left: Vec<_> = folder.lock().unwrap().assets.iter().filter(|(key, held)| key.contains(TOMBSTONE) && held.holds()).map(|(key, _)| key.clone()).collect();
    assert!(left.is_empty(), "{left:?}");
}

/// "Delete now" takes what was shown and nothing else: not an older box that had the same name, not a neighbour from the same edit, and nothing at all
/// once a take has come to it since.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn delete_now_takes_only_what_was_shown() {
    let root = tempfile::tempdir().unwrap();
    let (page, face) = Page::open(root.path()).await;
    let file = page.file(&face);
    page.ask("DELETE", "assets/Performer", Value::Null).await;
    page.ask("POST", "assets", json!({"name": "Performer", "exact": true, "kind": "text", "fields": {"text": "Another one"}})).await;
    page.ask("DELETE", "assets/Performer", Value::Null).await;
    let listed = page.deleted().await.items;
    assert_eq!(listed.iter().map(|item| (item.takes, item.file.is_some())).collect::<Vec<_>>(), [(0, false), (1, true)], "the empty one shows nothing of the other's");
    page.ask("DELETE", &format!("deleted/{}", listed[0].id), Value::Null).await;
    assert!(!page.purged(&file));
    page.restore(&listed[1].id).await;
    assert_eq!(page.sees("Performer").unwrap().1, 1);

    // Three in one edit, and a page that still has the list from before the first went.
    for name in ["Ann", "Bea", "Cleo"] {
        page.ask("POST", "assets", json!({"name": name, "exact": true, "kind": "text", "fields": {"text": name}})).await;
    }
    for name in ["Ann", "Bea", "Cleo"] {
        let said = page.http.delete(format!("{}/assets/{name}", page.at)).header("cozy-edit", "all three").send().await.unwrap();
        assert!(said.status().is_success());
    }
    let listed = page.deleted().await.items;
    let of = |name: &str| listed.iter().find(|item| item.name == name).unwrap().id.clone();
    page.ask("DELETE", &format!("deleted/{}", of("Ann")), Value::Null).await;
    page.ask("DELETE", &format!("deleted/{}", of("Bea")), Value::Null).await;
    assert_eq!(page.deleted().await.items.iter().map(|item| (item.name.as_str(), item.id.clone())).collect::<Vec<_>>(), [("Cleo", of("Cleo"))]);
    assert_eq!(page.tried("DELETE", &format!("deleted/{}", of("Bea")), Value::Null).await.0, 404);

    // A render of it was still going, and lands on it.
    page.ask("DELETE", "assets/Performer", Value::Null).await;
    let was = page.deleted().await.items.into_iter().find(|item| item.name == "Performer").unwrap();
    let id = page.project.folder.lock().unwrap().deleted_box("Performer", "").unwrap().id.clone();
    let late = Version { id: super::new_key(), number: 2, files: Files::from([("image".into(), face.clone())]), ..Default::default() };
    page.project.folder.update_lock(|lock| lock.list_deleted("Performer", &id, "image", late)).unwrap();
    let (status, said) = page.tried("DELETE", &format!("deleted/{}", was.id), Value::Null).await;
    assert!(status == 409 && said.contains("deleted_changed"), "{status} {said}");
    let is = page.deleted().await.items.into_iter().find(|item| item.name == "Performer").unwrap();
    assert_eq!(is.takes, 2);
    assert!(!page.purged(&file));
    page.ask("DELETE", &format!("deleted/{}", is.id), Value::Null).await;
    assert!(page.purged(&file));
}

/// What was deleted for good leaves the history and never comes back: not by Redo of a restore that was undone, nor by an older deletion of it, by Undo or in the list.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deleted_for_good_never_comes_back() {
    for undone in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let (page, face) = Page::open(root.path()).await;
        let file = page.file(&face);
        page.ask("PATCH", "assets/Performer", json!({"fields": {"description": "a tall singer"}})).await;
        page.ask("DELETE", "assets/Performer", Value::Null).await;
        page.restore(&page.deleted().await.items[0].id).await;
        match undone {
            true => page.ask("POST", "history/undo", json!({})).await,
            false => page.ask("DELETE", "assets/Performer", Value::Null).await,
        };
        page.ask("DELETE", &format!("deleted/{}", page.deleted().await.items[0].id), Value::Null).await;
        assert!(page.purged(&file));
        assert!(!page.ask("GET", "history?limit=200", Value::Null).await.contains("Performer"), "nor does the history name it");
        for (step, scope) in ["redo", "undo", "undo", "undo", "redo", "redo", "redo"].into_iter().flat_map(|step| [(step, json!({"scope": "canvas"})), (step, json!({}))]) {
            page.tried("POST", &format!("history/{step}"), scope).await;
            assert_eq!(page.sees("Performer"), None, "{step}, undone: {undone}");
            assert!(page.deleted().await.items.iter().all(|item| item.name != "Performer"), "{step}, undone: {undone}");
        }
    }
}

/// A render that waits still reads the take: it's not deleted under it, and that's said.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_that_a_waiting_render_reads_stays() {
    let root = tempfile::tempdir().unwrap();
    let (page, face) = Page::open(root.path()).await;
    let (folder, file) = (&page.project.folder, page.file(&face));
    page.ask("POST", "assets", json!({"name": "Boat", "exact": true, "tool": "p-h3-image/generate", "fields": {"prompt": "A boat beside <Performer.1>."}})).await;
    let (digest, snapshot) = folder.written().unwrap().snapshot();
    let take = Take { key: super::new_key(), asset: "Boat".into(), number: 1, ..Default::default() };
    folder.act(|| {
        folder.keep_snapshot(&digest, &snapshot)?;
        folder.update_walk(|walk| walk.walk.asks.push(Ask { id: "waits".into(), digest: digest.clone(), takes: vec![take.clone()].into(), ..Default::default() }))
    }).unwrap();
    page.ask("DELETE", "assets/Performer/versions/1", Value::Null).await;
    let item = page.deleted().await.items.remove(0);
    let (status, said) = page.tried("DELETE", &format!("deleted/{}", item.id), Value::Null).await;
    assert!(status == 409 && said.contains("deleted_in_use"), "{status} {said}");
    assert!(!page.purged(&file));
    assert_eq!(page.deleted().await.items, [item.clone()]);
    folder.update_walk(|walk| walk.walk.asks.clear()).unwrap();
    page.ask("DELETE", &format!("deleted/{}", item.id), Value::Null).await;
    assert!(page.purged(&file));
}

/// Its time was over and its picture gone as Undo brought the box back. Deleted again, with nothing made since, it's listed again and comes back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_box_that_came_back_without_its_files_is_listed_as_it_goes_again() {
    let root = tempfile::tempdir().unwrap();
    let (page, face) = Page::open(root.path()).await;
    let file = page.file(&face);
    // An older edit keeps the row of what's over.
    page.ask("PATCH", "canvas", json!({"cards": {"Slogan": {"x": 40.0, "y": 60.0}}})).await;
    page.ask("DELETE", "assets/Performer", Value::Null).await;
    let folder = &page.project.folder;
    purge::purge(folder, now_ms() + purge::window_ms() + 1).unwrap();
    assert!(!file.exists());
    page.ask("POST", "history/undo", json!({})).await;
    page.ask("DELETE", "assets/Performer", Value::Null).await;
    let listed = page.deleted().await.items;
    assert_eq!(listed.iter().map(|item| (item.name.as_str(), item.takes)).collect::<Vec<_>>(), [("Performer", 0)]);
    page.restore(&listed[0].id).await;
    assert!(page.sees("Performer").is_some());
}

/// A take of another picture that was asked with `file`.
pub(super) fn made_with(file: &str) -> Version {
    let request = json!({"prompt": {"text": "A lamp beside image 1", "references": [{"key": "Performer", "type": "image", "file": file}]}});
    let made = [("image".to_owned(), api::ids::Digest::of(b"a lamp").to_string())].into();
    Version { id: "take-lamp".into(), number: 1, files: made, request: request.as_object().cloned(), ..Default::default() }
}

/// Performer's picture is deleted for good, by the button or as its time ends, or was by a Cozy that left its copies: those go too, the uploaded one and the
/// one a run had staged. Another picture keeps its own, as does a take that the document has as gone while its file is there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_copies_of_a_deleted_picture_go_with_it() {
    use crate::runs::files;
    for how in ["told now", "its time ended", "by an earlier Cozy", "marked by mistake", "marked by mistake, on a machine"] {
        let root = tempfile::tempdir().unwrap();
        let (page, face) = Page::open(root.path()).await;
        let folder = &page.project.folder;
        let picture = std::fs::read(page.file(&face)).unwrap();
        let copies = |bytes: &[u8]| {
            let digest = api::ids::Digest::of(bytes);
            let staged = folder.dir.join(files::STAGED).join(hex::encode(digest.bytes()));
            std::fs::create_dir_all(staged.parent().unwrap()).unwrap();
            std::fs::write(&staged, bytes).unwrap();
            [files::uploaded(&folder.dir, bytes), staged]
        };
        let (its, own, others) = (copies(&picture), copies(b"its own picture"), copies(b"another picture"));
        assert_eq!(copies::clear(&page.api, folder).unwrap(), copies::Left::Nothing, "{how}: nothing is deleted");
        // A take that was made with it says so, and keeps nothing of it.
        page.ask("POST", "assets", json!({"name": "clip", "exact": true, "kind": "image"})).await;
        folder.update_lock(|lock| lock.asset_mut("clip", "image").list(made_with(&face))).unwrap();
        // Nor does the film of a shot on a video's Timeline.
        let shot = Version { id: "film-lamp".into(), number: super::folder::FILMS + 1, of_shot: Some(super::folder::OfShot { shot: "s1".into(), ..Default::default() }), ..made_with(&face) };
        folder.update_lock(|lock| lock.asset_mut("clip", "image").list(shot)).unwrap();
        assert!(folder.lock().unwrap().asset("clip").unwrap().films[0].request.is_some());
        page.ask("DELETE", "assets/Performer", Value::Null).await;
        // It showed one of its own, too, which no take has.
        folder.update_lock(|lock| {
            let held = lock.assets.iter_mut().find(|(key, _)| key.contains(TOMBSTONE)).unwrap().1;
            held.held = Some(api::ids::Digest::of(b"its own picture").to_string());
        }).unwrap();
        let later = if how == "told now" {
            page.ask("DELETE", &format!("deleted/{}", page.deleted().await.items[0].id), Value::Null).await;
            0
        } else { purge::window_ms() + 1 };
        purge::purge(folder, now_ms() + later).unwrap();
        if how == "by an earlier Cozy" { folder.copies_unknown(); }
        if how == "marked by mistake" {
            let file = root.path().join("picture.png");
            std::fs::write(&file, &picture).unwrap();
            assert_eq!(folder.keep(&file).unwrap(), face);
        }
        if how == "marked by mistake, on a machine" { folder.stays(&face, "rental", 6, "picture.png").unwrap(); }
        let marked = how.starts_with("marked by mistake");
        assert!(its.iter().chain(&own).chain(&others).all(|copy| copy.exists()), "{how}");
        copies::clear(&page.api, folder).unwrap();
        assert_eq!(its.each_ref().map(|copy| copy.exists()), [marked; 2], "{how}");
        if how == "marked by mistake, on a machine" { assert_eq!(folder.lock().unwrap().files[&face].machine, "rental", "which machine has it is still known"); }
        assert!(own.iter().all(|copy| !copy.exists()), "{how}: the one it showed");
        assert!(others.iter().all(|copy| copy.exists()), "{how}: another's stay");
        // Uploaded again while something of the first is still owed, it stays there for the box that will have it.
        if how == "told now" {
            let again = copies(&picture);
            assert!(matches!(copies::clear(&page.api, folder).unwrap(), copies::Left::Machine { waits: false, .. }));
            assert!(again[0].exists());
        }
        folder.copies_gone().unwrap();
        assert_eq!(copies::clear(&page.api, folder).unwrap(), copies::Left::Nothing, "{how}: once");
    }
}

/// A picture that somebody mentioned in a chat and one that the assistant looked at are deleted for good: their files and copies go, the answers keep their
/// words, and the next question is sent without them. What was only ever given to chats stays while one has it, and a chat that goes takes no box's picture.
#[test]
fn a_picture_deleted_for_good_leaves_the_chats() {
    plain_tests::deep(async {
        use super::chat::{self, Did, Looked};
        let root = tempfile::tempdir().unwrap();
        let (page, face) = Page::open(root.path()).await;
        let folder = &page.project.folder;
        let keep = |name: &str, bytes: &[u8]| {
            let from = root.path().join(name);
            std::fs::write(&from, bytes).unwrap();
            folder.keep(&from).unwrap()
        };
        let (lamp, pier, given, words) = (keep("lamp.png", b"a lamp"), keep("pier.png", b"a pier"), keep("given.png", b"only given"), keep("words.txt", b"She stands by the lamp."));
        for name in ["Lamp", "Pier"] { page.ask("POST", "assets", json!({"name": name, "exact": true, "kind": "image"})).await; }
        let called = |id: &str| serde_json::from_value::<api::calcifer::project::Called>(json!({"id": id, "name": "look_at", "arguments": "{}", "own": true})).unwrap();
        let did = |name: &str, sha256: &str| Did { output: format!("{name} take 1, image:"), file: Some(Looked { name: name.into(), kind: "image".into(), sha256: sha256.to_owned(), of: None }), ..Did::default() };
        let shown = |key: &str, sha256: &str| json!({"key": key, "type": "image", "file": sha256, "description": "", "role": "reference"});
        let answer = |id: u8| {
            let mut version = super::chat_tests::turn(id, 1, None, "");
            version.files = [("text".to_owned(), words.clone())].into();
            let turn = version.turn.as_mut().unwrap();
            turn.prompt = json!({"text": "Who is <Performer> beside <given>?", "references": [shown("Performer", &face), shown("given", &given)]});
            turn.calls = vec![called("call_1"), called("call_2")];
            turn.did = [("call_1".to_owned(), did("Lamp", &lamp)), ("call_2".to_owned(), did("Pier", &pier))].into();
            version
        };
        for name in ["chat", "other"] {
            page.ask("POST", "assets", json!({"name": name, "exact": true, "kind": "text", "tool": super::chat_tests::TOOL, "fields": {}})).await;
        }
        folder.update_lock(|lock| {
            for (name, file) in [("Lamp", &lamp), ("Pier", &pier)] {
                lock.asset_mut(name, "image").list(Version { number: 1, files: [("image".to_owned(), file.clone())].into(), created_at_ms: Some(now_ms()), ..Default::default() });
            }
            lock.asset_mut("chat", "text").list(answer(1));
            lock.asset_mut("other", "text").list(answer(2));
        }).unwrap();
        let staged = folder.dir.join(crate::runs::files::STAGED).join(super::folder::hex_of(&lamp));
        std::fs::create_dir_all(staged.parent().unwrap()).unwrap();
        std::fs::write(&staged, b"a lamp").unwrap();

        let there = || [&face, &lamp, &pier, &given].map(|sha256| folder.dir.join(super::folder::FILES).join(format!("{}.png", super::folder::hex_of(sha256))).exists());
        let read = || json!(chat::view(folder, &folder.lock().unwrap(), "chat", &super::chat_tests::id_of(1), &[], None).unwrap().messages).to_string();
        let deleted = async || {
            let read = axum::extract::Query(super::Read { assets: false });
            super::state(axum::extract::State(page.api.clone()), axum::extract::Path(page.project.id.clone()), read).await.unwrap().0.deleted_files
        };
        // The Timeline's assistant has turns of its own.
        let timelines = || {
            let row = super::db::DirectorTurnRow { box_id: "box-film".into(), turn_id: "turn-1".into(), ord: 1, after_id: None, record: String::new() };
            let held = serde_json::from_value(json!({"turn": answer(3).turn.unwrap(), "answer_text": "Both stand there."})).unwrap();
            let sent = super::director_chat::as_sent(&page.project, vec![(row, held)]).unwrap();
            json!(super::director_chat::build_history_state(&page.project.id, &sent).messages).to_string()
        };
        let both = |said: &str| [&face, &lamp].map(|sha256| said.contains(sha256.as_str()));

        // Within the time for Undo all is as it was, for the chat too.
        for name in ["Performer", "Lamp"] { page.ask("DELETE", &format!("assets/{name}"), Value::Null).await; }
        purge::purge(folder, now_ms()).unwrap();
        copies::clear(&page.api, folder).unwrap();
        assert_eq!((there(), both(&read()), deleted().await), ([true; 4], [true; 2], vec![]));
        assert!(timelines().contains(&lamp));

        // An open page hears of the purge, though it read the project after the time was over: nothing else changes then.
        let hears = async || match super::model::told(&page.api, page.project.id.clone(), &folder.dir, false).await {
            api::calcifer::StreamEvent::ProjectChanged { state, .. } => state.map(|state| state.deleted_files),
            other => panic!("{other:?}"),
        };
        folder.update_lock(|lock| {
            let gone = lock.assets.iter_mut().filter(|(key, _)| key.contains(TOMBSTONE));
            gone.for_each(|(_, held)| held.deleted_ms = Some(now_ms() - purge::window_ms() - 1));
        }).unwrap();
        hears().await;
        purge::purge(folder, now_ms()).unwrap();
        copies::clear(&page.api, folder).unwrap();
        assert!(there() == [false, false, true, true] && !staged.exists(), "{:?}", there());
        assert_eq!(hears().await.unwrap().len(), 2);
        let said = read();
        assert_eq!(both(&said), [false; 2], "{said}");
        assert!(said.contains("She stands by the lamp.") && said.contains(&given) && said.contains(&pier) && said.matches("The picture was deleted.").count() == 2, "{said}");
        assert_eq!(std::collections::BTreeSet::from_iter(deleted().await), std::collections::BTreeSet::from([face.clone(), lamp.clone()]));
        let said = timelines();
        assert!(!said.contains(&lamp) && said.contains(&pier) && said.contains("The picture was deleted.") && said.contains("Both stand there."), "{said}");

        // The next question is really sent.
        let ask = json!({"names": ["chat"], "on": ["rental"], "question": "And at noon?", "pickup": {"take": "<chat.1>", "out_frame": 0}});
        super::render(&page.api, &page.project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
        let (_, sent) = tokio::time::timeout(std::time::Duration::from_secs(60), plain_tests::first_run(&page.api, &page.project)).await.unwrap();
        let sent = sent.to_string();
        assert!(both(&sent) == [false; 2] && sent.contains("And at noon?") && sent.contains(&given), "{sent}");

        // A chat that goes takes what it was given only once no other has it, and never a box's.
        page.ask("DELETE", "assets/other", Value::Null).await;
        purge::purge(folder, now_ms() + purge::window_ms() + 1).unwrap();
        copies::clear(&page.api, folder).unwrap();
        assert_eq!(there(), [false, false, true, true]);
        let marked = folder.document().unwrap().unwrap().purged_files(&[]).unwrap();
        assert_eq!([&face, &lamp, &pier, &given].map(|sha256| marked.contains(sha256)), [true, true, false, false]);
    });
}

/// A picture that a character has among her photos and that a chat was shown: it stays while she's there, and goes with her, whatever the chat says.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_characters_photo_that_a_chat_saw_goes_with_her() {
    let root = tempfile::tempdir().unwrap();
    let (page, face) = Page::open(root.path()).await;
    let (folder, file) = (&page.project.folder, page.file(&face));
    let looks = json!([{"id": "default", "name": "Default", "prompt": "", "takes": []}]);
    let mara = json!({"character": {"raws": ["<Gone.1>"], "rawPins": [{"sha256": face}], "looks": looks}});
    page.ask("POST", "assets", json!({"name": "Mara", "exact": true, "kind": "image", "fields": mara})).await;
    page.ask("POST", "assets", json!({"name": "chat", "exact": true, "kind": "text", "tool": super::chat_tests::TOOL, "fields": {}})).await;
    let mut answer = super::chat_tests::turn(1, 1, None, "");
    answer.turn.as_mut().unwrap().prompt = json!({"text": "Who is <Performer>?", "references": [{"key": "Performer", "type": "image", "file": face}]});
    folder.update_lock(|lock| lock.asset_mut("chat", "text").list(answer)).unwrap();
    let ends = || purge::purge(folder, now_ms() + purge::window_ms() + 1).unwrap();
    page.ask("DELETE", "assets/Performer", Value::Null).await;
    ends();
    assert!(file.exists(), "it's one of Mara's");
    page.ask("DELETE", "assets/Mara", Value::Null).await;
    ends();
    assert!(!file.exists());
    let lock = folder.lock().unwrap();
    assert!(folder.gone(&lock, lock.assets.values().flat_map(super::folder::Asset::seen)).unwrap().contains(&face));
}

/// A film is deleted for good. The pieces that were cut from it for a run go with it, and what was cut from those: the clip, the one staged, and the one kept
/// among the project's files. A piece that a box shows stays, as does one that a run still reads, until that's over.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_pieces_of_a_deleted_film_go_with_it() {
    use crate::runs::files;
    let root = tempfile::tempdir().unwrap();
    let (page, film) = Page::open(root.path()).await;
    let folder = &page.project.folder;
    let clips = folder.dir.join(crate::private_io::OWN).join("clips");
    let staged = folder.dir.join(files::STAGED);
    for dir in [&clips, &staged] { std::fs::create_dir_all(dir).unwrap(); }
    // As `Clips::cut` names them, by the first of its source's hash.
    let cut = |of: &str, bytes: &[u8]| {
        let digest = api::ids::Digest::of(bytes);
        let at = [clips.join(format!("{}.0123456789abcdef.mp4", &super::folder::hex_of(of)[..48])), staged.join(hex::encode(digest.bytes()))];
        for path in &at { std::fs::write(path, bytes).unwrap(); }
        (digest.to_string(), at)
    };
    let (piece, at) = cut(&film, b"a piece of it");
    let (_, of_piece) = cut(&piece, b"a piece of the piece");
    let (_, another) = cut(&"5".repeat(64), b"a piece of another film");
    let kept = |bytes: &[u8]| {
        let from = root.path().join("kept.mp4");
        std::fs::write(&from, bytes).unwrap();
        folder.keep(&from).unwrap()
    };
    assert_eq!(kept(b"a piece of it"), piece);
    let file = page.file(&piece);
    let shown = clips.join(format!("{}.fedcba9876543210.mp4", &super::folder::hex_of(&film)[..48]));
    std::fs::write(&shown, b"a piece that a box shows").unwrap();
    let its = kept(b"a piece that a box shows");
    page.ask("POST", "assets", json!({"name": "Poster", "exact": true, "kind": "video"})).await;
    let take = Version { number: 1, files: Files::from([("video".into(), its.clone())]), ..Default::default() };
    folder.update_lock(|lock| lock.asset_mut("Poster", "video").versions.push(take)).unwrap();

    // No clip but named like one, and one that an earlier Calcifer was cutting.
    let (folder_of, broken) = (clips.join(format!("{}.frames", super::folder::hex_of(&film))), clips.join(".cut-abc.mp4"));
    std::fs::create_dir(&folder_of).unwrap();
    std::fs::write(&broken, b"the start of a piece").unwrap();
    std::fs::File::options().write(true).open(&broken).unwrap().set_modified(std::time::UNIX_EPOCH).unwrap();
    purge::started_ms();
    // Begun before the deletion, FFmpeg has written nothing yet.
    std::thread::sleep(std::time::Duration::from_millis(5));
    let going = clips.join(".cut-def.mp4");
    std::fs::write(&going, b"").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(5));
    page.ask("DELETE", "assets/Performer", Value::Null).await;
    purge::purge(folder, now_ms() + purge::window_ms() + 1).unwrap();
    assert!(file.exists() && at.iter().chain(&of_piece).all(|copy| copy.exists()));
    assert!(matches!(copies::clear(&page.api, folder).unwrap(), copies::Left::Machine { waits: false, .. }));
    assert!(!folder_of.exists() && !broken.exists() && going.exists());
    let left: Vec<_> = std::iter::once(&file).chain(&at).chain(&of_piece).filter(|copy| copy.exists()).collect();
    assert!(left.is_empty(), "{left:?}");
    assert!(!folder.lock().unwrap().files.contains_key(&piece));
    assert!(page.file(&its).exists() && another.iter().all(|copy| copy.exists()));
}
