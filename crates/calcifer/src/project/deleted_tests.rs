//! What was deleted, found and brought back over the routes a page uses (cl-1860).
use std::sync::Arc;

use api::calcifer::project::{Deleted, Restored};
use serde_json::{Value, json};

use super::{Project, folder::TOMBSTONE, now_ms, plain_tests, purge};

struct Page {
    http: reqwest::Client,
    at: String,
    project: Arc<Project>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for Page {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl Page {
    /// A project with the text Slogan, and Performer with one picture.
    async fn open(root: &std::path::Path) -> (Self, String) {
        let (api, project, face) = plain_tests::stage(root).await;
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{}", listen.local_addr().unwrap(), project.id);
        let routes = super::routes(&api).with_state(api.clone());
        let server = tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
        (Self { http: reqwest::Client::new(), at, project, server }, face)
    }

    async fn ask(&self, method: &str, path: &str, body: Value) -> String {
        let said = self.http.request(method.parse().unwrap(), format!("{}/{path}", self.at)).json(&body).send().await.unwrap();
        let (status, text) = (said.status(), said.text().await.unwrap());
        assert!(status.is_success(), "{method} {path}: {status} {text}");
        text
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
        page.ask("PATCH", "assets/Slogan", json!({"fields": {"text": format!("Open until {n}")}})).await;
    }
    let listed = page.deleted().await.items;
    assert_eq!(listed.len(), 1, "{listed:?}");
    assert_eq!((listed[0].name.as_str(), listed[0].takes, listed[0].file.as_ref(), listed[0].words.as_deref()), ("Performer", 1, Some(&face), Some("a tall singer")));
    assert_eq!(listed[0].gone_ms, Some(listed[0].at_ms + purge::window_ms()));

    assert_eq!(page.restore(&listed[0].id).await, Restored { name: "Performer".into(), was: None, take: None });
    assert_eq!(page.sees("Performer"), before);
    assert_eq!(page.project.folder.written().unwrap().get("Performer").unwrap().id, id);
    assert!(page.deleted().await.items.is_empty());
    page.ask("POST", "history/undo", json!({})).await;
    assert_eq!(page.sees("Performer"), None);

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
    let purged = || purge::purge(folder, now_ms(), &[]).unwrap();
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
    page.ask("DELETE", "deleted", Value::Null).await;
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
