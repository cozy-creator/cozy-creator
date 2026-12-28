//! A box's drafts through Calcifer's real routes and `project.db`.
use std::time::Instant;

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

    async fn put(&self, name: &str, id: &str, number: u32, active: bool, words: &str) -> reqwest::Response {
        self.put_at(name, id, number, 1000 + i64::from(number), active, words).await
    }

    async fn put_at(&self, name: &str, id: &str, number: u32, at_ms: i64, active: bool, words: &str) -> reqwest::Response {
        let draft = json!({ "number": number, "at_ms": at_ms, "active": active, "tool": "fixture/image", "fields": { "prompt": words } });
        self.http.put(format!("{}/assets/{name}/drafts/{id}", self.at)).json(&draft).send().await.unwrap()
    }

    async fn delete(&self, path: &str) -> reqwest::Response {
        self.http.delete(format!("{}/{path}", self.at)).send().await.unwrap()
    }

    async fn post(&self, path: &str, body: Value) {
        let answer = self.http.post(format!("{}/{path}", self.at)).json(&body).send().await.unwrap();
        assert!(answer.status().is_success(), "{path}: {}", answer.text().await.unwrap());
    }

    /// Its drafts as a page reads them with the box: each one's id, whether it's active, and its words.
    async fn drafts(&self, name: &str) -> (u64, Vec<(String, bool, String)>) {
        let read: Value = self.http.post(format!("{}/read", self.at)).json(&json!({ "names": [name] })).send().await.unwrap().json().await.unwrap();
        let drafts: Drafts = serde_json::from_value(read["found"][0]["drafts"].clone()).unwrap();
        (drafts.rev, drafts.takes.into_iter().map(|draft| (draft.id, draft.active, draft.fields["prompt"].as_str().unwrap().to_owned())).collect())
    }
}

fn said(id: &str, active: bool, words: &str) -> (String, bool, String) {
    (id.into(), active, words.into())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drafts_stay_with_their_box() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let (id, dir) = (project.id.clone(), project.folder.dir.clone());
    let page = Page::of(&api, &id).await;

    let first: Drafts = page.put("Performer", "a", 2, true, "Red").await.json().await.unwrap();
    let second: Drafts = page.put("Performer", "b", 3, true, "Blue").await.json().await.unwrap();
    assert!(second.rev > first.rev);
    let both = vec![said("b", true, "Blue"), said("a", false, "Red")];
    assert_eq!(page.drafts("Performer").await, (second.rev, both.clone()), "one is active");
    let again: Drafts = page.put("Performer", "b", 3, true, "Blue").await.json().await.unwrap();
    assert_eq!(again.takes, second.takes, "said twice is said once");

    page.post("rename", json!({ "from": "Performer", "to": "Singer" })).await;
    assert_eq!(page.drafts("Singer").await.1, both);

    drop(project);
    api.projects.close_all_open(Instant::now() + std::time::Duration::from_secs(10));
    let project = api.projects.open(&api, &dir).unwrap();
    let (rev, takes) = page.drafts("Singer").await;
    assert_eq!(takes, both, "read again from project.db");
    assert!(rev > again.rev, "what's read after a restart is later than anything before it");

    assert!(page.delete("assets/Singer").await.status().is_success());
    let window = purge::window_ms();
    let gone = || project.folder.journal_read(|conn| Ok(conn.query_row("SELECT count(*) FROM project_drafts WHERE gone_ms IS NOT NULL", [], |row| row.get::<_, u32>(0))?)).unwrap();
    assert_eq!(gone(), 2);
    assert!(settle(&project.folder, super::super::now_ms()).unwrap().is_some(), "due once Undo is over");
    page.post("history/undo", json!({})).await;
    assert_eq!(gone(), 0, "a later delete starts its own time");
    assert_eq!(page.drafts("Singer").await.1, both, "back with its box");
    assert_eq!(settle(&project.folder, super::super::now_ms() + 2 * window).unwrap(), None, "and no longer due");
    forget(&project);
    assert_eq!(page.drafts("Singer").await.1, both);

    assert!(page.delete("assets/Singer/drafts/a").await.status().is_success());
    assert!(page.delete("assets/Singer/drafts/a").await.status().is_success(), "gone already");
    assert_eq!(page.drafts("Singer").await.1, [said("b", true, "Blue")]);

    assert!(page.delete("assets/Singer").await.status().is_success());
    assert_eq!(settle(&project.folder, super::super::now_ms() + window + 1000).unwrap(), None);
    assert!(read(&project.folder).unwrap().is_empty(), "forgotten with what Undo no longer brings back");
    forget(&project);
    assert!(project.draft_takes.lock().unwrap().is_empty());

    assert_eq!(page.put("Singer", "c", 4, true, "Green").await.status(), 404);
    assert!(page.put("Slogan", "c", 0, true, "Green").await.status().is_client_error());

    // Creation chronology (`at_ms DESC`) governs draft ordering even when an older draft carries a higher speculative number (cl-1854).
    let _: Drafts = page.put_at("Slogan", "older-high", 9, 2000, false, "Older").await.json().await.unwrap();
    let latest: Drafts = page.put_at("Slogan", "newer-low", 2, 5000, true, "Newer").await.json().await.unwrap();
    let expected = vec![said("newer-low", true, "Newer"), said("older-high", false, "Older")];
    assert_eq!(latest.takes.iter().map(|d| (d.id.clone(), d.active, d.fields["prompt"].as_str().unwrap().to_owned())).collect::<Vec<_>>(), expected);
    assert_eq!(page.drafts("Slogan").await.1, expected);
    drop(project);
    api.projects.close_all_open(Instant::now() + std::time::Duration::from_secs(10));
    let _reopened = api.projects.open(&api, &dir).unwrap();
    assert_eq!(page.drafts("Slogan").await.1, expected, "creation order survives restart");
}
