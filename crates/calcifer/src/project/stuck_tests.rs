//! A disk that's kept busy, by a download say, can hold up a save of a project for minutes. Meanwhile the project is read, and a stop reaches the
//! machine that keeps the disk busy (cl-1906).
use std::{sync::Arc, time::Duration};

use reqwest::{Client, RequestBuilder};
use serde_json::json;

use super::{Project, called_models_tests::{free, makes, renders, room_for_10}, plain_tests::deep};
use crate::{api::Api, store::{RunFilter, RunJournal as _, RunRow, State}};

/// Where the routes of `project` are served.
async fn served(api: &Arc<Api>, project: &Project) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::routes(api).with_state(api.clone());
    tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    at
}

async fn soon<T>(what: &str, come: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(30), come).await.unwrap_or_else(|_| panic!("{what} waits"))
}

/// The run of `project` that's `wanted`.
async fn run_that(what: &str, api: &Arc<Api>, project: &Project, wanted: impl Fn(&RunRow) -> bool) -> RunRow {
    let store = api.projects.store(api, &project.id).await.unwrap();
    soon(what, async { loop {
        let runs = store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0;
        if let Some(run) = runs.into_iter().find(&wanted) { return run }
        tokio::time::sleep(Duration::from_millis(20)).await;
    } }).await
}

async fn answered(ask: RequestBuilder) {
    let answer = ask.header("idempotency-key", hex::encode(crate::random())).send().await.unwrap();
    assert!(answer.status().is_success(), "{}", answer.text().await.unwrap());
}

/// Each way to stop a run, while a save of its project waits for the disk: its machine hears it, and the project is read. A run of another
/// project is stopped to its end.
#[test]
fn a_stop_reaches_its_machine_while_a_save_waits_for_the_disk() {
    deep(async {
        for what in ["the run", "its box", "its box deleted", "the chat"] {
            let root = tempfile::tempdir().unwrap();
            let (api, project) = room_for_10(root.path()).await;
            free(&api, 300);
            let told = crate::runs::tests::up(&api, root.path(), "rental");
            let elsewhere = root.path().join("other");
            std::fs::create_dir(&elsewhere).unwrap();
            super::made_new(&api, &elsewhere, "Other", false).unwrap();
            let other = api.projects.open(&api, &elsewhere).unwrap();
            let (at, at_other, http) = (served(&api, &project).await, served(&api, &other).await, Client::new());
            makes(&api, &project, "Film", "minimax-h3/generate").await;
            let asks = json!({"names": ["Boat"], "on": ["rental"], "no_enhance": true});
            for project in [&project, &other] {
                makes(&api, project, "Boat", "p-h3-image/generate").await;
                if what != "the chat" || project.id == other.id { renders(&api, project, asks.clone()).await; }
            }
            if what == "the chat" {
                tokio::spawn(http.post(format!("{at}/assets/Film/director")).header("idempotency-key", "said").json(&json!({"message": "A boat in the rain.", "on": ["rental"]})).send());
            }
            let goes = |run: &RunRow| run.state == State::Accepted && run.target.contains(if what == "the chat" { "qwen4" } else { "p-h3-image" });
            let run = run_that(what, &api, &project, goes).await;
            let others = run_that("the other run", &api, &other, |run| run.state == State::Accepted).await;

            let stuck = project.folder.stuck();
            let stop = match what {
                "the run" => http.post(format!("{at}/runs/{}/cancel", run.id)),
                "its box" => http.post(format!("{at}/cancel")).json(&json!({"names": ["Boat"]})),
                "its box deleted" => http.delete(format!("{at}/assets/Boat")),
                _ => http.post(format!("{at}/assets/Film/director/stop")),
            };
            let stop = tokio::spawn(answered(stop));
            let hears = async { while !told.canceled.lock().unwrap().iter().any(|id| id == run.sent_id().as_str()) { tokio::time::sleep(Duration::from_millis(20)).await } };
            soon(&format!("the machine for the stop of {what}"), hears).await;
            soon("a read", answered(http.get(format!("{at}/assets/Film/director")))).await;
            soon("a stop in another project", answered(http.post(format!("{at_other}/runs/{}/cancel", others.id)))).await;
            assert!(stuck.waits());

            drop(stuck);
            soon("the stop's answer", stop).await.unwrap();
            run_that("the kept stop", &api, &project, |now| now.id == run.id && (now.cancel_requested || now.state == State::Settled)).await;
            api.down().await.unwrap();
        }
    });
}
