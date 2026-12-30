//! A disk that's kept busy, by a download say, can hold up a save of a project for minutes. Meanwhile the project is read, and a stop reaches the
//! machine that keeps the disk busy (cl-1906).
use std::{sync::Arc, time::Duration};

use api::{calcifer::Status, machine as v1};
use reqwest::{Client, RequestBuilder};
use serde_json::json;

use super::{Project, called_models_tests::{free, makes, renders, room_for_10}, migrate_tests::build_test_api, plain_tests::deep};
use crate::{api::Api, compute_machine::tests::Told, store::{RunFilter, RunJournal as _, RunRow, State}};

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

/// A project with a run of its box `Boat` on a rental, which is told of every stop.
struct Going {
    api: Arc<Api>,
    told: Arc<Told>,
    project: Arc<Project>,
    at: String,
    run: RunRow,
}

impl Going {
    async fn new(root: &std::path::Path) -> Self {
        let (api, project) = room_for_10(root).await;
        free(&api, 300);
        let told = crate::runs::tests::up(&api, root, "rental");
        makes(&api, &project, "Boat", "p-h3-image/generate").await;
        renders(&api, &project, json!({"names": ["Boat"], "on": ["rental"], "no_enhance": true})).await;
        let run = run_that("a render", &api, &project, |run| run.state == State::Accepted).await;
        let at = served(&api, &project).await;
        Self { api, told, project, at, run }
    }

    async fn hears(&self, what: &str) { self.told_of(what, &self.run).await }

    async fn told_of(&self, what: &str, run: &RunRow) {
        let told = || self.told.canceled.lock().unwrap().iter().any(|id| id == run.sent_id().as_str());
        soon(&format!("the machine for the stop of {what}"), async { while !told() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
    }
}

/// Each way to stop a run, while a save of its project waits for the disk: its machine hears it, and the project is read. The stop is kept once
/// the disk is through.
#[test]
fn a_stop_reaches_its_machine_while_a_save_waits_for_the_disk() {
    deep(async {
        for what in ["the run", "its box", "its box deleted"] {
            let root = tempfile::tempdir().unwrap();
            let going = Going::new(root.path()).await;
            let (project, at, run, http) = (&going.project, &going.at, &going.run, Client::new());
            let stuck = project.folder.stuck();
            let stop = tokio::spawn(answered(match what {
                "the run" => http.post(format!("{at}/runs/{}/cancel", run.id)),
                "its box" => http.post(format!("{at}/cancel")).json(&json!({"names": ["Boat"]})),
                _ => http.delete(format!("{at}/assets/Boat")),
            }));
            going.hears(what).await;
            soon("a read", answered(http.get(format!("{at}/assets/Boat")))).await;
            assert!(stuck.waits());

            drop(stuck);
            soon("the stop's answer", stop).await.unwrap();
            run_that("the kept stop", &going.api, project, |now| now.id == run.id && (now.cancel_requested || now.state == State::Settled)).await;
            going.api.down().await.unwrap();
        }
    });
}

/// Two runs stopped one after the other, while a save of their project waits for the disk: the second one's machine hears it too, though the first
/// stop isn't saved yet.
#[test]
fn a_second_stop_doesnt_wait_for_the_first() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let going = Going::new(root.path()).await;
        let (project, at) = (&going.project, &going.at);
        makes(&going.api, project, "Ship", "p-h3-image/generate").await;
        renders(&going.api, project, json!({"names": ["Ship"], "on": ["rental"], "no_enhance": true})).await;
        let ship = run_that("a second render", &going.api, project, |run| run.state == State::Accepted && run.id != going.run.id).await;
        let stuck = project.folder.stuck();
        let mut stops = vec![];
        for (what, run) in [("Boat", &going.run), ("Ship", &ship)] {
            stops.push(tokio::spawn(answered(Client::new().post(format!("{at}/runs/{}/cancel", run.id)))));
            going.told_of(what, run).await;
        }
        assert!(stuck.waits());
        drop(stuck);
        for stop in stops { soon("a stop's answer", stop).await.unwrap(); }
        going.api.down().await.unwrap();
    });
}

/// While another program has the project's file, no stop can be saved, and whoever asks is told so. Its machine hears it all the same.
#[test]
fn a_stop_that_cant_be_saved_reaches_its_machine() {
    deep(async {
        for what in ["the run", "its box"] {
            let root = tempfile::tempdir().unwrap();
            let going = Going::new(root.path()).await;
            let (project, at, run, http) = (&going.project, &going.at, &going.run, Client::new());
            let other = rusqlite::Connection::open(project.folder.db()).unwrap();
            other.busy_timeout(Duration::from_secs(5)).unwrap();
            other.execute_batch("BEGIN IMMEDIATE").unwrap();
            let stop = match what {
                "the run" => http.post(format!("{at}/runs/{}/cancel", run.id)),
                _ => http.post(format!("{at}/cancel")).json(&json!({"names": ["Boat"]})),
            };
            let refused = stop.header("idempotency-key", hex::encode(crate::random())).send().await.unwrap();
            assert!(refused.status().is_server_error(), "{what}, {}: {}", refused.status(), refused.text().await.unwrap());
            going.hears(what).await;
            other.execute_batch("ROLLBACK").unwrap();
            going.api.down().await.unwrap();
        }
    });
}

/// A stop that its machine heard, and that nothing here had written down as Calcifer ended: after the next start the run ends as canceled. It
/// isn't sent again, nor is another made for its box.
#[test]
fn a_stop_that_only_its_machine_heard_outlives_calcifer() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let going = Going::new(root.path()).await;
        let (project, run) = (&going.project, &going.run);
        going.api.calcifer.stop_at_machine(&run.id);
        going.hears("the run").await;
        let kept = run_that("the run", &going.api, project, |now| now.id == run.id).await;
        assert_eq!((kept.state, kept.cancel_requested), (State::Accepted, false));
        let (dir, id) = (project.folder.dir.clone(), run.id.clone());
        going.api.down().await.unwrap();
        drop(going);

        let api = build_test_api(root.path());
        let told = crate::runs::tests::up(&api, root.path(), "rental");
        *told.ended.lock().unwrap() = Some(v1::Outcome { status: "canceled".into(), ..Default::default() });
        let project = api.projects.open(&api, &dir).unwrap();
        let store = super::journal::RunOwner::of(&project, &api.calcifer).store().unwrap();
        api.calcifer.attach_project(&store).unwrap();
        super::take_up(&api, &store).unwrap();
        let ended = run_that("its end", &api, &project, |now| now.id == id && now.state == State::Settled).await;
        assert_eq!(ended.status, Some(Status::Canceled), "{:?}", ended.reason);
        soon("its box", async { while !project.folder.walk_now().unwrap().pending.is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        tokio::time::sleep(Duration::from_secs(1)).await;
        let runs = store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0;
        assert_eq!((runs.len(), told.sent.lock().unwrap().len()), (1, 0), "{runs:?}");
        api.down().await.unwrap();
    });
}
