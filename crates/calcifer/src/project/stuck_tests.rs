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

/// Two projects with a run each of their box `Boat` on one rental, which is told of every stop.
struct Two {
    api: Arc<Api>,
    told: Arc<Told>,
    /// Each project, where it's served, and its run.
    of: [(Arc<Project>, String, RunRow); 2],
}

impl Two {
    async fn going(root: &std::path::Path) -> Self {
        let (api, project) = room_for_10(root).await;
        free(&api, 300);
        let told = crate::runs::tests::up(&api, root, "rental");
        let elsewhere = root.join("other");
        std::fs::create_dir(&elsewhere).unwrap();
        super::made_new(&api, &elsewhere, "Other", false).unwrap();
        let other = api.projects.open(&api, &elsewhere).unwrap();
        let going = async |project: Arc<Project>| {
            makes(&api, &project, "Boat", "p-h3-image/generate").await;
            renders(&api, &project, json!({"names": ["Boat"], "on": ["rental"], "no_enhance": true})).await;
            let run = run_that("a render", &api, &project, |run| run.state == State::Accepted).await;
            let at = served(&api, &project).await;
            (project, at, run)
        };
        let of = [going(project).await, going(other).await];
        Self { api, told, of }
    }

    async fn hears(&self, what: &str, run: &RunRow) {
        let hears = async { while !self.told.canceled.lock().unwrap().iter().any(|id| id == run.sent_id().as_str()) { tokio::time::sleep(Duration::from_millis(20)).await } };
        soon(&format!("the machine for the stop of {what}"), hears).await;
    }
}

/// Each way to stop a run, while a save of its project waits for the disk: its machine hears it, and the project is read. The stop is kept once
/// the disk is through.
#[test]
fn a_stop_reaches_its_machine_while_a_save_waits_for_the_disk() {
    deep(async {
        for what in ["the run", "its box", "its box deleted", "the chat"] {
            let root = tempfile::tempdir().unwrap();
            let two = Two::going(root.path()).await;
            let ((project, at, boat), http) = (&two.of[0], Client::new());
            makes(&two.api, project, "Film", "minimax-h3/generate").await;
            let run = if what == "the chat" {
                let says = http.post(format!("{at}/assets/Film/director")).header("idempotency-key", "said").json(&json!({"message": "A boat in the rain.", "on": ["rental"]}));
                tokio::spawn(says.send());
                run_that("the chat", &two.api, project, |run| run.state == State::Accepted && run.target.contains("qwen4")).await
            } else { boat.clone() };

            let stuck = project.folder.stuck();
            let stop = tokio::spawn(answered(match what {
                "the run" => http.post(format!("{at}/runs/{}/cancel", run.id)),
                "its box" => http.post(format!("{at}/cancel")).json(&json!({"names": ["Boat"]})),
                "its box deleted" => http.delete(format!("{at}/assets/Boat")),
                _ => http.post(format!("{at}/assets/Film/director/stop")),
            }));
            two.hears(what, &run).await;
            soon("a read", answered(http.get(format!("{at}/assets/Film/director")))).await;
            assert!(stuck.waits());

            drop(stuck);
            soon("the stop's answer", stop).await.unwrap();
            run_that("the kept stop", &two.api, project, |now| now.id == run.id && (now.cancel_requested || now.state == State::Settled)).await;
            two.api.down().await.unwrap();
        }
    });
}

/// While a save of one project waits for the disk, and a stop there waits to be kept, a run of another project is stopped at once: its machine
/// hears it, it's kept, and whoever asked has their answer.
#[test]
fn a_stop_waits_for_no_other_projects_disk() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let two = Two::going(root.path()).await;
        let ([(project, at, run), (other, at_other, others)], http) = (&two.of, Client::new());
        let stuck = project.folder.stuck();
        let waits = tokio::spawn(answered(http.post(format!("{at}/runs/{}/cancel", run.id))));
        two.hears("the first run", run).await;
        tokio::time::sleep(Duration::from_millis(300)).await;

        soon("a stop in another project", answered(http.post(format!("{at_other}/runs/{}/cancel", others.id)))).await;
        two.hears("the other run", others).await;
        run_that("the other project's stop", &two.api, other, |now| now.id == others.id && now.cancel_requested).await;
        assert!(stuck.waits() && !waits.is_finished());

        drop(stuck);
        soon("the first stop's answer", waits).await.unwrap();
        two.api.down().await.unwrap();
    });
}

/// A stop that its machine heard, and that nothing here had written down as Calcifer ended: after the next start the run ends as canceled. It
/// isn't sent again, nor is another made for its box.
#[test]
fn a_stop_that_only_its_machine_heard_outlives_calcifer() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let two = Two::going(root.path()).await;
        let (project, _, run) = &two.of[0];
        two.api.calcifer.stop_at_machine(&run.id);
        two.hears("the run", run).await;
        let kept = run_that("the run", &two.api, project, |now| now.id == run.id).await;
        assert_eq!((kept.state, kept.cancel_requested), (State::Accepted, false));
        let (dir, id) = (project.folder.dir.clone(), run.id.clone());
        two.api.down().await.unwrap();
        drop(two);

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
