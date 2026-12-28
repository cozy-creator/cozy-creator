//! What a video's plan keeps of its finished shots (cl-1845): through a save typed before they were done, an Undo and a restart.
use std::{path::PathBuf, sync::Arc, time::Duration};

use axum::{body::Bytes, extract::{Path, State}, http::HeaderMap};
use serde_json::{Value, json};

use super::{Project, assets, history, migrate_tests::build_test_api, plain_tests::{self, deep}, vault::locking_tests::silent_machine, video_timeline_tests::filmed};
use crate::{api::Api, store::{RunFilter, RunJournal as _}};

struct Film {
    api: Arc<Api>,
    project: Arc<Project>,
    told: Arc<crate::compute_machine::tests::Told>,
    clip: PathBuf,
}

fn two_shots() -> Value {
    json!({
        "version": 2, "fps": {"num": 24, "den": 1}, "frames": 240,
        "shots": [{"id": "s1", "frames": 120, "prompt": "A ferry leaves the quay."}, {"id": "s2", "frames": 120, "prompt": "Gulls over the bay."}],
        "clips": [{"id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 120}, {"id": "c2", "shot_id": "s2", "track": "V1", "at": 120, "in": 0, "out": 120}]
    })
}

impl Film {
    async fn of(root: &std::path::Path) -> Self {
        let (api, project, _) = plain_tests::stage(root).await;
        let told = silent_machine(&api, "rental", root.join("rental.key")).await;
        let clip = root.join("clip.mp4");
        filmed(&clip, "testsrc2=", 5);
        let made = json!({"name": "Movie", "exact": true, "kind": "video", "fields": {}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let film = Self { api, project, told, clip };
        film.saves(two_shots()).await;
        film
    }

    /// As the page saves a plan: whole.
    async fn saves(&self, plan: Value) {
        let body = json!({"fields": {"video_timeline": plan}});
        let _ = assets::patch(State(self.api.clone()), Path((self.project.id.clone(), "Movie".into())), Ok(Bytes::from(body.to_string()))).await.map_err(|refused| refused.0).unwrap();
    }

    fn plan(&self) -> Value { self.project.folder.written().unwrap().get("Movie").unwrap().get("video_timeline").cloned().unwrap() }

    fn takes(&self) -> Vec<bool> { self.plan()["shots"].as_array().unwrap().iter().map(|shot| shot["take"].is_object()).collect() }

    async fn renders(&self) {
        let ask = json!({"names": ["Movie"], "on": ["rental"]});
        super::render(&self.api, &self.project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
    }

    async fn runs(&self) -> usize { self.api.projects.store(&self.api, &self.project.id).await.unwrap().runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len() }

    async fn accepted(&self, number: u64) {
        let store = self.api.projects.store(&self.api, &self.project.id).await.unwrap();
        let there = async { while !store.run_by_number(number).unwrap().is_some_and(|run| run.state == crate::store::State::Accepted) { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), there).await.unwrap_or_else(|_| panic!("run {number} isn't there: {:?}", self.project.jobs.board().ended));
    }

    /// Its machine has made run `number`'s film.
    async fn makes(&self, number: u64) {
        self.accepted(number).await;
        let store = self.api.projects.store(&self.api, &self.project.id).await.unwrap();
        let run = store.run_by_number(number).unwrap().unwrap();
        let bytes = std::fs::read(&self.clip).unwrap();
        self.told.made.lock().unwrap().insert((run.sent_id().as_str().to_owned(), "video".to_owned()), bytes.clone().into());
        let product = json!({"output": "video", "index": 0, "rev": 1, "length": bytes.len(), "digest": super::folder::hash(&self.clip).unwrap(), "media_type": "video/mp4"});
        let events = store.settle(run.id.as_str(), &serde_json::from_value(json!({"status": "succeeded", "outputs": [product]})).unwrap(), 1).unwrap();
        self.api.calcifer.publish(&run.id, events);
        self.api.calcifer.wake(&run.id);
    }

    fn versions(&self) -> Vec<(u32, bool)> { self.project.folder.lock().unwrap().asset("Movie").map(|held| held.versions.iter().map(|version| (version.number, version.failure.is_some())).collect()).unwrap_or_default() }

    async fn lands(&self, versions: usize) {
        let landed = async { while self.versions().len() < versions { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), landed).await.unwrap_or_else(|_| panic!("it doesn't land: {:?}, {:?}", self.versions(), self.project.jobs.board().ended));
    }

    async fn undoes(&self) -> Result<Value, api::error::Error> {
        history::undo(State(self.api.clone()), Path(self.project.id.clone()), HeaderMap::new(), Ok(Bytes::from("{}"))).await.map(|stepped| serde_json::to_value(stepped.0).unwrap()).map_err(|refused| refused.0)
    }
}

fn without_ffmpeg() -> bool { assert!(strassen_media::ffmpeg_available() && strassen_media::ffprobe_available(), "needs ffmpeg and ffprobe"); false }

/// The page saves the whole plan. What a person typed while the shots were made must not take the finished shots away.
#[test]
fn a_plan_typed_before_its_shots_were_done_keeps_them() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let mut typed = film.plan();
        film.renders().await;
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        assert_eq!(film.takes(), [true, true]);
        typed["shots"][1]["prompt"] = json!("Gulls over the bay, in the rain.");
        film.saves(typed).await;
        assert_eq!(film.takes(), [true, true], "the save took a finished shot away");
        film.renders().await;
        film.makes(3).await;
        film.lands(2).await;
        assert_eq!(film.runs().await, 3, "a finished shot was made and paid again");
        film.api.down().await.unwrap();
    });
}

/// Undo takes back what a person did to the plan, also once a render has finished since, and leaves the finished shots.
#[test]
fn undo_after_a_render_takes_back_the_edit_and_leaves_the_shots() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let mut plan = film.plan();
        plan["shots"][1]["prompt"] = json!("Gulls over the bay, in the rain.");
        film.saves(plan).await;
        film.renders().await;
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        let undone = film.undoes().await;
        assert_eq!(film.plan()["shots"][1]["prompt"], "Gulls over the bay.", "Undo did: {undone:?}");
        assert_eq!(film.takes(), [true, true], "Undo took a finished shot away: {undone:?}");
        film.api.down().await.unwrap();
    });
}

/// Cozy restarts while a video's first shot is made: that shot's film is no take of the video, and it isn't made twice.
#[test]
fn a_restart_goes_on_with_the_shot_on_its_way() {
    if without_ffmpeg() { return }
    let root = tempfile::tempdir().unwrap();
    let at = root.path().to_owned();
    deep(async move {
        let film = Film::of(&at).await;
        film.renders().await;
        film.accepted(1).await;
        film.accepted(2).await;
        super::chat_fit_tests::exits(&film.api).await;
    });
    let at = root.path().to_owned();
    deep(async move {
        let api = build_test_api(&at);
        let told = silent_machine(&api, "rental", at.join("rental.key")).await;
        let project = api.projects.open(&api, &at.join("project")).unwrap();
        let store = super::journal::RunOwner::of(&project, &api.calcifer).store().unwrap();
        api.calcifer.attach_project(&store).unwrap();
        super::take_up(&api, &store).unwrap();
        let film = Film { api, project, told, clip: at.join("clip.mp4") };
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        tokio::time::sleep(Duration::from_secs(3)).await;
        let frames = {
            let lock = film.project.folder.lock().unwrap();
            let video = lock.asset("Movie").unwrap().versions[0].files["video"].clone();
            strassen_media::Mp4Reader::read_video_frames_rgb8(&film.project.folder.path(&lock.files[&video].path).unwrap(), 0, None).unwrap().frame_count
        };
        assert_eq!((film.versions().len(), frames, film.runs().await, film.takes()), (1, 240, 2, vec![true, true]), "takes, frames of the first, runs, finished shots");
        film.api.down().await.unwrap();
    });
}
