//! What a video's plan keeps of its finished shots (cl-1845): through a save typed before they were done, an Undo and a restart.
use std::{path::PathBuf, sync::Arc, time::Duration};

use api::calcifer::project::JobState;
use axum::{body::Bytes, extract::{Path, State}};
use reqwest::Method;
use serde_json::{Value, json};

use super::{Project, assets, migrate_tests::build_test_api, plain_tests::{self, deep}, vault::locking_tests::silent_machine, video_timeline_tests::filmed};
use crate::{api::Api, store::{RunFilter, RunJournal as _}};

pub(super) struct Film {
    pub(super) api: Arc<Api>,
    pub(super) project: Arc<Project>,
    pub(super) told: Arc<crate::compute_machine::tests::Told>,
    pub(super) clip: PathBuf,
    /// The project's address, as a page asks it.
    pub(super) at: String,
}

pub(super) async fn served(api: &Arc<Api>, project: &Project) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}", listener.local_addr().unwrap(), project.id);
    let routes = super::routes(api).with_state(api.clone());
    tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    at
}

fn two_shots() -> Value {
    json!({
        "version": 2, "fps": {"num": 24, "den": 1}, "frames": 240,
        "shots": [{"id": "s1", "frames": 120, "prompt": "A ferry leaves the quay."}, {"id": "s2", "frames": 120, "prompt": "Gulls over the bay."}],
        "clips": [{"id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 120}, {"id": "c2", "shot_id": "s2", "track": "V1", "at": 120, "in": 0, "out": 120}]
    })
}

impl Film {
    pub(super) async fn of(root: &std::path::Path) -> Self {
        let (api, project, _) = plain_tests::stage(root).await;
        Self::within(api, project, root).await
    }

    /// What it's made of lies in `root`.
    pub(super) async fn within(api: Arc<Api>, project: Arc<Project>, root: &std::path::Path) -> Self {
        let told = silent_machine(&api, "rental", root.join("rental.key")).await;
        let clip = root.join("clip.mp4");
        filmed(&clip, "testsrc2=", 5);
        let made = json!({"name": "Movie", "exact": true, "kind": "video", "fields": {}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let at = served(&api, &project).await;
        let film = Self { api, project, told, clip, at };
        film.saves(two_shots()).await;
        film
    }

    /// As the page saves a plan: whole.
    async fn saves(&self, plan: Value) {
        let saved = reqwest::Client::new().patch(format!("{}/assets/Movie", self.at)).json(&json!({"fields": {"video_timeline": plan}})).send().await.unwrap();
        assert!(saved.status().is_success(), "{}", saved.text().await.unwrap());
    }

    fn plan(&self) -> Value { self.project.folder.written().unwrap().get("Movie").unwrap().get("video_timeline").cloned().unwrap() }

    pub(super) fn films(&self, shot: &str) -> Vec<String> { self.project.folder.lock().unwrap().asset("Movie").unwrap().films_of(shot).iter().map(|film| film.id.clone()).collect() }

    /// How many films each of its two shots has.
    fn takes(&self) -> [usize; 2] { ["s1", "s2"].map(|shot| self.films(shot).len()) }

    /// What the page is told: of each film its shot, whether it plays, and whether it was made for what the shot says now.
    pub(super) async fn shown(&self) -> Vec<(String, bool, bool)> {
        let model = super::model::of(&self.api, &self.project).await.unwrap();
        let i = model.doc.find("Movie").unwrap();
        model.row(&self.project, i).films.into_iter().map(|film| (film.shot, film.plays, film.suits)).collect()
    }

    /// Changes the plan as the page does, and saves it.
    pub(super) async fn changes(&self, change: impl FnOnce(&mut Value)) {
        let mut plan = self.plan();
        change(&mut plan);
        self.saves(plan).await;
    }

    /// Renders, and nothing is made for it.
    async fn plays_what_is_there(&self, runs: usize, versions: usize) {
        self.renders().await;
        self.is_over().await;
        assert_eq!((self.runs().await, self.versions().len()), (runs, versions), "runs and takes: a finished shot was made and paid again, or a take is missing");
    }

    async fn renders(&self) {
        let ask = json!({"names": ["Movie"], "on": ["rental"]});
        super::render(&self.api, &self.project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
    }

    pub(super) async fn runs(&self) -> usize { self.api.projects.store(&self.api, &self.project.id).await.unwrap().runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len() }

    pub(super) async fn accepted(&self, number: u64) {
        let store = self.api.projects.store(&self.api, &self.project.id).await.unwrap();
        let there = async { while !store.run_by_number(number).unwrap().is_some_and(|run| run.state == crate::store::State::Accepted) { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), there).await.unwrap_or_else(|_| {
            let runs: Vec<_> = store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.into_iter().map(|run| (run.target, run.state, run.machine)).collect();
            panic!("run {number} isn't there, but {runs:?}; {:?}", self.project.jobs.board().ended)
        });
    }

    /// Its machine has made run `number`'s film.
    pub(super) async fn makes(&self, number: u64) { self.makes_a(number, &self.clip).await }

    pub(super) async fn makes_a(&self, number: u64, clip: &std::path::Path) {
        self.accepted(number).await;
        let store = self.api.projects.store(&self.api, &self.project.id).await.unwrap();
        let run = store.run_by_number(number).unwrap().unwrap();
        let bytes = std::fs::read(clip).unwrap();
        self.told.made.lock().unwrap().insert((run.sent_id().as_str().to_owned(), "video".to_owned()), bytes.clone().into());
        let product = json!({"output": "video", "index": 0, "rev": 1, "length": bytes.len(), "digest": super::folder::hash(clip).unwrap(), "media_type": "video/mp4"});
        let events = store.settle(run.id.as_str(), &serde_json::from_value(json!({"status": "succeeded", "outputs": [product]})).unwrap(), 1).unwrap();
        self.api.calcifer.publish(&run.id, events);
        self.api.calcifer.wake(&run.id);
    }

    /// Its machine is lost under run `number`.
    pub(super) async fn loses(&self, number: u64) {
        self.accepted(number).await;
        let store = self.api.projects.store(&self.api, &self.project.id).await.unwrap();
        let run = store.run_by_number(number).unwrap().unwrap();
        let reason = json!({"code": api::calcifer::MACHINE_LOST, "message": "its machine shut down"});
        let events = store.settle(run.id.as_str(), &serde_json::from_value(json!({"status": "failed", "reason": reason})).unwrap(), 1).unwrap();
        self.api.calcifer.publish(&run.id, events);
        self.api.calcifer.wake(&run.id);
    }

    pub(super) fn versions(&self) -> Vec<(u32, bool)> { self.project.folder.lock().unwrap().asset("Movie").map(|held| held.versions.iter().map(|version| (version.number, version.failure.is_some())).collect()).unwrap_or_default() }

    pub(super) async fn lands(&self, versions: usize) {
        let landed = async { while self.versions().len() < versions { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), landed).await.unwrap_or_else(|_| panic!("it doesn't land: {:?}, {:?}", self.versions(), self.project.jobs.board().ended));
    }

    pub(super) async fn asks(&self, how: reqwest::Method, what: &str, body: Value) -> Value {
        let said = reqwest::Client::new().request(how, format!("{}/{what}", self.at)).json(&body).send().await.unwrap();
        let (status, words) = (said.status(), said.text().await.unwrap());
        assert!(status.is_success(), "{what}: {status} {words}");
        serde_json::from_str(&words).unwrap_or_default()
    }

    /// How the renders ended for the command that follows them: once a take has left the walk, the board is all it has to go by.
    fn told(&self) -> Vec<(JobState, String)> {
        self.project.jobs.board().jobs.iter().filter(|job| job.asset == "Movie").map(|job| (job.state, job.why.clone().or(job.error.as_ref().map(|error| error.message.clone())).unwrap_or_default())).collect()
    }

    /// Every render asked is done, and the board says so too: an ending is written there first, beside the job that's still in the walk.
    pub(super) async fn is_over(&self) {
        let open = || !self.project.folder.walk_now().unwrap().walk.asks.is_empty() || self.project.jobs.board().jobs.iter().any(|job| matches!(job.state, JobState::Waiting | JobState::Running));
        let over = async { while open() { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), over).await.unwrap_or_else(|_| panic!("it isn't over: {:?}", self.project.jobs.board().ended));
    }

    async fn undoes(&self) -> String {
        let undone = reqwest::Client::new().post(format!("{}/history/undo", self.at)).json(&json!({})).send().await.unwrap();
        format!("{}: {}", undone.status(), undone.text().await.unwrap())
    }
}

pub(super) fn without_ffmpeg() -> bool { assert!(strassen_media::ffmpeg_available() && strassen_media::ffprobe_available(), "needs ffmpeg and ffprobe"); false }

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
        assert_eq!(film.takes(), [1, 1]);
        typed["shots"][1]["prompt"] = json!("Gulls over the bay, in the rain.");
        film.saves(typed).await;
        assert_eq!(film.takes(), [1, 1], "the save took a finished shot away");
        let shown = |shot: &str, suits| (shot.to_owned(), true, suits);
        assert_eq!(film.shown().await, [shown("s1", true), shown("s2", false)], "the changed shot plays its last film, made for other words");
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
        assert_eq!(film.plan()["shots"][1]["prompt"], "Gulls over the bay.", "Undo did: {undone}");
        assert_eq!(film.takes(), [1, 1], "Undo took a finished shot away: {undone}");
        // The film for the words of before is found again.
        film.changes(|plan| plan["shots"][1]["prompt"] = json!("Gulls over the bay, in the rain.")).await;
        film.plays_what_is_there(2, 1).await;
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
        let film = Film { at: served(&api, &project).await, api, project, told, clip: at.join("clip.mp4") };
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        tokio::time::sleep(Duration::from_secs(3)).await;
        let frames = {
            let lock = film.project.folder.lock().unwrap();
            let video = lock.asset("Movie").unwrap().versions[0].files["video"].clone();
            strassen_media::Mp4Reader::read_video_frames_rgb8(&film.project.folder.path(&lock.files[&video].path).unwrap(), 0, None).unwrap().frame_count
        };
        assert_eq!((film.versions().len(), frames, film.runs().await, film.takes()), (1, 240, 2, [1, 1]), "takes, frames of the first, runs, finished shots");
        film.api.down().await.unwrap();
    });
}

/// A shot made shorter plays the beginning of its film, also where a song ends with it; as long as it was, it plays all of it. Neither is made again.
#[test]
fn a_shot_made_shorter_and_longer_again_plays_its_film() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let song = root.path().join("song.wav");
        let made = std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", "sine=f=300:d=20"]).arg(&song).status().unwrap();
        assert!(made.success());
        let song = film.project.folder.keep(&song).unwrap();
        film.changes(|plan| plan["audio_tracks"] = json!([{"id": "song", "at": 12, "in_s": 0.0, "out_s": 9.5, "sha256": song, "feed_to_model": true}])).await;
        film.renders().await;
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        let long = film.plan();
        film.changes(|plan| {
            plan["frames"] = json!(220);
            plan["shots"][1]["frames"] = json!(100);
            plan["clips"][1]["out"] = json!(100);
        }).await;
        film.plays_what_is_there(2, 2).await;
        film.saves(long).await;
        film.plays_what_is_there(2, 3).await;
        // Longer than what was made: that shot alone is made anew.
        film.changes(|plan| {
            plan["frames"] = json!(250);
            plan["shots"][1]["frames"] = json!(130);
            plan["clips"][1]["out"] = json!(130);
        }).await;
        assert_eq!(film.shown().await.iter().map(|(_, _, suits)| *suits).collect::<Vec<_>>(), [true, false]);
        film.api.down().await.unwrap();
    });
}

/// A person plays an older film of a shot, and the next render keeps to it; deletes one, which leaves by "Recently deleted" and comes back from there;
/// and deletes the box, which takes all of them along and brings them back.
#[test]
fn an_older_film_is_chosen_and_a_deleted_one_comes_back() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.renders().await;
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        let first = film.films("s1");
        film.changes(|plan| plan["shots"][0]["prompt"] = json!("A ferry leaves the quay at night.")).await;
        film.renders().await;
        film.makes(3).await;
        film.lands(2).await;
        let at = |id: &str| format!("assets/Movie/films/{id}");
        film.asks(Method::POST, &at(&first[0]), json!({})).await;
        assert_eq!(film.films("s1")[0], first[0]);
        film.plays_what_is_there(3, 3).await;
        film.asks(Method::DELETE, &at(&first[0]), json!({})).await;
        assert_eq!(film.films("s1").len(), 1);
        let kept = {
            let (doc, lock) = (super::Doc::load(&film.project.folder).unwrap(), film.project.folder.lock().unwrap());
            let video = lock.asset("Movie").unwrap().discarded[0].files["video"].clone();
            super::purge::kept(&doc, &lock, &[], &Default::default()).contains(&video)
        };
        assert!(kept, "the file of a film that can come back stays");
        let gone = film.asks(Method::GET, "deleted", json!({})).await["items"].clone();
        // The first two were made side by side, and landed in any order.
        assert_eq!([&gone[0]["name"], &gone[0]["noun"]], [&json!("Movie"), &json!("film")], "{gone}");
        assert!([json!(1), json!(2)].contains(&gone[0]["take"]), "{gone}");
        film.asks(Method::POST, &format!("deleted/{}", gone[0]["id"].as_str().unwrap()), json!({})).await;
        assert_eq!(film.films("s1").len(), 2);

        // Deleted and brought back, its box has them all, and one whose shot was taken out of the plan too.
        film.changes(|plan| {
            plan["frames"] = json!(120);
            plan["shots"].as_array_mut().unwrap().pop();
            plan["clips"].as_array_mut().unwrap().pop();
        }).await;
        assert_eq!(film.shown().await.iter().map(|(shot, plays, _)| (shot.as_str(), *plays)).collect::<Vec<_>>(), [("s1", true), ("s1", false), ("s2", false)]);
        film.asks(Method::DELETE, "assets/Movie", json!({})).await;
        film.asks(Method::POST, "history/undo", json!({})).await;
        assert_eq!(film.takes(), [2, 1]);
        film.api.down().await.unwrap();
    });
}

/// A shot's film keeps all that its function was asked with, from the moment it's sent, and is read as a take is. One that's deleted isn't read any more.
#[test]
fn a_shots_film_keeps_what_was_sent() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["prompt"] = json!("Gulls in the light of <s1:last>.")).await;
        film.renders().await;
        film.accepted(1).await;
        let first = film.sent(1).await;
        let on_its_way: Vec<_> = film.project.folder.walk_now().unwrap().pending.values().filter_map(|sent| sent.version.request.clone()).collect();
        assert_eq!(json!(on_its_way), json!([first]));
        film.makes(1).await;
        let second = film.sent(2).await;
        film.makes(2).await;
        film.lands(1).await;
        assert!(first["prompt"].to_string().contains("A ferry leaves the quay.") && second["prompt"].to_string().contains("sha256:"), "{first} {second}");
        for (shot, sent) in [("s1", first), ("s2", second)] {
            let id = &film.films(shot)[0];
            let read = film.asks(Method::GET, &format!("assets/Movie/films/{id}"), json!({})).await;
            assert_eq!((&read["request"], &read["id"], &read["seed"], &read["state"]), (&sent, &json!(id), &sent["seed"], &json!("done")), "{read}");
            assert_eq!(read["fields"]["video_shot"], json!(shot), "{read}");
            assert!(read["file"].is_string() && read["outputs"]["video"].is_string(), "{read}");
        }
        let id = film.films("s2").remove(0);
        film.project.folder.update_lock(|lock| lock.asset_mut("Movie", "").films.iter_mut().for_each(|film| film.request = None)).unwrap();
        assert_eq!(film.asks(Method::GET, &format!("assets/Movie/films/{id}"), json!({})).await.get("request"), None, "one from before this was kept");
        film.asks(Method::DELETE, &format!("assets/Movie/films/{id}"), json!({})).await;
        let gone = reqwest::get(format!("{}/assets/Movie/films/{id}", film.at)).await.unwrap();
        assert_eq!(gone.status(), 404);
        film.api.down().await.unwrap();
    });
}

/// A film is no take of its box: `<Movie.1>` of a box that only has an imported video goes on naming that one.
#[test]
fn a_film_is_no_take_of_a_box_that_has_none() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, sha) = plain_tests::stage(root.path()).await;
        project.folder.edit(|written| Ok(written.get_mut("Performer")?.set("approved", json!(super::folder::prefix_of(&sha))))).unwrap();
        project.folder.update_lock(|lock| {
            let held = lock.asset_mut("Performer", "image");
            held.versions.clear();
            let of_shot = Some(super::folder::OfShot { shot: "s1".into(), frames: 120, holds: 124, ..Default::default() });
            held.list(super::folder::Version { id: super::new_key(), number: super::folder::FILMS + 1, of_shot, ..Default::default() });
        }).unwrap();
        let (doc, lock) = (super::Doc::load(&project.folder).unwrap(), project.folder.lock().unwrap());
        let files = doc.version_files(doc.find("Performer").unwrap(), 1, &lock);
        assert_eq!(files.as_ref().and_then(super::folder::main_of), Some(&sha));
        api.down().await.unwrap();
    });
}

/// What a box is made with counts for its shots: with a LoRA all of them are to be made, and without it the films of before play again.
#[test]
fn a_lora_or_another_model_asks_for_new_films() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.renders().await;
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        for (lora, suits) in [(json!([{"ref": "fog", "strength": 0.5}]), false), (Value::Null, true)] {
            film.asks(Method::PATCH, "assets/Movie", json!({"fields": {"lora": lora}})).await;
            assert_eq!(film.shown().await.iter().map(|(_, _, suits)| *suits).collect::<Vec<_>>(), [suits, suits], "{lora}");
        }
        film.api.down().await.unwrap();
    });
}

/// The rental that a shot was to go to never comes: nothing was made, the shots after it aren't sent, and the video is still owed.
#[test]
fn a_shot_no_machine_took_leaves_its_video_owed() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        // Still booting, so what's sent there waits.
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let made = json!({"name": "Movie", "exact": true, "kind": "video", "fields": {}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let at = served(&api, &project).await;
        let film = Film { api: api.clone(), project: project.clone(), told: Default::default(), clip: PathBuf::new(), at };
        let mut plan = two_shots();
        plan["shots"][1]["prompt"] = json!("Gulls in the light of <s1:last>.");
        film.saves(plan).await;
        film.renders().await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let sent = async { while store.run_by_number(1).unwrap().is_none() { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), sent).await.expect("the first shot is sent");
        // Nobody ever reached it.
        let state = rusqlite::Connection::open(api.machines.hubs.home().calcifer().join("state.db")).unwrap();
        assert_eq!(state.execute("UPDATE machines SET served = 0 WHERE name = 'rental'", []).unwrap(), 1);
        api.calcifer.machine_ended("rental", "no rtx-a4000 x1 is on sale from any provider").unwrap();
        let back = async { while !project.folder.walk_now().unwrap().pending.is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), back).await.expect("its run is over");
        tokio::time::sleep(Duration::from_secs(1)).await;
        let walk = project.folder.walk_now().unwrap();
        assert_eq!(walk.walk.asks.iter().map(|ask| ask.takes.len()).collect::<Vec<_>>(), [1], "the video is owed: {:?}", project.jobs.board().ended);
        assert_eq!(film.runs().await, 1, "the second shot was sent though the first isn't there");
        assert!(project.folder.lock().unwrap().asset("Movie").is_none_or(|held| held.failed.is_none()));
        api.down().await.unwrap();
    });
}

/// "Render shot" of three that aren't made: that one alone, and with it only the shot whose frame it shows. The video isn't put together of what's there.
/// A gap elsewhere is no matter. And a second render at the same time makes none of them again.
#[test]
fn one_shot_alone_is_made_and_no_shot_is_made_twice() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| {
            plan["frames"] = json!(400);
            plan["shots"].as_array_mut().unwrap().push(json!({"id": "s3", "frames": 120, "prompt": "The light of <s1:last> over the town."}));
            plan["clips"].as_array_mut().unwrap().push(json!({"id": "c3", "shot_id": "s3", "track": "V1", "at": 280, "in": 0, "out": 120}));
        }).await;
        let one = |shot: &str| json!({"names": ["Movie"], "video_shot": shot, "on": ["rental"]});
        let told = async |of: &str| film.asks(Method::GET, "assets/Movie", json!({})).await["asset"]["will_make"][of].clone();
        assert_eq!(told("shots").await["s3"], json!({"shots": ["s1", "s3"]}), "what the page says before it's paid");
        assert!(told("video").await["refused"].as_str().is_some_and(|why| why.contains("nothing on the timeline from 10 s to 11.7 s")));
        let render = async |ask: Value| super::render(&film.api, &film.project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0);
        render(one("s3")).await.unwrap();
        film.makes(1).await;
        film.makes(2).await;
        film.is_over().await;
        assert_eq!((film.runs().await, film.takes(), film.films("s3").len(), film.versions().len()), (2, [1, 0], 1, 0));
        assert!(film.project.folder.lock().unwrap().asset("Movie").unwrap().films.iter().all(|film| film.seed.is_some()), "nobody can make a film again without its seed");
        assert_eq!(film.told(), [(JobState::Done, "the shot is made".to_owned())]);
        let job = film.project.jobs.board().jobs.remove(0);
        assert_eq!((job.number, job.run, job.noun.as_str()), (None, None, "shot"), "told as a take, it's one that stands, and somebody pays for it again");

        // The gap closed: two renders asked one after the other make the one shot that's missing once.
        film.changes(|plan| {
            plan["frames"] = json!(360);
            plan["clips"][2]["at"] = json!(240);
        }).await;
        assert_eq!(told("video").await, json!({"shots": ["s2"]}));
        // Shown another number than it makes now, nothing is sent.
        let less = render(json!({"names": ["Movie"], "video_makes": [], "on": ["rental"]})).await.map(|_| ()).unwrap_err();
        assert_eq!((less.code.as_str(), film.runs().await), ("video_makes_more", 2), "{less:?}");
        render(json!({"names": ["Movie"], "video_makes": ["s1", "s2"], "on": ["rental"]})).await.unwrap();
        film.accepted(3).await;
        film.renders().await;
        film.makes(3).await;
        film.lands(1).await;
        film.is_over().await;
        assert_eq!((film.runs().await, film.takes(), film.versions().len()), (3, [1, 1], 1), "made and paid twice, or the same video taken twice");
        assert_eq!(film.versions()[0].0, 1, "a shot made alone took a number of the video's");
        // Once more, there's nothing to make: its take is said to stand.
        render(json!({"names": ["Movie"], "video_makes": [], "on": ["rental"]})).await.unwrap();
        film.is_over().await;
        let last = film.project.jobs.board().jobs.pop().unwrap();
        assert_eq!((last.state, last.why.as_deref(), last.number), (JobState::Done, Some("nothing to do"), Some(film.versions()[0].0)));
        assert_eq!((film.runs().await, film.versions().len()), (3, 1));
        // Several at once would be the same film several times.
        let several = render(json!({"names": ["Movie"], "n": 3, "on": ["rental"]})).await.map(|_| ()).unwrap_err();
        assert!(several.message.contains("once at a time"), "{several:?}");
        // The first anew: the others keep their films, and only the one that shows it is outdated.
        render(one("s1")).await.unwrap();
        let other = root.path().join("other.mp4");
        filmed(&other, "testsrc=", 10);
        film.makes_a(4, &other).await;
        film.is_over().await;
        assert_eq!((film.runs().await, film.versions().len()), (4, 1));
        assert_eq!(film.shown().await.iter().filter(|(_, plays, _)| *plays).map(|(shot, _, suits)| (shot.as_str(), *suits)).collect::<Vec<_>>(), [("s1", true), ("s2", true), ("s3", false)]);
        // A seed for the third is its alone: the first, which it shows, stands.
        render(json!({"names": ["Movie"], "video_shot": "s3", "seeds": [7], "on": ["rental"]})).await.unwrap();
        film.makes(5).await;
        film.is_over().await;
        assert_eq!((film.runs().await, film.films("s1").len(), film.films("s3").len()), (5, 2, 2));
        film.api.down().await.unwrap();
    });
}

/// What a box is set to reaches its shots' runs, and counts for their films.
#[test]
fn the_boxs_settings_reach_its_shots() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.asks(Method::PATCH, "assets/Movie", json!({"tool": "_/minimax-h3/generate", "fields": {"steps": 21, "seed": 77, "quality": "high", "first_frame": "<Performer>"}})).await;
        film.renders().await;
        // Both are sent side by side, so either can be the first run.
        let sent = [film.sent(1).await, film.sent(2).await];
        let of = |words: &str| sent.iter().find(|sent| sent["prompt"]["text"].as_str().unwrap().contains(words)).unwrap_or_else(|| panic!("no run for {words}: {sent:?}"));
        let (ferry, gulls) = (of("ferry"), of("Gulls"));
        for sent in [ferry, gulls] {
            assert_eq!([&sent["steps"], &sent["seed"]], [&json!(21), &json!(77)], "{sent}");
        }
        assert!(ferry["first_frame"].is_string() && ferry["keyframes"].is_null(), "a first picture alone is H3's own first frame at any length: {ferry}");
        assert!(gulls["first_frame"].is_null(), "only the shot the video begins with has it: {gulls}");
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        film.asks(Method::PATCH, "assets/Movie", json!({"fields": {"steps": 30}})).await;
        assert!(film.shown().await.iter().all(|(_, _, suits)| !suits));
        film.api.down().await.unwrap();
    });
}

/// A box saved in the old form renders as it did until its timeline is changed: over a source by its own fields, a section only by its name, and the
/// whole of it only for who was shown what that makes.
#[test]
fn an_old_plan_over_a_source_is_made_only_by_a_sections_name() {
    let goes = super::video_timeline::uses_timeline_executor;
    let span = |id: &str, start: u32, end: u32| json!({"id": id, "start": start, "end": end, "cut": true, "prompt": "Fog fills the room"});
    let source = json!({"at": 0, "in": 0, "out": 240, "sha256": format!("sha256:{}", "a".repeat(64))});
    let plan = |spans: Value, source: Value| json!({"version": 1, "fps": {"num": 24, "den": 1}, "frames": 360, "source": source, "generate": spans});
    for spans in [json!([span("fog", 0, 240)]), json!([span("fog", 120, 360)]), json!([span("fog", 0, 120), span("rain", 120, 240)])] {
        let old = plan(spans, source.clone());
        assert_eq!((goes(Some(&old), None), goes(Some(&old), Some("fog"))), (false, true), "{old}");
        let saved = super::video_timeline::served(&old);
        assert!(goes(Some(&saved), None), "changed and saved, Render makes what the timeline shows: {saved}");
    }
    assert!(!goes(Some(&plan(json!([]), source)), None));
    assert!(!goes(Some(&plan(json!([span("fog", 0, 360)]), Value::Null)), None));
    assert!(goes(Some(&plan(json!([span("fog", 0, 120), span("rain", 120, 360)]), Value::Null)), None), "several shots of their own were refused before");
}

/// The timeline's own button on such a box: it's shown what that makes, and gets that. Render elsewhere makes the box as it did.
#[test]
fn an_old_plan_over_a_source_is_made_for_who_was_shown_it() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let clip = root.path().join("quay.mp4");
        filmed(&clip, "testsrc2=", 15);
        let source = project.folder.keep(&clip).unwrap();
        let old = json!({
            "version": 1, "frames": 360, "fps": {"num": 24, "den": 1}, "source": {"at": 0, "in": 0, "out": 360, "sha256": source},
            "generate": [{"id": "fog", "start": 120, "end": 240, "cut": true, "prompt": "Fog fills the room"}],
        });
        let made = json!({"name": "Movie", "exact": true, "kind": "video", "tool": "_/minimax-h3/generate", "fields": {"prompt": "A quay at noon.", "video_timeline": old}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let film = Film { at: served(&api, &project).await, api, project, told: Default::default(), clip };
        let will = film.asks(Method::GET, "assets/Movie", json!({})).await["asset"]["will_make"]["video"].clone();
        assert_eq!(will, json!({"shots": ["fog"]}));
        let store = film.api.projects.store(&film.api, &film.project.id).await.unwrap();
        for (number, more, tool, words) in [(1, json!({"no_enhance": true}), "minimax-h3/generate", "A quay at noon."), (2, json!({"video_makes": ["fog"]}), "minimax-h3/edit", "Fog fills the room")] {
            let mut ask = json!({"names": ["Movie"], "on": ["rental"]});
            ask.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            super::render(&film.api, &film.project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
            let sent = async { while store.run_by_number(number).unwrap().is_none() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(60), sent).await.unwrap_or_else(|_| panic!("run {number} isn't sent: {:?}", film.project.jobs.board().ended));
            let run = store.run_by_number(number).unwrap().unwrap();
            let sent = run.spec.payload.as_ref().unwrap().get();
            assert!(run.target.contains(tool) && sent.contains(words), "{}: {sent}", run.target);
        }
        film.api.down().await.unwrap();
    });
}

/// A shot whose machine is lost: its box says so and that its video makes it again. Its run alone isn't asked again, as nothing would take that film.
#[test]
fn a_lost_shot_is_made_again_by_its_video() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.renders().await;
        film.makes(1).await;
        film.loses(2).await;
        film.is_over().await;
        let failed = film.project.folder.lock().unwrap().asset("Movie").unwrap().failed.clone().expect("its box says why").error;
        assert_eq!(film.told(), [(JobState::Failed, failed.message.clone())]);
        assert!(failed.next.iter().any(|next| next == "cozy render Movie") && !failed.next.iter().any(|next| next.contains("retry")), "{failed:?}");
        let again = reqwest::Client::new().post(format!("{}/runs/2/retry", film.at)).header("Idempotency-Key", "again").send().await.unwrap();
        assert_eq!((again.status().is_client_error(), film.runs().await), (true, 2), "{}", again.text().await.unwrap());
        film.renders().await;
        film.makes(3).await;
        film.lands(1).await;
        assert_eq!((film.runs().await, film.takes()), (3, [1, 1]));
        film.api.down().await.unwrap();
    });
}

/// An old plan's words can be corrected by typing alone, though its project still holds it in the old form.
#[test]
fn the_words_of_an_old_plan_can_be_corrected() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let old = json!({"version": 1, "fps": {"num": 24, "den": 1}, "frames": 240, "generate": [
            {"id": "s1", "start": 0, "end": 120, "cut": true, "prompt": "A ferry leaves the quay."}, {"id": "s2", "start": 120, "end": 240, "cut": true, "prompt": "Fog closes."},
        ]});
        let made = json!({"name": "Movie", "exact": true, "kind": "video", "fields": {"video_timeline": old}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let film = Film { at: served(&api, &project).await, api, project, told: Default::default(), clip: PathBuf::new() };
        let read = film.asks(Method::GET, "assets/Movie", json!({})).await;
        assert_eq!(read["asset"]["fields"]["video_timeline"]["version"], 2, "{read}");
        let (first, second) = ("video_timeline.shots.0.prompt", "video_timeline.shots.1.prompt");
        let (one, two) = ("A ferry leaves the quay. Gulls follow.", "Fog closes in.");
        // Both in one save.
        let typed = json!({"typed": {"heads": read["heads"], "fields": {(first): [{"at": 24, "delete": 0, "insert": " Gulls follow."}], (second): [{"at": 10, "delete": 0, "insert": " in"}]}, "to": {(first): one, (second): two}}});
        film.asks(Method::PATCH, "assets/Movie", typed).await;
        let read = film.asks(Method::GET, "assets/Movie", json!({})).await;
        let shots = &read["asset"]["fields"]["video_timeline"]["shots"];
        assert_eq!([&shots[0]["prompt"], &shots[1]["prompt"]], [one, two]);
        film.api.down().await.unwrap();
    });
}

/// A copied box has films of its own: nothing is made again for it, and deleting one leaves the first box's.
#[test]
fn a_copied_box_plays_films_of_its_own() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.renders().await;
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        let copied = film.asks(Method::POST, "copies", json!({"boxes": [{"from": "Movie"}]})).await;
        let copy = copied["made"][0]["name"].as_str().unwrap().to_owned();
        let ids = |of: &str| film.project.folder.lock().unwrap().asset(of).unwrap().films.iter().map(|film| film.id.clone()).collect::<Vec<_>>();
        assert_eq!(ids(&copy).len(), 2);
        assert!(ids(&copy).iter().all(|id| !ids("Movie").contains(id)));
        let ask = json!({"names": [copy], "on": ["rental"]});
        super::render(&film.api, &film.project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
        film.is_over().await;
        assert_eq!(film.runs().await, 2, "a copy's shots were made and paid again");
        film.asks(Method::DELETE, &format!("assets/{copy}/films/{}", ids(&copy)[0]), json!({})).await;
        assert_eq!((ids(&copy).len(), ids("Movie").len()), (1, 2));
        film.api.down().await.unwrap();
    });
}

/// A shot is taken out of the plan while it's made: its film is kept with the box, and Undo of the removal finds it.
#[test]
fn a_shot_taken_out_while_its_made_keeps_its_film() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.renders().await;
        film.accepted(1).await;
        film.accepted(2).await;
        film.changes(|plan| {
            plan["frames"] = json!(120);
            plan["shots"].as_array_mut().unwrap().pop();
            plan["clips"].as_array_mut().unwrap().pop();
        }).await;
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        assert_eq!(film.takes(), [1, 1]);
        assert_eq!(film.shown().await.last(), Some(&("s2".to_owned(), false, false)), "it's listed, and no shot plays it");
        film.undoes().await;
        assert_eq!(film.shown().await.iter().map(|(_, plays, suits)| (*plays, *suits)).collect::<Vec<_>>(), [(true, true), (true, true)]);
        film.api.down().await.unwrap();
    });
}

/// A video is deleted for good: of its shots' films, and of the frame that was cut from one for another, nothing is left anywhere.
#[test]
fn nothing_is_left_of_a_deleted_videos_films() {
    if without_ffmpeg() { return }
    fn all(dir: &std::path::Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => all(&entry.path(), found),
                Ok(kind) if kind.is_file() => found.push(entry.path()),
                _ => {}
            }
        }
    }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["prompt"] = json!("Gulls in the light of <s1:last>.")).await;
        film.renders().await;
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        film.is_over().await;
        let holds = |bytes: &[u8]| {
            let (mut files, part) = (vec![], bytes[bytes.len() / 2..].iter().take(64).copied().collect::<Vec<u8>>());
            all(root.path(), &mut files);
            files.retain(|file| *file != film.clip && std::fs::read(file).unwrap_or_default().windows(part.len()).any(|here| here == part));
            files
        };
        let made = std::fs::read(&film.clip).unwrap();
        let of = super::folder::hash(&film.clip).unwrap();
        let mut files = vec![];
        all(root.path(), &mut files);
        let frame = files.iter().find(|file| file.extension().is_some_and(|end| end == "png") && file.file_name().unwrap().to_string_lossy().starts_with(super::folder::hex_of(&of))).expect("the frame cut for the second shot");
        let frame = std::fs::read(frame).unwrap();
        assert!(!holds(&made).is_empty() && !holds(&frame).is_empty());
        // What the second was asked with names the frame, which holds it no longer than the film.
        let named = film.project.folder.lock().unwrap().asset("Movie").unwrap().films_of("s2")[0].request.clone().unwrap();
        assert!(json!(named).to_string().contains("sha256:"), "{named:?}");

        let folder = &film.project.folder;
        film.asks(Method::DELETE, "assets/Movie", json!({})).await;
        // Looked at again while something of its runs is still on its way, as Cozy does.
        let began = std::time::Instant::now();
        loop {
            super::purge::purge(folder, super::now_ms() + super::purge::window_ms() + 1).unwrap();
            super::copies::clear(&film.api, folder).unwrap();
            let left = [holds(&made), holds(&frame)].concat();
            if left.is_empty() { break }
            assert!(began.elapsed() < Duration::from_secs(60), "{left:?}");
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        film.api.down().await.unwrap();
    });
}

impl Film {
    async fn run(&self, number: u64) -> crate::store::RunRow {
        self.accepted(number).await;
        self.api.projects.store(&self.api, &self.project.id).await.unwrap().run_by_number(number).unwrap().unwrap()
    }

    async fn run_row(&self, number: u64) -> crate::store::RunRow { self.api.projects.store(&self.api, &self.project.id).await.unwrap().run_by_number(number).unwrap().unwrap() }

    /// What run `number` was sent.
    pub(super) async fn sent(&self, number: u64) -> Value { serde_json::from_str(self.run(number).await.spec.payload.as_ref().unwrap().get()).unwrap() }

    /// Its machine downloads nothing for run `number` without a word: it would be `bytes`.
    async fn would_download(&self, number: u64, bytes: u64) {
        let run = self.run(number).await;
        let store = self.api.projects.store(&self.api, &self.project.id).await.unwrap();
        let reason = json!({"code": crate::vlm::UNAGREED, "message": "This downloads 37 GB first.", "needs_bytes": bytes});
        let events = store.settle(run.id.as_str(), &serde_json::from_value(json!({"status": "failed", "reason": reason})).unwrap(), 1).unwrap();
        self.api.calcifer.publish(&run.id, events);
        self.api.calcifer.wake(&run.id);
    }

    /// Its machine has searched for run `number`: with `picture`, it's of the first it was asked for; with none, nobody is in the film. Err: it failed.
    pub(super) async fn searched(&self, number: u64, picture: Result<Option<&std::path::Path>, ()>) { self.searched_for(number, 1, picture).await }

    /// The same of `many` who were asked for at once: `picture` shows each.
    pub(super) async fn searched_for(&self, number: u64, many: usize, picture: Result<Option<&std::path::Path>, ()>) {
        let run = self.run(number).await;
        let outcome = match picture {
            Err(()) => json!({"status": "failed"}),
            Ok(None) => json!({"status": "succeeded", "result": {"of": [], "why": ["It isn't there."], "answer": NOTED}, "outputs": []}),
            Ok(Some(picture)) => {
                let bytes = std::fs::read(picture).unwrap();
                self.told.made.lock().unwrap().insert((run.sent_id().as_str().to_owned(), "pictures".to_owned()), bytes.clone().into());
                let still = |index: usize| json!({"output": "pictures", "index": index, "rev": 1, "length": bytes.len(), "digest": super::folder::hash(picture).unwrap(), "media_type": "image/png"});
                let of: Vec<usize> = (0..many).collect();
                json!({"status": "succeeded", "result": {"of": of, "at_s": vec![1.0; many], "why": vec![SEEN; many], "answer": NOTED}, "outputs": (1..=many).map(still).collect::<Vec<_>>()})
            }
        };
        let store = self.api.projects.store(&self.api, &self.project.id).await.unwrap();
        let events = store.settle(run.id.as_str(), &serde_json::from_value(outcome).unwrap(), 1).unwrap();
        self.api.calcifer.publish(&run.id, events);
        self.api.calcifer.wake(&run.id);
    }

    fn warnings(&self) -> Vec<String> { self.project.folder.lock().unwrap().asset("Movie").unwrap().versions.last().unwrap().warnings.clone() }
}

/// What a search answers that was asked for notes too.
pub(super) const NOTED: &str = "<Ines> stands at the left end of the quay, barefoot, a red scarf in her hand. Things: a copper lantern with a dented lid, on the ground. As it ends: she looks at the water.";

/// What a search says of the frame it found.
pub(super) const SEEN: &str = "A heron stands on the third bollard.";

const MARA: &str = "a woman of about 30, short black hair, red wool coat";

/// The second shot takes Mara over from the first, as she is after its first second.
fn with_mara(plan: &mut Value) {
    plan["shots"][1]["prompt"] = json!("<Mara> walks back onto the quay.");
    plan["shots"][1]["refs"] = json!([{"kind": "shot_frame", "shot_id": "s1", "selector": {"by": "seconds", "at_s": 1.0}, "label": "Mara", "subject": MARA}]);
}

pub(super) fn still_at(root: &std::path::Path) -> PathBuf {
    let still = root.join("still.png");
    let made = std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64", "-frames:v", "1"]).arg(&still).status().unwrap();
    assert!(made.success());
    still
}

/// How a shot's words name somebody whom H3 is to see: as a mention or as words of their own, not in what's spoken, and not within another mention.
#[test]
fn a_shots_words_name_somebody() {
    use super::video_timeline::{Said, says};
    let plainly = |text: &str, before: &str| assert_eq!(says(text, "Mara", &["Mara", "Mara Lind"]), Said::Plainly(before.len()..before.len() + 4), "{text}");
    plainly("[Shot 1] [0:00] MARA's coat is wet.", "[Shot 1] [0:00] ");
    plainly("Über die Brücke geht Mara", "Über die Brücke geht ");
    plainly("<Mara Portrait> hangs on the wall as Mara comes in.", "<Mara Portrait> hangs on the wall as ");
    plainly("As in <mara:1.2s>, Mara sits. <d>[English] Mara!</d>", "As in <mara:1.2s>, ");
    plainly("Mara Lind comes in. MARA LIND sits, and Mara waves.", "Mara Lind comes in. MARA LIND sits, and ");
    for never in ["Mara Lind comes in.", "Marathon runners, and Tamara.", "He calls: <d>[English] Mara!</d> Nobody comes.", "<Mara Portrait> hangs on the wall."] {
        assert_eq!(says(never, "Mara", &["Mara Lind"]), Said::Never, "{never}");
    }
    assert_eq!(says("Rain. <mara> runs, and Mara falls.", "Mara", &[]), Said::Mentioned);
    assert_eq!(says("Mara Lind comes in.", "Mara Lind", &["Mara"]), Said::Plainly(0..9));
}

/// Mara is found before the render that looks for her knows which run does: her picture stays until it has it.
#[test]
fn whoever_is_found_at_once_isnt_cleared_away() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.renders().await;
        film.makes(1).await;
        film.makes(2).await;
        film.lands(1).await;
        film.is_over().await;
        film.changes(with_mara).await;
        let unnoted = film.api.calcifer.unnoted.lock().await;
        film.renders().await;
        film.searched(3, Ok(Some(&still_at(root.path())))).await;
        let landed = async {
            loop {
                let run = film.api.calcifer.record(&film.run_row(3).await).unwrap();
                if !run.output.is_empty() && !run.output.iter().any(api::calcifer::OutputItem::owed) { break }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(60), landed).await.expect("the picture doesn't arrive");
        // What would clear it away does so right after.
        tokio::time::sleep(Duration::from_millis(500)).await;
        drop(unnoted);
        let sent = film.sent(4).await;
        assert_eq!(sent["prompt"]["references"].as_array().unwrap().len(), 1, "{}", sent["prompt"]);
        film.makes(4).await;
        film.lands(2).await;
        assert!(film.warnings().is_empty(), "{:?}", film.warnings());
        film.api.down().await.unwrap();
    });
}

/// Mara was found and Mara Lind wasn't: her words don't get Mara's picture.
#[test]
fn nobody_gets_the_picture_of_another_whose_name_theirs_holds() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let from = |name: &str| json!({"kind": "shot_frame", "shot_id": "s1", "selector": {"by": "seconds", "at_s": 1.0}, "label": name, "subject": MARA});
        film.changes(|plan| {
            plan["shots"][1]["prompt"] = json!("Mara Lind walks in as Mara waves.");
            plan["shots"][1]["refs"] = json!([from("Mara"), from("Mara Lind")]);
        }).await;
        film.renders().await;
        film.makes(1).await;
        film.searched(2, Ok(Some(&still_at(root.path())))).await;
        let sent = film.sent(3).await;
        assert!(sent["prompt"]["text"].as_str().unwrap().starts_with("Mara Lind walks in as <Mara> waves."), "{}", sent["prompt"]);
        assert_eq!(sent["prompt"]["references"].as_array().unwrap().len(), 1);
        film.makes(3).await;
        film.lands(1).await;
        film.api.down().await.unwrap();
    });
}

/// Whom a shot takes over is looked for in the film of the shot they were in, shown to H3 by their name, and not looked for again while neither changed.
/// The picture isn't left among the project's files.
#[test]
fn whom_a_shot_takes_over_is_cut_out_of_the_other_shots_film() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let still = still_at(root.path());
        let picture = super::folder::hash(&still).unwrap();
        film.changes(with_mara).await;
        film.renders().await;
        film.makes(1).await;
        assert!(film.run(2).await.target.contains("character/find_in_video"), "{}", film.run(2).await.target);
        let look = json!([{"looks": format!("Mara: {MARA}"), "place": false, "from_s": 1.0, "until_s": 5.0}]);
        let asked = film.sent(2).await;
        assert_eq!((&asked["video"], &asked["look_for"]), (&json!(super::folder::hash(&film.clip).unwrap()), &look));
        film.searched(2, Ok(Some(&still))).await;

        let shown = |sent: &Value| {
            let of: Vec<Value> = sent["prompt"]["references"].as_array().unwrap().iter().map(|one| json!([one["key"], one["file"], one["asset_type"], one["role"], one["description"]])).collect();
            assert_eq!(of, [json!(["Mara", picture, "character", "returns", MARA])]);
            assert!(sent["prompt"]["text"].as_str().unwrap().starts_with("<Mara> walks back"), "{}", sent["prompt"]["text"]);
        };
        shown(&film.sent(3).await);
        assert!(film.run(3).await.inputs.iter().any(|(input, _)| input.to_string() == picture), "the picture isn't sent along");
        film.makes(3).await;
        film.lands(1).await;
        assert_eq!((film.runs().await, film.warnings()), (3, Vec::<String>::new()));
        assert!(!film.project.folder.lock().unwrap().files.contains_key(&picture), "the picture stays among the project's files");
        assert!(!matches!(film.project.folder.copies().unwrap(), super::copies::Copies::Owed { .. }), "nothing was deleted");
        let doc = super::Doc::load(&film.project.folder).unwrap();
        let missing = doc.missing_names(doc.find("Movie").unwrap(), &[], &film.project.folder.lock().unwrap());
        assert!(missing.is_empty(), "whom it takes over counts as a box that isn't there: {missing:?}");

        film.changes(|plan| plan["shots"][1]["prompt"] = json!("<Mara> walks back onto the quay, in the rain.")).await;
        film.renders().await;
        shown(&film.sent(4).await);
        film.makes(4).await;
        film.lands(2).await;
        assert_eq!(film.runs().await, 4, "she was looked for again");
        film.api.down().await.unwrap();
    });
}

/// Of an encrypted project, neither the picture of whom a shot takes over nor what's said of them is outside of it, while it's made and after.
#[test]
fn whom_a_shot_takes_over_stays_in_an_encrypted_project() {
    use super::vault::locking_tests::{VAULT_TEST_SERIAL, clocks_off, make_api, open_test_vault};
    if without_ffmpeg() { return }
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let (temp, own) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let root = platform::durable::canonical(temp.path()).unwrap();
        let api = make_api(&root);
        let vault = open_test_vault(&api, &root, "film", "one");
        clocks_off(&vault.root);
        let project = api.projects.open(&api, &vault.root).unwrap();
        let film = Film::within(api, project, own.path()).await;
        let still = still_at(own.path());
        let picture = std::fs::read(&still).unwrap();
        let outside = || {
            let (mut dirs, mut found, mut inside) = (vec![root.clone()], vec![], 0);
            while let Some(dir) = dirs.pop() {
                for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|entry| entry.path()) {
                    if entry.is_dir() { dirs.push(entry); continue }
                    let held = std::fs::read(&entry).unwrap_or_default();
                    let has = |what: &[u8]| held.windows(what.len()).any(|part| part == what);
                    if !has(&picture) && !has(MARA.as_bytes()) { continue }
                    if entry.starts_with(&film.project.folder.dir) { inside += 1 } else { found.push(entry) }
                }
            }
            (found, inside > 0)
        };
        film.changes(with_mara).await;
        film.renders().await;
        film.makes(1).await;
        film.searched(2, Ok(Some(&still))).await;
        film.accepted(3).await;
        assert_eq!(outside(), (vec![], true), "while the shot is made");
        let keeps = |version: &super::folder::Version| json!(version.request).to_string().contains(MARA);
        assert!(film.project.folder.walk_now().unwrap().pending.values().any(|sent| keeps(&sent.version)));
        film.makes(3).await;
        film.lands(1).await;
        assert_eq!(outside(), (vec![], true), "once it's made");
        assert!(film.project.folder.lock().unwrap().asset("Movie").unwrap().films_of("s2").iter().any(|film| keeps(film)));
        film.api.down().await.unwrap();
    });
}

/// Who isn't found is said so, and the shot is made without them.
#[test]
fn a_shot_is_made_without_whom_nobody_finds() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(with_mara).await;
        film.renders().await;
        film.makes(1).await;
        film.searched(2, Ok(None)).await;
        let sent = film.sent(3).await;
        assert!(sent["prompt"]["references"].as_array().is_none_or(Vec::is_empty), "{sent}");
        assert!(sent["prompt"].to_string().contains("Mara walks back") && !sent["prompt"].to_string().contains("<Mara>"), "{sent}");
        film.makes(3).await;
        film.lands(1).await;
        let picture = reqwest::get(format!("{}/assets/Movie/shots/s2/refs/0/picture", film.at)).await.unwrap();
        assert_eq!((picture.status(), shows(&picture)), (reqwest::StatusCode::OK, "unfound"), "a frame that H3 never got is told as one");
        assert!(film.warnings().iter().any(|said| said.starts_with("No picture of Mara was found in the shot they were in")), "{:?}", film.warnings());
        film.api.down().await.unwrap();
    });
}

/// A search that failed isn't one that found nobody: the shot isn't made without her, the finished one stays, and the next render looks again. Her
/// picture is kept by its film's hash, and goes with that film.
#[test]
fn a_failed_search_makes_no_shot_and_a_picture_goes_with_its_film() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let still = still_at(root.path());
        film.changes(with_mara).await;
        film.renders().await;
        film.makes(1).await;
        film.searched(2, Err(())).await;
        let why = || film.project.folder.lock().unwrap().asset("Movie").and_then(|held| held.failed.as_ref().map(|failed| failed.error.message.clone()));
        let fails = async { while why().is_none() { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), fails).await.expect("the render goes on");
        assert!(why().unwrap().contains("couldn't look for Mara in another shot"), "{:?}", why());
        assert_eq!((film.runs().await, film.takes(), film.versions().len()), (2, [1, 0], 0), "the shot was made and paid without her");

        film.renders().await;
        film.searched(3, Ok(Some(&still))).await;
        film.makes(4).await;
        film.lands(1).await;
        assert_eq!((film.runs().await, film.takes()), (4, [1, 1]));

        // By this it's found as a piece of that film, and goes with it (`copies`).
        let of = super::folder::hash(&film.clip).unwrap();
        let clips = std::fs::read_dir(film.project.folder.dir.join(crate::private_io::OWN).join("clips")).unwrap().flatten();
        let pieces: Vec<_> = clips.filter(|file| crate::runs::clip::is_of(&file.file_name().to_string_lossy(), &of)).map(|file| super::folder::hash(&file.path()).unwrap()).collect();
        assert_eq!(pieces, [super::folder::hash(&still).unwrap()]);
        film.api.down().await.unwrap();
    });
}

/// The rental that a search was to go to never comes: nothing was made without her, and the video is still owed.
#[test]
fn a_search_no_machine_took_leaves_its_video_owed() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(with_mara).await;
        film.renders().await;
        film.accepted(1).await;
        // From here on what's sent there waits.
        let state = rusqlite::Connection::open(film.api.machines.hubs.home().calcifer().join("state.db")).unwrap();
        assert_eq!(state.execute("UPDATE machines SET state = 'booting', served = 0 WHERE name = 'rental'", []).unwrap(), 1);
        film.makes(1).await;
        let store = film.api.projects.store(&film.api, &film.project.id).await.unwrap();
        let sent = async { while store.run_by_number(2).unwrap().is_none() { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), sent).await.expect("the search is sent");
        film.api.calcifer.machine_ended("rental", "no rtx-a4000 x1 is on sale from any provider").unwrap();
        let ends = async { while store.run_by_number(2).unwrap().unwrap().state != crate::store::State::Settled { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), ends).await.expect("the search is over");
        tokio::time::sleep(Duration::from_secs(1)).await;
        let walk = film.project.folder.walk_now().unwrap();
        assert_eq!(walk.walk.asks.iter().map(|ask| ask.takes.len()).collect::<Vec<_>>(), [1], "the video is owed: {:?}", film.project.jobs.board().ended);
        assert!(film.project.folder.lock().unwrap().asset("Movie").is_none_or(|held| held.failed.is_none()) && film.takes() == [1, 0]);
        film.api.down().await.unwrap();
    });
}

/// On a person's own computer, with less than Cozy needs for its models, a search that would download its model asks first, as the video's own
/// models do: nothing is made and nobody looked for again until they agree, then both once. In a terminal nobody is asked: the render ends.
#[test]
fn a_search_asks_before_it_downloads_its_model_here() {
    if without_ffmpeg() { return }
    const GB: u64 = 1_000_000_000;
    deep(async {
        for terminal in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let film = Film::of(root.path()).await;
            let _runs = super::called_models_tests::here(&film.api, 300, 26);
            let frame = film.api.machines.frame("local").unwrap();
            let told = silent_machine(&film.api, "local", root.path().join("local.key")).await;
            film.api.machines.stream_test_frame("local", frame);
            let film = Film { told, ..film };
            let small = api::calcifer::ConfigSetRequest { key: "machine.models_budget".into(), value: Some("60GB".into()) };
            let _ = crate::settings::patch(State(film.api.clone()), axum::Json(small)).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
            film.changes(with_mara).await;
            let ask = json!({"names": ["Movie"], "on": ["local"], "downloads": terminal});
            super::render(&film.api, &film.project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
            film.makes(1).await;
            let search = film.run(2).await;
            assert!(search.target.contains("character/find_in_video"), "{}", search.target);
            film.would_download(2, 37 * GB).await;
            if terminal {
                film.is_over().await;
                let told = film.told();
                assert!(told.iter().any(|(state, why)| *state == JobState::Failed && why.contains("This downloads 37 GB first.")), "{told:?}");
                assert_eq!((film.runs().await, film.takes()), (2, [1, 0]));
                film.api.down().await.unwrap();
                continue;
            }
            assert_eq!(search.spec.downloads.bytes, 0, "nobody has agreed yet");
            let asked = async { loop {
                let row = super::queue(&film.project, &film.project.folder.walk_now().unwrap()).into_iter().find_map(|row| row.asks);
                if let Some(asks) = row { break asks }
                tokio::time::sleep(Duration::from_millis(20)).await;
            } };
            let asks = tokio::time::timeout(Duration::from_secs(60), asked).await.unwrap_or_else(|_| panic!("its box doesn't ask: {:?}", film.project.jobs.board().ended));
            assert_eq!((asks.bytes, asks.budget.is_none()), (37 * GB, true), "{} {}", asks.line, asks.detail);
            tokio::time::sleep(Duration::from_secs(1)).await;
            let owed = film.project.folder.walk_now().unwrap().walk.asks.iter().map(|ask| ask.takes.len()).collect::<Vec<_>>();
            assert_eq!((film.runs().await, film.takes(), owed), (2, [1, 0], vec![1]), "it went on without a word");

            film.asks(Method::POST, "assets/Movie/downloads", json!({"bytes": asks.bytes, "models": asks.models})).await;
            let again = film.run(3).await;
            assert_eq!((&again.target, again.spec.downloads.bytes), (&search.target, 37 * GB));
            film.searched(3, Ok(Some(&still_at(root.path())))).await;
            film.makes(4).await;
            film.lands(1).await;
            assert_eq!((film.runs().await, film.takes()), (4, [1, 1]));
            film.api.down().await.unwrap();
        }
    });
}

/// Stopped while it looks for somebody, a render ends the search too, and makes nothing more.
#[test]
fn a_stop_ends_the_search_too() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(with_mara).await;
        film.renders().await;
        film.makes(1).await;
        let search = film.run(2).await;
        film.asks(Method::POST, "cancel", json!({"names": ["Movie"]})).await;
        let store = film.api.projects.store(&film.api, &film.project.id).await.unwrap();
        let ends = async { while !store.run(search.id.as_str()).unwrap().unwrap().cancel_requested { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(60), ends).await.expect("the search goes on");
        assert_eq!((film.runs().await, film.takes()), (2, [1, 0]));
        film.api.down().await.unwrap();
    });
}

/// A shot that goes on from another by 39 frames says so to both: the one before keeps that many for it.
#[test]
fn both_shots_are_told_how_many_frames_go_on() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["continue_from"] = json!({"shot_id": "s1", "carried_frames": 39})).await;
        film.renders().await;
        film.makes(1).await;
        // As H3 gives it: the film before it, and it.
        let joined = root.path().join("joined.mp4");
        filmed(&joined, "testsrc2=", 11);
        film.makes_a(2, &joined).await;
        let store = film.api.projects.store(&film.api, &film.project.id).await.unwrap();
        let sent = [1, 2].map(|number| serde_json::from_str::<Value>(store.run_by_number(number).unwrap().unwrap().spec.payload.as_ref().unwrap().get()).unwrap());
        assert_eq!(sent.each_ref().map(|sent| &sent["carried_frames"]), [&json!(39), &json!(39)], "{sent:?}");
        assert!(sent[0]["pickup"].is_null() && !sent[1]["pickup"].is_null(), "{sent:?}");
        film.lands(1).await;
        assert_eq!(film.takes(), [1, 1]);
        film.api.down().await.unwrap();
    });
}

/// What a reference's picture is, by the route's own word.
fn shows(answer: &reqwest::Response) -> &str { answer.headers().get("cozy-picture").and_then(|shows| shows.to_str().ok()).unwrap_or_default() }

/// A shot reference's picture route serves the cached cutout once cut out, else the referenced frame from the source shot's playing film (cached
/// under `clips/<film-64-hex>-...`), and returns 404 without starting any GPU work when no film exists yet.
#[test]
fn a_shot_references_picture_shows_its_cutout_or_frame_and_follows_its_second() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let still = still_at(root.path());
        let cutout_bytes = std::fs::read(&still).unwrap();
        let http = reqwest::Client::new();
        let pic_url = |shot: &str, idx: usize| format!("{}/assets/Movie/shots/{shot}/refs/{idx}/picture", film.at);

        film.changes(|plan| {
            with_mara(plan);
            plan["shots"][1]["refs"].as_array_mut().unwrap().push(json!({
                "kind": "shot_frame", "shot_id": "s1", "selector": {"by": "last"}
            }));
        }).await;

        // Before the source shot has a film, every valid/invalid picture ask returns 404 without starting any run.
        for (shot, idx) in [("s2", 0), ("s2", 1), ("s2", 9), ("unknown", 0)] {
            let res = http.get(pic_url(shot, idx)).send().await.unwrap();
            assert_eq!(res.status(), reqwest::StatusCode::NOT_FOUND, "{shot}[{idx}]");
        }
        assert_eq!(film.runs().await, 0, "fetching reference pictures must never start GPU work");

        // Render s1; while s2's cutout search (run 2) has not settled yet, the route extracts and serves s1's frame on demand.
        film.renders().await;
        film.makes(1).await;
        let _ = film.run(2).await;

        let res0 = http.get(pic_url("s2", 0)).send().await.unwrap();
        assert_eq!(res0.status(), reqwest::StatusCode::OK);
        assert_eq!(res0.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()), Some("image/png"));
        assert_eq!(res0.headers().get(reqwest::header::CACHE_CONTROL).and_then(|v| v.to_str().ok()), Some("private, no-store"));
        assert_eq!(shows(&res0), "unsought", "the whole frame, as nobody has been cut out yet");
        let etag0 = res0.headers().get(reqwest::header::ETAG).and_then(|v| v.to_str().ok()).unwrap().to_owned();
        let frame_1s = res0.bytes().await.unwrap();
        assert!(frame_1s.starts_with(b"\x89PNG\r\n\x1a\n"), "expected PNG bytes");

        // Conditional request with matching ETag answers 304 Not Modified.
        let not_mod = http.get(pic_url("s2", 0)).header(reqwest::header::IF_NONE_MATCH, &etag0).send().await.unwrap();
        assert_eq!(not_mod.status(), reqwest::StatusCode::NOT_MODIFIED);

        // Plain frame ref (refs[1], `last`) serves a different frame from the same film.
        let res1 = http.get(pic_url("s2", 1)).send().await.unwrap();
        assert_eq!(res1.status(), reqwest::StatusCode::OK);
        assert_eq!(shows(&res1), "frame");
        let frame_last = res1.bytes().await.unwrap();
        assert!(frame_last.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_ne!(frame_1s, frame_last, "1.0s and last frame should differ");

        // Once the cutout is cached by #6461, the route serves the exact cutout PNG (and matches shot ID by canonical name_key).
        film.searched(2, Ok(Some(&still))).await;
        film.makes(3).await;
        film.lands(1).await;
        film.is_over().await;

        let res_cutout = http.get(pic_url("S2", 0)).send().await.unwrap();
        assert_eq!(res_cutout.status(), reqwest::StatusCode::OK);
        assert_eq!(res_cutout.headers().get(reqwest::header::CACHE_CONTROL).and_then(|v| v.to_str().ok()), Some("private, no-store"));
        assert_eq!(shows(&res_cutout), "cutout");
        assert_eq!(res_cutout.bytes().await.unwrap().as_ref(), cutout_bytes.as_slice());

        // Picking another second (3.0s) immediately serves that second's frame under `clips/<film-64-hex>-...`.
        film.changes(|plan| plan["shots"][1]["refs"][0]["selector"] = json!({"by": "seconds", "at_s": 3.0})).await;
        let res_3s = http.get(pic_url("s2", 0)).send().await.unwrap();
        assert_eq!(res_3s.status(), reqwest::StatusCode::OK);
        let frame_3s = res_3s.bytes().await.unwrap();
        assert!(frame_3s.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_ne!(frame_3s.as_ref(), cutout_bytes.as_slice());
        assert_ne!(frame_3s, frame_1s);

        // Every cached cutout and extracted frame sits under `clips/<film-64-hex>-...` so deleting the film purges them all.
        let of = super::folder::hash(&film.clip).unwrap();
        let clips_dir = film.project.folder.dir.join(crate::private_io::OWN).join("clips");
        let names: Vec<String> = std::fs::read_dir(&clips_dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(names.len() >= 4, "expected cutout + 3 extracted frames in clips/: {names:?}");
        assert!(names.iter().all(|name| crate::runs::clip::is_of(name, &of)), "unexpected non-film clip files: {names:?}");

        film.api.down().await.unwrap();
    });
}

/// For an encrypted project, the reference picture route keeps extracted frames and cutouts strictly inside the encrypted project folder, sets
/// `private, no-store`, and refuses access once the project is locked.
#[test]
fn a_shot_references_picture_stays_in_an_encrypted_project_and_stops_when_locked() {
    use super::vault::locking_tests::{VAULT_TEST_SERIAL, clocks_off, make_api, open_test_vault};
    if without_ffmpeg() { return }
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let (temp, own) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let root = platform::durable::canonical(temp.path()).unwrap();
        let api = make_api(&root);
        let vault = open_test_vault(&api, &root, "refpic", "one");
        clocks_off(&vault.root);
        let project = api.projects.open(&api, &vault.root).unwrap();
        let film = Film::within(api, project, own.path()).await;
        let still = still_at(own.path());
        let cutout_bytes = std::fs::read(&still).unwrap();
        let http = reqwest::Client::new();
        let url = format!("{}/assets/Movie/shots/s2/refs/0/picture", film.at);

        let leaked = |needle: &[u8], inside_dir: &std::path::Path| -> (Vec<PathBuf>, bool) {
            let (mut dirs, mut outside, mut inside) = (vec![root.clone()], vec![], false);
            while let Some(dir) = dirs.pop() {
                for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|entry| entry.path()) {
                    if entry.is_dir() { dirs.push(entry); continue }
                    let held = std::fs::read(&entry).unwrap_or_default();
                    if !held.windows(needle.len()).any(|part| part == needle) { continue }
                    if entry.starts_with(inside_dir) { inside = true } else { outside.push(entry) }
                }
            }
            (outside, inside)
        };

        film.changes(with_mara).await;
        assert_eq!(http.get(&url).send().await.unwrap().status(), reqwest::StatusCode::NOT_FOUND);

        film.renders().await;
        film.makes(1).await;
        let _ = film.run(2).await;

        let res_frame = http.get(&url).send().await.unwrap();
        assert_eq!(res_frame.status(), reqwest::StatusCode::OK);
        assert_eq!(res_frame.headers().get(reqwest::header::CACHE_CONTROL).and_then(|v| v.to_str().ok()), Some("private, no-store"));
        let frame_bytes = res_frame.bytes().await.unwrap();
        assert!(frame_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let frame_part = &frame_bytes[frame_bytes.len() / 2..][..frame_bytes.len().min(64).min(frame_bytes.len() - frame_bytes.len() / 2)];
        assert_eq!(leaked(frame_part, &film.project.folder.dir), (vec![], true), "extracted frame must stay inside encrypted view");

        film.searched(2, Ok(Some(&still))).await;
        film.makes(3).await;
        film.lands(1).await;
        film.is_over().await;

        let res_cutout = http.get(&url).send().await.unwrap();
        assert_eq!(res_cutout.status(), reqwest::StatusCode::OK);
        assert_eq!(res_cutout.headers().get(reqwest::header::CACHE_CONTROL).and_then(|v| v.to_str().ok()), Some("private, no-store"));
        assert_eq!(res_cutout.bytes().await.unwrap().as_ref(), cutout_bytes.as_slice());
        assert_eq!(leaked(&cutout_bytes, &film.project.folder.dir), (vec![], true), "cutout must stay inside encrypted view");

        // Lock the vault and confirm the picture route refuses access cleanly without leaking bytes.
        let Film { api, at, project, .. } = film;
        drop(project);
        let locked = http.post(format!("{at}/vault")).json(&json!({"action": "lock"})).send().await.unwrap();
        assert!(locked.status().is_success(), "lock failed: {} {}", locked.status(), locked.text().await.unwrap());

        let denied = http.get(&url).send().await.unwrap();
        assert_eq!(denied.status(), reqwest::StatusCode::CONFLICT);
        assert_eq!(denied.headers().get(reqwest::header::CACHE_CONTROL).and_then(|v| v.to_str().ok()), Some("private, no-store"));
        let denied_body = denied.text().await.unwrap();
        assert!(denied_body.contains("project_locked"), "{denied_body}");

        api.down().await.unwrap();
    });
}

/// An old box that's only a file, with one shot on its timeline: Render makes nothing of it, as before, and its buttons say why until it's changed.
#[test]
fn an_old_shot_without_a_model_says_what_helps() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let old = json!({"version": 1, "fps": {"num": 24, "den": 1}, "frames": 240, "generate": [{"id": "s1", "start": 0, "end": 240, "cut": true, "prompt": "Fog closes."}]});
        let made = json!({"name": "Movie", "exact": true, "kind": "video", "fields": {"video_timeline": old}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let film = Film { at: served(&api, &project).await, api, project, told: Default::default(), clip: PathBuf::new() };
        let will = async || film.asks(Method::GET, "assets/Movie", json!({})).await["asset"]["will_make"].clone();
        let said = will().await;
        assert!(said["video"]["refused"].as_str().is_some_and(|why| why.contains("no model")) && said["shots"]["s1"]["refused"] == said["video"]["refused"], "{said}");
        film.changes(|plan| *plan = super::video_timeline::served(plan)).await;
        assert_eq!(will().await["video"], json!({"shots": ["s1"]}));
        // One of more than 15 seconds is still its box's after a change of its words, so that isn't what helps.
        let lasts = async |frames: u32| film.changes(|plan| {
            plan["frames"] = json!(frames);
            plan["shots"][0]["frames"] = json!(frames);
            plan["clips"][0]["out"] = json!(frames);
        }).await;
        lasts(480).await;
        let long = will().await["video"]["refused"].clone();
        assert!(long.as_str().is_some_and(|why| why.contains("Shorten its shot")), "{long}");
        lasts(360).await;
        assert_eq!(will().await["video"], json!({"shots": ["s1"]}));
        film.api.down().await.unwrap();
    });
}
