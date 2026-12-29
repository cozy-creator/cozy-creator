//! The director loop over the real walk (cl-1848): what it does as something else changes, renders, fails or closes meanwhile. Qwen4 is scripted, and
//! the machine that makes the films.
use std::{collections::VecDeque, sync::{Arc, Mutex}, time::Duration};

use api::{
    calcifer::project::{Called, DirectorLoopResume, DirectorLoopStart, DirectorLoopStatus, DirectorLoopView},
    error::Error,
};
use reqwest::Method;
use serde_json::{Value, json};

use super::{
    director_chat::{self, DirectorModel, DirectorModelReply, DirectorModelRequest},
    director_loop::{self, CalciferLoopExecutor},
    migrate_tests::build_test_api,
    plain_tests::deep,
    timeline_kept_tests::{Film, served, still_at},
    video_timeline_tests::filmed,
    vault::locking_tests::silent_machine,
};
use crate::{compute_machine::BoxFuture, store::RunJournal as _};

const S1: &str = "s1";

/// What Qwen4 answers, in turn, and what happens to the project just before it does.
struct Qwen4 {
    answers: Mutex<VecDeque<(Option<(Method, String, Value)>, DirectorModelReply)>>,
    /// What it was told last.
    told: Mutex<String>,
    at: String,
    project: Arc<super::Project>,
    api: Arc<crate::api::Api>,
}

impl Qwen4 {
    fn says(film: &Film, answers: impl IntoIterator<Item = (Option<(Method, String, Value)>, DirectorModelReply)>) -> Arc<Self> {
        Arc::new(Self { answers: Mutex::new(answers.into_iter().collect()), told: Mutex::default(), at: film.at.clone(), project: film.project.clone(), api: film.api.clone() })
    }

    fn was_told(&self, words: &str) -> bool { self.told.lock().unwrap().contains(words) }
}

impl DirectorModel for Qwen4 {
    fn complete<'a>(&'a self, req: DirectorModelRequest) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
        Box::pin(async move {
            *self.told.lock().unwrap() = json!(req.messages).to_string();
            let Some((first, reply)) = self.answers.lock().unwrap().pop_front() else { return Ok(DirectorModelReply { answer_text: "Done.".into(), ..Default::default() }) };
            // `OLDEST` and `NEWEST` are the first shot's films, as they are before anything is done.
            let films = self.project.folder.lock().unwrap().asset("Movie").map(|held| held.films_of(S1).iter().map(|film| film.id.clone()).collect::<Vec<_>>()).unwrap_or_default();
            let named = |text: String| match (films.first(), films.last()) {
                (Some(newest), Some(oldest)) => text.replace("NEWEST", newest).replace("OLDEST", oldest),
                _ => text,
            };
            let mut reply = reply;
            reply.calls.iter_mut().for_each(|call| call.arguments = named(std::mem::take(&mut call.arguments)));
            if let Some((how, what, body)) = first {
                if what == GOES {
                    stands(&self.api, body.as_str().unwrap(), api::calcifer::MachineState::Ended);
                    return Ok(reply);
                }
                let what = named(what);
                let done = reqwest::Client::new().request(how, format!("{}/{what}", self.at)).json(&body).send().await.unwrap();
                assert!(done.status().is_success(), "{}", done.text().await.unwrap());
            }
            Ok(reply)
        })
    }
}

fn calls(name: &str, args: Value) -> (Option<(Method, String, Value)>, DirectorModelReply) {
    let id = args.to_string();
    let call = Called { id: format!("{name}-{id}"), name: name.into(), arguments: id, own: true, did: String::new(), failed: false };
    (None, DirectorModelReply { calls: vec![call], ..Default::default() })
}

fn after(first: (Method, &str, Value), answer: (Option<(Method, String, Value)>, DirectorModelReply)) -> (Option<(Method, String, Value)>, DirectorModelReply) {
    (Some((first.0, first.1.to_owned(), first.2)), answer.1)
}

/// As what is asked first: machine `body` goes.
const GOES: &str = "GOES";

fn stands(api: &Arc<crate::api::Api>, name: &str, state: api::calcifer::MachineState) {
    let store = api.calcifer.store();
    store.put_machine(&crate::store::MachineRow { state, ..store.machine(name).unwrap().unwrap() }).unwrap();
}

/// "second", another rental.
async fn second(film: &Film, root: &std::path::Path) {
    let _ = silent_machine(&film.api, "second", root.join("second.key")).await;
}

async fn goes_on(film: &Film, asked: DirectorLoopResume, qwen4: Arc<Qwen4>) -> Result<(DirectorLoopView, Option<Ends>), Error> {
    director_loop::spawn_resume_with(&film.api, &film.project, "Movie", asked, move |_, _, _, _, _| qwen4, Arc::new(CalciferLoopExecutor)).await
}

const GOOD: &str = "The ferry leaves as it should.";

async fn proposes(film: &Film, shots: &[&str]) {
    director_loop::toggle_loop(&film.api, &film.project, "Movie", true).await.unwrap();
    let (id, name, _) = director_chat::resolve_video_box(&film.project, "Movie").unwrap();
    let asked = json!({"shot_ids": shots, "max_renders": 6, "max_retries_per_shot": 1, "rationale": "A test."});
    let did = director_loop::execute_propose_loop(&film.api, &film.project, &id, &name, &asked.to_string()).await.unwrap();
    assert!(!did.failed, "{}", did.output);
}

type Ends = tokio::sync::oneshot::Receiver<Result<DirectorLoopView, Error>>;

async fn starts(film: &Film, qwen4: Arc<Qwen4>) -> Ends {
    let asked = DirectorLoopStart::default();
    director_loop::spawn_start_with(&film.api, &film.project, "Movie", asked, move |_, _, _, _, _| qwen4, Arc::new(CalciferLoopExecutor)).await.unwrap().1.unwrap()
}

async fn ends(film: &Film, ends: Ends) -> DirectorLoopView {
    tokio::time::timeout(Duration::from_secs(90), ends).await.unwrap_or_else(|_| panic!("it doesn't end: {:?}", film.project.jobs.board().ended)).unwrap().unwrap()
}

async fn view(film: &Film) -> DirectorLoopView {
    serde_json::from_value(film.asks(Method::GET, "assets/Movie/director", json!({})).await["loop_state"].clone()).unwrap()
}

/// The person changes the shot's words while Qwen4 looks at its film: it isn't taken for a film of the new words, which are made then.
#[test]
fn a_film_isnt_accepted_for_words_it_wasnt_made_for() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let mut changed = film.asks(Method::GET, "assets/Movie", json!({})).await["asset"]["fields"]["video_timeline"].clone();
        changed["shots"][0]["prompt"] = json!("A ferry leaves the quay at night.");
        let accept = || calls("accept_shot", json!({"shot_id": S1, "reason": GOOD}));
        let watch = || calls("watch_shot", json!({"shot_id": S1}));
        let qwen4 = Qwen4::says(&film, [
            calls("render_shot", json!({"shot_id": S1})), watch(),
            after((Method::PATCH, "assets/Movie", json!({"fields": {"video_timeline": changed}})), accept()),
            calls("render_shot", json!({"shot_id": S1, "reason": "It was made for the words of before."})), watch(), accept(),
        ]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("was changed since"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await, film.films(S1).len()), (DirectorLoopStatus::Completed, 2, 2), "{}", done.status_message);
        assert_eq!(film.shown().await.into_iter().filter(|(shot, _, suits)| shot == S1 && *suits).count(), 1, "the first film counts as one of the new words");
        film.api.down().await.unwrap();
    });
}

/// Qwen4 accepts a film and changes the shot in the same answer, as it did on a card: the change is made, and the loop isn't over before its film is.
#[test]
fn a_shot_changed_as_its_film_is_accepted_is_made_again() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let accept = || calls("accept_shot", json!({"shot_id": S1, "reason": GOOD}));
        let watch = || calls("watch_shot", json!({"shot_id": S1}));
        let mut both = accept();
        let night = json!({"summary": "At night.", "ops": [{"op": "upsert_shot", "id": S1, "prompt": "A ferry leaves the quay at night."}]});
        both.1.calls.extend(calls("edit_video_timeline", night).1.calls);
        let qwen4 = Qwen4::says(&film, [
            calls("render_shot", json!({"shot_id": S1})), watch(), both,
            calls("render_shot", json!({"shot_id": S1, "reason": "It has to be at night."})), watch(), accept(),
        ]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("says something else now than its accepted film"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await, film.films(S1).len()), (DirectorLoopStatus::Completed, 2, 2), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

fn render(shot: &str) -> (Option<(Method, String, Value)>, DirectorModelReply) { calls("render_shot", json!({"shot_id": shot, "reason": "It isn't yet as it should be."})) }
fn watch(shot: &str) -> (Option<(Method, String, Value)>, DirectorModelReply) { calls("watch_shot", json!({"shot_id": shot})) }
fn accept(shot: &str) -> (Option<(Method, String, Value)>, DirectorModelReply) { calls("accept_shot", json!({"shot_id": shot, "reason": GOOD, "differs": "nothing"})) }
/// Both in one answer.
fn and(mut one: (Option<(Method, String, Value)>, DirectorModelReply), other: (Option<(Method, String, Value)>, DirectorModelReply)) -> (Option<(Method, String, Value)>, DirectorModelReply) {
    one.1.calls.extend(other.1.calls);
    one
}

/// Somebody is taken over into a shot that was accepted: it has a reference that its film wasn't made with, so it's made again.
#[test]
fn an_accepted_shot_that_somebody_is_taken_over_into_is_made_again() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["prompt"] = json!("<Mara> feeds the gulls over the bay.")).await;
        proposes(&film, &[S1, "s2"]).await;
        let mara = calls("extract_subject_anchor", json!({"shot_id": S1, "label": "Mara", "subject": "a woman in a red coat", "target_shot_ids": ["s2"]}));
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), render("s2"), watch("s2"), accept("s2"), and(accept(S1), mara), render("s2"), watch("s2"), accept("s2")]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        film.searched(3, Ok(Some(&still_at(root.path())))).await;
        let words = film.sent(4).await["prompt"]["text"].as_str().unwrap().to_owned();
        assert!(words.starts_with("<Mara> feeds the gulls"), "H3 looks at no picture whose name isn't in brackets: {words}");
        film.makes(4).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("Shot `s2` says something else now"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await, film.films(S1).len(), film.films("s2").len()), (DirectorLoopStatus::Completed, 4, 1, 2), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// A film of somebody taken over is watched beside the picture that H3 was given of them, and isn't accepted before it's said what differs.
#[test]
fn a_film_is_watched_beside_whom_it_has_to_show() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["prompt"] = json!("Mara feeds the gulls over the bay.")).await;
        proposes(&film, &[S1, "s2"]).await;
        let mara = calls("extract_subject_anchor", json!({"shot_id": S1, "label": "Mara", "subject": "a woman in a red coat", "target_shot_ids": ["s2"]}));
        let silent = calls("accept_shot", json!({"shot_id": "s2", "reason": GOOD}));
        let differs = calls("accept_shot", json!({"shot_id": "s2", "reason": GOOD, "differs": "Her coat is a shade darker."}));
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), and(accept(S1), mara), render("s2"), watch("s2"), silent, differs]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.searched(2, Ok(Some(&still_at(root.path())))).await;
        film.makes(3).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("Say in `differs` what differs"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Completed, 3), "{}", done.status_message);
        let messages: Vec<Value> = serde_json::from_str(&qwen4.told.lock().unwrap()).unwrap();
        let watched = messages.iter().rfind(|one| one["images"].is_array()).unwrap();
        let said: Value = serde_json::from_str(watched["text"].as_str().unwrap()).unwrap();
        let (frames, images) = (said["frames_sampled"].as_u64().unwrap() as usize, watched["images"].as_array().unwrap().len());
        assert_eq!((images, said["compare_with"].as_array().unwrap().len()), (frames + 1, 1), "{said}");
        assert!(said["compare_with"][0].as_str().unwrap().starts_with(&format!("<frame_{frames}> `Mara` as cut out of shot `s1`")), "{said}");
        film.api.down().await.unwrap();
    });
}

/// Qwen4 looks at the film that was there before the loop and finds it wrong: it's rendered again, though the film was made for these very words.
#[test]
fn a_film_from_before_the_loop_that_was_found_wrong_is_made_again() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let own = json!({"names": ["Movie"], "on": ["rental"], "video_shot": S1});
        super::render(&film.api, &film.project.id, serde_json::from_value(own).unwrap()).await.map_err(|refused| refused.0).unwrap();
        film.makes(1).await;
        let there = async { while film.films(S1).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(30), there).await.expect("the person's film lands");
        proposes(&film, &[S1]).await;
        let end = starts(&film, Qwen4::says(&film, [watch(S1), render(S1), watch(S1), accept(S1)])).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert_eq!((done.status, film.runs().await, film.films(S1).len(), done.renders_used), (DirectorLoopStatus::Completed, 2, 2, 1), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

const UNSEEN: &str = "before you now. Watch it with watch_shot before accepting it";

/// It was watched, and then the loop was paused: after Go on Qwen4 has only the words of that look, so it doesn't count, and the shot is to be watched first.
#[test]
fn a_look_from_before_a_pause_doesnt_count() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let end = starts(&film, Qwen4::says(&film, [render(S1), watch(S1)])).await;
        film.makes(1).await;
        assert_eq!(ends(&film, end).await.status, DirectorLoopStatus::Paused);
        let qwen4 = Qwen4::says(&film, [accept(S1), render(S1), watch(S1), accept(S1)]);
        let (_, end) = goes_on(&film, DirectorLoopResume::default(), qwen4.clone()).await.unwrap();
        let done = ends(&film, end.unwrap()).await;
        assert!(qwen4.was_told("to be watched first: s1") && qwen4.was_told(UNSEEN) && qwen4.was_told("and render again in your next answer"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Completed, 1), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// The person changes a shot while the loop is paused. Its film is of other words then: it isn't to be watched first, and is made anew at once.
#[test]
fn a_film_of_other_words_is_nothing_to_watch_first() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let end = starts(&film, Qwen4::says(&film, [render(S1), watch(S1)])).await;
        film.makes(1).await;
        assert_eq!(ends(&film, end).await.status, DirectorLoopStatus::Paused);
        film.changes(|plan| plan["shots"][0]["prompt"] = json!("A ferry leaves the quay at night.")).await;
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), accept(S1)]);
        let (_, end) = goes_on(&film, DirectorLoopResume::default(), qwen4.clone()).await.unwrap();
        film.makes(2).await;
        let done = ends(&film, end.unwrap()).await;
        assert!(qwen4.was_told("to be watched first: none") && !qwen4.was_told("before you now"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Completed, 2), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// A second try of the same words: without a seed of the person's it's another film.
#[test]
fn a_second_try_of_the_same_words_draws_another_seed() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let end = starts(&film, Qwen4::says(&film, [render(S1), watch(S1), render(S1), watch(S1), accept(S1)])).await;
        let first = film.sent(1).await["seed"].clone();
        film.makes(1).await;
        let seeds = [first, film.sent(2).await["seed"].clone()];
        assert!(seeds[0].is_u64() && seeds[1].is_u64() && seeds[0] != seeds[1], "{seeds:?}");
        film.makes(2).await;
        assert_eq!(ends(&film, end).await.status, DirectorLoopStatus::Completed);
        film.api.down().await.unwrap();
    });
}

/// The person has set the shot's seed: the same film isn't paid again. Qwen4 has to change something first.
#[test]
fn a_set_seed_isnt_paid_twice_for_the_same_film() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][0]["seed"] = json!(41)).await;
        proposes(&film, &[S1]).await;
        let night = calls("edit_video_timeline", json!({"summary": "At night.", "ops": [{"op": "upsert_shot", "id": S1, "prompt": "A ferry leaves the quay at night."}]}));
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), render(S1), night, render(S1), watch(S1), accept(S1)]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        let second = film.sent(2).await;
        assert!(second["seed"] == 41 && second["prompt"]["text"].as_str().unwrap().contains("at night"), "the same film was asked for again: {second}");
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("the very same film would come out"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await, done.renders_used, done.attempts_by_shot[S1]), (DirectorLoopStatus::Completed, 2, 2, 2), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// With the same seed and words, a shorter shot is another film: it's made.
#[test]
fn a_shortened_shot_is_another_film_with_a_set_seed_too() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let long = root.path().join("long.mp4");
        filmed(&long, "testsrc2=", 7);
        film.changes(|plan| {
            (plan["shots"][1]["seed"], plan["shots"][1]["frames"]) = (json!(41), json!(168));
            (plan["clips"][1]["out"], plan["frames"]) = (json!(168), json!(288));
        }).await;
        proposes(&film, &["s2"]).await;
        let shorter = calls("edit_video_timeline", json!({"summary": "Shorter.", "ops": [{"op": "upsert_shot", "id": "s2", "duration_s": 5.0}]}));
        let qwen4 = Qwen4::says(&film, [render("s2"), watch("s2"), shorter, render("s2"), watch("s2"), accept("s2")]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes_a(1, &long).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert!(!qwen4.was_told("the very same film would come out"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await, done.renders_used), (DirectorLoopStatus::Completed, 2, 2), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// This computer's machine couldn't start: the proposal says why instead of that it's starting, and nothing else it says is written over.
#[test]
fn a_machine_that_didnt_start_is_told_of() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let (id, _, _) = director_chat::resolve_video_box(&film.project, "Movie").unwrap();
        let says = |words: &str| {
            let mut state = director_loop::load_and_reconcile(&film.api, &film.project, &id).unwrap().unwrap();
            state.status_message = words.to_owned();
            director_loop::save_state(&film.project, &state).unwrap();
        };
        let said = || director_loop::load_and_reconcile(&film.api, &film.project, &id).unwrap().unwrap();
        says(director_loop::IS_STARTING);
        director_loop::didnt_start(&film.project, &id, "the disk is full").await.unwrap();
        assert_eq!((said().status, said().status_message.as_str()), (DirectorLoopStatus::Proposed, "This computer's machine couldn't start: the disk is full"));
        says("Something else.");
        director_loop::didnt_start(&film.project, &id, "the disk is full").await.unwrap();
        assert_eq!(said().status_message, "Something else.");
        film.api.down().await.unwrap();
    });
}

/// Qwen4 changes a shot's words without having looked at its film: another isn't paid before it has. Then the first film has what was wrong with it beside it.
#[test]
fn changed_words_dont_save_the_look_at_a_film() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let night = calls("edit_video_timeline", json!({"summary": "At night.", "ops": [{"op": "upsert_shot", "id": S1, "prompt": "A ferry leaves the quay at night."}]}));
        let dark = calls("render_shot", json!({"shot_id": S1, "reason": "It was broad daylight there."}));
        let qwen4 = Qwen4::says(&film, [render(S1), night, dark.clone(), watch(S1), dark, watch(S1), accept(S1)]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("and render again in your next answer"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await, film.films(S1).len()), (DirectorLoopStatus::Completed, 2, 2), "{}", done.status_message);
        let kept = film.project.folder.director_loop(&done.box_id).unwrap().unwrap();
        assert!(kept.contains("It was broad daylight there."), "what was wrong with the first film is lost: {kept}");
        film.api.down().await.unwrap();
    });
}

/// Watched and accepted in one answer: Qwen4 hadn't been sent a frame yet.
#[test]
fn a_look_of_the_same_answer_doesnt_count() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let qwen4 = Qwen4::says(&film, [render(S1), and(watch(S1), accept(S1)), accept(S1)]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told(UNSEEN), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Completed, 1), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// Twelve pictures stay before Qwen4: a look whose pictures gave way to later ones doesn't count any more.
#[test]
fn a_look_that_gave_way_to_others_doesnt_count() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1, "s2"]).await;
        let qwen4 = Qwen4::says(&film, [render(S1), render("s2"), watch(S1), watch("s2"), watch("s2"), accept(S1), watch(S1), and(accept(S1), accept("s2"))]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told(UNSEEN), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Completed, 2), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// Nobody was found of whom the shot takes over: there's nothing to compare, and nothing is asked of it.
#[test]
fn without_a_picture_nothing_is_said_of_likeness() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| {
            plan["shots"][1]["prompt"] = json!("Mara feeds the gulls over the bay.");
            plan["shots"][1]["refs"] = json!([{"kind": "shot_frame", "shot_id": S1, "selector": {"by": "seconds", "at_s": 1.0}, "label": "Mara", "subject": "a woman in a red coat"}]);
        }).await;
        proposes(&film, &[S1, "s2"]).await;
        let plain = |shot: &str| calls("accept_shot", json!({"shot_id": shot, "reason": GOOD}));
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), render("s2"), watch("s2"), and(plain(S1), plain("s2"))]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.searched(2, Ok(None)).await;
        film.makes(3).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("`Mara` wasn't found in shot `s1`") && !qwen4.was_told("the very same one"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Completed, 3), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// A film that goes on from another shot's is watched beside how that one ends.
#[test]
fn a_film_that_goes_on_is_watched_beside_the_end_before_it() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["continue_from"] = json!({"shot_id": S1, "carried_frames": 39})).await;
        proposes(&film, &[S1, "s2"]).await;
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), accept(S1), render("s2"), watch("s2"), accept("s2")]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Completed, 2), "{}", done.status_message);
        assert!(qwen4.was_told("how shot `s1` ends, from where this one goes on"), "{}", qwen4.told.lock().unwrap());
        film.api.down().await.unwrap();
    });
}

/// Two are taken over, and one's name holds the other's: each is shown to H3 where they're named, and a mention that holds a name stays whole.
#[test]
fn each_who_is_taken_over_is_named_to_h3() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["prompt"] = json!("Mara Lind walks in as Mara waves.")).await;
        proposes(&film, &[S1, "s2"]).await;
        let takes = |name: &str| calls("extract_subject_anchor", json!({"shot_id": S1, "label": name, "subject": format!("{name}, a woman in a coat"), "target_shot_ids": ["s2"]}));
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), and(accept(S1), and(takes("Mara"), takes("Mara Lind"))), render("s2"), watch("s2"), accept("s2")]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        let still = still_at(root.path());
        film.searched(2, Ok(Some(&still))).await;
        film.searched(3, Ok(Some(&still))).await;
        let sent = film.sent(4).await["prompt"].clone();
        let key = |of: &str| sent["references"].as_array().unwrap().iter().find(|one| one["description"].as_str().unwrap().starts_with(of)).unwrap()["key"].as_str().unwrap().to_owned();
        let (lind, mara) = (key("Mara Lind,"), key("Mara,"));
        assert!(lind != mara && sent["text"].as_str().unwrap().starts_with(&format!("<{lind}> walks in as <{mara}> waves.")), "{sent}");
        film.makes(4).await;
        let done = ends(&film, end).await;
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Completed, 4), "{}: {}", done.status_message, qwen4.told.lock().unwrap());
        film.api.down().await.unwrap();
    });
}

/// A shot that doesn't say the name gets nobody taken over into it, and nobody is looked for: H3 wouldn't look at the picture.
#[test]
fn nobody_is_looked_for_whom_the_shot_never_names() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1, "s2"]).await;
        let mara = calls("extract_subject_anchor", json!({"shot_id": S1, "label": "Mara", "subject": "a woman in a red coat", "target_shot_ids": ["s2"]}));
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), and(accept(S1), mara)]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("never says `Mara`"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Paused, 1), "somebody was looked for, and paid: {}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// The second shot takes a picture from the first one's film. The first is made again after both were accepted, and so the second is too.
#[test]
fn an_accepted_shot_is_made_again_after_the_one_it_reads() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["refs"] = json!([{"kind": "shot_frame", "shot_id": S1, "selector": {"by": "last"}}])).await;
        proposes(&film, &[S1, "s2"]).await;
        let night = calls("edit_video_timeline", json!({"summary": "At night.", "ops": [{"op": "upsert_shot", "id": S1, "prompt": "A ferry leaves the quay at night."}]}));
        let qwen4 = Qwen4::says(&film, [
            render(S1), watch(S1), accept(S1), render("s2"), watch("s2"), and(accept("s2"), night),
            render(S1), watch(S1), accept(S1), render("s2"), watch("s2"), accept("s2"),
        ]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        let other = root.path().join("night.mp4");
        filmed(&other, "smptebars=", 5);
        film.makes_a(3, &other).await;
        film.makes(4).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("Shot `s2` says something else now"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await, film.films(S1).len(), film.films("s2").len()), (DirectorLoopStatus::Completed, 4, 2, 2), "{}", done.status_message);
        assert!(film.shown().await.into_iter().filter(|(_, plays, _)| *plays).all(|(_, _, suits)| suits), "the person's next Render would pay one again");
        film.api.down().await.unwrap();
    });
}

/// A shot that was accepted is rendered once more: its new film plays, so that one is looked at too.
#[test]
fn a_new_film_of_an_accepted_shot_is_watched_too() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), and(accept(S1), render(S1)), accept(S1), watch(S1), accept(S1)]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("not the one you accepted") && qwen4.was_told(UNSEEN), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await, film.films(S1).len()), (DirectorLoopStatus::Completed, 2, 2), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// The person chooses the first film while Qwen4 is about to accept the second: the first one stays.
#[test]
fn the_film_that_the_person_chose_stands() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let own = calls("accept_shot", json!({"shot_id": S1, "film_id": "NEWEST", "reason": GOOD}));
        let qwen4 = Qwen4::says(&film, [render(S1), watch(S1), render(S1), watch(S1), after((Method::POST, "assets/Movie/films/OLDEST", json!({})), own), accept(S1)]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("and that one stands"), "{}", qwen4.told.lock().unwrap());
        let made: Vec<String> = film.project.folder.lock().unwrap().asset("Movie").unwrap().films.iter().map(|film| film.id.clone()).collect();
        assert_eq!((done.status, film.runs().await, film.films(S1)[0].as_str()), (DirectorLoopStatus::Completed, 2, made[0].as_str()), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// The person changes an accepted shot while the loop is paused: Go on doesn't count it as accepted.
#[test]
fn a_shot_changed_while_it_was_paused_isnt_accepted_any_more() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1, "s2"]).await;
        let end = starts(&film, Qwen4::says(&film, [render(S1), watch(S1), accept(S1)])).await;
        film.makes(1).await;
        assert_eq!(ends(&film, end).await.status, DirectorLoopStatus::Paused);
        film.changes(|plan| plan["shots"][0]["prompt"] = json!("A ferry leaves the quay at night.")).await;
        let qwen4 = Qwen4::says(&film, []);
        let (asked, told) = (DirectorLoopResume::default(), qwen4.clone());
        let end = director_loop::spawn_resume_with(&film.api, &film.project, "Movie", asked, move |_, _, _, _, _| qwen4, Arc::new(CalciferLoopExecutor)).await.unwrap().1.unwrap();
        assert_eq!(ends(&film, end).await.status, DirectorLoopStatus::Paused);
        assert!(told.was_told("Remaining unaccepted shots: s1, s2"), "{}", told.told.lock().unwrap());
        film.api.down().await.unwrap();
    });
}

/// The loop's machine goes while it's paused. Go on names the one that's ready, and begins there only by the person's click on it.
#[test]
fn go_on_offers_another_machine_and_waits_for_the_click() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let end = starts(&film, Qwen4::says(&film, [])).await;
        assert_eq!(ends(&film, end).await.status, DirectorLoopStatus::Paused);
        let asks = async |asked: DirectorLoopResume, qwen4: Arc<Qwen4>| goes_on(&film, asked, qwen4).await.unwrap();

        stands(&film.api, "rental", api::calcifer::MachineState::Ended);
        let (none, began) = asks(DirectorLoopResume::default(), Qwen4::says(&film, [])).await;
        assert!(began.is_none() && none.status == DirectorLoopStatus::Paused && none.other_machine.is_none() && none.status_message.starts_with("rental isn't ready any more"), "{none:?}");

        second(&film, root.path()).await;
        let (offered, began) = asks(DirectorLoopResume::default(), Qwen4::says(&film, [])).await;
        let other = offered.other_machine.clone().unwrap();
        assert!(began.is_none() && offered.status == DirectorLoopStatus::Paused, "it began by itself: {offered:?}");
        assert_eq!((other.name.as_str(), view(&film).await.other_machine), ("second", Some(other.clone())));

        let there = || DirectorLoopResume { on: vec![api::calcifer::On::Machine("second".into())], ..Default::default() };
        let old = DirectorLoopResume { proposal_id: Some("another".into()), ..there() };
        assert_eq!(goes_on(&film, old, Qwen4::says(&film, [])).await.err().unwrap().code, "director_loop_replaced");
        let (goes, began) = asks(there(), Qwen4::says(&film, [render(S1), watch(S1), accept(S1)])).await;
        assert_eq!((goes.status, goes.target_machine.as_deref(), goes.other_machine), (DirectorLoopStatus::Running, Some("second"), None));
        film.accepted(1).await;
        let store = film.api.projects.store(&film.api, &film.project.id).await.unwrap();
        assert_eq!(store.run_by_number(1).unwrap().unwrap().machine.as_deref(), Some("second"));
        film.asks(Method::POST, "assets/Movie/director/stop", json!({})).await;
        assert_eq!(ends(&film, began.unwrap()).await.status, DirectorLoopStatus::Stopped);
        film.api.down().await.unwrap();
    });
}

/// The machine goes while the loop works: it's paused, not ended, its shot is counted once, and it can go on elsewhere.
#[test]
fn a_loop_whose_machine_goes_is_paused_and_counts_once() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1, "s2"]).await;
        let gone = after((Method::POST, GOES, json!("rental")), render("s2"));
        let end = starts(&film, Qwen4::says(&film, [render(S1), watch(S1), accept(S1), gone])).await;
        film.makes(1).await;
        let paused = ends(&film, end).await;
        assert_eq!((paused.status, paused.renders_used, film.runs().await), (DirectorLoopStatus::Paused, 1, 1), "{}", paused.status_message);
        second(&film, root.path()).await;
        let (offered, began) = goes_on(&film, DirectorLoopResume::default(), Qwen4::says(&film, [])).await.unwrap();
        assert_eq!((began.is_none(), offered.renders_used, offered.other_machine.map(|other| other.name)), (true, 1, Some("second".into())));
        film.api.down().await.unwrap();
    });
}

/// A loop from when it had a sum opens, its sum passed over, and what ended by it reads as ended by its limit. It says how long the renders take that are left.
#[test]
fn an_older_loop_with_a_sum_opens_and_says_what_is_left() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1, "s2"]).await;
        let (id, _, _) = director_chat::resolve_video_box(&film.project, "Movie").unwrap();
        let mut old: Value = serde_json::from_str(&film.project.folder.director_loop(&id).unwrap().unwrap()).unwrap();
        for new in ["searches_used", "times"] { old.as_object_mut().unwrap().remove(new); }
        let sum = json!({"status": "budget_reached", "max_usd_micros": 600_000, "spent_usd_micros": 580_000, "hourly_usd_micros": 2_000_000, "estimated_per_render_usd_micros": 30_000,
            "in_flight_reserved_usd_micros": 10, "uncounted_runs": ["run-1"], "is_local_machine": false, "target_rental": "rental-1", "other_machine": {"name": "second", "usd_micros_per_hour": 2_000_000}});
        old.as_object_mut().unwrap().extend(sum.as_object().unwrap().clone());
        film.project.folder.save_director_loop(&id, &old.to_string()).unwrap();
        let opened = view(&film).await;
        assert_eq!((opened.status, opened.max_renders, opened.left_ms), (DirectorLoopStatus::LimitReached, 6, None));

        let mut state = director_loop::load_and_reconcile(&film.api, &film.project, &id).unwrap().unwrap();
        let left = |state: &director_loop::DirectorLoopState| state.to_view().left_ms;
        state.times.shot_ms = [(S1.to_owned(), 60_000)].into();
        assert_eq!(left(&state), None, "a shot's time is made up");
        state.times.shot_ms.insert("s2".into(), 90_000);
        assert_eq!(left(&state), Some(150_000));
        state.latest_film_by_shot.insert(S1.into(), "film-1".into());
        assert_eq!(left(&state), Some(90_000), "a shot that has a film counts still");
        state.current_shot_id = Some(S1.into());
        assert_eq!(left(&state), Some(150_000), "a second try isn't counted");
        state.current_shot_id = None;
        state.times.answer_ms = Some(10_000);
        assert_eq!((left(&state), state.to_view().answers_counted), (Some(20_000 + 90_000 + 30_000), true), "Qwen4's answers aren't counted");
        film.api.down().await.unwrap();
    });
}

/// The person approved it for a machine that's gone by their click: it doesn't begin on another, but names it, and begins there by a click of its own.
#[test]
fn start_never_goes_to_another_machine_than_the_one_that_was_named() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        assert_eq!(view(&film).await.target_machine.as_deref(), Some("rental"));
        stands(&film.api, "rental", api::calcifer::MachineState::Ended);
        second(&film, root.path()).await;
        let on = |name: &str| DirectorLoopStart { on: vec![api::calcifer::On::Machine(name.into())], ..Default::default() };
        let (named, began) = director_loop::prepare_start(&film.api, &film.project, "Movie", on("rental")).await.unwrap();
        assert!(began.is_none(), "it began on another machine: {named:?}");
        let shown = view(&film).await;
        assert_eq!((shown.status, shown.target_machine.as_deref(), shown.status_message.as_str()), (DirectorLoopStatus::Proposed, Some("second"), "rental isn't ready any more, second is."));
        let (goes, began) = director_loop::prepare_start(&film.api, &film.project, "Movie", on("second")).await.unwrap();
        assert_eq!((began.is_some(), goes.status, goes.target_machine.as_deref()), (true, DirectorLoopStatus::Running, Some("second")));
        film.api.down().await.unwrap();
    });
}

/// Whom a shot takes over is looked for before it's sent. That search fails: the machine has worked, so the render and the try count.
#[test]
fn a_render_whose_search_failed_counts() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| {
            plan["shots"][1]["prompt"] = json!("<Mara> walks back onto the quay.");
            plan["shots"][1]["refs"] = json!([{"kind": "shot_frame", "shot_id": S1, "selector": {"by": "seconds", "at_s": 1.0}, "label": "Mara", "subject": "a woman in a red coat"}]);
        }).await;
        proposes(&film, &[S1, "s2"]).await;
        let end = starts(&film, Qwen4::says(&film, [render(S1), watch(S1), accept(S1), render("s2")])).await;
        film.makes(1).await;
        film.searched(2, Err(())).await;
        let done = ends(&film, end).await;
        assert_eq!((film.runs().await, done.renders_used, done.attempts_by_shot.get("s2")), (2, 2, Some(&1)), "it can be tried again and again: {}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// Searches cost no render, so they have a bound of their own: two for each render that was approved.
#[test]
fn searches_have_a_bound_of_their_own() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["prompt"] = json!("Mara, Odile and Tomasz feed the gulls.")).await;
        proposes(&film, &[S1, "s2"]).await;
        let takes = |name: &str| calls("extract_subject_anchor", json!({"shot_id": S1, "label": name, "subject": "somebody in a coat", "target_shot_ids": ["s2"]}));
        let qwen4 = Qwen4::says(&film, [render(S1), and(takes("Mara"), and(takes("Odile"), takes("Tomasz")))]);
        let asked = DirectorLoopStart { max_renders: Some(1), ..Default::default() };
        let (told, tells) = (qwen4.clone(), qwen4);
        let end = director_loop::spawn_start_with(&film.api, &film.project, "Movie", asked, move |_, _, _, _, _| tells, Arc::new(CalciferLoopExecutor)).await.unwrap().1.unwrap();
        film.makes(1).await;
        let still = still_at(root.path());
        film.searched(2, Ok(Some(&still))).await;
        film.searched(3, Ok(Some(&still))).await;
        let done = ends(&film, end).await;
        assert!(told.was_told("All 2 searches of this loop are used"), "{}", told.told.lock().unwrap());
        assert_eq!((done.max_searches, film.runs().await), (2, 3), "a third search was sent: {}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// Qwen4's own requests this time, not a script of them: the frames it asked to watch are sent to it, though no file of the project holds them.
#[test]
fn what_is_watched_reaches_qwen4() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let (api, project) = (film.api.clone(), film.project.clone());
        let asked = DirectorLoopStart::default();
        let end = director_loop::spawn_start_with(&film.api, &film.project, "Movie", asked, move |cancel, on, hub, active, began| director_loop::qwen4_loop_model(api, project, on, hub, cancel, active, began), Arc::new(CalciferLoopExecutor)).await.unwrap().1.unwrap();
        let store = film.api.projects.store(&film.api, &film.project.id).await.unwrap();
        let answers = async |number: u64, name: &str, args: Value| {
            film.accepted(number).await;
            let run = store.run_by_number(number).unwrap().unwrap();
            let call = json!({"id": format!("call-{number}"), "name": name, "arguments": args.to_string()});
            let answer = json!({"status": "succeeded", "result": {"texts": [""], "items": [{"text": "", "thinking": "", "calls": [call]}]}, "outputs": []});
            let events = store.settle(run.id.as_str(), &serde_json::from_value(answer).unwrap(), 1).unwrap();
            film.api.calcifer.publish(&run.id, events);
            film.api.calcifer.wake(&run.id);
        };
        answers(1, "render_shot", json!({"shot_id": S1})).await;
        film.makes(2).await;
        answers(3, "watch_shot", json!({"shot_id": S1, "sample_count": 3})).await;
        film.accepted(4).await;
        let sent = serde_json::to_value(&store.run_by_number(4).unwrap().unwrap().spec).unwrap().to_string();
        let watched = std::fs::read_dir(film.project.folder.dir.join(crate::private_io::OWN).join("clips")).unwrap().flatten()
            .filter_map(|entry| Some(entry.file_name().to_str()?.split_once("-watch-")?.1.trim_end_matches(".png").to_owned())).collect::<Vec<_>>();
        assert!(!watched.is_empty() && watched.iter().all(|hash| sent.contains(hash)), "{watched:?} in {sent}");
        answers(4, "accept_shot", json!({"shot_id": S1, "reason": GOOD})).await;
        let done = ends(&film, end).await;
        assert_eq!((done.status, film.films(S1).len()), (DirectorLoopStatus::Completed, 1), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// Cozy closes while the loop's shot is made. It's made once, Go on waits for it and takes it over.
#[test]
fn a_restart_doesnt_lose_the_shot() {
    let root = tempfile::tempdir().unwrap();
    let at = root.path().to_owned();
    deep(async move {
        let film = Film::of(&at).await;
        proposes(&film, &[S1]).await;
        let qwen4 = Qwen4::says(&film, [calls("render_shot", json!({"shot_id": S1}))]);
        let end = starts(&film, qwen4).await;
        film.accepted(1).await;
        super::chat_fit_tests::exits(&film.api).await;
        assert!(!matches!(end.await, Ok(Ok(_))), "Cozy closing is told as an end of the loop's own");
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
        let paused = view(&film).await;
        assert_eq!(paused.status, DirectorLoopStatus::Paused, "{}", paused.status_message);
        assert!(paused.status_message.contains("still being made"), "{}", paused.status_message);

        let qwen4 = Qwen4::says(&film, [calls("watch_shot", json!({"shot_id": S1})), calls("accept_shot", json!({"shot_id": S1, "reason": GOOD}))]);
        let end = director_loop::spawn_resume_with(&film.api, &film.project, "Movie", DirectorLoopResume::default(), move |_, _, _, _, _| qwen4, Arc::new(CalciferLoopExecutor)).await.unwrap().1.unwrap();
        film.makes(1).await;
        let done = ends(&film, end).await;
        assert_eq!((done.status, film.runs().await, film.films(S1).len(), done.renders_used), (DirectorLoopStatus::Completed, 1, 1, 1), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// The person renders the shot themselves meanwhile: the loop waits, looks at that film, and has paid and tried nothing.
#[test]
fn the_persons_own_render_is_waited_for_and_used() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let own = json!({"names": ["Movie"], "on": ["rental"], "video_shot": S1});
        super::render(&film.api, &film.project.id, serde_json::from_value(own).unwrap()).await.map_err(|refused| refused.0).unwrap();
        film.accepted(1).await;
        let qwen4 = Qwen4::says(&film, [calls("render_shot", json!({"shot_id": S1})), calls("watch_shot", json!({"shot_id": S1})), calls("accept_shot", json!({"shot_id": S1, "reason": GOOD}))]);
        let end = starts(&film, qwen4).await;
        let waits = async { while !view(&film).await.status_message.contains("Waiting for your own render") { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::time::timeout(Duration::from_secs(30), waits).await.expect("it says what it waits for");
        film.makes(1).await;
        let done = ends(&film, end).await;
        assert_eq!((done.status, film.runs().await, done.renders_used, done.attempts_by_shot.get(S1).copied().unwrap_or(0)), (DirectorLoopStatus::Completed, 1, 0, 0), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// Whom Qwen4 wants to take over from a later shot into the one it goes on from isn't looked for, as nothing could be made so; it's told, and goes on.
#[test]
fn a_loop_in_the_plan_is_refused_before_anybody_is_cut_out() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        film.changes(|plan| plan["shots"][1]["refs"] = json!([{"kind": "shot_frame", "shot_id": S1, "selector": {"by": "last"}}])).await;
        proposes(&film, &[S1, "s2"]).await;
        let qwen4 = Qwen4::says(&film, [
            calls("render_shot", json!({"shot_id": S1})), calls("render_shot", json!({"shot_id": "s2"})),
            calls("extract_subject_anchor", json!({"shot_id": "s2", "label": "Mara", "subject": "a woman in a red coat", "target_shot_ids": [S1]})),
        ]);
        let end = starts(&film, qwen4.clone()).await;
        film.makes(1).await;
        film.makes(2).await;
        let done = ends(&film, end).await;
        assert!(qwen4.was_told("would wait for each other"), "{}", qwen4.told.lock().unwrap());
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Paused, 2), "somebody was looked for, and paid: {}", done.status_message);
        film.api.down().await.unwrap();
    });
}

/// An error ends it with its own words, never as if Cozy had been closed.
#[test]
fn an_error_is_told_as_one() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        proposes(&film, &[S1]).await;
        let qwen4 = Qwen4::says(&film, [after((Method::DELETE, "assets/Movie", json!({})), calls("render_shot", json!({"shot_id": S1})))]);
        let end = starts(&film, qwen4).await;
        let done = ends(&film, end).await;
        assert_eq!((done.status, film.runs().await), (DirectorLoopStatus::Paused, 0));
        assert!(done.status_message.contains("because of an error") && done.status_message.contains("deleted"), "{}", done.status_message);
        film.api.down().await.unwrap();
    });
}
