//! A Timeline's assistant (cl-1913): a message makes shots, which are boxes of their own, and lays them on the film.
use std::sync::Arc;

use api::calcifer::project::Rename;
use axum::{
    body::Bytes,
    extract::{Path, State},
    http::HeaderMap,
};
use serde_json::{Value, json};

use super::{
    Project, assets,
    director_chat::{self, DirectorModelReply},
    director_tests::{ScriptedDirector, call},
    folder, history,
    plain_tests::{self, deep},
    timeline_plan,
};
use crate::api::Api;

async fn cut(root: &std::path::Path) -> (Arc<Api>, Arc<Project>) {
    let (api, project, _) = plain_tests::stage(root).await;
    let made = json!({ "name": "Cut", "exact": true, "kind": "video", "tool": "cozy/edit" });
    let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
    (api, project)
}

fn plans(args: Value) -> DirectorModelReply {
    DirectorModelReply { calls: vec![call("c", timeline_plan::TOOL, args)], ..Default::default() }
}

fn done() -> DirectorModelReply {
    DirectorModelReply { answer_text: "Done.".into(), ..Default::default() }
}

/// Whether the person asked for it, as the model says when it's asked back.
fn verdict(asked: bool) -> Result<Value, api::error::Error> {
    Ok(json!({ "text": json!({ "why": "So it is.", "asked": if asked { vec![1] } else { vec![] } }).to_string() }))
}

fn field(project: &Project, name: &str, field: &str) -> Value {
    project.folder.written().unwrap().get(name).and_then(|held| held.get(field).cloned()).unwrap_or_default()
}

fn film(project: &Project) -> Value {
    field(project, "Cut", "tracks")[0]["clips"].clone()
}

/// What the assistant's call was answered with.
fn answers(reply: &api::calcifer::project::DirectorSendReply, model: &ScriptedDirector) -> Vec<Value> {
    assert!(!reply.running);
    let last = model.requests().pop().unwrap();
    last.messages.iter().filter(|message| message["role"] == "tool").map(|message| serde_json::from_str(message["text"].as_str().unwrap()).unwrap()).collect()
}

#[test]
fn a_message_makes_shots_and_one_undo_takes_them_back() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = cut(root.path()).await;
        let shot = |name: &str, words: &str, seconds: f64| json!({ "shot": name, "prompt": words, "seconds": seconds });
        let model = ScriptedDirector::new([
            plans(json!({ "summary": "A storm", "length_s": 60, "aspect_ratio": "9:16", "shots": [shot("Quay", "Rain on a quay.", 17.0), shot("Crane at dawn", "A crane falls, seen from <Quay:last>.", 40.0)] })),
            plans(json!({ "summary": "A storm", "length_s": 60, "aspect_ratio": "9:16", "shots": [shot("Quay", "Rain on a quay.", 17.0), shot("Crane at dawn", "A crane falls, seen from <Quay:last>.", 40.0), shot("Ship", "A ship leaves.", 3.0)] })),
            done(),
        ]);
        let reply = director_chat::run_director_turn(&api, &project, "Cut", "A storm in a harbor, 60 seconds long, upright", &[], &model).await.unwrap();
        let answers = answers(&reply, &model);
        assert!(answers[0]["errors"][0]["message"].as_str().unwrap().contains("57.0 seconds"), "{answers:?}");
        assert_eq!((&answers[1]["length_s"], &answers[1]["made"]), (&json!(60.0), &json!(["Quay", "Crane_at_dawn", "Ship"])), "{answers:?}");
        assert!(reply.timeline_committed);
        assert_eq!(film(&project), json!([{ "video": "<Quay>", "out": 408 }, { "video": "<Crane_at_dawn>", "out": 960 }, { "video": "<Ship>", "out": 72 }]));
        assert_eq!(field(&project, "Crane_at_dawn", "prompt"), "A crane falls, seen from <Quay:last>.");
        assert_eq!(field(&project, "Crane_at_dawn", "duration_s").as_f64(), Some(40.0));
        assert_eq!(field(&project, "Ship", "duration_s").as_f64(), Some(5.0), "shorter than its model makes, it's cut in the film");
        assert_eq!((field(&project, "Ship", "aspect_ratio"), field(&project, "Cut", "aspect_ratio")), (json!("9:16"), json!("9:16")));

        let step = async |back: bool| {
            let (api, id) = (State(api.clone()), Path(project.id.clone()));
            let step = if back { history::undo(api, id, HeaderMap::new(), Ok(Bytes::new())).await } else { history::redo(api, id, HeaderMap::new(), Ok(Bytes::new())).await };
            assert!(!step.unwrap().0.already);
        };
        let there = || ["Quay", "Crane_at_dawn", "Ship"].map(|name| project.folder.written().unwrap().get(name).is_some());
        step(true).await;
        assert_eq!((there(), film(&project)), ([false; 3], Value::Null), "one Undo takes back the whole message");
        step(false).await;
        assert_eq!((there(), film(&project).as_array().map(Vec::len)), ([true; 3], Some(3)));
        api.down().await.unwrap();
    });
}

/// Nothing of a wrong call is written, and all that's wrong with it is said at once.
#[test]
fn a_wrong_call_writes_nothing_and_names_every_fault() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = cut(root.path()).await;
        let before = project.folder.written().unwrap().boxes.len();
        let model = ScriptedDirector::new([
            plans(json!({ "summary": "Two", "shots": [
                { "shot": "Quay", "prompt": "Rain, as in <Crane:last>, and <Mara> waits.", "seconds": 6 },
                { "shot": "Crane", "prompt": "A crane, as in <Quay:last>.", "seconds": 6 },
                { "shot": "Slogan", "prompt": "Late.", "seconds": 6 },
                { "shot": "Ship", "seconds": 5000 },
            ], "film": ["Quay", "Slogan", "Nobody"], "delete": ["Performer"] })),
            plans(json!({ "summary": "Two", "loud": true, "shots": [{ "name": "Quay" }] })),
            done(),
        ]);
        let reply = director_chat::run_director_turn(&api, &project, "Cut", "Two shots of a harbor", &[], &model).await.unwrap();
        let answers = answers(&reply, &model);
        let said = answers[0]["errors"].to_string();
        for part in ["<Mara> names no box", "need each other", "Slogan was brought in", "Ship is a new shot, so it needs its words", "at most", "Slogan is no video", "There's no Nobody", "There's no Performer on this Timeline"] {
            assert!(said.contains(part), "{part}: {said}");
        }
        let said = answers[1]["errors"].to_string();
        assert!(said.contains("shots[0]") && said.contains("unknown field `name`") && said.contains("There's no such argument"), "{said}");
        assert_eq!((project.folder.written().unwrap().boxes.len(), film(&project), reply.timeline_committed), (before, Value::Null, false));
        api.down().await.unwrap();
    });
}

/// Words that the person wrote are written over once they ask for that, and their own changes are told with their next message.
#[test]
fn what_the_person_wrote_stays_until_they_ask() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = cut(root.path()).await;
        let first = plans(json!({ "summary": "Two shots", "shots": [{ "shot": "Quay", "prompt": "Rain.", "seconds": 6 }, { "shot": "Crane", "prompt": "Wind.", "seconds": 6 }], "film": ["Crane", { "clip": "Performer", "seconds": 2 }, "Quay"] }));
        let model = ScriptedDirector::new([first, done()]);
        director_chat::run_director_turn(&api, &project, "Cut", "Rain and wind", &[], &model).await.unwrap();
        assert_eq!(film(&project), json!([{ "video": "<Crane>", "out": 144 }, { "image": "<Performer>", "frames": 48 }, { "video": "<Quay>", "out": 144 }]));
        project.folder.edit(|written| Ok(written.get_mut("Quay")?.set("prompt", json!("Snow.")))).unwrap();

        let other = || plans(json!({ "summary": "Sun", "shots": [{ "shot": "Quay", "prompt": "Sun.", "seconds": 8 }], "delete": ["Crane"] }));
        let model = ScriptedDirector::with_raw_replies([other(), done()], [verdict(false)]);
        director_chat::run_director_turn(&api, &project, "Cut", "How long is it?", &[], &model).await.unwrap();
        let told = model.requests()[0].messages.last().unwrap().to_string();
        assert!(told.contains("Quay: other prompt."), "{told}");
        let asked = model.raw_requests()[0]["messages"][0]["text"].as_str().unwrap().to_owned();
        assert!(asked.contains("write over the words of Quay, and take Crane away on Cut (timeline)"), "{asked}");
        assert_eq!((field(&project, "Quay", "prompt"), field(&project, "Crane", "prompt")), (json!("Snow."), json!("Wind.")));

        let model = ScriptedDirector::with_raw_replies([other(), done()], [verdict(true)]);
        director_chat::run_director_turn(&api, &project, "Cut", "Sun on the quay for 8 seconds, and drop the crane", &[], &model).await.unwrap();
        assert_eq!((field(&project, "Quay", "prompt"), field(&project, "Crane", "prompt")), (json!("Sun."), Value::Null));
        assert_eq!(film(&project), json!([{ "image": "<Performer>", "frames": 48 }, { "video": "<Quay>", "out": 192 }]));
        api.down().await.unwrap();
    });
}

/// What the assistant did for a message is the Timeline's own step of Undo: the canvas' leaves it alone, a shot that was renamed since goes too,
/// and one that has a take by now stays.
#[test]
fn a_message_is_one_step_of_the_timelines_own_undo() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = cut(root.path()).await;
        let scope = format!("node:{}", project.folder.written().unwrap().get("Cut").unwrap().id);
        let shot = |name: &str| json!({ "shot": name, "prompt": "Rain.", "seconds": 6 });
        let model = ScriptedDirector::new([plans(json!({ "summary": "Three shots", "shots": [shot("Quay"), shot("Crane"), shot("Ship")] })), done()]);
        director_chat::run_director_turn(&api, &project, "Cut", "Three shots", &[], &model).await.unwrap();
        let there = |name: &str| project.folder.written().unwrap().get(name).is_some();
        let undo = async |scope: &str| {
            let asked = Ok(Bytes::from(json!({ "scope": scope }).to_string()));
            history::undo(State(api.clone()), Path(project.id.clone()), HeaderMap::new(), asked).await.map(|stepped| stepped.0)
        };
        let renamed = Rename { from: "Quay".into(), to: "Harbor".into() };
        history::as_page(async { super::rename_now(&project, &project.id, renamed).map(drop) }).await.unwrap();
        project.folder.update_lock(|lock| {
            lock.asset_mut("Ship", "video").versions.push(folder::Version { id: "take".into(), number: 1, created_at_ms: Some(i64::MAX), ..Default::default() });
        }).unwrap();
        let stepped = undo(&scope).await.unwrap();
        assert!(!stepped.already && stepped.lost.iter().any(|said| said.contains("Ship has takes by now")), "{:?}", stepped.lost);
        assert_eq!((there("Harbor"), there("Quay"), there("Crane"), there("Ship")), (false, false, false, true));
        assert_eq!(film(&project), Value::Null);
        api.down().await.unwrap();
    });
}
