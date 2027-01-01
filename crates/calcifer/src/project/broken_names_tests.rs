//! A name in a box's words that doesn't work is refused before anything is queued, and its box says so (cl-1919).
use std::{sync::Arc, time::Duration};

use axum::extract::{Path, Query, State};
use serde_json::{Value, json};

use super::{Project, deleted_tests::Page, folder::{File, Files, Version}, model, now_ms, plain_tests::deep};

/// The boxes a test names besides Performer, who has a picture: a clip of ten seconds, a picture that was deleted, and Mara, who was never made.
async fn boxes(page: &Page) {
    for (name, kind) in [("Clip", "video"), ("Photo", "image")] {
        page.ask("POST", "assets", json!({"name": name, "exact": true, "kind": kind})).await;
    }
    let (clip, photo) = (format!("sha256:{}", "c".repeat(64)), format!("sha256:{}", "d".repeat(64)));
    page.project.folder.update_lock(|lock| {
        for (name, kind, sha256, ext) in [("Clip", "video", &clip, "mp4"), ("Photo", "image", &photo, "png")] {
            let path = format!("{}/{}.{ext}", super::folder::FILES, &sha256[7..]);
            std::fs::write(page.project.folder.dir.join(&path), b"a file").unwrap();
            lock.files.insert(sha256.clone(), File { sha256: sha256.clone(), path, here: true, frames: 240, fps: 24.0, duration_ms: 10_000, ..Default::default() });
            lock.asset_mut(name, kind).versions.push(Version { number: 1, files: Files::from([(kind.into(), sha256.clone())]), created_at_ms: Some(now_ms()), ..Default::default() });
        }
    }).unwrap();
    page.ask("DELETE", "assets/Photo", Value::Null).await;
    for model in ["flux.3-klein/image", "minimax-h3/generate", "qwen4/write"] {
        super::hear_own(&page.api, model.to_owned()).await;
    }
    written(page, "Mara", "flux.3-klein/image", json!({"prompt": "A baker in a white apron", "node_kind": "image"}));
}

fn written(page: &Page, name: &str, tool: &str, fields: Value) {
    page.project.folder.edit(|written| {
        if written.get(name).is_some() { written.set(name, fields.as_object().unwrap()) } else { written.added(name, tool, fields.as_object().unwrap()) }
    }).unwrap();
}

async fn row(page: &Page, name: &str) -> Value {
    let read = super::state(State(page.api.clone()), Path(page.project.id.clone()), Query(super::Read { assets: true })).await.unwrap().0;
    serde_json::to_value(read).unwrap()["assets"].as_array().unwrap().iter().find(|row| row["name"] == name).unwrap().clone()
}

/// What box `name` says at rest of why it can't be rendered.
async fn says(page: &Page, name: &str) -> Option<String> {
    row(page, name).await["runs"]["refused"].as_str().map(str::to_owned)
}

async fn render(page: &Page, names: &[&str]) -> Result<(), String> {
    let asked = serde_json::from_value(json!({"names": names, "on": ["rental"], "rewriter": "off"})).unwrap();
    super::render(&page.api, &page.project.id, asked).await.map(|_| ()).map_err(|refused| refused.0.message.clone())
}

fn nothing_is_queued(project: &Project) -> bool {
    let walk = project.folder.walk_now().unwrap();
    walk.pending.is_empty() && walk.walk.asks.is_empty()
}

#[test]
fn a_name_that_doesnt_work_is_refused_with_what_helps_and_nothing_is_queued() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (page, _) = Page::open(root.path()).await;
        boxes(&page).await;
        let frames = |count: usize| (0..count).map(|n| format!("<Clip:{}>", n * 24)).collect::<Vec<_>>().join(" ");
        for (words, wrong) in [
            ("<Ghost> at sea".to_owned(), "There's no Ghost in this project. Take it out of the prompt, or add a box with that name."),
            ("<Performr> at sea".into(), "There's no Performr in this project. Did you mean Performer?"),
            ("<Photo> at sea".into(), "Photo was deleted. Take it out of the prompt, or bring it back with Undo."),
            ("<Performer.4> at sea".into(), "Performer has no take 4, only 1. Name one of those."),
            ("<Mara> at sea".into(), "Mara has no picture yet. Render it first, or take it out of the prompt."),
            ("<Clip> as a painting".into(), "Clip is a video, and FLUX.3 Klein takes only pictures. Take it out of the prompt, or choose another model."),
            ("<Clip:900> as a painting".into(), ""),
            ("<Performer:2s> as a painting".into(), "Performer is a picture, and only a video has frames. Name it whole."),
            (format!("<Performer> {}", frames(9)), ""),
            (format!("<Performer> {}", frames(10)), "FLUX.3 Klein takes at most 10 pictures; this has 11. Take 1 out of the prompt."),
            ("<Ghost> and <Photo>".into(), "There's no Ghost in this project. Take it out of the prompt, or add a box with that name. Photo was deleted. Take it out of the prompt, or bring it back with Undo."),
        ] {
            written(&page, "Poster", "flux.3-klein/image", json!({"prompt": words, "node_kind": "image"}));
            assert_eq!(says(&page, "Poster").await.unwrap_or_default(), wrong, "{words}");
            if !wrong.is_empty() {
                assert_eq!(render(&page, &["Poster"]).await, Err(format!("Poster: {wrong}")), "{words}");
                assert!(nothing_is_queued(&page.project), "{words}");
            }
        }
        // A plan of one shot is rendered with that shot's words, and it's those that count.
        let plan = |words: &str| json!({"version": 1, "frames": 120, "fps": {"num": 24, "den": 1}, "generate": [{"id": "a", "start": 0, "end": 120, "cut": true, "prompt": words}]});
        for (own, shot, wrong) in [("<Ghost>", "Fog", None), ("Fog", "<Ghost>", Some("There's no Ghost in this project. Take it out of the prompt, or add a box with that name."))] {
            written(&page, "Film", "minimax-h3/generate", json!({"prompt": own, "node_kind": "video", "video_timeline": plan(shot)}));
            assert_eq!(says(&page, "Film").await.as_deref(), wrong);
        }
        assert_eq!(render(&page, &["Film"]).await, Err("Film: There's no Ghost in this project. Take it out of the prompt, or add a box with that name.".into()));
        assert!(nothing_is_queued(&page.project));
        page.api.down().await.unwrap();
    });
}

/// Mara has no picture yet. That's no fault while she's asked for, before or together with what names her, and its box is told anew.
#[test]
fn what_is_being_made_is_waited_for() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (page, _) = Page::open(root.path()).await;
        boxes(&page).await;
        written(&page, "Poster", "flux.3-klein/image", json!({"prompt": "<Mara> at sea", "node_kind": "image"}));
        let told = async || {
            let api::calcifer::StreamEvent::ProjectChanged { assets, .. } = model::told(&page.api, page.project.id.clone(), &page.project.folder.dir, true).await else { unreachable!() };
            assets
        };
        assert!(says(&page, "Poster").await.unwrap().starts_with("Mara has no picture yet."));
        told().await;
        render(&page, &["Mara"]).await.unwrap();
        assert_eq!(says(&page, "Poster").await, None);
        assert!(told().await.unwrap().contains(&"Poster".to_owned()));
        render(&page, &["Poster"]).await.unwrap();
        page.api.down().await.unwrap();

        let root = tempfile::tempdir().unwrap();
        let (page, _) = Page::open(root.path()).await;
        boxes(&page).await;
        written(&page, "Poster", "flux.3-klein/image", json!({"prompt": "<Mara> at sea", "node_kind": "image"}));
        render(&page, &["Poster", "Mara"]).await.unwrap();
        page.api.down().await.unwrap();
    });
}

/// `<div>` never was a name; Photo was one.
#[test]
fn a_chat_is_asked_about_words_in_angle_brackets() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (page, _) = Page::open(root.path()).await;
        boxes(&page).await;
        written(&page, "Talk", "qwen4/write", json!({"prompt": "What does <div> do?", "node_kind": "text"}));
        let told = row(&page, "Talk").await;
        assert_eq!((&told["runs"]["refused"], &told["missing"]), (&Value::Null, &Value::Null), "{told}");
        written(&page, "Talk", "qwen4/write", json!({"prompt": "Who is in <Photo>?"}));
        assert_eq!(says(&page, "Talk").await.as_deref(), Some("Photo was deleted. Take it out of the prompt, or bring it back with Undo."));
        assert_eq!(row(&page, "Talk").await["missing"], json!(["Photo"]));
        assert!(render(&page, &["Talk"]).await.unwrap_err().starts_with("Talk: Photo was deleted."));
        assert!(nothing_is_queued(&page.project));
        page.api.down().await.unwrap();
    });
}

/// To the project's assistant a box that isn't made yet is a name: nothing is refused, and nothing waits for it. Any other box needs it.
#[test]
fn the_assistant_may_be_asked_about_a_box_that_isnt_made() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (page, _) = Page::open(root.path()).await;
        boxes(&page).await;
        page.ask("POST", "assistant", json!({"take": super::new_key(), "text": "Hello", "on": ["rental"]})).await;
        for name in ["assistant", "Talk"] {
            written(&page, name, "qwen4/write", json!({"prompt": "Use <Mara>, then <Performer>."}));
        }
        let doc = super::format::Doc::load(&page.project.folder).unwrap();
        let waits_for = |name: &str| doc.upstream[doc.find(name).unwrap()].iter().map(|&j| doc.assets[j].name.clone()).collect::<Vec<_>>();
        assert_eq!((waits_for("assistant"), waits_for("Talk")), (vec!["Performer".to_owned()], vec!["Mara".to_owned(), "Performer".to_owned()]));
        let stand = doc.stand(&page.project.folder.lock().unwrap());
        assert_eq!(["assistant", "Talk"].map(|name| stand[doc.find(name).unwrap()].inputs.is_some()), [true, false], "one can be sent, the other waits");
        assert_eq!(says(&page, "assistant").await, None);
        assert!(says(&page, "Talk").await.is_some_and(|said| said.contains("Mara has no picture yet")));
        page.api.down().await.unwrap();
    });
}

/// A name written as it's said is no word of the prompt: it's refused with the box it means, or as one that nobody has.
#[test]
fn a_name_with_a_space_is_never_left_out_without_a_word() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (page, _) = Page::open(root.path()).await;
        boxes(&page).await;
        written(&page, "Post_office", "flux.3-klein/image", json!({"prompt": "A post office", "node_kind": "image"}));
        written(&page, "Morning", "flux.3-klein/image", json!({"prompt": "<Post office> in the morning", "node_kind": "image"}));
        assert_eq!(says(&page, "Morning").await.as_deref(), Some("There's no box called Post office. Did you mean <Post_office>?"));
        assert!(render(&page, &["Morning"]).await.is_err() && nothing_is_queued(&page.project));
        written(&page, "Morning", "flux.3-klein/image", json!({"prompt": "<Old Tom> in the morning"}));
        assert_eq!(says(&page, "Morning").await.as_deref(), Some("There's no box called Old Tom. Take it out of the prompt."));
        written(&page, "Morning", "flux.3-klein/image", json!({"prompt": "The man in <Picture 1>, in the morning"}));
        assert_eq!(says(&page, "Morning").await, None);
        page.api.down().await.unwrap();
    });
}

/// A shot is bound as it's made: what's said names it.
#[test]
fn a_shot_that_names_nothing_says_which_shot() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (page, _) = Page::open(root.path()).await;
        boxes(&page).await;
        let shot = |id: &str, label: &str, words: &str| json!({"id": id, "label": label, "frames": 120, "prompt": words});
        let clip = |id: &str, shot: &str, at: u32| json!({"id": id, "shot_id": shot, "track": "V1", "at": at, "in": 0, "out": 120});
        let plan = json!({
            "version": 2, "fps": {"num": 24, "den": 1}, "frames": 240,
            "shots": [shot("s1", "Harbor", "<Ghost> comes ashore."), shot("s2", "Arrival", "<Ghost> walks off.")], "clips": [clip("c1", "s1", 0), clip("c2", "s2", 120)],
        });
        written(&page, "Film", "minimax-h3/generate", json!({"prompt": "", "node_kind": "video", "video_timeline": plan}));
        render(&page, &["Film"]).await.unwrap();
        let project: &Arc<Project> = &page.project;
        let ended = tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                if let Some(error) = project.jobs.board().ended.and_then(|ended| ended.error) { return error.message.clone() }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }).await.unwrap();
        assert!(ended.contains("Film, Harbor: There's no Ghost in this project.") || ended.contains("Film, Arrival: There's no Ghost in this project."), "{ended}");
        page.api.down().await.unwrap();
    });
}
