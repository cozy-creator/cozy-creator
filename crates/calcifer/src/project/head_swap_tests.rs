//! What people saved with H3's head swap, which Cozy no longer has (cl-1901). `old_boxes/head-swap.zip` is a made-up project that the version before
//! saved: a timeline whose first shot is a head swap, with its film; `Made`, a finished one; and boxes that nobody has rendered yet.
use std::{collections::BTreeSet, sync::Arc, time::Duration};

use axum::extract::{Path, Query, State};
use serde_json::{Value, json};

use super::{Project, files_room_tests::rental, migrate_tests::build_test_api, nodes, old_boxes_tests::unpacked, plain_tests::{deep, has_qwen4}, rewrite_tests::rewrite_ends};
use crate::{api::Api, store::{RunFilter, RunJournal as _, RunRow}};

const SAVED: &[u8] = include_bytes!("old_boxes/head-swap.zip");

async fn runs(api: &Arc<Api>, project: &Project) -> Vec<RunRow> {
    api.projects.store(api, &project.id).await.unwrap().runs(&RunFilter { limit: 99, ..Default::default() }).unwrap().0
}

fn payload(run: &RunRow) -> Value { serde_json::from_str(run.spec.payload.as_ref().unwrap().get()).unwrap() }

async fn node(api: &Arc<Api>, project: &Project, name: &str) -> Value {
    let asked = Query(serde_json::from_value(json!({"names": name})).unwrap());
    serde_json::to_value(nodes::read(State(api.clone()), Path(project.id.clone()), asked).await.unwrap().0).unwrap()["nodes"][name].clone()
}

/// Renders `name`, with Qwen4 choosing a character swap where it's asked: the run that edits, and what Qwen4 was asked.
async fn edits(api: &Arc<Api>, project: &Project, name: &str) -> (RunRow, Option<Value>) {
    let before: BTreeSet<u64> = runs(api, project).await.iter().map(|run| run.number).collect();
    let ask = json!({"names": [name], "on": ["rental"]});
    super::render(api, &project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
    let store = api.projects.store(api, &project.id).await.unwrap();
    let mut asked = None;
    let sent = async {
        loop {
            for run in runs(api, project).await.into_iter().filter(|run| !before.contains(&run.number) && run.status.is_none()) {
                if !run.target.contains("prompt-enhancer") { return run }
                if asked.is_none() {
                    asked = Some(payload(&run));
                    rewrite_ends(api, &store, &run, Ok(json!({"prompt": "His face is <Performer>'s; his clothes stay.", "params": {"edit": "character_swap"}})));
                }
            }
            if let Some(error) = project.jobs.board().ended.and_then(|ended| ended.error) { panic!("{name}: {}", error.message) }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    let run = tokio::time::timeout(Duration::from_secs(60), sent).await.unwrap_or_else(|_| panic!("{name} is never sent"));
    (run, asked)
}

/// Why `name` isn't rendered, said as it's asked for: before a machine is waited for or rented.
async fn refused(api: &Arc<Api>, project: &Project, name: &str) -> String {
    let owed = || project.folder.walk_now().unwrap().walk.asks.len();
    let (before, ask) = (owed(), json!({"names": [name], "on": ["rental"]}));
    let Err(refused) = super::render(api, &project.id, serde_json::from_value(ask).unwrap()).await else { panic!("{name} is asked for") };
    assert_eq!(owed(), before, "{name} waits");
    refused.0.message.clone()
}

async fn patched(api: &Arc<Api>, project: &Project, name: &str, fields: Value) {
    let body = axum::body::Bytes::from(json!({"fields": fields}).to_string());
    let _ = super::assets::patch(State(api.clone()), Path((project.id.clone(), name.to_owned())), Ok(body)).await.map_err(|refused| refused.0).unwrap();
}

fn said(run: &RunRow) -> String { run.warnings.iter().map(|warning| warning.message.as_str()).collect::<Vec<_>>().join("\n") }

#[test]
fn what_was_saved_with_the_head_swap_opens_and_never_becomes_another_edit_by_itself() {
    assert!(strassen_media::ffmpeg_available() && strassen_media::ffprobe_available(), "an edit's part of its film is cut with ffmpeg");
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let dir = unpacked(SAVED, root.path());
        let api = build_test_api(root.path());
        let project = api.projects.open(&api, &dir).unwrap();
        rental(&api, "rental", 1, Some(1 << 40));
        has_qwen4(&api);

        // It opens, with its takes, their settings and their files.
        let made = node(&api, &project, "Made").await;
        let take = &made["takes"][0];
        assert_eq!((&take["state"], made["minimax-h3/edit"]["edit"].as_str()), (&json!("done"), Some("head_swap")), "{made}");
        assert!(std::path::Path::new(take["file"].as_str().unwrap()).is_file(), "{take}");
        let version = project.folder.lock().unwrap().asset("Made").unwrap().versions[0].clone();
        assert_eq!(version.fields.as_ref().and_then(|fields| fields.get("edit")), Some(&json!("head_swap")), "{version:?}");
        assert_eq!(node(&api, &project, "Movie").await["video_timeline"]["shots"][0]["edit_mode"], "head_swap");

        // Its finished film is its shot's still, and isn't made or paid again.
        let model = super::model::of(&api, &project).await.unwrap();
        let films: Vec<_> = model.row(&project, model.doc.find("Movie").unwrap()).films.into_iter().map(|film| (film.shot, film.plays, film.suits)).collect();
        assert_eq!(films, [("s1".to_owned(), true, true), ("s2".to_owned(), true, true)]);

        // Without a rewriter nobody has chosen another: nothing is sent, and it says what there is. Once somebody has, it goes.
        let kinds = "(Character swap, Motion transfer, Style transfer or VFX edit). It was Head swap, which MiniMax H3 no longer has.";
        for name in ["Plain", "Own"] {
            let (before, why) = (runs(&api, &project).await.len(), refused(&api, &project, name).await);
            assert_eq!(why, format!("{name} can't render until you choose its Edit {kinds}"));
            assert_eq!(runs(&api, &project).await.len(), before, "{name} was sent");
            patched(&api, &project, name, json!({"edit": "style_transfer"})).await;
            let (run, asked) = edits(&api, &project, name).await;
            assert!(asked.is_none() && payload(&run)["edit"] == "style_transfer", "{name}: {}", payload(&run));
            assert_eq!(said(&run).contains("Cozy ignored models.head_swap"), name == "Own", "{}", said(&run));
        }
        // With one it's Qwen4's to choose, also where a rewrite was made for a head swap or had chosen it.
        for name in ["Rewritten", "Chosen"] {
            let (run, asked) = edits(&api, &project, name).await;
            // Both ask the same, so the second has the first one's answer.
            assert_eq!(asked.is_some(), name == "Rewritten", "{name}");
            if let Some(asked) = asked {
                let kinds = asked["inferable_params"].as_array().unwrap().iter().find(|one| one["name"] == "edit").unwrap()["choices"].clone();
                assert_eq!((kinds, asked.get("edit_mode")), (json!(["character_swap", "motion_transfer", "style_transfer", "vfx_edit"]), None), "{name}");
            }
            let words = payload(&run)["prompt"]["text"].as_str().unwrap().to_owned();
            assert!(words.contains("his clothes stay") && !words.contains("head swap"), "{name}: the rewrite for a head swap was sent: {words}");
            assert_eq!(payload(&run)["edit"], "character_swap", "{name}");
            // Kept with the take, for whoever wasn't watching.
            let noted = async {
                loop {
                    // The take has its run's number a moment after the run is there.
                    if let Some(sent) = project.folder.walk_now().unwrap().pending.values().find(|sent| sent.run == run.number) { return sent.version.warnings.join("\n") }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            };
            let told = tokio::time::timeout(Duration::from_secs(60), noted).await.expect("its take has the run's number");
            let says = told.contains(&format!("{name}'s Edit was Head swap, which MiniMax H3 no longer has. The prompt rewriter chose Character swap."));
            assert_eq!(says, name == "Rewritten", "{name}: {told}");
        }
        patched(&api, &project, "Rewritten", json!({"edit": "head_swap", "prompt": "<Performer>'s face is his."})).await;
        // Qwen4 leaves out what isn't called for: that's no choice, and it isn't made as the default.
        let ask = json!({"names": ["Rewritten"], "on": ["rental"]});
        let before: BTreeSet<u64> = runs(&api, &project).await.iter().map(|run| run.number).collect();
        super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let mut ended = BTreeSet::new();
        let failed = async {
            loop {
                for run in runs(&api, &project).await.into_iter().filter(|run| !before.contains(&run.number)) {
                    assert!(run.target.contains("prompt-enhancer"), "{} was sent: {}", run.target, payload(&run));
                    if run.status.is_none() && ended.insert(run.number) { rewrite_ends(&api, &store, &run, Ok(json!({"prompt": "His face is <Performer>'s."}))) }
                }
                if let Some(failed) = project.folder.lock().unwrap().asset("Rewritten").and_then(|held| held.failed.clone()) { return failed.error.message.clone() }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let why = tokio::time::timeout(Duration::from_secs(60), failed).await.expect("it's refused after its rewrite");
        assert_eq!((why, ended.len()), (format!("Rewritten can't render until you choose its Edit {kinds}"), 1));

        // The whole project written to a file and applied again changes only what was changed in it, beside a head swap nobody touched.
        let asked = Query(serde_json::from_value(json!({})).unwrap());
        let read = serde_json::to_value(nodes::read(State(api.clone()), Path(project.id.clone()), asked).await.unwrap().0).unwrap();
        let mut file = read["nodes"].clone();
        for node in file.as_object_mut().unwrap().values_mut() { node.as_object_mut().unwrap().retain(|key, _| !matches!(key.as_str(), "approved" | "takes")) }
        file["Plain"]["minimax-h3/edit"]["prompt"] = json!("As a woodcut.");
        let applies = async |nodes: Value| {
            let body = axum::body::Bytes::from(json!({"nodes": nodes}).to_string());
            super::apply::apply(State(api.clone()), Path(project.id.clone()), Ok(body)).await.map_err(|refused| refused.0).unwrap().0
        };
        let applied = applies(file).await;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
        assert!(serde_json::to_string(&applied).unwrap().contains("head_swap is no longer available"), "{applied:?}");
        // Another word is a mistake, and refused.
        let typo = applies(json!({"Plain": {"kind": "video", "minimax-h3/edit": {"edit": "head_swop"}}})).await;
        assert!(typo.errors.iter().any(|error| error.message.contains("character_swap")), "{typo:?}");
        let now = |node: Value| (node["minimax-h3/edit"]["edit"].clone(), node["minimax-h3/edit"]["prompt"].clone());
        assert_eq!(now(node(&api, &project, "Rewritten").await), (json!("head_swap"), json!("<Performer>'s face is his.")));
        assert_eq!(now(node(&api, &project, "Plain").await), (json!("style_transfer"), json!("As a woodcut.")));

        // Of several boxes the others are rendered, and it's said which one isn't.
        patched(&api, &project, "Own", json!({"edit": "head_swap"})).await;
        let ask = json!({"names": ["Own", "Plain"], "on": ["rental"]});
        let asked = super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap();
        assert!(serde_json::to_string(&asked).unwrap().contains("Own can't render until you choose its Edit"), "{asked:?}");

        // Both shots are changed, so both are to be made: none is before the first one's edit is chosen, and the page's button says so.
        let mut plan = node(&api, &project, "Movie").await["video_timeline"].clone();
        for shot in 0..2 { plan["shots"][shot]["prompt"] = json!("In the rain, by <Performer>.") }
        patched(&api, &project, "Movie", json!({"video_timeline": plan})).await;
        let says = format!("s1 can't render until you choose its Edit {kinds}");
        let model = super::model::of(&api, &project).await.unwrap();
        let will = model.row(&project, model.doc.find("Movie").unwrap()).will_make.unwrap();
        assert_eq!((will.video.refused.as_deref(), will.shots["s1"].refused.as_deref(), &will.shots["s2"].refused), (Some(says.as_str()), Some(says.as_str()), &None));
        let before = runs(&api, &project).await.len();
        assert_eq!(refused(&api, &project, "Movie").await, says);
        assert_eq!(runs(&api, &project).await.len(), before, "a shot was sent");
        plan["shots"][0]["edit_mode"] = json!("character_swap");
        patched(&api, &project, "Movie", json!({"video_timeline": plan})).await;
        let before: BTreeSet<u64> = runs(&api, &project).await.iter().map(|run| run.number).collect();
        edits(&api, &project, "Movie").await;
        let both = async {
            loop {
                let new: Vec<_> = runs(&api, &project).await.into_iter().filter(|run| !before.contains(&run.number)).collect();
                if new.len() == 2 { return new }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let both = tokio::time::timeout(Duration::from_secs(60), both).await.expect("both shots are sent");
        let edit = both.iter().find(|run| run.target.contains("minimax-h3/edit")).expect("one is an edit");
        assert_eq!(payload(edit)["edit"], "character_swap");
        api.down().await.unwrap();
    });
}

/// Whoever asks for it now is refused in words: an older `cozy run`, and a director's change of a timeline.
#[test]
fn a_head_swap_asked_for_now_is_refused_in_words() {
    let interface = api::builtins::find("minimax-h3").unwrap().interface();
    let edit = interface.callables.iter().find(|callable| callable.name == "edit").unwrap().field("edit").unwrap();
    let api::interface::Type::Literal(kinds) = edit.ty.plain() else { panic!("{edit:?}") };
    assert_eq!(kinds, &["character_swap", "motion_transfer", "style_transfer", "vfx_edit"].map(Value::from));
    let refused = crate::runs::bind::refuse_choice("minimax-h3/edit", "edit", kinds, &json!("head_swap"));
    assert!(refused.message.ends_with("edit: \"head_swap\" is not one of character_swap, motion_transfer, style_transfer, vfx_edit"), "{}", refused.message);
    assert!(super::timeline_edit::parse_edit_mode("head_swap").is_none() && super::timeline_edit::parse_edit_mode("vfx_edit").is_some());
}
