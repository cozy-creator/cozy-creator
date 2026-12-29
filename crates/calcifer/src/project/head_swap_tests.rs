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

fn said(run: &RunRow) -> String { run.warnings.iter().map(|warning| warning.message.as_str()).collect::<Vec<_>>().join("\n") }

#[test]
fn what_was_saved_with_the_head_swap_opens_and_nobody_is_given_another_unsaid() {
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

        // Without a rewriter the default is used, and that's said.
        let gone = |name: &str| format!("{name}'s Edit was Head swap, which MiniMax H3 no longer has.");
        for name in ["Plain", "Own"] {
            let (run, asked) = edits(&api, &project, name).await;
            assert!(asked.is_none() && payload(&run).get("edit").is_none(), "{name}: {asked:?}, {}", payload(&run));
            assert!(said(&run).contains(&format!("{} Nothing else was chosen, so Cozy used VFX edit.", gone(name))), "{name}: {}", said(&run));
            assert_eq!(said(&run).contains("Cozy ignored models.head_swap"), name == "Own", "{}", said(&run));
        }
        // With one it's Qwen4's to choose, also where a rewrite was made for a head swap or had chosen it.
        for name in ["Rewritten", "Chosen"] {
            let (run, asked) = edits(&api, &project, name).await;
            let asked = asked.unwrap_or_else(|| panic!("{name}: the rewrite for a head swap was sent"));
            let kinds = asked["inferable_params"].as_array().unwrap().iter().find(|one| one["name"] == "edit").unwrap()["choices"].clone();
            assert_eq!((kinds, asked.get("edit_mode")), (json!(["character_swap", "motion_transfer", "style_transfer", "vfx_edit"]), None), "{name}");
            assert_eq!(payload(&run)["edit"], "character_swap", "{name}");
            let says = said(&run).contains(&format!("{} The prompt rewriter chose Character swap.", gone(name)));
            assert_eq!(says, name == "Rewritten", "{name}, whose person never chose: {}", said(&run));
        }
        // A shot that's changed is made anew: as a default edit, and that's said.
        let mut plan = node(&api, &project, "Movie").await["video_timeline"].clone();
        plan["shots"][0]["prompt"] = json!("His face is <Performer>'s, in the rain.");
        let body = axum::body::Bytes::from(json!({"fields": {"video_timeline": plan}}).to_string());
        let _ = super::assets::patch(State(api.clone()), Path((project.id.clone(), "Movie".to_owned())), Ok(body)).await.map_err(|refused| refused.0).unwrap();
        let (run, _) = edits(&api, &project, "Movie").await;
        assert!(run.target.contains("minimax-h3/edit") && payload(&run).get("edit").is_none(), "{} {}", run.target, payload(&run));
        assert!(said(&run).contains(&gone("Movie")), "{}", said(&run));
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
