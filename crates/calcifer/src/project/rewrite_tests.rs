//! A box's prompt is what a person or an agent wrote. Its rewrite is the rewriter's: shown, never edited, and skipped when they say so (cl-1476).
use std::{collections::BTreeMap, sync::Arc, time::Duration};

use api::{calcifer::{On, Run, SubmitRun, project::JobState}, error::{Error, Kind}, machine as v1};
use axum::{body::Bytes, extract::{Path, Query, State}};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::{
    Project, apply, assets, db, draft_takes, folder, format::{self, Doc}, host::{Host, Member}, migrate_tests::build_test_api, nodes, plain_tests::{deep, first_run, priority, stage},
    vault::{locking_tests::{VAULT_TEST_SERIAL, open_test_vault}, start_tests::until}, vlm_routes,
};
use crate::{api::Api, store::{NewRun, RunFilter, RunJournal as _, RunRow, Task}};

const TOOL: &str = "minimax-h3/generate";
const WORDS: &str = "Medium shot, eye level. <Performer> turns to the camera on a rainy platform, then walks out of frame.\n\nRain on the roof. No music.";
const REWRITTEN: &str = "The rewriter's words.";

/// What a file says of the node `shot`, applied: what was said back of it.
async fn applied(api: &Arc<Api>, project: &Project, node: Value) -> Vec<String> {
    let body = Bytes::from(json!({"nodes": {"shot": node}}).to_string());
    let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(body)).await.unwrap().0;
    assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
    applied.notes.into_iter().map(|said| format!("{}: {}", said.path, said.message)).collect()
}

/// The node `shot` as `cozy get` gives it, without its takes.
async fn node(api: &Arc<Api>, project: &Project) -> Value {
    let asked = Query(serde_json::from_value(json!({"names": "shot"})).unwrap());
    let nodes = serde_json::to_value(nodes::read(State(api.clone()), Path(project.id.clone()), asked).await.unwrap().0).unwrap();
    let mut node = nodes["nodes"]["shot"].clone();
    node.as_object_mut().unwrap().retain(|key, _| !matches!(key.as_str(), "approved" | "takes"));
    node
}

/// A rewrite of the box `shot` as it is now, saved as a render and the page save one.
fn rewritten(project: &Project) { rewritten_from(project, |basis| basis) }

/// The same, saved as written from what `saved` makes of the box's basis.
fn rewritten_from(project: &Project, saved: impl Fn(String) -> String) {
    let (doc, lock) = (Doc::load(&project.folder).unwrap(), project.folder.lock().unwrap());
    let now = doc.stand(&lock)[doc.find("shot").unwrap()].basis.clone();
    let basis = now.clone().map(saved);
    let entry = format::EnhancedPrompt { prompt: Some(REWRITTEN.into()), active: true, basis, rewriter: Some("qwen4".into()), ..Default::default() };
    assert!(vlm_routes::persist_enhanced_prompt(&project.folder, "shot", TOOL, now.as_deref(), entry).unwrap());
}

/// `cozy run show --full` of an encrypted project's ended run that nothing else has open: it has the words the person typed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_of_a_project_no_one_has_open_shows_the_words_typed() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let home = tempfile::tempdir().unwrap();
    let api = build_test_api(home.path());
    let vault = open_test_vault(&api, home.path(), "film", "a passphrase");
    let id = {
        let store = api.projects.store(&api, &vault.id).await.unwrap();
        let (asked, id) = (json!({"asked": {"typed": {"prompt": WORDS}}}), api::ids::RunId::mint([9; 12]));
        store.submit("shot", "shot", NewRun {
            project: Some(vault.id.clone()), id: id.clone(), kind: api::calcifer::Kind::Call, target: TOOL.into(), hub: None, machine: None, pinned: false,
            spec: v1::RunSpec { payload: Some(v1::Json::parse(json!({"prompt": REWRITTEN}).to_string()).unwrap()), ..Default::default() }, out_dir: super::landing(&vault.root),
            warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![], batch: String::new(), job: Some(asked.to_string().into_bytes()), task: Task::None,
        }).unwrap();
        store.request_cancel(id.as_str()).unwrap();
        id
    };
    api.calcifer.release_run(&id);
    // Whatever looks at every open project, as the vault clock does, has it for a moment.
    until("closed", || api.projects.open_now(&vault.id).is_none()).await;

    let routes = super::routes(&api).with_state(api.clone());
    let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}/runs/{id}?detail=full", listen.local_addr().unwrap(), vault.id);
    tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
    let run: Value = reqwest::get(at).await.unwrap().json().await.unwrap();
    assert_eq!((&run["status"], &run["request"]["prompt"]["typed"]["prompt"]), (&json!("canceled"), &json!(WORDS)), "{run}");
}

/// Renders `shot` along the middle second of a film that was made in `own`, and waits for its rewriter's run: what that is sent for the clip.
async fn seen_by_the_rewriter(api: &Arc<Api>, project: &Project, own: &std::path::Path) -> std::path::PathBuf {
    let film = own.join("film.mp4");
    let made = std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=24:duration=3", "-pix_fmt", "yuv420p"]).arg(&film).status();
    assert!(made.unwrap().success());
    let bytes = std::fs::read(&film).unwrap();
    let hash = hex::encode(Sha256::digest(&bytes));
    let (sha, path) = (format!("sha256:{hash}"), format!("{}/{hash}.mp4", folder::FILES));
    std::fs::create_dir_all(project.folder.dir.join(folder::FILES)).unwrap();
    std::fs::write(project.folder.dir.join(&path), &bytes).unwrap();
    let turn = json!({"name": "Turn", "exact": true, "kind": "video"}).to_string();
    let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(turn))).await.unwrap();
    project.folder.update_lock(|lock| {
        lock.files.insert(sha.clone(), folder::File { sha256: sha.clone(), path, here: true, frames: 72, fps: 24.0, duration_ms: 3000, width: 64, height: 64, ..Default::default() });
        lock.asset_mut("Turn", "video").versions.push(folder::Version { number: 1, files: folder::Files::from([("video".into(), sha.clone())]), ..Default::default() });
    }).unwrap();
    applied(api, project, json!({"minimax-h3/edit": {"plate": "<Turn:12-36>", "prompt": "A man in a red coat takes the dancer's place.", "edit": "motion_transfer"}, "rewriter": "qwen4"})).await;
    super::render(api, &project.id, serde_json::from_value(json!({"names": ["shot"], "on": ["rental"]})).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
    let (target, payload) = tokio::time::timeout(Duration::from_secs(60), first_run(api, project)).await.expect("a run is recorded");
    assert!(target.contains("prompt-enhancer"), "{target}");
    let clip = payload["clip"].as_str().unwrap_or_else(|| panic!("no clip: {payload}"));
    assert_ne!(clip, sha, "the whole film");
    crate::runs::files::held_for(&project.folder.dir, &clip.parse().unwrap()).expect("the part is held with the project's uploads")
}

/// For motion transfer the rewriter looks at the clip (cr-804): of a trimmed one it's sent the part alone, and no more of the film.
#[test]
fn a_rewriter_sees_only_the_part_of_a_trimmed_clip() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let part = seen_by_the_rewriter(&api, &project, root.path()).await;
        assert_eq!(strassen_media::Mp4Reader::probe(&part).unwrap().frame_count, Some(24));
    });
}

/// Of an encrypted project, that part is nowhere outside of it.
#[test]
fn what_a_rewriter_sees_of_a_clip_stays_in_an_encrypted_project() {
    use super::vault::locking_tests::{clocks_off, make_api};
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let (temp, own) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let root = platform::durable::canonical(temp.path()).unwrap();
        let api = make_api(&root);
        let vault = open_test_vault(&api, &root, "film", "one");
        clocks_off(&vault.root);
        let project = api.projects.open(&api, &vault.root).unwrap();
        super::plain_tests::rental(&api, &root);
        let part = seen_by_the_rewriter(&api, &project, own.path()).await;
        let bytes = std::fs::read(&part).unwrap();
        assert!(part.starts_with(&project.folder.dir), "{}", part.display());
        let (mut dirs, mut outside) = (vec![root.clone()], vec![]);
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|entry| entry.path()) {
                if entry.is_dir() { dirs.push(entry); continue }
                let held = std::fs::read(&entry).unwrap_or_default();
                if !entry.starts_with(&project.folder.dir) && held.windows(bytes.len()).any(|part| part == bytes) { outside.push(entry) }
            }
        }
        assert!(outside.is_empty(), "{outside:?}");
        api.down().await.unwrap();
    });
}

/// A render of `shot` sends its prompt word for word, its mention bound, when its file or the render says to skip the rewrite, whatever
/// rewrite is saved. Else it sends the saved one, or asks the rewriter first, also when one is posted that doesn't say what it was written from.
/// Its run keeps the words as written, and whether they were to be rewritten.
#[test]
fn a_render_that_skips_the_rewrite_sends_the_words_as_written() {
    deep(async {
        let posted = json!({"enhanced": {TOOL: {"prompt": REWRITTEN}}});
        let cases = [
            ("off", None, false, json!({}), Some(WORDS)),
            ("off", None, true, json!({}), Some(WORDS)),
            ("qwen4", None, true, json!({"no_enhance": true}), Some(WORDS)),
            ("qwen4", None, true, json!({}), Some(REWRITTEN)),
            ("qwen4", None, false, json!({}), None),
            ("qwen4", Some(posted), false, json!({}), None),
        ];
        for (rewriter, posted, saved, mut ask, sends) in cases {
            let root = tempfile::tempdir().unwrap();
            let (api, project, sha) = stage(root.path()).await;
            let said = format!("{rewriter} {posted:?} {saved} {ask}");
            let chosen = if ask["no_enhance"] == true { "off" } else { rewriter };
            applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": rewriter})).await;
            if let Some(fields) = posted {
                let body = Bytes::from(json!({"fields": fields}).to_string());
                let _ = assets::patch(State(api.clone()), Path((project.id.clone(), "shot".to_owned())), Ok(body)).await.unwrap();
            }
            if saved {
                rewritten(&project);
            }
            ask.as_object_mut().unwrap().extend(json!({"names": ["shot"], "on": ["rental"]}).as_object().unwrap().clone());
            super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
            let ran = tokio::time::timeout(Duration::from_secs(60), first_run(&api, &project)).await;
            let (target, payload) = ran.unwrap_or_else(|_| panic!("no run was recorded: {said}"));
            assert_eq!(priority(&api, &project).await, api::machine::Priority::Normal, "a render, its rewrite too, pauses no other: {said}");
            if let Some(words) = sends {
                assert!(target.contains(TOOL), "{said}: {target}");
                assert_eq!(payload["prompt"]["text"], json!(words), "{said}");
                assert_eq!(payload["prompt"]["references"][0]["key"], json!("Performer"), "{said}: {payload}");
                assert_eq!(payload["prompt"]["references"][0]["file"], json!(sha), "{said}: {payload}");
                let run = api.projects.store(&api, &project.id).await.unwrap().run_by_number(1).unwrap().unwrap();
                let typed = if words == WORDS { json!({"rewriter": chosen}) } else { json!({"typed": {"prompt": WORDS}, "rewriter": chosen}) };
                assert_eq!(json!(api.calcifer.prompt(&run).unwrap().asked), typed, "{said}");
            } else {
                assert!(target.contains("prompt-enhancer/enhance"), "{said}: {target}");
                assert!(!payload.to_string().contains(REWRITTEN), "{said}: {payload}");
            }
            api.down().await.unwrap();
        }
    });
}

/// A rewrite is written for a length and for sound or none. One written for silence isn't sent once the sound is on: another is asked for (cr-675).
/// One that an earlier build saved doesn't say what it was written for, and still goes.
#[test]
fn a_rewrite_written_for_silence_isnt_sent_with_sound() {
    deep(async {
        for (sound, earlier, sent) in [(false, false, true), (true, false, false), (true, true, true)] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _) = stage(root.path()).await;
            applied(&api, &project, json!({TOOL: {"prompt": WORDS, "generate_audio": false}, "rewriter": "qwen4"})).await;
            rewritten_from(&project, |basis| if earlier { basis.split_once('+').unwrap().0.to_owned() } else { basis });
            applied(&api, &project, json!({"rev": node(&api, &project).await["rev"], TOOL: {"generate_audio": sound}})).await;
            let ask = serde_json::from_value(json!({"names": ["shot"], "on": ["rental"]})).unwrap();
            super::render(&api, &project.id, ask).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
            let said = format!("sound {sound}, saved by an earlier build {earlier}");
            let ran = tokio::time::timeout(Duration::from_secs(60), first_run(&api, &project)).await;
            let (target, payload) = ran.unwrap_or_else(|_| panic!("no run was recorded: {said}"));
            assert!(target.contains(if sent { TOOL } else { "prompt-enhancer/enhance" }), "{said}: {target}");
            assert_eq!(payload.to_string().contains(REWRITTEN), sent, "{said}: {payload}");
            api.down().await.unwrap();
        }
    });
}

/// Renders `shot`, joining what is going already (`cozy render`), with `more` said of it.
async fn asked(api: &Arc<Api>, project: &Project, more: Value) -> Result<api::calcifer::project::Asked, api::error::Error> {
    let mut ask = json!({"names": ["shot"], "on": ["rental"], "join": true});
    ask.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    super::render(api, &project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0)
}

/// Waits until everything asked was sent to a machine: only its runs are owed.
async fn all_sent(project: &Project) {
    let sent = async {
        loop {
            let walk = project.folder.walk_now().unwrap();
            if walk.walk.asks.iter().all(|ask| ask.takes.is_empty()) && !walk.pending.is_empty() && walk.pending.values().all(|pending| pending.run > 0) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(60), sent).await.expect("the takes were never sent");
}

/// Version `number` of the picture `name`, its file filled with `fill`.
fn landed(project: &Project, name: &str, number: u32, fill: &str) {
    let (sha, path) = (format!("sha256:{}", fill.repeat(64)), format!("files/{}.png", fill.repeat(64)));
    std::fs::write(project.folder.dir.join(&path), fill).unwrap();
    project.folder.update_lock(|lock| {
        lock.files.insert(sha.clone(), folder::File { sha256: sha.clone(), path, here: true, ..Default::default() });
        let files = folder::Files::from([("image".into(), sha)]);
        lock.asset_mut(name, "image").versions.push(folder::Version { number, id: format!("{name}-{number}"), files, ..Default::default() });
    }).unwrap();
}

/// Asked again while it renders, before and after it's sent, a render that joins is answered by the take that is what it asks for. Another seed,
/// an edited prompt and a newer version of what it reads are another take, as is one asked after a cancel. A rewriter nobody knows is refused,
/// not left to Settings.
#[test]
fn a_render_asked_again_joins_only_its_own_take() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let new = |answer: &api::calcifer::project::Asked, others: &[&str]| answer.added == 1 && answer.takes.len() == 1 && !others.contains(&answer.takes[0].as_str());
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
        let first = asked(&api, &project, json!({})).await.unwrap();
        assert_eq!((first.added, first.takes.len()), (1, 1));
        all_sent(&project).await;
        let again = asked(&api, &project, json!({})).await.unwrap();
        assert_eq!((again.added, &again.takes), (0, &first.takes));
        assert_eq!(again.said.last().unwrap().message, "shot is rendering: joined");
        let anywhere = asked(&api, &project, json!({"on": ["any"]})).await.unwrap();
        assert_eq!((anywhere.added, &anywhere.takes), (0, &first.takes));
        assert!(new(&asked(&api, &project, json!({"seeds": [7]})).await.unwrap(), &[&first.takes[0]]));
        let both = asked(&api, &project, json!({"n": 2})).await.unwrap();
        assert_eq!((both.added, both.takes.len(), &both.takes[0]), (1, 2, &first.takes[0]));

        // Another box's words are nothing to it. What it reads is.
        let body = Bytes::from(json!({"fields": {"text": "Closed"}}).to_string());
        let _ = assets::patch(State(api.clone()), Path((project.id.clone(), "Slogan".to_owned())), Ok(body)).await.unwrap();
        assert_eq!(asked(&api, &project, json!({"n": 2})).await.unwrap().added, 0);
        landed(&project, "Performer", 2, "b");
        let newer = asked(&api, &project, json!({})).await.unwrap();
        assert!(new(&newer, &[&both.takes[0], &both.takes[1]]));

        applied(&api, &project, json!({"rev": node(&api, &project).await["rev"], TOOL: {"prompt": "Another prompt."}})).await;
        let edited = asked(&api, &project, json!({})).await.unwrap();
        assert!(new(&edited, &[&both.takes[0], &both.takes[1], &newer.takes[0]]));
        all_sent(&project).await;
        super::stop_jobs(&api, &project, &|name, _| name == "shot", &|_| "canceled".into()).unwrap();
        assert!(new(&asked(&api, &project, json!({})).await.unwrap(), &[&edited.takes[0]]));

        let refused = asked(&api, &project, json!({"rewriter": "qwen/qwen3.5-9b"})).await.unwrap_err();
        assert!(refused.message.starts_with("rewriter is off, qwen4, native or null, not \"qwen/qwen3.5-9b\""), "{}", refused.message);
        assert!(asked(&api, &project, json!({"rewriter": "official"})).await.is_ok());
        assert!(asked(&api, &project, json!({"rewriter": "acme/my-enhancer/enhance"})).await.is_ok());
        api.down().await.unwrap();
    });
}

/// A picture approved by its hash is on the disk before its box names it: refused there, it isn't approved.
#[cfg(unix)]
#[test]
fn a_picture_approved_by_its_hash_is_on_the_disk() {
    use std::os::unix::fs::PermissionsExt as _;
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        landed(&project, "Performer", 2, "c");
        let (path, hash) = (format!("files/{}.png", "c".repeat(64)), "c".repeat(64));
        let at = project.folder.dir.join(&path);
        let approve = async || super::approve(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"name": "Performer", "version": hash}).to_string()))).await;
        project.folder.unsure().insert(path);
        std::fs::set_permissions(&at, std::fs::Permissions::from_mode(0o000)).unwrap();
        // Nothing is refused to root.
        if std::fs::File::open(&at).is_err() {
            let refused = approve().await.map(drop).unwrap_err().0;
            assert!(refused.message.contains("Permission denied"), "{refused:?}");
        }
        std::fs::set_permissions(&at, std::fs::Permissions::from_mode(0o444)).unwrap();
        assert_eq!(approve().await.map_err(|refused| refused.0).unwrap().number, 2);
        assert!(project.folder.unsure().is_empty());
        api.down().await.unwrap();
    });
}

/// A cancel saved as its render's walk ends finds nothing left to end, and the project renders on.
#[test]
fn a_cancel_saved_as_its_walk_ends_ends_nothing_else() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
        {
            let (lock, mut reading) = (project.folder.lock().unwrap(), super::AskedText::new(super::Doc::load(&project.folder).unwrap()));
            let mut walker = project.walker.lock().unwrap();
            let take = super::Named { key: "take".into(), asset: "shot".into(), approve: true, reads: Default::default() };
            let jobs = walker.graph.add("render", &mut super::Now { reading: &mut reading, lock: &lock }, &super::walker::Asked { takes: vec![take] });
            walker.graph.go(jobs[0]);
        }
        let ended = project.clone();
        project.folder.act(|| {
            project.folder.then(move |_| *ended.walker.lock().unwrap() = Default::default());
            super::stop_jobs(&api, &project, &|name, _| name == "shot", &|_| "canceled".into())
        }).unwrap();
        assert_eq!(asked(&api, &project, json!({})).await.unwrap().added, 1);
        all_sent(&project).await;
        api.down().await.unwrap();
    });
}

/// A take that is going is joined also while the board has no row of it, as when a picture of the walk from before it was asked is drawn last.
/// Else the same is rendered twice, and paid for twice.
#[test]
fn a_render_asked_again_joins_a_take_the_board_lacks() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
        let first = asked(&api, &project, json!({})).await.unwrap();
        all_sent(&project).await;
        // Ended, the board takes no row any more. The walk goes on, and would draw the take's again at any moment.
        project.jobs.end(0, Default::default());
        assert!(project.jobs.board().jobs.is_empty());
        let again = asked(&api, &project, json!({})).await.unwrap();
        assert_eq!((again.added, &again.takes), (0, &first.takes));
        let how = super::Terms { receipt: true, ..Default::default() };
        let action = serde_json::from_value(json!({"names": ["shot"], "on": ["rental"]})).unwrap();
        let bound = super::render_scoped(&api, &project.id, action, how).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        assert_eq!((bound.added, &bound.takes), (0, &first.takes));
        api.down().await.unwrap();
    });
}

/// A take goes on as its box is renamed, or a rename of it undone, and lands in it by the name it has then.
#[test]
fn a_take_goes_on_as_its_box_is_renamed() {
    deep(async {
        for undone in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _) = stage(root.path()).await;
            let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let at = format!("http://{}/v1/projects/{}", listen.local_addr().unwrap(), project.id);
            let routes = super::routes(&api).with_state(api.clone());
            let server = tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
            let post = async |path: &str, body: Value| {
                let said = reqwest::Client::new().post(format!("{at}/{path}")).json(&body).send().await.unwrap();
                assert!(said.status().is_success(), "{path}: {}", said.text().await.unwrap());
            };
            let rename = json!({"from": "shot", "to": "lead"});
            applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
            let (was, is) = if undone { ("lead", "shot") } else { ("shot", "lead") };
            if undone {
                post("rename", rename.clone()).await;
            }
            let take = asked(&api, &project, json!({"names": [was]})).await.unwrap().takes.remove(0);
            all_sent(&project).await;
            match undone {
                true => post("history/undo", json!({})).await,
                false => post("rename", rename).await,
            }
            // The walk has had its turn since, once it sent another.
            asked(&api, &project, json!({"names": [is], "seeds": [7]})).await.unwrap();
            all_sent(&project).await;
            let pending = project.folder.walk_now().unwrap().pending[&take].clone();
            let run = api.projects.store(&api, &project.id).await.unwrap().run_by_number(pending.run).unwrap().unwrap();
            assert_eq!((pending.asset.as_str(), run.cancel_requested), (is, false), "undone: {undone}");
            super::Walk::new(&api, &project).land(&take, &super::Run { result: Some(json!({})), output: vec![landing(root.path(), &take)], ..super::audit_tests::sample_run(super::RunStatus::Completed, None) }).unwrap();
            assert_eq!(project.folder.lock().unwrap().asset(is).unwrap().versions[0].id, take);
            server.abort();
            api.down().await.unwrap();
        }
    });
}

/// What the run of `take` made: a picture.
fn landing(root: &std::path::Path, take: &str) -> api::calcifer::OutputItem {
    let path = root.join(take);
    std::fs::write(&path, take).unwrap();
    let output = json!({"id": "42/image", "name": "image", "index": 0, "rev": 1, "length": take.len(), "media_type": "image/png", "status": "completed"});
    api::calcifer::OutputItem { path: Some(path), ..serde_json::from_value(output).unwrap() }
}

/// A walk that stops with an error, as on a full disk, leaves the takes it had begun. Asked again, a render joins its take, or is refused as
/// the box is busy with it, and the take is made: before, it was joined and nobody made it.
#[test]
fn what_a_stopped_walk_owes_goes_on_as_its_box_is_asked_again() {
    deep(async {
        for edited in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _) = stage(root.path()).await;
            let picture = Bytes::from(json!({"nodes": {"Frame": {"flux.3-klein/image": {"prompt": "A platform."}, "rewriter": "off"}}}).to_string());
            let _ = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(picture)).await.unwrap();
            applied(&api, &project, json!({TOOL: {"prompt": WORDS}})).await;
            let first = asked(&api, &project, json!({})).await.unwrap();
            let _ = first_run(&api, &project).await;
            // While the shot's prompt is rewritten, the walk can't write that another render is over.
            let other = rusqlite::Connection::open(project.folder.db()).unwrap();
            other.busy_timeout(Duration::from_secs(5)).unwrap();
            let asks = |record: &str| format!("json_array_length({record}, '$.walk.asks')");
            other.execute_batch(&format!("CREATE TRIGGER full BEFORE INSERT ON walk BEGIN SELECT RAISE(ABORT, 'full') WHERE {} < (SELECT {} FROM walk); END", asks("NEW.record"), asks("record"))).unwrap();
            asked(&api, &project, json!({"names": ["Frame"]})).await.unwrap();
            let _ = super::cancel(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"names": ["Frame"]}).to_string()))).await.unwrap();
            let stops = async { while *project.walking.lock().unwrap() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(60), stops).await.expect("the walk goes on");
            assert!(project.jobs.board().ended.is_some_and(|ended| ended.error.is_some()));
            other.execute_batch("DROP TRIGGER full").unwrap();

            if edited {
                applied(&api, &project, json!({"rev": node(&api, &project).await["rev"], TOOL: {"prompt": "An empty platform."}})).await;
                let how = super::Terms { receipt: true, ..Default::default() };
                let action = serde_json::from_value(json!({"names": ["shot"], "on": ["rental"]})).unwrap();
                assert_eq!(super::render_scoped(&api, &project.id, action, how).await.err().unwrap().0.code, "render_action_busy");
            } else {
                let again = asked(&api, &project, json!({})).await.unwrap();
                assert_eq!((again.added, &again.takes), (0, &first.takes));
            }
            sent_rewritten(&api, &project, &first.takes[0]).await;
            api.down().await.unwrap();
        }
    });
}

/// A stop of Calcifer while a take waits for its rewrite never sends the take as it was written: the next Calcifer sends it rewritten.
#[test]
fn a_take_outlives_a_stop_while_its_prompt_is_rewritten() {
    let root = tempfile::tempdir().unwrap();
    let (first, next) = (root.path().to_owned(), root.path().to_owned());
    deep(async move {
        let (api, project, _) = stage(&first).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "qwen4"})).await;
        asked(&api, &project, json!({})).await.unwrap();
        assert!(first_run(&api, &project).await.0.contains("prompt-enhancer"));
        api.down().await.unwrap();
        let sent = async {
            while !project.folder.walk_now().unwrap().pending.values().any(|pending| pending.run > 0) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        assert!(tokio::time::timeout(Duration::from_secs(5), sent).await.is_err(), "sent as it was written");
    });
    deep(async move {
        let api = build_test_api(&next);
        super::resume(&api);
        let project = api.projects.open(&api, &next.join("project")).unwrap();
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let sent = async {
            loop {
                let (runs, ..) = store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap();
                for run in runs {
                    if run.target.contains(TOOL) {
                        return serde_json::from_str::<Value>(run.spec.payload.as_ref().unwrap().get()).unwrap();
                    }
                    if run.status.is_none() && store.mark_sent(run.id.as_str(), "rental").unwrap() {
                        let running = v1::RunState { id: run.id.to_string(), number: run.number, state: "running".into(), ..Default::default() };
                        store.accept(run.id.as_str(), "rental", &running).unwrap();
                        api.calcifer.ended_here(&run.id, Ok(json!({"prompt": REWRITTEN})));
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let payload = tokio::time::timeout(Duration::from_secs(60), sent).await.expect("the take is lost");
        assert_eq!(payload["prompt"]["text"], json!(REWRITTEN));
        api.down().await.unwrap();
    });
}

/// The rewrite a render saves in its box doesn't make the same render another one.
#[test]
fn a_render_asked_again_joins_after_its_rewrite_is_saved() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}})).await;
        let first = asked(&api, &project, json!({})).await.unwrap();
        let _ = first_run(&api, &project).await;
        rewritten(&project);
        let again = asked(&api, &project, json!({})).await.unwrap();
        assert_eq!((first.added, again.added, &again.takes), (1, 0, &first.takes));
        api.down().await.unwrap();
    });
}

/// A shot asked together with the picture it reads is to read the new picture: the same shot going alone isn't that. The same two asked again are.
#[test]
fn a_render_with_what_it_reads_joins_only_one_asked_so() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let picture = Bytes::from(json!({"nodes": {"Frame": {"flux.3-klein/image": {"prompt": "A platform."}, "rewriter": "off"}}}).to_string());
        let picture = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(picture)).await.unwrap().0;
        assert!(picture.errors.is_empty(), "{picture:?}");
        landed(&project, "Frame", 1, "c");
        applied(&api, &project, json!({TOOL: {"prompt": "<Frame> comes alive."}, "rewriter": "off"})).await;
        let alone = asked(&api, &project, json!({})).await.unwrap();
        all_sent(&project).await;
        let both = asked(&api, &project, json!({"names": ["Frame", "shot"]})).await.unwrap();
        assert_eq!((both.added, both.takes.contains(&alone.takes[0])), (2, false));
        let again = asked(&api, &project, json!({"names": ["Frame", "shot"]})).await.unwrap();
        assert_eq!((again.added, again.takes.iter().all(|take| both.takes.contains(take))), (0, true));
        // Another picture now, so the shot going reads another than the one asked for.
        let _ = assets::patch(State(api.clone()), Path((project.id.clone(), "Frame".to_owned())), Ok(Bytes::from(json!({"fields": {"flux.3-klein/image": {"prompt": "An empty platform."}}}).to_string()))).await.unwrap();
        let edited = asked(&api, &project, json!({"names": ["Frame", "shot"]})).await.unwrap();
        assert_eq!((edited.added, edited.takes.iter().any(|take| both.takes.contains(take))), (2, false));
        api.down().await.unwrap();
    });
}

/// A shot asked with a picture that is rendering already joins that picture and waits for it. A picture told to stop isn't joined.
#[test]
fn a_render_waits_for_the_take_it_joined_of_what_it_reads() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let picture = Bytes::from(json!({"nodes": {"Frame": {"flux.3-klein/image": {"prompt": "A platform."}, "rewriter": "off"}}}).to_string());
        let picture = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(picture)).await.unwrap().0;
        assert!(picture.errors.is_empty(), "{picture:?}");
        landed(&project, "Frame", 1, "c");
        applied(&api, &project, json!({TOOL: {"prompt": "<Frame> comes alive."}, "rewriter": "off"})).await;
        let frame = asked(&api, &project, json!({"names": ["Frame"]})).await.unwrap();
        all_sent(&project).await;
        let both = asked(&api, &project, json!({"names": ["Frame", "shot"]})).await.unwrap();
        assert_eq!((both.added, both.takes.contains(&frame.takes[0])), (1, true));
        let shot = both.board.jobs.iter().find(|job| job.asset == "shot").unwrap();
        assert_eq!((shot.state, &shot.needs), (api::calcifer::project::JobState::Waiting, &vec!["Frame".to_owned()]));
        let again = asked(&api, &project, json!({"names": ["Frame", "shot"]})).await.unwrap();
        assert_eq!((again.added, again.takes.len()), (0, 2));

        let run = project.folder.walk_now().unwrap().pending[&frame.takes[0]].run;
        let store = api.calcifer.project_store(&project.id).unwrap();
        let row = store.run_by_number(run).unwrap().unwrap();
        assert!(store.mark_sent(row.id.as_str(), row.machine.as_deref().unwrap()).unwrap());
        store.request_cancel(row.id.as_str()).unwrap();
        assert!(store.run_by_number(run).unwrap().unwrap().cancel_requested);
        assert!(!asked(&api, &project, json!({"names": ["Frame"]})).await.unwrap().takes.contains(&frame.takes[0]));
        api.down().await.unwrap();
    });
}

/// `rewriter: off` is in the file both ways, and its box starts no rewrite as its prompt is typed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_says_which_box_skips_the_rewrite() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = stage(root.path()).await;
    let typed = async || {
        let body = Bytes::from(json!({"speculative": true}).to_string());
        vlm_routes::enhance_asset(State(api.clone()), Path((project.id.clone(), "shot".to_owned())), Ok(body)).await.unwrap().0
    };
    applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
    assert_eq!(node(&api, &project).await["rewriter"], json!("off"));
    assert!(node(&api, &project).await[TOOL].get("rewriter").is_none());
    assert_eq!(typed().await, json!({"status": "off"}));
    assert!(node(&api, &project).await.get("enhanced").is_none());

    // A copy of what it holds changes nothing, and null leaves it to Settings again.
    assert_eq!(applied(&api, &project, node(&api, &project).await).await, [""; 0]);
    applied(&api, &project, json!({"rev": node(&api, &project).await["rev"], "rewriter": null})).await;
    assert!(node(&api, &project).await.get("rewriter").is_none());
    // YAML 1.1 reads `off` as false.
    applied(&api, &project, json!({"rev": node(&api, &project).await["rev"], "rewriter": false})).await;
    assert_eq!(node(&api, &project).await["rewriter"], json!("off"));

    // A word that skips nothing is refused, and the box is as it was.
    for word in ["no", "skip", "disabled", "acme/rewriter"] {
        let body = Bytes::from(json!({"nodes": {"shot": {"rev": node(&api, &project).await["rev"], "rewriter": word}}}).to_string());
        let said = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(body)).await.unwrap().0.errors;
        assert_eq!((said.len(), said[0].path.as_str()), (1, "shot.rewriter"), "{said:?}");
        assert_eq!(said[0].message, format!("rewriter is off, qwen4, native or null, not \"{word}\": off sends the prompt as you wrote it"));
        assert_eq!(node(&api, &project).await["rewriter"], json!("off"));
    }
    api.down().await.unwrap();
}

/// A node says which rewrite a render would send: none of a box that skips it, nor one written from another prompt. A copy of the file
/// from either side of that change says nothing new.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_says_whether_a_rewrite_is_in_use() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = stage(root.path()).await;
    applied(&api, &project, json!({TOOL: {"prompt": WORDS}})).await;
    rewritten(&project);
    let used = node(&api, &project).await;
    assert_eq!(used["enhanced"][TOOL]["active"], json!(true));
    for (change, active) in [(json!({"rewriter": "off"}), false), (json!({"rewriter": null}), true), (json!({TOOL: {"prompt": "Another prompt."}}), false)] {
        let mut file = json!({"rev": node(&api, &project).await["rev"], "enhanced": used["enhanced"]});
        file.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
        assert_eq!(applied(&api, &project, file).await, [""; 0], "{change}");
        let now = node(&api, &project).await;
        assert_eq!((&now["enhanced"][TOOL]["prompt"], &now["enhanced"][TOOL]["active"]), (&json!(REWRITTEN), &json!(active)), "{change}");
        assert_eq!(applied(&api, &project, now).await, [""; 0], "{change}");
    }
    api.down().await.unwrap();
}

/// A file can't change a rewrite, and is told where its own words go. The rest of it applies.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_leaves_a_rewrite_as_it_stands() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = stage(root.path()).await;
    let told = ["shot.enhanced: the rewritten prompt is read-only: left as it stands. To send words of your own, put them in the prompt and set `rewriter: off`"];
    let mine = json!({TOOL: {"prompt": "My own words.", "active": true}});
    assert_eq!(applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "enhanced": mine})).await, told);
    assert!(node(&api, &project).await.get("enhanced").is_none());

    let before = node(&api, &project).await;
    rewritten(&project);
    let now = node(&api, &project).await;
    assert_eq!(now["enhanced"][TOOL]["prompt"], json!(REWRITTEN));
    // Read before it was written, and read since.
    for same in [&before, &now] {
        assert_eq!(applied(&api, &project, same.clone()).await, [""; 0]);
    }
    for (enhanced, description) in [(mine, "Mine"), (Value::Null, "None")] {
        let mut file = node(&api, &project).await;
        file["enhanced"] = enhanced;
        file["description"] = json!(description);
        assert_eq!(applied(&api, &project, file).await, told);
        assert_eq!(node(&api, &project).await["enhanced"], now["enhanced"]);
        assert_eq!(node(&api, &project).await["description"], json!(description));
    }
    api.down().await.unwrap();
}

/// A project an earlier build kept a rewrite edited by hand in: it opens, and those words go as any rewrite's do, replaced by the next.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_with_a_rewrite_edited_by_hand_opens() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = stage(root.path()).await;
    applied(&api, &project, json!({TOOL: {"prompt": WORDS}})).await;
    rewritten(&project);
    let mut edited = node(&api, &project).await["enhanced"].clone();
    edited[TOOL]["prompt"] = json!("Edited by hand.");
    edited[TOOL]["manual"] = json!(true);
    project.folder.edit(|written| written.set("shot", &Map::from_iter([("enhanced".to_owned(), edited.clone())])).map(drop)).unwrap();
    assert_eq!(project.folder.written().unwrap().get("shot").unwrap().get("enhanced").unwrap()[TOOL]["manual"], json!(true));
    let dir = project.folder.dir.clone();
    drop(project);
    api.down().await.unwrap();

    let api = build_test_api(&root.path().join("again"));
    let project = api.projects.open(&api, &dir).unwrap();
    let held = node(&api, &project).await["enhanced"][TOOL].clone();
    assert_eq!((&held["prompt"], held.get("manual")), (&json!("Edited by hand."), None));
    rewritten(&project);
    assert_eq!(node(&api, &project).await["enhanced"][TOOL]["prompt"], json!(REWRITTEN));
    api.down().await.unwrap();
}

/// Two pictures are going, and a shot is asked with the older one: it reads that one, whichever lands first.
#[test]
fn a_shot_reads_the_picture_it_joined() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let picture = Bytes::from(json!({"nodes": {"Frame": {"flux.3-klein/image": {"prompt": "A platform."}, "rewriter": "off"}}}).to_string());
        let picture = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(picture)).await.unwrap().0;
        assert!(picture.errors.is_empty(), "{picture:?}");
        landed(&project, "Frame", 1, "c");
        applied(&api, &project, json!({TOOL: {"prompt": "<Frame> comes alive."}, "rewriter": "off"})).await;
        let mut pictures = vec![];
        for seed in [1, 2] {
            pictures.extend(asked(&api, &project, json!({"names": ["Frame"], "seeds": [seed]})).await.unwrap().takes);
            all_sent(&project).await;
        }
        let both = asked(&api, &project, json!({"names": ["Frame", "shot"], "seeds": [1]})).await.unwrap();
        assert_eq!((both.added, both.takes.contains(&pictures[0])), (1, true));

        let pending = project.folder.walk_now().unwrap().pending;
        let walk = super::Walk::new(&api, &project);
        for take in [&pictures[1], &pictures[0]] {
            walk.land(take, &super::Run { result: Some(json!({})), output: vec![landing(root.path(), take)], ..super::audit_tests::sample_run(super::RunStatus::Completed, None) }).unwrap();
        }
        let walk = project.folder.walk_now().unwrap().walk;
        let shot = walk.asks.iter().find(|ask| ask.takes.iter().any(|take| take.asset == "shot")).unwrap();
        let doc = Doc::asked(&project.folder, &project.folder.asked(shot).unwrap()).unwrap();
        let read = doc.stand(&project.folder.lock().unwrap())[doc.find("Frame").unwrap()].version();
        assert_eq!(read, Some(pending[&pictures[0]].version.number));
        api.down().await.unwrap();
    });
}

/// A shot is asked with a frame another render owes, then the frame is moved: the shot reads the frame it was asked with, though the
/// moved one is made last. FFmpeg is a script that writes the time it is asked for.
#[cfg(unix)]
#[test]
fn a_shot_reads_the_frame_it_joined() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let tools = platform::tools::ffmpeg_dir(&api.machines.hubs.home().tools());
        std::fs::create_dir_all(&tools).unwrap();
        for name in ["ffmpeg", "ffprobe"] {
            use std::os::unix::fs::PermissionsExt as _;
            let script = r#"#!/bin/sh
case "$*" in
*-encoders*) echo ' V libx264 x'; echo 'ffmpeg version 9.0.2' >&2 ;;
*) for o; do [ "$p" = -ss ] && at=$o; p=$o; done; printf 'the frame at %s' "$at" > "$o" ;;
esac
"#;
            std::fs::write(tools.join(name), script).unwrap();
            std::fs::set_permissions(tools.join(name), std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let nodes = json!({"nodes": {"Clip": {TOOL: {"prompt": "A train leaves."}, "rewriter": "off"}}});
        apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap();
        let frame = json!({"name": "Frame", "exact": true, "tool": "cozy/frame", "fields": {"video": "<Clip>", "at": 1.0}});
        assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(frame.to_string()))).await.unwrap();
        applied(&api, &project, json!({TOOL: {"prompt": "<Frame> comes alive."}, "rewriter": "off"})).await;
        asked(&api, &project, json!({"names": ["Clip", "Frame"]})).await.unwrap();
        let sent = async {
            while !project.folder.walk_now().unwrap().pending.values().any(|clip| clip.run > 0) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(60), sent).await.expect("the clip was never sent");
        let shot = asked(&api, &project, json!({"names": ["Clip", "Frame", "shot"]})).await.unwrap();
        assert_eq!(shot.added, 1);
        let moved = Bytes::from(json!({"fields": {"at": 2.0}}).to_string());
        assets::patch(State(api.clone()), Path((project.id.clone(), "Frame".to_owned())), Ok(moved)).await.unwrap();
        asked(&api, &project, json!({"names": ["Clip", "Frame"]})).await.unwrap();

        let walk = super::Walk::new(&api, &project);
        let (take, clip) = project.folder.walk_now().unwrap().pending.into_iter().next().unwrap();
        let (sha, path) = (format!("sha256:{}", "f".repeat(64)), format!("files/{}.mp4", "f".repeat(64)));
        std::fs::write(project.folder.dir.join(&path), "a clip").unwrap();
        project.folder.update_lock(|lock| {
            lock.files.insert(sha.clone(), folder::File { sha256: sha.clone(), path, here: true, ..Default::default() });
            let files = folder::Files::from([("video".into(), sha.clone())]);
            lock.asset_mut("Clip", "video").versions.push(folder::Version { number: 1, id: take.clone(), files, ..Default::default() });
        }).unwrap();
        walk.select_read(&clip.ask, clip.job_of(&take), "Clip", 1, &sha).unwrap();
        let asks = project.folder.walk_now().unwrap().walk.asks;
        let frames: Vec<_> = asks.iter().filter(|ask| ask.takes.iter().any(|take| take.asset == "Frame")).collect();
        assert_eq!(frames.len(), 2);
        for ask in frames {
            let (doc, lock) = (Doc::asked(&project.folder, &project.folder.asked(ask).unwrap()).unwrap(), project.folder.lock().unwrap());
            walk.tool(ask, &doc, &doc.stand(&lock), &lock, doc.find("Frame").unwrap()).await.unwrap();
        }

        let shot = project.folder.walk_now().unwrap().walk.asks.into_iter().find(|ask| ask.takes.iter().any(|take| take.asset == "shot")).unwrap();
        let (doc, lock) = (Doc::asked(&project.folder, &project.folder.asked(&shot).unwrap()).unwrap(), project.folder.lock().unwrap());
        let read = &doc.stand(&lock)[doc.find("Frame").unwrap()];
        let file = lock.files.get(folder::main_of(read.files.as_ref().unwrap()).unwrap()).unwrap();
        assert!(std::fs::read_to_string(project.folder.dir.join(&file.path)).unwrap().starts_with("the frame at 0.9"));
        api.down().await.unwrap();
    });
}

/// The picture a shot reads has nothing yet, and is described anew: the shot going was asked with the old description.
#[test]
fn a_shot_of_a_picture_described_anew_is_another() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let picture = Bytes::from(json!({"nodes": {"Frame": {"flux.3-klein/image": {"prompt": "A platform."}, "rewriter": "off", "description": "a red train"}}}).to_string());
        let picture = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(picture)).await.unwrap().0;
        assert!(picture.errors.is_empty(), "{picture:?}");
        applied(&api, &project, json!({TOOL: {"prompt": "<Frame> comes alive."}, "rewriter": "off"})).await;
        let both = json!({"names": ["Frame", "shot"]});
        let first = asked(&api, &project, both.clone()).await.unwrap();
        assert_eq!((first.added, asked(&api, &project, both.clone()).await.unwrap().added), (2, 0));
        project.folder.edit(|written| {
            let at = written.find("Frame").unwrap();
            written.boxes[at].set("description", json!("a blue boat"));
            Ok(())
        }).unwrap();
        let again = asked(&api, &project, both).await.unwrap();
        let shot = again.board.jobs.iter().filter(|job| job.asset == "shot").count();
        assert_eq!((again.added, shot), (1, 2), "{again:?}");
        api.down().await.unwrap();
    });
}

/// Waits for what becomes of `take`: what was sent, or nothing when it isn't needed or was canceled.
async fn decided(project: &Project, take: &str) -> Option<folder::Pending> {
    let decided = async {
        loop {
            let walk = project.folder.walk_now().unwrap();
            let owed = walk.walk.asks.iter().flat_map(|ask| &ask.takes).any(|owed| owed.key == take);
            let pending = walk.pending.get(take).cloned();
            if !owed && pending.as_ref().is_none_or(|pending| pending.run > 0) {
                return pending;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(60), decided).await.expect("the take was neither sent nor dropped")
}

async fn sent(project: &Project, take: &str) -> folder::Pending {
    decided(project, take).await.expect("the take wasn't sent")
}

/// The rewrite `run` ends on its machine with `end`.
pub(super) fn rewrite_ends(api: &Arc<Api>, store: &super::ProjectStore, run: &RunRow, end: Result<Value, Error>) {
    store.place(run.id.as_str(), "rental").unwrap();
    store.mark_sent(run.id.as_str(), "rental").unwrap();
    let running = v1::RunState { id: run.id.to_string(), number: run.number, state: "running".into(), ..Default::default() };
    store.accept(run.id.as_str(), "rental", &running).unwrap();
    api.calcifer.ended_here(&run.id, end);
}

/// Ends each rewrite that is asked for until `take` is sent.
async fn sent_rewritten(api: &Arc<Api>, project: &Project, take: &str) -> folder::Pending {
    let store = api.projects.store(api, &project.id).await.unwrap();
    let mut ended = std::collections::HashSet::new();
    let made = async {
        while !project.folder.walk_now().unwrap().pending.get(take).is_some_and(|pending| pending.run > 0) {
            let (runs, ..) = store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap();
            for run in runs.into_iter().filter(|run| run.status.is_none() && run.target.contains("prompt-enhancer")) {
                if ended.insert(run.number) {
                    rewrite_ends(api, &store, &run, Ok(json!({"prompt": REWRITTEN})));
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(60), made).await.expect("nobody makes the take");
    sent(project, take).await
}

/// Its run ends on its machine, and that reaches its box: the run's number.
async fn ends(api: &Arc<Api>, project: &Project, take: &str, outcome: v1::Outcome) -> u64 {
    let store = api.projects.store(api, &project.id).await.unwrap();
    let run = store.run_by_number(sent(project, take).await.run).unwrap().unwrap();
    let (id, machine) = (run.id.as_str(), run.machine.as_deref().unwrap());
    assert!(store.mark_sent(id, machine).unwrap());
    store.accept(id, machine, &v1::RunState { id: id.to_owned(), number: run.number, state: "running".into(), ..Default::default() }).unwrap();
    api.calcifer.publish(&run.id, store.settle(id, &outcome, 1).unwrap());
    let ended = async {
        while project.folder.walk_now().unwrap().pending.contains_key(take) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(60), ended).await.expect("the ended run is still going");
    run.number
}

async fn fails(api: &Arc<Api>, project: &Project, take: &str) -> u64 {
    ends(api, project, take, v1::Outcome { status: "failed".into(), ..Default::default() }).await
}

async fn lands(api: &Arc<Api>, project: &Project, take: &str) {
    let digest = format!("sha256:{}", hex::encode(Sha256::digest(take)));
    let video = v1::Product { output: "video".into(), rev: 1, length: 42, digest, media_type: "video/mp4".into(), ..Default::default() };
    ends(api, project, take, v1::Outcome { status: "succeeded".into(), outputs: vec![video], ..Default::default() }).await;
}

/// Takes are numbered in the order asked, whichever is sent and lands first. A canceled one's number is no other's, also in a later render
/// (cl-1573).
#[test]
fn takes_are_numbered_in_the_order_asked() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "qwen4"})).await;
        // Two wait for a rewrite nobody makes. The third skips it.
        let waiting = asked(&api, &project, json!({"seeds": [101, 102]})).await.unwrap().takes;
        let ahead = asked(&api, &project, json!({"seeds": [103], "no_enhance": true})).await.unwrap().takes.remove(0);
        let pending = sent(&project, &ahead).await;
        assert_eq!((pending.version.number, pending.version.seed), (3, Some(103)));
        let read = Query(super::Read { assets: true });
        let read = super::state(State(api.clone()), Path(project.id.clone()), read).await.unwrap().0;
        let row = read.assets.iter().find(|row| row.name == "shot").unwrap();
        let mut said: Vec<_> = row.takes.iter().map(|take| (take.id.as_str(), take.number)).collect();
        said.sort_by_key(|(_, number)| *number);
        assert_eq!((said, row.last_number), (vec![(waiting[0].as_str(), Some(1)), (waiting[1].as_str(), Some(2)), (ahead.as_str(), Some(3))], 3));

        lands(&api, &project, &ahead).await;
        super::stop_jobs(&api, &project, &|name, _| name == "shot", &|_| "canceled".into()).unwrap();
        for take in &waiting {
            assert!(decided(&project, take).await.is_none());
        }
        let next = asked(&api, &project, json!({"seeds": [104], "no_enhance": true})).await.unwrap().takes.remove(0);
        sent(&project, &next).await;
        lands(&api, &project, &next).await;
        let lock = project.folder.lock().unwrap();
        let listed: Vec<_> = lock.asset("shot").unwrap().versions.iter().map(|version| (version.number, version.seed)).collect();
        assert_eq!(listed, [(3, Some(103)), (4, Some(104))]);
        api.down().await.unwrap();
    });
}

/// The boxes `shot`, which waits for its rewrite, and `plain`, which takes none, rendered at once.
async fn two_boxes(api: &Arc<Api>, project: &Project) {
    let nodes = json!({"shot": {TOOL: {"prompt": WORDS}, "rewriter": "qwen4"}, "plain": {TOOL: {"prompt": WORDS}, "rewriter": "off"}});
    let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"nodes": nodes}).to_string()))).await.unwrap().0;
    assert!(applied.errors.is_empty(), "{applied:?}");
    asked(api, project, json!({"names": ["shot", "plain"]})).await.unwrap();
}

/// Of two boxes rendered at once, the one that takes no rewrite is sent while the other still waits for its, and says so (cl-1714). That one goes
/// with the new words once they're made, with those typed if they can't be, and not at all if it's stopped.
#[test]
fn a_take_that_is_ready_waits_for_no_rewrite() {
    deep(async {
        for (end, words) in [
            (Some(Ok(json!({"prompt": REWRITTEN}))), Some(REWRITTEN)),
            (Some(Err(Error::new(Kind::Conflict, "refused", "It can't be rewritten."))), Some(WORDS)),
            (None, None),
        ] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _) = stage(root.path()).await;
            two_boxes(&api, &project).await;
            until("sent", || project.folder.walk_now().unwrap().pending.values().any(|pending| pending.asset == "plain" && pending.run > 0)).await;
            let says = || super::queue(&project, &project.folder.walk_now().unwrap()).into_iter().map(|item| (item.name, item.rewriting)).collect::<BTreeMap<_, _>>();
            until("said", || says() == BTreeMap::from([("plain".into(), false), ("shot".into(), true)])).await;

            let store = api.projects.store(&api, &project.id).await.unwrap();
            let rewrite = || store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.into_iter().find(|run| run.target.contains("prompt-enhancer"));
            until("asked for", || rewrite().is_some()).await;
            let walk = project.folder.walk_now().unwrap();
            let waits = walk.walk.asks.iter().flat_map(|ask| &ask.takes).find(|take| take.asset == "shot").unwrap();
            match end {
                Some(end) => rewrite_ends(&api, &store, &rewrite().unwrap(), end),
                None => {
                    // Its walk hears of the stop once this is saved, and lets go of the take after that (cl-1767).
                    let said = project.folder.act(|| {
                        super::cancelled(&api, &project, &["shot".into()], &[], &|_| "canceled".into()).map_err(|refusal| refusal.0)?;
                        let rows: Vec<_> = project.jobs.board().jobs.into_iter().filter(|job| job.asset == "shot").map(|job| job.state).collect();
                        Ok((rows, says().contains_key("shot")))
                    }).unwrap();
                    assert_eq!(said, (vec![JobState::Canceled], false));
                }
            }
            let went = decided(&project, &waits.key).await.map(|pending| store.run_by_number(pending.run).unwrap().unwrap());
            let sent = went.map(|run| serde_json::from_str::<Value>(run.spec.payload.as_ref().unwrap().get()).unwrap()["prompt"]["text"].clone());
            assert_eq!(sent, words.map(|words| json!(words)));
            until("ended", || rewrite().unwrap().status.is_some()).await;
            assert!(says().values().all(|rewriting| !rewriting));
            api.down().await.unwrap();
        }
    });
}

/// A rewrite that can't be in line yet, as its machine moves to another Cozy first, holds up no take that's ready.
#[test]
fn a_rewrite_whose_machine_is_updated_first_holds_up_no_take() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        api.machines.record_test_frame("rental", v1::StatusFrame { node: v1::NodeStatus { version: api::version().into(), ..Default::default() }, ..Default::default() });
        api.calcifer.maintenance_store().submit(&format!("{}rental", crate::rc::BOOT_MOVE), "", NewRun {
            project: None, id: api::ids::RunId::mint([7; 12]), kind: api::calcifer::Kind::Update, target: String::new(), hub: None, machine: Some("rental".into()), pinned: true,
            spec: v1::RunSpec::default(), out_dir: std::path::PathBuf::new(), warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![], batch: String::new(), job: None, task: Task::None,
        }).unwrap();
        two_boxes(&api, &project).await;
        until("sent", || project.folder.walk_now().unwrap().pending.values().any(|pending| pending.asset == "plain" && pending.run > 0)).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        assert!(store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.iter().all(|run| !run.target.contains("prompt-enhancer")));
        api.down().await.unwrap();
    });
}

/// Runs that go to a machine at once go together. Those that wait for their rewrites hold up none that's ready: they go together after it, without one
/// that's stopped meanwhile.
#[test]
fn rewritten_takes_go_together() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let on = On::Machine("rental".into());
        let run = SubmitRun {
            project: Some(project.id.clone()), on: on.clone(), hub: String::new(), kind: api::calcifer::Kind::Call, target: TOOL.into(), spec: v1::RunSpec::default(), inputs: vec![],
            held: vec![], out: None, warnings: vec![], agreed: None, stays: vec![], placed: false, prompt: Default::default(), goes: None,
        };
        let together = Host::for_project(&api, &project.id).together(&project, on);
        let [first, second, third, fourth, stopped] = [(); 5].map(|()| together.member());
        for waits in [&third, &fourth, &stopped] {
            waits.awaits_rewrite();
        }
        let send = |member: Member, key: &'static str| { let run = run.clone(); async move { member.submit(key, run).await.unwrap() } };
        let (first, _) = tokio::join!(send(first, "first"), send(second, "second"));
        let (third, ..) = tokio::join!(send(third, "third"), send(fourth, "fourth"), async { drop(stopped) });
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let with = |run: &Run| store.batched(run.id.as_str()).unwrap().into_iter().map(|run| run.number).collect::<Vec<_>>();
        assert_eq!((with(&first), with(&third)), (vec![1, 2], vec![3, 4]));
        // One that was sent already is asked after by itself, and one whose record can't be read says so itself.
        for (number, change) in [(2, "state = 'sent'"), (4, "job = x'00'")] {
            store.journal_write(|tx| Ok(drop(tx.execute(&format!("UPDATE runs SET {change} WHERE number = {number}"), [])?))).unwrap();
        }
        assert_eq!((with(&first), with(&third)), (vec![1], vec![3]));
        api.down().await.unwrap();
    });
}

/// A box with a seed of its own renders with that one after a render with another, while that one goes and once it's made. What it has made
/// isn't made again.
#[test]
fn a_box_renders_with_its_own_seed_after_another() {
    deep(async {
        for landed in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _) = stage(root.path()).await;
            applied(&api, &project, json!({TOOL: {"prompt": WORDS, "seed": 5}, "rewriter": "off"})).await;
            let other = asked(&api, &project, json!({"seeds": [101]})).await.unwrap().takes.remove(0);
            sent(&project, &other).await;
            if landed {
                lands(&api, &project, &other).await;
            }
            let own = asked(&api, &project, json!({})).await.unwrap().takes.remove(0);
            let run = sent(&project, &own).await.run;
            let run = api.projects.store(&api, &project.id).await.unwrap().run_by_number(run).unwrap().unwrap();
            let payload: Value = serde_json::from_str(run.spec.payload.as_ref().unwrap().get()).unwrap();
            assert_eq!(payload["seed"], json!(5), "landed: {landed}");
            if !landed {
                lands(&api, &project, &other).await;
            }
            lands(&api, &project, &own).await;
            for made in [json!({}), json!({"seeds": [5]}), json!({"seeds": [101]})] {
                for take in asked(&api, &project, made.clone()).await.unwrap().takes {
                    assert!(decided(&project, &take).await.is_none(), "{made}");
                }
            }
            let lock = project.folder.lock().unwrap();
            let shot = lock.asset("shot").unwrap();
            assert_eq!((shot.versions.len(), shot.last_number()), (2, 2), "what isn't needed takes no number");
            // Asked together with one it already has, whichever comes first, a take keeps its number, and the next one gets another.
            let mut numbers = std::collections::BTreeSet::new();
            for (one, other) in [(5, 102), (103, 5), (104, 5)] {
                let (one, other) = tokio::join!(asked(&api, &project, json!({"seeds": [one]})), asked(&api, &project, json!({"seeds": [other]})));
                for take in one.unwrap().takes.iter().chain(&other.unwrap().takes) {
                    numbers.extend(decided(&project, take).await.map(|sent| sent.version.number));
                }
            }
            assert!(numbers.len() == 3 && numbers.iter().all(|number| *number > 2), "{numbers:?}");
            api.down().await.unwrap();
        }
    });
}

/// A take with a set seed isn't made twice, but asked for once its file is gone it's made again (cl-1862). One a machine keeps isn't gone.
#[test]
fn a_take_whose_file_is_gone_is_made_again_when_asked() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS, "seed": 5}, "rewriter": "off"})).await;
        let first = asked(&api, &project, json!({})).await.unwrap().takes.remove(0);
        sent(&project, &first).await;
        lands(&api, &project, &first).await;
        let kept = |machine: &str| {
            project.folder.update_lock(|lock| {
                let sha256 = lock.asset("shot").unwrap().version(1).unwrap().main().unwrap().clone();
                lock.files.get_mut(&sha256).unwrap().machine = machine.into();
            }).unwrap();
        };
        kept("studio");
        for take in asked(&api, &project, json!({})).await.unwrap().takes {
            assert!(decided(&project, &take).await.is_none(), "a machine has it");
        }
        kept("");
        let again = asked(&api, &project, json!({})).await.unwrap().takes.remove(0);
        assert_eq!(sent(&project, &again).await.version.number, 2);
        api.down().await.unwrap();
    });
}

/// What a box is told whose picture's file is gone helps: a take it names by number, or an approved one, isn't replaced by a newer one.
#[test]
fn what_brings_a_gone_file_back_goes_by_the_take_thats_read() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
        let first = asked(&api, &project, json!({})).await.unwrap().takes.remove(0);
        sent(&project, &first).await;
        lands(&api, &project, &first).await;
        let kept = |machine: &str| {
            project.folder.update_lock(|lock| {
                let sha256 = lock.asset("shot").unwrap().version(1).unwrap().main().unwrap().clone();
                lock.files.get_mut(&sha256).unwrap().machine = machine.into();
            }).unwrap();
        };
        let helps = async |name: &str, words: &str| {
            let body = json!({"nodes": {name: {TOOL: {"prompt": words}, "rewriter": "off"}}}).to_string();
            let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(body))).await.unwrap().0;
            assert!(applied.errors.is_empty(), "{applied:?}");
            asked(&api, &project, json!({"names": [name]})).await.unwrap();
            let failed = || project.folder.lock().unwrap().asset(name).and_then(|held| held.failed.clone());
            until("refused", || failed().is_some()).await;
            let error = failed().unwrap().error;
            assert_eq!(error.code, "file_missing", "{error:?}");
            error.remedy.clone().unwrap()
        };
        kept("");
        let newest = helps("newest", "<shot> comes alive.").await;
        assert!(newest.starts_with("Render shot again, take shot out of newest"), "{newest}");
        let numbered = helps("numbered", "<shot.1> comes alive.").await;
        assert!(numbered.starts_with("Render shot again and use the new one in numbered, take shot.1 out"), "{numbered}");
        kept("studio");
        let pin = Bytes::from(json!({"name": "shot", "version": "1"}).to_string());
        super::approve(State(api.clone()), Path(project.id.clone()), Ok(pin)).await.map_err(|refused| refused.0).unwrap();
        kept("");
        let approved = helps("approved", "<shot> comes alive.").await;
        assert!(approved.starts_with("Render shot again and approve the new one"), "{approved}");
        api.down().await.unwrap();
    });
}

/// Which machines a render may go to can't be read at its turn: it ends, and its box says that and what helps. It neither waits without a word
/// nor goes somewhere else (cl-1833).
#[test]
fn a_render_whose_machines_cant_be_read_says_so() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        project.folder.set_machines(&["rental".into()]).unwrap();
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
        let first = asked(&api, &project, json!({})).await.unwrap().takes.remove(0);
        sent(&project, &first).await;
        let body = json!({"nodes": {"after": {TOOL: {"prompt": "<shot> comes alive."}, "rewriter": "off"}}}).to_string();
        assert!(apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(body))).await.unwrap().0.errors.is_empty());
        asked(&api, &project, json!({"names": ["after"], "on": []})).await.unwrap();
        let set = |value: &str| {
            let db = rusqlite::Connection::open(project.folder.dir.join(db::DB)).unwrap();
            assert_eq!(db.execute("UPDATE meta SET value = ?1 WHERE key = 'machines'", [value]).unwrap(), 1);
        };
        set("rental");
        lands(&api, &project, &first).await;
        let failed = || project.folder.lock().unwrap().asset("after").and_then(|held| held.failed.clone());
        until("said", || failed().is_some()).await;
        let error = failed().unwrap().error;
        assert_eq!(error.code, "project_machines", "{error:?}");
        assert!(error.remedy.is_some(), "{error:?}");
        assert!(project.folder.walk_now().unwrap().walk.asks.iter().all(|ask| ask.takes.is_empty()));
        api.down().await.unwrap();
    });
}

/// An older take that's lost is told as itself, not as one of its box that still waits. One whose version is listed isn't lost (cl-1833).
#[test]
fn each_take_of_a_box_is_told_as_itself() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "qwen4"})).await;
        // Two wait for a rewrite nobody makes.
        let waiting = asked(&api, &project, json!({"seeds": [101, 102]})).await.unwrap().takes;
        let states = || project.jobs.board().jobs.into_iter().map(|job| (job.id, job.state)).collect::<BTreeMap<_, _>>();
        until("waiting", || waiting.iter().all(|take| states().contains_key(take))).await;
        let sent_without_a_run = |listed: bool| {
            let key = super::new_key();
            let version = folder::Version { id: key.clone(), number: if listed { 7 } else { 8 }, ..Default::default() };
            let pending = json!({"job": key, "ask": "gone", "asset": "shot", "version": version, "target": folder::Target::default(), "run": 42});
            project.folder.update_lock(|lock| {
                if listed { lock.asset_mut("shot", "video").list(version.clone()); }
                lock.pending.insert(key.clone(), serde_json::from_value(pending.clone()).unwrap());
            }).unwrap();
            project.asked.notify_one();
            key
        };
        let gone = |key: &str| !project.folder.walk_now().unwrap().pending.contains_key(key);
        let failed = || project.folder.lock().unwrap().asset("shot").unwrap().failed.clone().map(|failed| failed.error.code.clone());
        let made = sent_without_a_run(true);
        until("made", || gone(&made)).await;
        assert_eq!((failed(), states().get(&made)), (None, None), "its version says what became of it");
        let lost = sent_without_a_run(false);
        until("lost", || gone(&lost)).await;
        until("said", || states().get(&lost) == Some(&JobState::Failed)).await;
        assert_eq!(failed().as_deref(), Some("render_lost"));
        let states = states();
        assert!(waiting.iter().all(|take| states.get(take) == Some(&JobState::Waiting)), "{states:?}");
        api.down().await.unwrap();
    });
}

/// A take that another computer's version took the number of meanwhile lands with the next one, and its row on the board is still its own.
#[test]
fn a_take_that_lands_with_another_number_ends_as_itself() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
        let take = asked(&api, &project, json!({})).await.unwrap().takes.remove(0);
        let number = sent(&project, &take).await.version.number;
        project.folder.update_lock(|lock| {
            lock.asset_mut("shot", "video").list(folder::Version { id: super::new_key(), number, ..Default::default() });
        }).unwrap();
        lands(&api, &project, &take).await;
        let ended = || project.jobs.board().jobs.into_iter().filter(|job| job.state == JobState::Done).collect::<Vec<_>>();
        until("told", || !ended().is_empty()).await;
        assert_eq!(ended().into_iter().map(|job| (job.id, job.number)).collect::<Vec<_>>(), [(take, Some(number + 1))]);
        api.down().await.unwrap();
    });
}

/// A failed take asked again has its own seed, though another of its box failed after it, and no other take gets that one. `cozy render`
/// joins the one with the seed it would go on with.
#[test]
fn a_take_asked_again_has_its_own_seed() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        project.folder.set_machines(&["rental".into()]).unwrap();
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
        let mut runs = vec![];
        for take in asked(&api, &project, json!({"seeds": [101, 102]})).await.unwrap().takes {
            runs.push(fails(&api, &project, &take).await);
        }
        for run in runs.into_iter().rev() {
            let (id, key) = (Path((project.id.clone(), run.to_string())), crate::api::IdempotencyKey(format!("again {run}")));
            let _ = super::retry(State(api.clone()), id, key).await.map_err(|refusal| refusal.0).unwrap();
            assert_eq!(asked(&api, &project, json!({"on": []})).await.unwrap().added, 0, "run {run}");
        }
        for _ in 0..2 {
            asked(&api, &project, json!({"join": false})).await.unwrap();
        }
        all_sent(&project).await;
        let walk = project.folder.walk_now().unwrap();
        let seeds: std::collections::BTreeSet<_> = walk.pending.values().filter_map(|pending| pending.version.seed).collect();
        assert!(walk.pending.len() == 4 && seeds.len() == 4 && seeds.contains(&101) && seeds.contains(&102), "{seeds:?}");
        api.down().await.unwrap();
    });
}

/// `cozy render` of a box with a seed of its own joins a retry of that seed, and of no other.
#[test]
fn a_box_with_its_own_seed_joins_only_a_retry_of_that_one() {
    deep(async {
        for (seed, added) in [(101, 1), (5, 0)] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _) = stage(root.path()).await;
            project.folder.set_machines(&["rental".into()]).unwrap();
            applied(&api, &project, json!({TOOL: {"prompt": WORDS, "seed": 5}, "rewriter": "off"})).await;
            let take = asked(&api, &project, json!({"seeds": [seed]})).await.unwrap().takes.remove(0);
            let run = fails(&api, &project, &take).await;
            let (id, key) = (Path((project.id.clone(), run.to_string())), crate::api::IdempotencyKey("again".into()));
            let _ = super::retry(State(api.clone()), id, key).await.map_err(|refusal| refusal.0).unwrap();
            assert_eq!(asked(&api, &project, json!({"on": []})).await.unwrap().added, added, "a retry with seed {seed}");
            api.down().await.unwrap();
        }
    });
}

/// An older build numbered a take as it was sent, in its walk alone. What it left on its way or queued has a number no other take gets.
#[test]
fn takes_an_older_build_left_have_numbers_of_their_own() {
    let (root, dir, queued, going) = deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "qwen4"})).await;
        let queued = asked(&api, &project, json!({"seeds": [101]})).await.unwrap().takes.remove(0);
        assert!(first_run(&api, &project).await.0.contains("prompt-enhancer"));
        let going = asked(&api, &project, json!({"seeds": [102], "no_enhance": true})).await.unwrap().takes.remove(0);
        sent(&project, &going).await;
        project.folder.update_lock(|lock| lock.asset_mut("shot", "video").numbered = 0).unwrap();
        (root, project.folder.dir.clone(), queued, going)
    });
    deep(async move {
        let written = db::open(&dir.join(db::DB)).unwrap();
        let text: String = written.query_row("SELECT record FROM walk WHERE id = 1", [], |row| row.get(0)).unwrap();
        let mut record: Value = serde_json::from_str(&text).unwrap();
        let unnumbered = |take: &mut Value| assert!(take.as_object_mut().unwrap().remove("number").is_some());
        unnumbered(&mut record["pending"][&going]["take"]);
        record["pending"][&going]["version"]["number"] = json!(1);
        record["walk"]["asks"].as_array_mut().unwrap().iter_mut().filter_map(|ask| ask.get_mut("takes")?.as_array_mut()).flatten().for_each(unnumbered);
        record["walk"]["numbered"] = json!({"shot": 1});
        assert_eq!(written.execute("UPDATE walk SET record = ?1 WHERE id = 1", [record.to_string()]).unwrap(), 1);
        drop(written);

        let api = build_test_api(root.path());
        let project = api.projects.open(&api, &dir).unwrap();
        let next = asked(&api, &project, json!({"seeds": [103], "no_enhance": true})).await.unwrap().takes.remove(0);
        let numbers = [sent(&project, &going).await, sent_rewritten(&api, &project, &queued).await, sent(&project, &next).await].map(|sent| sent.version.number);
        assert_eq!(numbers, [1, 3, 2]);
        fails(&api, &project, &queued).await;
        let lock = project.folder.lock().unwrap();
        let listed: Vec<_> = lock.asset("shot").unwrap().versions.iter().map(|version| (version.number, version.seed, version.is_failed())).collect();
        assert_eq!(listed, [(3, Some(101), true)]);
        api.down().await.unwrap();
    });
}

/// Owner decision (2026-12-25 / `cl-1629`): `cozy/auto` routes on the verbatim original prompt
/// and then enhances for the concrete routed tool by default (`qwen4`), respects `rewriter: off`,
/// and `official` mode falls back cleanly to `qwen4` when a model has no declared native rewriter.
#[test]
fn auto_node_enhances_after_routing_and_official_falls_back_to_qwen4() {
    deep(async {
        let wait_for_run = |api: Arc<Api>, project: Arc<Project>, seen_count: usize| async move {
            let store = api.projects.store(&api, &project.id).await.unwrap();
            loop {
                let (mut runs, ..) = store.runs(&RunFilter { limit: 16, ..Default::default() }).unwrap();
                runs.sort_by_key(|r| r.number);
                if runs.len() > seen_count {
                    return runs.into_iter().nth(seen_count).unwrap();
                }
                if let Some(error) = project.jobs.board().ended.and_then(|ended| ended.error) {
                    panic!("render ended early: {}", error.message);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let settle = |api: &Arc<Api>, store: &super::ProjectStore, run: &crate::store::RunRow, result: Value| {
            store.place(run.id.as_str(), "rental").unwrap();
            store.mark_sent(run.id.as_str(), "rental").unwrap();
            let running = v1::RunState { id: run.id.to_string(), number: run.number, state: "running".into(), ..Default::default() };
            store.accept(run.id.as_str(), "rental", &running).unwrap();
            api.calcifer.ended_here(&run.id, Ok(result));
        };

        // 1. `cozy/auto` default (`qwen4`): routes verbatim prompt -> enhances for concrete routed
        //    `qwen-image-2/image` -> submits `qwen-image-2/image` with the enhanced prompt.
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let auto_prompt = "Portrait of <Performer> standing in moody neon rain.";
        applied(&api, &project, json!({"cozy/auto": {"prompt": auto_prompt}})).await;
        let _ = asked(&api, &project, json!({})).await.unwrap();

        let store = api.projects.store(&api, &project.id).await.unwrap();
        let router_run = tokio::time::timeout(Duration::from_secs(60), wait_for_run(api.clone(), project.clone(), 0))
            .await
            .expect("cozy/auto must submit router run");
        assert!(router_run.target.contains("qwen4/ask"), "expected router qwen4/ask, got {}", router_run.target);
        let router_payload: Value = serde_json::from_str(router_run.spec.payload.as_ref().unwrap().get()).unwrap();
        assert!(
            router_payload["prompt"]
                .as_str()
                .unwrap_or_default()
                .contains("ORIGINAL PROMPT:\nPortrait of Image 1 standing in moody neon rain."),
            "router must see verbatim original prompt (with canonicalized media label): {router_payload}"
        );
        settle(
            &api,
            &store,
            &router_run,
            json!({
                "texts": [r#"{"tool":"qwen-image-2/image","params":{"aspect_ratio":"1:1"},"rationale":"Best image edit model."}"#],
                "finish_reason": "stop"
            }),
        );

        let enhance_run = tokio::time::timeout(Duration::from_secs(60), wait_for_run(api.clone(), project.clone(), 1))
            .await
            .expect("cozy/auto must enhance prompt for routed concrete tool by default");
        assert!(
            enhance_run.target.contains("prompt-enhancer/enhance"),
            "expected prompt-enhancer/enhance after auto routing, got {}",
            enhance_run.target
        );
        let enhance_payload: Value = serde_json::from_str(enhance_run.spec.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!(enhance_payload["mode"], json!("qwen4"));
        assert_eq!(enhance_payload["target_model"], json!("qwen-image-2/image"));
        let enhanced_text = "Medium portrait of the person from <image1> standing in moody neon-lit rain with wet street reflections.";
        settle(
            &api,
            &store,
            &enhance_run,
            json!({
                "prompt": enhanced_text,
                "rewriter": "qwen4",
                "rewriter_label": "Qwen-4",
                "checkpoint": "openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1"
            }),
        );

        let model_run = tokio::time::timeout(Duration::from_secs(60), wait_for_run(api.clone(), project.clone(), 2))
            .await
            .expect("routed concrete model run must be submitted after enhancement");
        assert!(
            model_run.target.contains("qwen-image-2/image"),
            "expected qwen-image-2/image, got {}",
            model_run.target
        );
        let model_payload: Value = serde_json::from_str(model_run.spec.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!(model_payload["prompt"]["text"], json!(enhanced_text));

        // What was kept uses a name that nothing goes by any more: that isn't sent here either, and nothing is refused.
        project.folder.edit(|written| {
            let held = written.get_mut("shot")?;
            let mut kept = held.get("enhanced").unwrap().clone();
            for rewrite in kept.as_object_mut().unwrap().values_mut() {
                rewrite["prompt"] = json!("Portrait of <Nobody> in the rain.");
                rewrite["selected_references"] = json!(["Nobody"]);
            }
            held.set("enhanced", kept);
            Ok(())
        }).unwrap();
        let _ = asked(&api, &project, json!({"join": false})).await.unwrap();
        let next = |seen| tokio::time::timeout(Duration::from_secs(60), wait_for_run(api.clone(), project.clone(), seen));
        let mut run = next(3).await.expect("the second render asks for something");
        if run.target.contains("qwen4/ask") {
            settle(&api, &store, &run, json!({"texts": [r#"{"tool":"qwen-image-2/image","params":{"aspect_ratio":"1:1"},"rationale":"Best image edit model."}"#], "finish_reason": "stop"}));
            run = next(4).await.expect("it goes on");
        }
        // The rewriter's answer for these words is still held, so nobody is asked again.
        let sends: Value = serde_json::from_str(run.spec.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!((run.target.contains("qwen-image-2/image"), &sends["prompt"]["text"]), (true, &json!(enhanced_text)));
        api.down().await.unwrap();

        // 2. `official` mode on a pipeline without a declared native rewriter (`minimax-h3/generate`)
        //    must fall back cleanly to `qwen4` rather than skipping to raw prompt.
        let root2 = tempfile::tempdir().unwrap();
        let (api2, project2, _) = stage(root2.path()).await;
        applied(&api2, &project2, json!({TOOL: {"prompt": WORDS}, "rewriter": "official"})).await;
        let _ = asked(&api2, &project2, json!({})).await.unwrap();
        let (target2, payload2) = tokio::time::timeout(Duration::from_secs(60), first_run(&api2, &project2))
            .await
            .expect("official fallback must invoke prompt-enhancer/enhance");
        assert!(
            target2.contains("prompt-enhancer/enhance"),
            "official mode without native rewriter must fall back to prompt-enhancer/enhance, got {target2}"
        );
        assert_eq!(payload2["mode"], json!("qwen4"));
        assert_eq!(payload2["target_model"], json!(TOOL));
        api2.down().await.unwrap();
    });
}

/// Two boxes that mention each other: only one of them can read the other, but both send it, so a rewrite of either holds and is made once.
#[test]
fn a_rewrite_holds_where_boxes_mention_each_other() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "qwen4"})).await;
        let body = json!({"tool": "qwen-image-2/image", "fields": {"prompt": "The singer of <shot>."}});
        let _ = assets::patch(State(api.clone()), Path((project.id.clone(), "Performer".into())), Ok(Bytes::from(body.to_string()))).await.unwrap();
        let doc = Doc::load(&project.folder).unwrap();
        let chosen = |name: &str, chose: &str| doc.mentions_chosen(doc.find(name).unwrap(), &format::EnhancedPrompt { selected_references: vec![chose.into()], ..Default::default() });
        assert_eq!([chosen("shot", "Performer"), chosen("Performer", "shot"), chosen("shot", "Slogan")], [true, true, false]);
        let reads = |name: &str| doc.assets[doc.find(name).unwrap()].reads.len();
        assert_eq!(reads("shot") + reads("Performer"), 1, "one of the two closes the cycle");

        let store = api.projects.store(&api, &project.id).await.unwrap();
        let rewrites = || store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.into_iter().filter(|run| run.target.contains("prompt-enhancer")).collect::<Vec<_>>();
        let first = asked(&api, &project, json!({"seeds": [1], "join": false})).await.unwrap().takes.remove(0);
        until("asked for", || !rewrites().is_empty()).await;
        rewrite_ends(&api, &store, &rewrites()[0], Ok(json!({"prompt": "Slow push in on <Performer> under the station roof.", "references": ["Performer"], "params": {}})));
        sent(&project, &first).await;
        let second = asked(&api, &project, json!({"seeds": [2], "join": false})).await.unwrap().takes.remove(0);
        sent(&project, &second).await;
        assert_eq!(rewrites().len(), 1);
        api.down().await.unwrap();
    });
}

/// An expansion holds settings beside its words: each goes out while its person hasn't set it, and theirs goes before it. A take keeps all it was asked with.
#[test]
fn an_expansion_holds_settings_and_a_take_keeps_its_request() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "qwen4"})).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let rewrites = || store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.into_iter().filter(|run| run.target.contains("prompt-enhancer")).collect::<Vec<_>>();
        let asks = async |seed: u64| asked(&api, &project, json!({"seeds": [seed], "join": false})).await.unwrap().takes.remove(0);
        let payload = async |take: &str| {
            let run = store.run_by_number(sent(&project, take).await.run).unwrap().unwrap();
            serde_json::from_str::<Map<String, Value>>(run.spec.payload.as_ref().unwrap().get()).unwrap()
        };
        let first = asks(1).await;
        until("asked for", || !rewrites().is_empty()).await;
        rewrite_ends(&api, &store, &rewrites()[0], Ok(json!({"prompt": "Slow push in on <Performer> under the station roof.", "references": ["Performer"], "params": {}})));
        assert_ne!(payload(&first).await.get("turbo"), Some(&json!(false)));
        let writes = |change: &dyn Fn(&mut super::written::Boxed)| project.folder.edit(|written| { change(written.get_mut("shot")?); Ok(()) }).unwrap();
        writes(&|held| {
            let mut kept = held.get("enhanced").unwrap().clone();
            kept.as_object_mut().unwrap().values_mut().for_each(|kept| kept["inferred_params"] = json!({"turbo": false}));
            held.set("enhanced", kept);
        });
        let second = asks(2).await;
        let sent_with = payload(&second).await;
        assert_eq!((&sent_with["turbo"], &sent_with["seed"]), (&json!(false), &json!(2)));
        lands(&api, &project, &second).await;
        let kept = project.folder.lock().unwrap().asset("shot").unwrap().versions.iter().find(|version| version.id == second).unwrap().clone();
        assert_eq!(kept.request.as_ref(), Some(&sent_with));
        let whole = Query(serde_json::from_value(json!({"names": format!("shot.{}", kept.number), "full": true})).unwrap());
        let read = serde_json::to_value(nodes::read(State(api.clone()), Path(project.id.clone()), whole).await.unwrap().0).unwrap();
        assert!(read.to_string().contains(&format!("\"request\":{}", json!(sent_with))), "{read}");
        assert_eq!(kept.inferred_params, BTreeMap::from([("turbo".to_owned(), json!(false))]));
        // The words are the same, so the rewriter isn't asked again.
        writes(&|held| held.set("turbo", json!(true)));
        let third = asks(3).await;
        assert_eq!((&payload(&third).await["turbo"], rewrites().len()), (&json!(true), 1));
        api.down().await.unwrap();
    });
}

/// What take `number` of the shot says its model read, `full` or not.
async fn prompt_read(api: &Arc<Api>, project: &Project, number: u32, full: bool) -> Value {
    let asked = Query(serde_json::from_value(json!({"names": format!("shot.{number}"), "full": full})).unwrap());
    let read = nodes::read(State(api.clone()), Path(project.id.clone()), asked).await.unwrap().0;
    serde_json::to_value(read).unwrap()["nodes"]["shot"]["takes"][0]["prompt_read"].clone()
}

/// `take`'s run ends with `result`: its number in the box.
async fn lands_with(api: &Arc<Api>, project: &Project, take: &str, result: &Value) -> u32 {
    let digest = format!("sha256:{}", hex::encode(Sha256::digest(take)));
    let video = v1::Product { output: "video".into(), rev: 1, length: 42, digest, media_type: "video/mp4".into(), ..Default::default() };
    let said = v1::Json::parse(&result.to_string()).unwrap();
    ends(api, project, take, v1::Outcome { status: "succeeded".into(), result: Some(said), outputs: vec![video], ..Default::default() }).await;
    project.folder.lock().unwrap().asset("shot").unwrap().by_id(take).unwrap().number
}

/// A model says in its run's result what it read, and the take read in full has it, also where that's what was sent. A project opened on another computer brings its
/// runs with it. Where it isn't known there is none: for a shot made in several goes, a model that doesn't say, and a run that isn't here, as after a sync.
#[test]
fn a_take_says_what_its_model_read() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": "A lit street."}, "rewriter": "off"})).await;
        const SECTIONS: &str = "integrated_multimodal_description: A lit street.\n\nnon_diegetic_music: N/A";
        let mut first = None;
        for (result, known) in [(json!({"prompt": SECTIONS}), Some(SECTIONS)), (json!({"prompt": "A lit street."}), Some("A lit street.")), (json!({"prompt": SECTIONS, "shot": {}}), None), (json!({"prompt": ""}), None), (json!({}), None)] {
            let take = asked(&api, &project, json!({"join": false})).await.unwrap().takes.remove(0);
            let number = lands_with(&api, &project, &take, &result).await;
            assert_eq!(prompt_read(&api, &project, number, true).await, json!(known), "{result}");
            assert_eq!(prompt_read(&api, &project, number, false).await, Value::Null, "only in full");
            first.get_or_insert(number);
        }
        let dir = project.folder.dir.clone();
        api.down().await.unwrap();
        drop((api, project));
        let other = super::copied_tests::computer(&root.path().join("another"));
        let there = other.projects.open(&other, &dir).unwrap();
        assert_eq!(prompt_read(&other, &there, first.unwrap(), true).await, json!(SECTIONS), "the project's folder has its runs");
        other.down().await.unwrap();
        drop((other, there));
        // A sync brings the takes and not the runs.
        let records = rusqlite::Connection::open(dir.join("project.db")).unwrap();
        records.execute_batch("PRAGMA foreign_keys = OFF; DELETE FROM outputs; DELETE FROM runs").unwrap();
        drop(records);
        let synced = super::copied_tests::computer(&root.path().join("third"));
        let there = synced.projects.open(&synced, &dir).unwrap();
        assert!(there.folder.lock().unwrap().asset("shot").unwrap().versions.iter().all(|version| version.request.is_some()));
        assert_eq!(prompt_read(&synced, &there, first.unwrap(), true).await, Value::Null, "its run isn't here");
        synced.down().await.unwrap();
    });
}

/// A chat's answer keeps no request: each is sent the whole conversation, which its turns hold already.
#[test]
fn a_chats_answers_dont_keep_the_conversation_again() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let made = json!({"name": "chat", "exact": true, "kind": "text", "tool": super::chat_tests::TOOL, "fields": {}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let store = api.projects.store(&api, &project.id).await.unwrap();
        for (question, after) in [("Which lamp is it?", None), ("And at noon?", Some("<chat.1>"))] {
            let mut ask = json!({"names": ["chat"], "on": ["rental"], "question": question, "join": false});
            if let Some(take) = after { ask["pickup"] = json!({"take": take, "out_frame": 0}); }
            let take = super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await.map_err(|refused| refused.0).unwrap().takes.remove(0);
            let pending = sent(&project, &take).await;
            let run = store.run_by_number(pending.run).unwrap().unwrap();
            assert!(run.spec.payload.unwrap().get().contains("Which lamp is it?"), "{question}");
            assert!(pending.version.turn.is_some() && pending.version.request.is_none(), "{question}: {:?}", pending.version.request);
            let result = v1::Json::parse(r#"{"text": "The old one."}"#).unwrap();
            ends(&api, &project, &take, v1::Outcome { status: "succeeded".into(), result: Some(result), ..Default::default() }).await;
        }
        let lock = project.folder.lock().unwrap();
        let answers = &lock.asset("chat").unwrap().versions;
        assert!(answers.len() == 2 && answers.iter().all(|answer| answer.turn.is_some() && answer.request.is_none()), "{answers:?}");
        api.down().await.unwrap();
    });
}

/// Of what a take of an encrypted project was asked with, and of what its model read, nothing is written outside it: not while it's on its way, and not once it's there.
#[test]
fn an_encrypted_projects_request_stays_in_it() {
    deep(async {
        const WORD: &str = "zinnia-lamplighter";
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let vault = open_test_vault(&api, root.path(), "film", "a passphrase");
        let project = api.projects.open(&api, &vault.root).unwrap();
        super::plain_tests::rental(&api, root.path());
        applied(&api, &project, json!({TOOL: {"prompt": format!("A {WORD} crosses the square")}, "rewriter": "off"})).await;
        let take = asked(&api, &project, json!({"join": false})).await.unwrap().takes.remove(0);
        let has = |file: &std::path::PathBuf| std::fs::read(file).unwrap_or_default().windows(WORD.len()).any(|part| part == WORD.as_bytes());
        let kept_in_it = |when: &str| {
            let (within, outside): (Vec<_>, Vec<_>) = super::director_loop_tests::snapshot_tree_files(root.path()).into_iter().filter(has)
                .partition(|file| file.starts_with(&project.folder.dir));
            assert!(!within.is_empty() && outside.is_empty(), "{when}: {within:?} {outside:?}");
        };
        let pending = sent(&project, &take).await;
        assert!(json!(pending.version.request).to_string().contains(WORD));
        kept_in_it("on its way");
        // What its model says it read is the project's too.
        let read = format!("summary: a {WORD} on a square");
        let number = lands_with(&api, &project, &take, &json!({"prompt": read})).await;
        assert_eq!(prompt_read(&api, &project, number, true).await, json!(read));
        assert_eq!(project.folder.lock().unwrap().asset("shot").unwrap().by_id(&take).unwrap().request, pending.version.request);
        kept_in_it("there");
        api.down().await.unwrap();
    });
}

/// A box that a rewrite mentions is called something else: the next render still sends its picture, by the name that its words have for it.
#[test]
fn a_rename_leaves_a_rewrite_its_pictures() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, face) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "qwen4"})).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let rewrites = || store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.into_iter().filter(|run| run.target.contains("prompt-enhancer")).collect::<Vec<_>>();
        let asks = async |seed: u64| asked(&api, &project, json!({"seeds": [seed], "join": false})).await.unwrap().takes.remove(0);
        let prompt = async |take: &str| {
            let run = store.run_by_number(sent(&project, take).await.run).unwrap().unwrap();
            serde_json::from_str::<Value>(run.spec.payload.as_ref().unwrap().get()).unwrap()["prompt"].clone()
        };
        let first = asks(1).await;
        until("asked for", || !rewrites().is_empty()).await;
        rewrite_ends(&api, &store, &rewrites()[0], Ok(json!({"prompt": "Slow push in on <Performer> under the station roof.", "references": ["Performer"], "params": {}})));
        let before = prompt(&first).await;
        let _ = super::rename(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"from": "Performer", "to": "Singer"}).to_string()))).await.map_err(|refused| refused.0).unwrap();
        let after = prompt(&asks(2).await).await;
        assert_eq!(rewrites().len(), 1, "the same rewrite");
        for (prompt, name) in [(before, "Performer"), (after, "Singer")] {
            assert_eq!(prompt["text"], format!("Slow push in on <{name}> under the station roof."));
            let [picture] = &prompt["references"].as_array().unwrap()[..] else { panic!("{name}: {prompt}") };
            assert_eq!((&picture["file"], &picture["key"]), (&json!(face), &json!(name)));
        }
        // One kept with a name from before, as an earlier Cozy left it, isn't sent: it's asked for anew.
        project.folder.edit(|written| {
            let held = written.get_mut("shot")?;
            let old = held.get("enhanced").unwrap().to_string().replace("Singer", "Performer");
            held.set("enhanced", serde_json::from_str(&old).unwrap());
            Ok(())
        }).unwrap();
        asks(3).await;
        until("asked for anew", || rewrites().len() == 2).await;
        api.down().await.unwrap();
    });
}

/// A draft is rendered as it is, open or not, and the box goes on saying what it did. It stays while a take of it is on its way, and after one that
/// failed or was canceled; once one is there it's gone, unless its person wrote on in it. The open one goes when it's left.
#[test]
fn a_draft_goes_with_the_take_made_of_it() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}, "rewriter": "off"})).await;
        let write = |words: &str| {
            let fields = Map::from_iter([("prompt".to_owned(), json!(words)), ("rewriter".to_owned(), json!("off"))]);
            let draft = draft_takes::DraftWrite { name: "shot".into(), tool: Some(TOOL.into()), fields, ..Default::default() };
            draft_takes::write(&api, &project, &[draft]).unwrap().remove(0).0
        };
        let drafts = || project.folder.reading_boxes(|written| draft_takes::list(written.get("shot").unwrap()).into_iter().map(|draft| (draft.id, draft.active)).collect::<BTreeMap<_, _>>()).unwrap();
        let said = || project.folder.reading_boxes(|written| written.get("shot").unwrap().get("prompt").cloned()).unwrap();
        let ask = async |draft: &str, seeds: &[u64]| asked(&api, &project, json!({"draft": draft, "join": false, "seeds": seeds})).await.unwrap().takes;
        let store = api.projects.store(&api, &project.id).await.unwrap();

        let night = write("The same platform at night.");
        let mine = drafts().into_iter().find(|(_, open)| *open).unwrap().0;
        let takes = ask(&night, &[1, 2]).await;
        for take in &takes {
            let run = store.run_by_number(sent(&project, take).await.run).unwrap().unwrap();
            assert_eq!(serde_json::from_str::<Value>(run.spec.payload.as_ref().unwrap().get()).unwrap()["prompt"]["text"], "The same platform at night.");
        }
        let read = super::state(State(api.clone()), Path(project.id.clone()), Query(super::Read { assets: true })).await.unwrap().0;
        let row = read.assets.into_iter().find(|row| row.name == "shot").unwrap();
        assert!(row.takes.len() == 2 && row.takes.iter().all(|take| take.draft.as_ref() == Some(&night)), "{:?}", row.takes);
        assert_eq!(said(), Some(json!(WORDS)));

        lands(&api, &project, &takes[0]).await;
        assert!(drafts().contains_key(&night), "the other is on its way");
        project.folder.set_machines(&["rental".into()]).unwrap();
        let retried = async |run: u64| {
            let path = Path((project.id.clone(), run.to_string()));
            let answer = super::retry(State(api.clone()), path, crate::api::IdempotencyKey(format!("again {run}"))).await.map_err(|refusal| refusal.0).unwrap();
            let again: Value = serde_json::from_slice(&axum::body::to_bytes(answer.into_body(), usize::MAX).await.unwrap()).unwrap();
            let again = again["takes"][0].as_str().unwrap().to_owned();
            let run = store.run_by_number(sent(&project, &again).await.run).unwrap().unwrap();
            let payload: Value = serde_json::from_str(run.spec.payload.as_ref().unwrap().get()).unwrap();
            (again, payload["prompt"]["text"].as_str().unwrap().to_owned(), payload["seed"].as_u64())
        };
        let failed = fails(&api, &project, &takes[1]).await;
        assert_eq!(drafts(), BTreeMap::from([(mine.clone(), true)]), "gone with what's left of it");
        // The one that failed is asked again with what the draft said, though that's gone.
        let (again, words, seed) = retried(failed).await;
        assert_eq!((words.as_str(), seed), ("The same platform at night.", Some(2)));
        fails(&api, &project, &again).await;

        let noon = write("The same platform at noon.");
        let failed = fails(&api, &project, &ask(&noon, &[3]).await[0]).await;
        // Again from its run: this draft's, though the box says another.
        let (again, words, seed) = retried(failed).await;
        assert_eq!((words.as_str(), seed), ("The same platform at noon.", Some(3)));
        fails(&api, &project, &again).await;
        let canceled = ask(&noon, &[4]).await.remove(0);
        sent(&project, &canceled).await;
        super::cancelled(&api, &project, &[], &[canceled], &|_| "canceled".into()).map_err(|refused| refused.0).unwrap();
        assert!(drafts().contains_key(&noon), "none of it is there");
        let take = ask(&noon, &[5]).await.remove(0);
        sent(&project, &take).await;
        let more = draft_takes::DraftWrite { name: "shot".into(), id: Some(noon.clone()), tool: Some(TOOL.into()), fields: Map::from_iter([("prompt".to_owned(), json!("At noon, in the rain."))]), ..Default::default() };
        draft_takes::write(&api, &project, &[more]).unwrap();
        lands(&api, &project, &take).await;
        assert!(drafts().contains_key(&noon), "written on since");

        let take = ask(&mine, &[6]).await.remove(0);
        sent(&project, &take).await;
        lands(&api, &project, &take).await;
        assert_eq!((drafts(), said()), (BTreeMap::from([(noon.clone(), false), (mine.clone(), true)]), Some(json!(WORDS))), "open as long as it isn't left");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{}/assets/shot", listener.local_addr().unwrap(), project.id);
        let routes = super::routes(&api).with_state(api.clone());
        tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        let http = reqwest::Client::new();
        let page = async |path: &str, body: Value| {
            let answer = http.patch(format!("{at}{path}")).json(&body).send().await.unwrap();
            assert!(answer.status().is_success(), "{path}: {}", answer.text().await.unwrap());
        };
        // A setting changed since is its own: it stays with it. As it was made, it goes once it's left.
        let made = || project.folder.reading_boxes(|written| draft_takes::list(written.get("shot").unwrap()).into_iter().find(|draft| draft.id == mine).unwrap().made).unwrap();
        assert_eq!(made().as_ref(), Some(&take));
        page("", json!({"fields": {"duration_s": 7}})).await;
        assert_eq!(made(), None, "it says more by now");
        page(&format!("/drafts/{noon}"), json!({"active": true})).await;
        assert_eq!(drafts(), BTreeMap::from([(noon.clone(), true), (mine.clone(), false)]));
        let kept = project.folder.reading_boxes(|written| draft_takes::list(written.get("shot").unwrap()).into_iter().find(|draft| draft.id == mine).unwrap().fields).unwrap();
        assert_eq!((&kept["prompt"], &kept["duration_s"]), (&json!(WORDS), &json!(7)));
        page(&format!("/drafts/{mine}"), json!({"active": true, "fields": {"duration_s": null}})).await;
        page(&format!("/drafts/{noon}"), json!({"active": true})).await;
        assert_eq!(drafts(), BTreeMap::from([(noon.clone(), true)]), "a take says the same");
        // Closed after its take, it goes with that, and the answer says so.
        page("", json!({"fields": {"rewriter": "off"}})).await;
        let take = ask(&noon, &[7]).await.remove(0);
        sent(&project, &take).await;
        lands(&api, &project, &take).await;
        let answer: Value = http.patch(format!("{at}/drafts/{noon}")).json(&json!({"active": false})).send().await.unwrap().json().await.unwrap();
        assert_eq!((&answer["etag"], &answer["drafts"]["takes"], drafts().len()), (&json!(""), &json!([]), 0), "{answer}");
        let noon = write("At noon again.");
        // What no machine makes, and a video put together from its shots, say it in their ask alone.
        let walk = super::Walk::new(&api, &project);
        for (key, together) in [("cut-1", false), ("film-1", true)] {
            let draft = write(key);
            let drafted = project.folder.written().map(|mut written| draft_takes::ask(&mut written, &["shot".to_owned()], &draft).unwrap()).unwrap();
            let take = folder::Take { key: key.into(), asset: "shot".into(), draft: Some(drafted), ..Default::default() };
            project.folder.update_walk(|walk| walk.walk.asks.push(folder::Ask { id: key.into(), takes: vec![take].into(), ..Default::default() })).unwrap();
            let version = folder::Version { id: key.into(), files: folder::Files::from([("video".to_owned(), "sha256:00".into())]), ..Default::default() };
            match together {
                true => drop(walk.record(None, "shot", "video", version, "take", false, |lock, _, _| lock.leaves(key, super::owed::Left::Made)).unwrap()),
                false => drop(walk.record_free("shot", "video", version, "version", false).unwrap()),
            }
            assert!(!drafts().contains_key(&draft), "{key}");
        }
        for wrong in [json!({"draft": "none"}), json!({"draft": noon, "names": ["shot", "Performer"]})] {
            assert!(asked(&api, &project, wrong).await.is_err());
        }
        api.down().await.unwrap();
    });
}

/// A draft's prompt is rewritten as soon as it's written, each from its own words alone, and kept with it: its render sends that and asks for no other.
/// Changed since, it's rewritten anew.
#[test]
fn a_draft_is_rewritten_ahead_and_keeps_it() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
        super::plain_tests::has_qwen4(&api);
        project.folder.set_machines(&["rental".into()]).unwrap();
        applied(&api, &project, json!({TOOL: {"prompt": WORDS}})).await;
        let write = |id: Option<&str>, words: &str| {
            let fields = Map::from_iter([("prompt".to_owned(), json!(words))]);
            let draft = draft_takes::DraftWrite { name: "shot".into(), id: id.map(str::to_owned), tool: Some(TOOL.into()), fields, ..Default::default() };
            draft_takes::write(&api, &project, &[draft]).unwrap().remove(0).0
        };
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let rewrites = || store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.into_iter().filter(|run| run.target.contains("prompt-enhancer")).collect::<Vec<_>>();
        let asked_for = |run: &RunRow| serde_json::from_str::<Value>(run.spec.payload.as_ref().unwrap().get()).unwrap()["prompt"].as_str().unwrap().to_owned();
        let of = |words: &str| rewrites().into_iter().find(|run| asked_for(run) == words);
        let kept = |id: &str| {
            let draft = project.folder.reading_boxes(|written| draft_takes::list(written.get("shot").unwrap()).into_iter().find(|draft| draft.id == id)).unwrap().unwrap();
            draft.fields.get("enhanced").and_then(|kept| kept.as_object()?.values().next()?.get("prompt")?.as_str().map(str::to_owned))
        };

        let night = write(None, "The same platform at night.");
        let noon = write(None, "The same platform at noon.");
        until("both asked for", || of("The same platform at night.").is_some() && of("The same platform at noon.").is_some()).await;
        assert_eq!(rewrites().len(), 2, "none for the box's own words");
        rewrite_ends(&api, &store, &of("The same platform at night.").unwrap(), Ok(json!({"prompt": REWRITTEN})));
        until("kept", || kept(&night).is_some()).await;
        assert_eq!((kept(&night).as_deref(), kept(&noon)), (Some(REWRITTEN), None));
        assert!(project.folder.reading_boxes(|written| written.get("shot").unwrap().get("enhanced").is_none()).unwrap());

        let take = asked(&api, &project, json!({"draft": night, "join": false})).await.unwrap().takes.remove(0);
        let run = store.run_by_number(sent(&project, &take).await.run).unwrap().unwrap();
        assert_eq!(serde_json::from_str::<Value>(run.spec.payload.as_ref().unwrap().get()).unwrap()["prompt"]["text"], REWRITTEN);
        assert_eq!(rewrites().len(), 2, "its render asks for no other");

        write(Some(&noon), "The same platform at noon, in the rain.");
        until("asked for anew", || of("The same platform at noon, in the rain.").is_some()).await;
        assert_eq!(kept(&noon), None);

        // One that's changed by hand or deleted meanwhile, or whose box is, isn't rewritten to its end.
        let over = |words: &str| { let run = of(words).unwrap(); run.cancel_requested || run.status.is_some() };
        let at = |draft: &str| Path((project.id.clone(), "shot".to_owned(), draft.to_owned()));
        assert!(!over("The same platform at noon, in the rain."));
        let _ = draft_takes::patch(State(api.clone()), at(&noon), Ok(Bytes::from(json!({"fields": {"prompt": "At noon."}}).to_string()))).await.map_err(|refused| refused.0).unwrap();
        until("no longer rewritten, as it changed", || over("The same platform at noon, in the rain.")).await;
        let dawn = write(None, "The same platform at dawn.");
        let dusk = write(None, "The same platform at dusk.");
        until("asked for too", || of("The same platform at dawn.").is_some() && of("The same platform at dusk.").is_some()).await;
        let _ = draft_takes::delete(State(api.clone()), at(&dawn)).await.map_err(|refused| refused.0).unwrap();
        until("no longer rewritten, as it's gone", || over("The same platform at dawn.")).await;
        assert!(!over("The same platform at dusk."), "{dusk}");
        assets::deleted(&api, &project, &project.id, "shot").map_err(|refused| refused.0).unwrap();
        until("no longer rewritten, as its box is gone", || over("The same platform at dusk.")).await;
        api.down().await.unwrap();
    });
}

/// A rewrite made ahead is its draft's, whether that's opened or closed meanwhile: opening it alone stops nothing, and what makes the rewrite useless stops it
/// all the same. What the draft kept for another model stays.
#[test]
fn a_rewrite_made_ahead_stays_its_drafts() {
    deep(async {
        let mut wrong = vec![];
        for case in ["goes on", "goes on, closed again", "a stop", "typed in the box", "asked for again", "written by a chat", "typed and closed", "written open, typed and closed", "put"] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _) = stage(root.path()).await;
            super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
            super::plain_tests::has_qwen4(&api);
            project.folder.set_machines(&["rental".into()]).unwrap();
            applied(&api, &project, json!({TOOL: {"prompt": WORDS}})).await;
            let write = |id: Option<&str>, words: &str, open: bool| {
                let mut fields = Map::from_iter([("prompt".to_owned(), json!(words))]);
                if id.is_none() { fields.insert("enhanced".to_owned(), json!({"another/model": {"prompt": "Its own."}})); }
                let draft = draft_takes::DraftWrite { name: "shot".into(), id: id.map(str::to_owned), tool: Some(TOOL.into()), fields, open, ..Default::default() };
                draft_takes::write(&api, &project, &[draft]).unwrap().remove(0).0
            };
            let store = api.projects.store(&api, &project.id).await.unwrap();
            let rewrites = || store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.into_iter().filter(|run| run.target.contains("prompt-enhancer")).collect::<Vec<_>>();
            let night = "The same platform at night.";
            let of = || rewrites().into_iter().filter(|run| serde_json::from_str::<Value>(run.spec.payload.as_ref().unwrap().get()).unwrap()["prompt"] == night).collect::<Vec<_>>();
            let over = || of().iter().all(|run| run.cancel_requested || run.status.is_some());
            let id = write(None, night, case.starts_with("written open"));
            until("asked for", || !of().is_empty()).await;
            let at = || Path((project.id.clone(), "shot".to_owned(), id.clone()));
            let patch = async |body: Value| drop(draft_takes::patch(State(api.clone()), at(), Ok(Bytes::from(body.to_string()))).await.map_err(|refused| refused.0).unwrap());
            if !matches!(case, "written by a chat" | "written open, typed and closed" | "put") { patch(json!({"active": true})).await; }
            match case {
                "goes on" => {}
                "goes on, closed again" => patch(json!({"active": false})).await,
                "a stop" => drop(vlm_routes::cancel_plan(State(api.clone()), at()).await.map_err(|refused| refused.0).unwrap()),
                "typed in the box" => drop(assets::patch(State(api.clone()), Path((project.id.clone(), "shot".into())), Ok(Bytes::from(json!({"fields": {"prompt": "At dawn."}}).to_string()))).await.map_err(|refused| refused.0).unwrap()),
                "asked for again" => vlm_routes::plan_ahead(&api, &project, "shot", &id),
                "written by a chat" => drop(write(Some(&id), "At dawn.", true)),
                "typed and closed" | "written open, typed and closed" => patch(json!({"active": false, "fields": {"prompt": "At dawn."}})).await,
                _ => drop(draft_takes::put(State(api.clone()), at(), Ok(Bytes::from(json!({"tool": TOOL, "fields": {"prompt": "At dawn."}, "active": false}).to_string()))).await.map_err(|refused| refused.0).unwrap()),
            }
            let useless = !matches!(case, "goes on" | "goes on, closed again" | "asked for again");
            let mut ends = false;
            for _ in 0..40 {
                ends = over();
                if ends && useless { break }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            if ends != useless || of().len() != 1 { wrong.push(format!("{case}: over {ends}, asked {} times", of().len())); }
            if !useless && !ends {
                rewrite_ends(&api, &store, &of()[0], Ok(json!({"prompt": REWRITTEN})));
                let kept = || project.folder.reading_boxes(|written| {
                    let held = written.get("shot").unwrap();
                    let draft = draft_takes::list(held).into_iter().find(|draft| draft.id == id).unwrap();
                    let kept = if draft.active { held.get("enhanced").cloned() } else { draft.fields.get("enhanced").cloned() };
                    kept.and_then(|kept| Some(kept.as_object()?.values().filter_map(|kept| kept["prompt"].as_str().map(str::to_owned)).collect::<std::collections::BTreeSet<_>>())).unwrap_or_default()
                }).unwrap();
                for _ in 0..40 {
                    if kept().contains(REWRITTEN) { break }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                if kept() != ["Its own.".to_owned(), REWRITTEN.to_owned()].into() { wrong.push(format!("{case}: kept {:?}", kept())); }
            }
            api.down().await.unwrap();
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    });
}

/// The box's own words are rewritten as they become its first draft. What stops a rewrite of that one stops this, too.
#[test]
fn a_first_drafts_words_are_rewritten_to_no_end_once_they_change() {
    deep(async {
        for stopped in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _) = stage(root.path()).await;
            super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
            super::plain_tests::has_qwen4(&api);
            project.folder.set_machines(&["rental".into()]).unwrap();
            let words = "On the platform at night.";
            applied(&api, &project, json!({TOOL: {"prompt": words}})).await;
            let store = api.projects.store(&api, &project.id).await.unwrap();
            let rewrites = || store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.into_iter().filter(|run| run.target.contains("prompt-enhancer")).collect::<Vec<_>>();
            let whose = || Path((project.id.clone(), "shot".to_owned()));
            tokio::spawn(vlm_routes::enhance_asset(State(api.clone()), whose(), Ok(Bytes::from(json!({"speculative": true}).to_string()))));
            until("asked for", || !rewrites().is_empty()).await;
            let body = json!({"tool": TOOL, "fields": {"prompt": words}, "active": true});
            let _ = draft_takes::put(State(api.clone()), Path((project.id.clone(), "shot".into(), "first".into())), Ok(Bytes::from(body.to_string()))).await.map_err(|refused| refused.0).unwrap();
            let over = || rewrites().iter().all(|run| run.cancel_requested || run.status.is_some());
            assert!(!over(), "its words are the same");
            match stopped {
                true => drop(vlm_routes::cancel_enhance_asset(State(api.clone()), whose()).await.map_err(|refused| refused.0).unwrap()),
                false => drop(assets::patch(State(api.clone()), whose(), Ok(Bytes::from(json!({"fields": {"prompt": "At dawn."}}).to_string()))).await.map_err(|refused| refused.0).unwrap()),
            }
            until("no longer rewritten", over).await;
            api.down().await.unwrap();
        }
    });
}
