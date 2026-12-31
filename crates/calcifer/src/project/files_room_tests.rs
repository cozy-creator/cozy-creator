//! An encrypted project's render needs room in memory for its files on a rental, counted as they're sent (cl-1585).
use std::{path::PathBuf, sync::Arc, time::Duration};

use api::{calcifer::{MachineKind, MachineState, On}, machine as v1};
use axum::{body::Bytes, extract::{Path, State}};
use serde_json::{Value, json};

use super::{Placed, Project, Said, Walk, apply, folder::{self, File, Files, Version}, migrate_tests::build_test_api, plain_tests::{self, deep}, vault::locking_tests::{TestVault, VAULT_TEST_SERIAL, open_test_vault}};
use crate::{api::{Api, follow_tests::accept_run}, outputs::saved_marks, placement, store::{Endpoint, MachineRow, RunFilter, RunJournal as _, Trust}};

const MIB: u64 = 1 << 20;
const TOOL: &str = "minimax-h3/generate";
/// Of 100 MiB of zeros.
const ZEROS: &str = "20492a4d0d84f8beb1767f6616229f85d44c2827b64bdbfb260ee12fa1109e0e";
/// Of 8 MiB of zeros.
const ZEROS_8: &str = "2daeb1f36095b44b318410b3f4e8b5d989dcc7bb023d1426c492dab0a3053e74";

/// An encrypted project, and a rental called rental with `room` for a run's files.
pub(super) fn stage(root: &std::path::Path, room: u64) -> (Arc<Api>, Arc<Project>, TestVault) {
    let api = build_test_api(root);
    let vault = open_test_vault(&api, root, "room", "a passphrase");
    let project = api.projects.open(&api, &vault.root).unwrap();
    rental(&api, "rental", 1, Some(room));
    (api, project, vault)
}

/// A ready rental called `name`, the `n`th, with `room` for a run's files. None: it's still starting, and says nothing of what it can take.
pub(crate) fn rental(api: &Api, name: &str, n: u8, room: Option<u64>) {
    let key = api.machines.hubs.home().owner_key();
    std::fs::create_dir_all(key.parent().unwrap()).unwrap();
    std::fs::write(&key, v1::capability::MlDsa65Keypair::from_seed(&[77; 32]).unwrap().to_pkcs8_pem().unwrap().as_bytes()).unwrap();
    let endpoint = Endpoint { worker_id: api::ids::Digest::from_bytes([n; 32]).to_string(), address: "127.0.0.1:9".into(), addresses: vec![], pin: [n; 32] };
    api.calcifer.maintenance_store().put_machine(&MachineRow {
        name: name.into(), kind: MachineKind::Rental, trust: Trust::Own, hub: String::new(), rental_id: None, endpoint: Some(endpoint),
        key: api.machines.hubs.home().owner_key(), state: MachineState::Ready, served: true, reason: None, tier: None,
    }).unwrap();
    let Some(room) = room else { return api.machines.stream_test_frame(name, v1::StatusFrame::default()) };
    api.machines.stream_test_frame(name, v1::StatusFrame {
        node: v1::NodeStatus { phase: v1::NodePhase::Ready, version: api::release().into(), ..Default::default() },
        gpus: vec![v1::Gpu { name: "NVIDIA H100".into(), memory_bytes: 80 << 30, ..Default::default() }],
        serving_gpus: 1,
        files_memory_bytes: Some(room), swap: Some(api::machine::Swap::Off),
        ..Default::default()
    });
}

/// `length` bytes at `path`, none of them written.
fn sized(path: &std::path::Path, length: u64) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::File::create(path).unwrap().set_len(length).unwrap();
}

/// The project's file `hex`, of `length`, on this computer or not, as a version of `name`: its digest.
pub(super) fn made(project: &Project, name: &str, kind: &str, hex: &str, length: u64, here: bool) -> String {
    let ending = if kind == "image" { "png" } else { "mp4" };
    let (sha, path) = (format!("sha256:{hex}"), format!("{}/{hex}.{ending}", folder::FILES));
    if here {
        sized(&project.folder.dir.join(&path), length);
    }
    project.folder.update_lock(|lock| {
        lock.files.insert(sha.clone(), File { sha256: sha.clone(), path, here, length, ..Default::default() });
        lock.asset_mut(name, kind).versions.push(Version { number: 1, files: Files::from([(kind.to_owned(), sha.clone())]), ..Default::default() });
    }).unwrap();
    sha
}

/// An interval edit's clip and a cut range count as what's sent, not as the film they're of; another box's output counts as long as it is,
/// and a file that isn't on this computer as the project says. A machine that doesn't say its room holds nothing up.
#[test]
fn a_render_counts_the_files_it_sends() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, _vault) = stage(root.path(), 1536 * MIB);
        let walk = Walk::new(&api, &project);
        let package = walk.host.foreseen("", "minimax-h3/edit", &project.folder.dir, &[]).await.unwrap();
        let film = made(&project, "Film", "video", &"a".repeat(64), 600 * MIB, true);
        let away = made(&project, "Away", "video", &"b".repeat(64), 600 * MIB, false);
        let clip = |fill: &str| (format!("sha256:{}", fill.repeat(64)), root.path().join(format!("{fill}.mp4")));
        let (plate, range) = (clip("c"), clip("d"));
        sized(&plate.1, 10 * MIB);
        sized(&range.1, 100 * MIB);
        walk.clips.lock().unwrap().insert(range.0.clone(), range.1.clone());

        let offer = placement::tests::offer("rental");
        let scope = crate::private_io::of_path(&project.folder.dir).unwrap();
        {
            let mut walker = project.walker.lock().unwrap();
            walker.quotables.insert("take".into(), placement::Job { scope, ..Default::default() });
            walker.placed.insert("take".into(), Placed { offers: vec![offer.clone()], soonest: offer });
        }
        let count = |input: Value, plate: Option<(String, PathBuf)>| {
            let outgrows = walk.outgrows("take", &package, "edit", input.as_object().unwrap(), plate);
            (outgrows, project.walker.lock().unwrap().quotables["take"].files_bytes / MIB)
        };
        // Its files, 64 frames of each video, and twice what it makes: a video of four times what it reads, at least 256 MiB, and its
        // latents of 256 MiB.
        let takes = |read: u64| read + 192 + 2 * ((4 * read).max(256) + 256);
        assert_eq!(count(json!({"plate": plate.0}), Some(plate.clone())), (false, takes(10)));
        assert_eq!(count(json!({"references": [{"video": range.0}]}), None), (true, takes(100)));
        assert_eq!(count(json!({"video": film}), None), (true, takes(600)));
        assert_eq!(count(json!({"video": away}), None), (true, takes(600)));
        api.machines.stream_test_frame("rental", v1::StatusFrame::default());
        assert_eq!(count(json!({"video": film}), None), (false, takes(600)));
        api.down().await.unwrap();
    });
}

/// A render that turns out to need more as it's sent, for the picture it reads, is held back where its machine has too little room, and
/// sent where there's enough.
#[test]
fn a_render_its_files_are_too_large_for_waits_unsent() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        for (room, fits) in [(1200 * MIB, false), (1536 * MIB, true)] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _vault) = stage(root.path(), room);
            let nodes = json!({"nodes": {"Performer": {"kind": "image"}, "shot": {TOOL: {"prompt": "<Performer> turns to the camera."}, "rewriter": "off"}}});
            let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap().0;
            assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
            made(&project, "Performer", "image", ZEROS, 100 * MIB, true);
            let ask = json!({"names": ["shot"], "on": ["rental"]});
            super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
            let decided = async {
                loop {
                    let sent = project.folder.walk_now().unwrap().pending.values().any(|pending| pending.run > 0);
                    let held = project.walker.lock().unwrap().unable.values().next().map(|held| held.offer.clone());
                    if sent || held.is_some() {
                        return (sent, held);
                    }
                    if let Some(error) = project.jobs.board().ended.and_then(|ended| ended.error) {
                        panic!("the render ended: {}", error.message);
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            };
            let (sent, held) = tokio::time::timeout(Duration::from_secs(300), decided).await.expect("the render was neither sent nor held");
            assert_eq!((sent, held.is_some_and(|held| held.memory_small())), (fits, !fits));
            let count = project.walker.lock().unwrap().quotables.values().next().unwrap().files_bytes;
            assert_eq!(count / MIB, 100 + 2 * (400 + 256));
            assert!(fits || api.projects.store(&api, &project.id).await.unwrap().runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.is_empty());
            api.down().await.unwrap();
        }
    });
}

/// A render waiting for a machine with more room, asked for again (cl-1676): naming no machine, it stays where it was asked to go, and says
/// why it waits. It goes to machines named now, still one render, and says it there too if none of those can run it.
#[test]
fn a_waiting_render_goes_to_the_machines_named_now() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, _vault) = stage(root.path(), 1200 * MIB);
        rental(&api, "another", 2, Some(1200 * MIB));
        rental(&api, "larger", 3, Some(1536 * MIB));
        let shot = |prompt: &str| json!({TOOL: {"prompt": prompt}, "rewriter": "off"});
        let nodes = json!({"nodes": {"Performer": {"kind": "image"}, "shot": shot("<Performer> turns to the camera."), "next": shot("<shot> goes on.")}});
        let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap().0;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
        made(&project, "Performer", "image", ZEROS, 100 * MIB, true);
        let render_of = async |name: &str, on: &[&str]| {
            let ask = json!({"names": [name], "on": on, "join": true});
            super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0))
        };
        let render = async |on: &[&str]| render_of("shot", on).await;
        let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
            let waited = async { while !is() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(300), waited).await.unwrap_or_else(|_| panic!("never: {what}"));
        };
        let warned = |machine: &str| project.jobs.board().said.iter().filter(|said| said.message.starts_with(&format!("shot: {machine} "))).count();
        let first = render(&["rental"]).await;
        until("it waits", &|| warned("rental") == 1).await;
        for (on, goes, warnings) in [(&[][..], "rental", 1), (&["another"], "another", 1), (&["rental"], "rental", 2)] {
            let again = render(on).await;
            assert_eq!((again.added, &again.takes), (0, &first.takes));
            let hint = again.said.iter().any(|said| said.message.starts_with("shot: rental ") && said.message.ends_with("--on <machine>."));
            assert_eq!(hint, on.is_empty(), "{:?}", again.said);
            until(goes, &|| warned(goes) == warnings).await;
            let walk = project.folder.walk_now().unwrap();
            assert_eq!(walk.walk.asks[0].goes(&first.takes[0]).on, [On::Machine(goes.into())]);
            let why = super::takes_now(&project, &walk)["shot"][0].why.clone().unwrap();
            assert!(why.starts_with(&format!("shot: {goes} ")), "{why}");
        }
        // Another box that waits for it says so too.
        assert_eq!(render_of("next", &["larger"]).await.added, 1);
        let told = |said: &Said| said.message.starts_with("next waits for shot: rental ") && said.message.ends_with("To send shot elsewhere, render it again the same way with --on <machine>.");
        until("what the next one waits for", &|| project.jobs.board().said.iter().any(told)).await;
        let last = render(&["rental", "larger"]).await;
        assert_eq!((last.added, &last.takes), (0, &first.takes));
        let sent = || project.folder.walk_now().unwrap().pending.into_iter().find(|(_, pending)| pending.run > 0);
        until("it's sent", &|| sent().is_some()).await;
        let (key, pending) = sent().unwrap();
        assert_eq!(pending.job_of(&key), first.takes[0]);
        let runs = api.projects.store(&api, &project.id).await.unwrap().runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0;
        assert_eq!(runs.iter().map(|run| run.machine.as_deref()).collect::<Vec<_>>(), [Some("larger")]);
        api.down().await.unwrap();
    });
}

/// A machine that refuses a render as its disk has no room for the models, though its quote had counted less, leaves it waiting, not failed:
/// for as much room as that machine says it takes. It's sent again once there is (cl-1762).
#[test]
fn a_render_its_machine_has_no_disk_room_for_waits_for_it() {
    deep(async {
        const GIB: u64 = 1 << 30;
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, _vault) = stage(root.path(), 1 << 50);
        let free = |free: u64| {
            let mut frame = api.machines.frame("rental").unwrap();
            frame.node.worker_id = "rental's".into();
            frame.disk = Some(v1::Disk { total_bytes: 500 * GIB, free_bytes: free * GIB, reserve_bytes: 50 * GIB, ..Default::default() });
            api.machines.stream_test_frame("rental", frame);
            api.calcifer.machine_changed();
        };
        let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
            let waited = async { while !is() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(300), waited).await.unwrap_or_else(|_| panic!("never: {what}"));
        };
        free(75);
        let nodes = json!({"nodes": {"shot": {TOOL: {"prompt": "A boat leaves."}, "rewriter": "off"}}});
        let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap().0;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
        let ask = serde_json::from_value(json!({"names": ["shot"], "on": ["rental"]})).unwrap();
        super::render(&api, &project.id, ask).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let sent = || project.folder.walk_now().unwrap().pending.values().map(|pending| pending.run).find(|run| *run > 0);
        until("it's sent", &|| sent().is_some()).await;

        let (first, store) = (sent().unwrap(), api.projects.store(&api, &project.id).await.unwrap());
        let run = store.run_by_number(first).unwrap().unwrap();
        store.place(run.id.as_str(), "rental").unwrap();
        store.mark_sent(run.id.as_str(), "rental").unwrap();
        store.accept(run.id.as_str(), "rental", &v1::RunState { id: run.id.to_string(), number: run.number, state: "preparing".into(), ..Default::default() }).unwrap();
        let reason = v1::Reason { code: "machine_disk_full".into(), message: "The models for this take 28GB.".into(), needs_bytes: 26 * GIB, ..Default::default() };
        let refused = v1::Outcome { status: "failed".into(), reason: Some(reason), ..Default::default() };
        api.calcifer.publish(&run.id, store.settle(run.id.as_str(), &refused, 1).unwrap());

        let short = || project.walker.lock().unwrap().unable.values().next().map(|held| held.offer.short_bytes);
        until("it waits for the room", &|| short() == Some(GIB)).await;
        assert!(sent().is_none() && project.jobs.board().ended.is_none());
        assert!(project.folder.lock().unwrap().asset("shot").is_none_or(|shot| shot.versions.is_empty()), "no take failed");
        free(76);
        until("it's sent again", &|| sent().is_some_and(|run| run != first)).await;
        api.down().await.unwrap();
    });
}

/// Asked for again on a machine that's still starting, or on any, a waiting render goes there as a new one would (cl-1676): what
/// held it back on the first machine no longer does.
#[test]
fn a_waiting_render_goes_where_nothing_is_known_of_the_machine() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        for on in ["starting", "any"] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _vault) = stage(root.path(), 1200 * MIB);
            rental(&api, "starting", 2, None);
            let nodes = json!({"nodes": {"Performer": {"kind": "image"}, "shot": {TOOL: {"prompt": "<Performer> turns to the camera."}, "rewriter": "off"}}});
            let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap().0;
            assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
            made(&project, "Performer", "image", ZEROS, 100 * MIB, true);
            let render = async |on: &str| {
                let ask = json!({"names": ["shot"], "on": [on], "join": true});
                super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0))
            };
            let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
                let waited = async { while !is() { tokio::time::sleep(Duration::from_millis(20)).await } };
                tokio::time::timeout(Duration::from_secs(300), waited).await.unwrap_or_else(|_| panic!("{on}, never: {what}"));
            };
            let first = render("rental").await;
            until("it waits", &|| !project.walker.lock().unwrap().unable.is_empty()).await;
            assert_eq!(render(on).await.takes, first.takes);
            until("it's sent", &|| {
                assert!(project.jobs.board().ended.and_then(|ended| ended.error).is_none(), "{:?}", project.jobs.board().ended);
                project.folder.walk_now().unwrap().pending.values().any(|pending| pending.run > 0)
            }).await;
            assert!(project.walker.lock().unwrap().unable.is_empty());
            api.down().await.unwrap();
        }
    });
}

/// Of more boxes than one plan looks at, rendered at once, each has its quote before it's sent (cl-1791): where none has room they all wait,
/// and with room they all go.
#[test]
fn every_one_of_many_boxes_is_planned() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, _vault) = stage(root.path(), 1000 * MIB);
        let names: Vec<String> = (0..80).map(|n| format!("shot{n}")).collect();
        let nodes: serde_json::Map<String, Value> = names.iter().map(|name| (name.clone(), json!({TOOL: {"prompt": "A lit street."}, "rewriter": "off"}))).collect();
        let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"nodes": nodes}).to_string()))).await.unwrap().0;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
        let ask = serde_json::from_value(json!({"names": names, "on": ["rental"]})).unwrap();
        super::render(&api, &project.id, ask).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let sent = || project.folder.walk_now().unwrap().pending.values().filter(|pending| pending.run > 0).count();
        let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
            let waited = async { while !is() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(300), waited).await.unwrap_or_else(|_| panic!("never: {what}"));
        };
        until("all wait", &|| {
            assert_eq!(sent(), 0, "sent where nothing has room for it");
            project.walker.lock().unwrap().unable.len() == names.len()
        }).await;
        rental(&api, "rental", 1, Some(4096 * MIB));
        api.calcifer.machine_changed();
        until("all are sent", &|| sent() == names.len()).await;
        assert_eq!(project.walker.lock().unwrap().quotables.len(), names.len());
        api.down().await.unwrap();
    });
}

/// More boxes than one plan looks at wait for two busy machines: a box for a third, free one goes at once, and a question for the busy ones
/// has its place before them (cl-1791).
#[test]
fn many_boxes_for_busy_machines_hold_up_no_others() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        for (n, name) in [(1, "one"), (2, "two"), (3, "free")] {
            rental(&api, name, n, Some(4096 * MIB));
            let mut frame = api.machines.frame(name).unwrap();
            let runs = v1::Queued { run: "video".into(), function: "org/video/generate".into(), widths: vec![1], running: true, width: 1, gpu_at_unix_ms: 1_000, ..Default::default() };
            frame.queue = Some(if name == "free" { vec![] } else { vec![runs] });
            api.machines.stream_test_frame(name, frame);
        }
        let mut names: Vec<String> = (0..80).map(|n| format!("shot{n}")).collect();
        let mut nodes: serde_json::Map<String, Value> = names.iter().map(|name| (name.clone(), json!({TOOL: {"prompt": "A lit street."}, "rewriter": "off"}))).collect();
        nodes.insert("talk".into(), json!({"qwen4/write": {}}));
        let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"nodes": nodes}).to_string()))).await.unwrap().0;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
        let render = async |ask: Value| super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0)).takes;
        let sent = || project.folder.walk_now().unwrap().pending.values().filter(|pending| pending.run > 0).map(|pending| pending.asset.clone()).collect::<Vec<_>>();
        let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
            let waited = async { while !is() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(60), waited).await.unwrap_or_else(|_| panic!("never: {what}"));
        };
        let last = names.pop().unwrap();
        render(json!({"names": names, "on": ["one", "two"]})).await;
        until("64 have a place", &|| project.walker.lock().unwrap().placed.len() == 64).await;
        let asked = render(json!({"names": ["talk"], "on": ["one", "two"], "question": "What's a lit street?"})).await;
        until("the question has its place", &|| project.walker.lock().unwrap().placed.contains_key(&asked[0]) || sent().contains(&"talk".to_owned())).await;
        render(json!({"names": [last], "on": ["free"]})).await;
        until("the box for the free machine goes", &|| sent().contains(&last)).await;
        assert!(!sent().iter().any(|name| names.contains(name)), "{:?}", sent());
        api.down().await.unwrap();
    });
}

/// With 64 waiting ahead of it, one that turns out to need more waits like them, and doesn't get its turn again and again.
#[test]
fn a_render_behind_many_that_wait_has_its_turn_once_more() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, _vault) = stage(root.path(), 1028 * MIB);
        let shot = |rewriter: &str, words: &str| json!({TOOL: {"prompt": format!("<Performer> {words}.")}, "rewriter": rewriter});
        let mut nodes = json!({"Performer": {"kind": "image"}, "first": shot("qwen4", "sits down"), "last": shot("qwen4", "stands up")});
        let held: Vec<String> = (1..64).map(|n| format!("shot{n}")).collect();
        held.iter().for_each(|name| nodes[name] = shot("off", "turns to the camera"));
        let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"nodes": nodes}).to_string()))).await.unwrap().0;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
        made(&project, "Performer", "image", ZEROS_8, 8 * MIB, true);
        let render = async |names: &[String]| {
            let ask = serde_json::from_value(json!({"names": names, "on": ["rental"]})).unwrap();
            super::render(&api, &project.id, ask).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        };
        let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
            let waited = async { while !is() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(300), waited).await.unwrap_or_else(|_| panic!("never: {what}"));
        };
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let rewrites = || store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.into_iter().filter(|run| run.target.contains("prompt-enhancer")).collect::<Vec<_>>();
        let waiting = |count: usize| project.walker.lock().unwrap().unable.len() == count;
        let sent = || project.folder.walk_now().unwrap().pending.values().filter(|pending| pending.run > 0).map(|pending| pending.asset.clone()).collect::<Vec<_>>();
        // The first and the last are quoted and placed, and wait for their rewrite; those between wait for a machine with more room.
        render(&["first".into()]).await;
        until("the first is rewritten", &|| rewrites().len() == 1).await;
        render(&held).await;
        until("63 wait", &|| waiting(63)).await;
        render(&["last".into()]).await;
        until("the last is rewritten", &|| rewrites().len() == 2).await;
        let mut asked = rewrites();
        asked.sort_by_key(|run| run.number);
        for (run, done) in asked.iter().zip([64, 65]) {
            let running = v1::RunState { id: run.id.to_string(), number: run.number, state: "running".into(), ..Default::default() };
            store.place(run.id.as_str(), "rental").unwrap();
            store.mark_sent(run.id.as_str(), "rental").unwrap();
            store.accept(run.id.as_str(), "rental", &running).unwrap();
            api.calcifer.ended_here(&run.id, Ok(json!({"prompt": format!("The rewriter's words, {}.", run.number)})));
            until("a rewritten one waits", &|| waiting(done)).await;
        }
        assert!(rewrites().len() == 2 && sent().is_empty(), "each is rewritten once, whatever turns it has");
        api.down().await.unwrap();
    });
}

/// A rental may delete an output once it's whole in the encrypted project (cl-1695): not while it's still coming, after its save failed, for a
/// newer one than the one here, or while the project is locked.
#[test]
fn a_rental_hears_of_an_output_once_its_whole_in_the_project() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, vault) = stage(root.path(), MIB);
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let id = accept_run(&api.calcifer, &store, Some(project.id.clone()), Default::default(), &project.root, 9, "k-saved");
        let id = id.as_str();
        let digest = format!("sha256:{}", "e".repeat(64));
        let product = json!({"output": "image", "index": 0, "rev": 2, "length": 9, "digest": digest, "media_type": "image/png"});
        store.settle(id, &serde_json::from_value(json!({"status": "succeeded", "outputs": [product]})).unwrap(), 1).unwrap();
        let recorded = || {
            let row = store.run(id).unwrap().unwrap();
            (api.calcifer.record(&row).unwrap(), row)
        };
        let saved = || {
            let (run, row) = recorded();
            saved_marks(&row, run).into_iter().map(|mark| mark.digest).collect::<Vec<_>>()
        };
        let at = super::vault::resolve_path(&super::landing(&project.root)).unwrap().join("1-image.png");
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(at.with_extension("png.part"), "a pic").unwrap();
        assert!(saved().is_empty(), "half of it is here");
        store.export_failed(id, "image", 0, 2, "the disk is full").unwrap();
        assert!(saved().is_empty(), "its save failed");
        std::fs::write(&at, "a picture").unwrap();
        store.exported(id, "image", 0, 1, &at, Default::default()).unwrap();
        assert!(saved().is_empty(), "the one here is older");
        store.exported(id, "image", 0, 2, &at, Default::default()).unwrap();
        assert_eq!(saved(), [digest]);

        let (run, row) = recorded();
        api.down().await.unwrap();
        drop(vault);
        assert!(super::vault::require_path(&project.root).is_err(), "it's locked");
        assert!(saved_marks(&row, run).is_empty(), "nobody can say that it's here");
    });
}
