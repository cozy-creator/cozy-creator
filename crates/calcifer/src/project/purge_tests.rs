//! What a purge takes, and when, while something of its project is still being made.
use serde_json::json;
use sha2::Digest as _;

use super::{Landed, RunStatus, Walk, assets, audit_tests::sample_run, chat_tests::make, folder, graph::name_key, now_ms, plain_tests, purge};

/// A box is deleted as its take is made, and the take's file is still on its way here when Undo's time is over: the file goes too, whether the
/// take was listed before that or after.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_comes_after_undo_ended_goes_too() {
    for listed_first in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let folder = &project.folder;
        make(&api, &project, json!({"name": "Boat", "kind": "image", "exact": true})).await;
        let key = super::new_key();
        let box_id = folder.written().unwrap().get("Boat").unwrap().id.clone();
        folder.update_walk(|walk| {
            let version = folder::Version { id: key.clone(), number: 1, ..Default::default() };
            walk.pending.insert(key.clone(), folder::Pending {
                kind: "image".into(), job: String::new(), ask: String::new(), asset: "Boat".into(), version, run: 0, take: None, words: None,
                target: folder::Target::default(), stopped: false, box_id,
            });
            walk.sent_as(&key, 42);
        }).unwrap();
        let digest = format!("sha256:{}", hex::encode(sha2::Sha256::digest("a boat")));
        let mut run = sample_run(RunStatus::Completed, None);
        run.output.push(serde_json::from_value(json!({
            "id": "42/image", "name": "image", "index": 0, "rev": 1, "length": 6, "media_type": "image/png", "status": "completed", "sha256": digest,
        })).unwrap());
        let walk = Walk::new(&api, &project);
        let deletes = || drop(assets::deleted(&api, &project, &project.id, "Boat").map_err(|refused| refused.0).unwrap());
        if !listed_first { deletes() }
        let coming = walk.land(&key, &run).unwrap();
        folder.update_walk(|walk| drop(walk.pending.remove(&key))).unwrap();
        assert_eq!(coming.is_some(), listed_first);
        if listed_first { deletes() }
        let deleted = || folder.lock().unwrap().assets.iter().filter(|(at, held)| at.starts_with(&name_key("Boat")) && held.holds()).count();
        assert_eq!(deleted(), 1);

        let late = now_ms() + purge::window_ms() + 1;
        purge::purge(folder, late, &[]).unwrap();
        assert_eq!(deleted(), 1, "its file is on its way");
        let landing = root.path().join("landing.png");
        std::fs::write(&landing, "a boat").unwrap();
        let made = Landed { run_id: &run.id, run: 42, target: "org/pkg/fn", output: "image", index: 0, digest: &digest, measured: None };
        let (file, ..) = super::landed(&project.root, &made, &landing).unwrap();
        let file = file.unwrap();
        walk.arrived(&run, coming).unwrap();
        assert!(file.exists());
        purge::purge(folder, late, &[]).unwrap();
        assert!(!file.exists(), "listed first: {listed_first}");
    }
}

/// Boat waits to be made. It mentions Lamp and one certain take of Buoy, its timeline names the file that Reel shows, and a file of Crane's take
/// is on its way. Ship has nothing to do with any of it, nor has Buoy_2, a copy of Buoy with the same file. All are deleted, and Undo's time is over: Ship and the copy go at once, the
/// others as nothing uses them any more.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deleted_box_waits_only_for_a_render_that_uses_it() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let folder = &project.folder;
    let boxes = [("Buoy", "Buoy", 41), ("Lamp", "Lamp", 44), ("Reel", "Reel", 45), ("Crane", "Crane", 42), ("Ship", "Ship", 43), ("Buoy_2", "Buoy", 41)];
    let (mut files, mut reel) = (vec![], String::new());
    for (name, shows, run) in boxes {
        make(&api, &project, json!({"name": name, "kind": "image", "exact": true})).await;
        let picture = root.path().join(format!("{name}.png"));
        std::fs::write(&picture, shows).unwrap();
        let sha256 = folder.keep(&picture).unwrap();
        folder.update_lock(|lock| {
            let version = folder::Version { id: super::new_key(), number: 1, run: Some(run), files: folder::Files::from([("image".to_owned(), sha256.clone())]), ..Default::default() };
            lock.asset_mut(name, "image").list(version);
        }).unwrap();
        files.push(folder.path(&folder.lock().unwrap().files[&sha256].path).unwrap());
        if name == "Reel" { reel = sha256; }
    }
    let copy = files.pop().unwrap();
    assert_eq!(files[0], copy);
    make(&api, &project, json!({"name": "Boat", "exact": true, "tool": "p-h3-image/generate", "fields": {"prompt": "A boat beside <Buoy.1> with <Lamp>."}})).await;
    let mut asked = folder.written().unwrap();
    let boat = asked.boxes.iter_mut().find(|held| held.name == "Boat").unwrap();
    boat.fields.push(("video_timeline".to_owned(), json!({"source": {"sha256": reel}})));
    let (digest, snapshot) = asked.snapshot();
    let take = folder::Take { key: super::new_key(), asset: "Boat".into(), number: 1, ..Default::default() };
    folder.act(|| {
        folder.keep_snapshot(&digest, &snapshot)?;
        folder.update_walk(|walk| {
            walk.walk.asks.push(folder::Ask { id: "waits".into(), digest: digest.clone(), takes: vec![take.clone()], ..Default::default() });
            walk.walk.runs.insert(42, None);
        })
    }).unwrap();
    for (name, ..) in boxes {
        assets::deleted(&api, &project, &project.id, name).map_err(|refused| refused.0).unwrap();
    }
    let here = || files.iter().map(|file| file.exists()).collect::<Vec<_>>();
    let holds = |name: &str| folder.lock().unwrap().deleted_box(name, "").is_some_and(|held| held.holds());
    let late = now_ms() + purge::window_ms() + 1;
    let next = purge::purge(folder, late, &[]).unwrap();
    assert_eq!(here(), [true, true, true, true, false]);
    assert_eq!(boxes.map(|(name, ..)| holds(name)), [true, true, true, true, false, false]);
    // Looked at again, but not at once.
    assert!(next.is_some_and(|next| next > late), "{next:?}");
    folder.update_walk(|walk| walk.walk.runs.clear()).unwrap();
    purge::purge(folder, late, &[]).unwrap();
    assert_eq!(here(), [true, true, true, false, false]);
    // What it was asked with can't be read: it may be any box.
    folder.update_walk(|walk| walk.walk.asks[0].digest = "gone".into()).unwrap();
    purge::purge(folder, late, &[]).unwrap();
    assert_eq!(here(), [true, true, true, false, false]);
    folder.update_walk(|walk| walk.walk.asks.clear()).unwrap();
    assert_eq!(purge::purge(folder, late, &[]).unwrap(), None);
    assert_eq!(here(), [false; 5]);
}

/// Boat was deleted, its time ended, and Undo brought it back. It's deleted again while it renders: the take that comes then has three hours from this
/// deletion, not from the first. Also where Boat had never given a number.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_of_a_box_deleted_twice_has_the_time_of_the_second() {
    for numbered in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let folder = &project.folder;
        let long_ago = now_ms() - purge::window_ms() - 1000;
        // An edit from before keeps the row of what's over.
        let older = super::db::OpRow { uid: "older".into(), id: 1, at_ms: long_ago - 1000, by: r#"{"via": "page"}"#.into(), words: "Moved Slogan".into(), edits: "[]".into(), changes: "[]".into(), undone: None, scope: String::new() };
        folder.act(|| folder.write_ops(vec![older], vec![])).unwrap();
        make(&api, &project, json!({"name": "Boat", "kind": "image", "exact": true})).await;
        let picture = root.path().join("first.png");
        std::fs::write(&picture, "a first boat").unwrap();
        let sha256 = folder.keep(&picture).unwrap();
        folder.update_lock(|lock| drop(lock.joined_import("Boat", "image", folder::Files::from([("image".to_owned(), sha256.clone())])))).unwrap();
        let boxed = folder.written().unwrap().get("Boat").unwrap().clone();
        let deletes = || drop(assets::deleted(&api, &project, &project.id, "Boat").map_err(|refused| refused.0).unwrap());
        deletes();
        folder.update_lock(|lock| {
            let row = lock.assets.values_mut().find(|held| held.id == boxed.id).unwrap();
            row.deleted_ms = Some(long_ago);
        }).unwrap();
        purge::purge(folder, now_ms(), &[]).unwrap();
        folder.update_lock(|lock| {
            let row = lock.assets.values_mut().find(|held| held.id == boxed.id).unwrap();
            assert!(!row.holds());
            if !numbered { row.numbered = 0; }
        }).unwrap();
        assets::put_back_box(&project, &project.id, boxed.clone(), None).map_err(|refused| refused.0).unwrap();

        let key = super::new_key();
        folder.update_walk(|walk| {
            let version = folder::Version { id: key.clone(), number: if numbered { 2 } else { 1 }, ..Default::default() };
            walk.pending.insert(key.clone(), folder::Pending {
                kind: "image".into(), job: String::new(), ask: String::new(), asset: "Boat".into(), version, run: 0, take: None, words: None,
                target: folder::Target::default(), stopped: false, box_id: boxed.id.clone(),
            });
            walk.sent_as(&key, 42);
        }).unwrap();
        deletes();
        let digest = format!("sha256:{}", hex::encode(sha2::Sha256::digest("a second boat")));
        let mut run = sample_run(RunStatus::Completed, None);
        run.output.push(serde_json::from_value(json!({
            "id": "42/image", "name": "image", "index": 0, "rev": 1, "length": 13, "media_type": "image/png", "status": "completed", "sha256": digest,
        })).unwrap());
        let walk = Walk::new(&api, &project);
        let coming = walk.land(&key, &run).unwrap();
        folder.update_walk(|walk| drop(walk.pending.remove(&key))).unwrap();
        let landing = root.path().join("landing.png");
        std::fs::write(&landing, "a second boat").unwrap();
        let made = Landed { run_id: &run.id, run: 42, target: "org/pkg/fn", output: "image", index: 0, digest: &digest, measured: None };
        let file = super::landed(&project.root, &made, &landing).unwrap().0.unwrap();
        walk.arrived(&run, coming).unwrap();

        purge::purge(folder, now_ms(), &[]).unwrap();
        assert!(file.exists(), "it has just been deleted, numbered: {numbered}");
        let lock = folder.lock().unwrap();
        let held = lock.deleted_box("Boat", &boxed.id).unwrap();
        assert!(held.versions.len() == 1 && held.deleted_ms.unwrap() > long_ago + purge::window_ms(), "numbered: {numbered}");
        purge::purge(folder, now_ms() + purge::window_ms() + 1, &[]).unwrap();
        assert!(!file.exists(), "its time is over, numbered: {numbered}");
    }
}
