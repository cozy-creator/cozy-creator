//! An interval edit, from its render to the film it's put back into (cl-1580).
use std::time::Duration;

use axum::{body::Bytes, extract::{Path, State}};
use serde_json::{Value, json};

use super::{Landed, apply, assets, files_room_tests::stage, folder::Version, plain_tests::{self, deep}, vault::{self, locking_tests::VAULT_TEST_SERIAL}};
use crate::store::{MachineRow, RunFilter, RunJournal as _};

/// A clip of `seconds` that shows `pattern`.
pub(super) fn filmed(at: &std::path::Path, pattern: &str, seconds: u32) {
    let source = format!("{pattern}s=128x72:r=24:d={seconds}");
    let made = std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", &source, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "1"]).arg(at).output().unwrap();
    assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
}

/// In an encrypted project too, the interval its machine made goes into its film, and that film is the take.
#[test]
fn an_encrypted_projects_interval_becomes_a_take_of_its_film() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping an interval's assembly, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, _vault) = stage(root.path(), 64 << 30);
        let (film, interval) = (root.path().join("film.mp4"), root.path().join("interval.mp4"));
        filmed(&film, "testsrc2=", 15);
        filmed(&interval, "color=c=blue:", 5);
        let source = project.folder.keep(&film).unwrap();
        project.folder.update_lock(|lock| {
            lock.asset_mut("Film", "video").versions.push(Version { number: 1, files: [("video".to_owned(), source.clone())].into(), ..Default::default() });
        }).unwrap();
        let timeline = json!({
            "version": 1, "frames": 360, "fps": {"num": 24, "den": 1}, "source": {"at": 0, "in": 0, "out": 360, "sha256": source},
            "generate": [{"id": "fog", "start": 120, "end": 240, "cut": true, "prompt": "Fog fills the room"}],
        });
        let nodes = json!({"nodes": {"Part": {"kind": "video", "video_timeline": timeline}}});
        let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap().0;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
        let ask = json!({"names": ["Part"], "video_span": "fog", "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
            let waited = async {
                while !is() {
                    if let Some(error) = project.jobs.board().ended.and_then(|ended| ended.error) {
                        panic!("the render ended: {}", error.message);
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            };
            tokio::time::timeout(Duration::from_secs(300), waited).await.unwrap_or_else(|_| panic!("never: {what}"));
        };
        let sent = || project.folder.walk_now().unwrap().pending.values().map(|pending| pending.run).find(|run| *run > 0);
        until("it's sent", &|| sent().is_some()).await;

        // Its machine makes the interval, and it lands as `Calcifer::land` lands one.
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let run = store.run_by_number(sent().unwrap()).unwrap().unwrap();
        let (id, digest) = (run.id.as_str(), super::folder::hash(&interval).unwrap());
        let product = json!({"output": "video", "index": 0, "rev": 1, "length": interval.metadata().unwrap().len(), "digest": digest, "media_type": "video/mp4"});
        store.mark_sent(id, "rental").unwrap();
        store.accept(id, "rental", &serde_json::from_value(json!({"id": id, "number": 1, "state": "running"})).unwrap()).unwrap();
        store.settle(id, &serde_json::from_value(json!({"status": "succeeded", "outputs": [product]})).unwrap(), 1).unwrap();
        let dest = vault::resolve_path(&super::landing(&project.root)).unwrap().join("1-video.mp4");
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::copy(&interval, &dest).unwrap();
        let landed = Landed { run_id: &run.id, run: run.number, target: &run.target, output: "video", index: 0, digest: &digest, measured: None };
        let (kept, ..) = super::landed(&project.root, &landed, &dest).unwrap();
        store.exported(id, "video", 0, 1, &kept.unwrap(), Default::default()).unwrap();
        let ended = api.calcifer.record(&store.run(id).unwrap().unwrap()).unwrap();
        api.calcifer.publish(&run.id, vec![api::calcifer::Event::Completed { sequence_number: 1, run: ended }]);

        // As another run's input it's read from here, whatever became of its machine.
        let named = api::ids::ArtifactRef::parse(&format!("run:{id}/video")).unwrap();
        let held = api.calcifer.resolve_remote_artifact(Some(&project.id), &named).unwrap().unwrap();
        assert_eq!(held.local_path.map(|path| super::folder::hash(&path).unwrap()), Some(digest.clone()));

        let take = || project.folder.lock().unwrap().asset("Part").and_then(|part| part.versions.last().cloned());
        until("its take is here", &|| take().is_some()).await;
        let take = take().unwrap();
        let made = take.files.get("video").unwrap_or_else(|| panic!("{:?}", take.failure));
        assert!(*made != digest && *made != source, "the take is the film with the interval in it");
        api.down().await.unwrap();
    });
}

/// A box with one shot on its timeline is rendered as that shot, whatever its own fields say: one run, in the segments and words that are on
/// the timeline. Its estimate reads the same shot. Several shots aren't rendered.
#[test]
fn a_box_is_rendered_as_the_one_shot_on_its_timeline() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let machines = api.calcifer.maintenance_store();
        machines.put_machine(&MachineRow { state: api::calcifer::MachineState::Ready, ..machines.machine("rental").unwrap().unwrap() }).unwrap();
        let made = json!({"name": "Walk", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "a walk", "duration_s": 5}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let save = async |shots: Value| {
            let timeline = json!({"version": 1, "frames": 720, "fps": {"num": 24, "den": 1}, "generate": shots});
            let body = Bytes::from(json!({"fields": {"video_timeline": timeline}}).to_string());
            assets::patch(State(api.clone()), Path((project.id.clone(), "Walk".to_owned())), Ok(body)).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        };
        let render = || super::render(&api, &project.id, serde_json::from_value(json!({"names": ["Walk"], "on": ["rental"]})).unwrap());
        // Multi-shot timelines are now accepted by prepare_snapshot (cl-1845 deletes the v1 single-shot gate).
        save(json!([{"id": "a", "start": 0, "end": 360, "cut": true, "prompt": "One"}, {"id": "b", "start": 360, "end": 720, "cut": true, "prompt": "Two"}])).await;
        {
            let mut snap = project.folder.written().unwrap();
            let lock = project.folder.lock().unwrap();
            let ask: api::calcifer::project::Runs =
                serde_json::from_value(json!({"names": ["Walk"], "on": ["rental"]})).unwrap();
            super::video_timeline::prepare_snapshot(&mut snap, &lock, &ask, None)
                .expect("multi-shot timeline must be accepted");
        }

        let segments: Vec<Value> = [0, 243, 481, 720].windows(2).enumerate().map(|(n, at)| json!({"start": at[0], "end": at[1], "prompt": format!("Part {}", n + 1), "ends": "She stands"})).collect();
        let same = json!({"look": "Anime", "people": ["a cat: orange"], "place": "", "light": "", "camera": "", "sound": "", "music": ""});
        save(json!([{"id": "a", "start": 0, "end": 720, "cut": true, "prompt": "A cat walks for half a minute.", "same": same, "segments": segments}])).await;
        let asking = super::Asking::of(&api, &project.folder).unwrap();
        let walk = asking.doc.find("Walk").unwrap();
        let fields = asking.doc.inputs_of(walk);
        assert_eq!((&fields["duration_s"], &fields["prompt"]), (&json!(30.0), &json!("A cat walks for half a minute.")));

        render().await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let (target, payload) = tokio::time::timeout(Duration::from_secs(60), plain_tests::first_run(&api, &project)).await.unwrap();
        assert!(target.contains("minimax-h3/generate"), "{target}");
        assert_eq!((payload["duration_s"].as_f64().unwrap() * 24.0).round(), 243.0, "{payload}");
        let words = payload["prompt"]["text"].as_str().or(payload["prompt"].as_str()).unwrap();
        assert!(words.contains("Anime. a cat: orange. Part 1. She stands."), "{words}");
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let run = store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap().0.remove(0);
        let goes = api.calcifer.prompt(&run).unwrap().goes.unwrap();
        assert_eq!((goes.count(), goes.divide, &goes.asked()["duration_s"]), (3, false, &json!(30.0)));
        // Divided at other frames than its model's, it's divided again.
        let timeline = asking.doc.assets[walk].video_timeline.as_ref().unwrap();
        assert!(super::video_timeline::divided(timeline, goes.ends()).is_some() && super::video_timeline::divided(timeline, &[240, 480, 720]).is_none());
        api.down().await.unwrap();
    });
}

/// A shot that ended early is there to be seen. It isn't approved, its render failed, and a box that reads it isn't made from it.
#[test]
fn what_builds_on_a_shot_waits_for_all_of_it() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let machines = api.calcifer.maintenance_store();
        machines.put_machine(&MachineRow { state: api::calcifer::MachineState::Ready, ..machines.machine("rental").unwrap().unwrap() }).unwrap();
        for (name, prompt, seconds) in [("Walk", "A cat walks for half a minute.", 30), ("After", "<Walk> goes on in the rain.", 5)] {
            let made = json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": prompt, "duration_s": seconds}});
            let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        }
        let asked = json!({"names": ["Walk", "After"], "on": ["rental"], "approve": true});
        super::render(&api, &project.id, serde_json::from_value(asked).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let (target, payload) = tokio::time::timeout(Duration::from_secs(60), plain_tests::first_run(&api, &project)).await.unwrap();
        assert!(target.contains("minimax-h3/generate"), "{target}: {payload}");
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let run = store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap().0.remove(0);
        let id = run.id.as_str();

        // Its first segment is here when its rental is lost.
        let bytes = b"the first segment";
        let digest = format!("sha256:{}", hex::encode(<sha2::Sha256 as sha2::Digest>::digest(bytes)));
        store.mark_sent(id, "rental").unwrap();
        store.accept(id, "rental", &serde_json::from_value(json!({"id": run.id, "number": 1, "state": "running"})).unwrap()).unwrap();
        let output = json!({"output": "video", "rev": 1, "length": bytes.len(), "digest": digest, "media_type": "video/mp4"});
        store.settle(id, &serde_json::from_value(json!({"status": "succeeded", "result": {"video": {"num_frames": 243}}, "outputs": [output], "execution_ms": 100})).unwrap(), 1).unwrap();
        let dest = root.path().join("1-video.mp4");
        std::fs::write(&dest, bytes).unwrap();
        let landed = Landed { run_id: &run.id, run: run.number, target: &run.target, output: "video", index: 0, digest: &digest, measured: None };
        let (kept, ..) = super::landed(&project.root, &landed, &dest).unwrap();
        let film = store.output(id, api::calcifer::goes::FILM, 0).unwrap().unwrap();
        store.exported(id, api::calcifer::goes::FILM, 0, film.rev, &kept.unwrap(), Default::default()).unwrap();
        for (run, event) in store.requeue_machine("rental", "rental shut down", &|_| None).unwrap() {
            api.calcifer.publish(&run, vec![event]);
            api.calcifer.wake(&run);
        }

        let ended = async {
            loop {
                if let Some(ended) = project.jobs.board().ended { return ended }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let ended = tokio::time::timeout(Duration::from_secs(60), ended).await.unwrap();
        let why = ended.error.unwrap().message.clone();
        assert!(why.contains("10 s of the 30 s asked for (1 of 3 segments)") && why.contains("rental shut down"), "{why}");
        let lock = project.folder.lock().unwrap();
        let walk = lock.asset("Walk").unwrap();
        assert_eq!((walk.versions.len(), walk.versions[0].files["video"].as_str(), walk.versions[0].stopped()), (1, digest.as_str(), true));
        assert!(walk.latest_succeeded().is_none());
        assert_eq!(walk.failed.as_ref().unwrap().error.code, api::calcifer::goes::SHORT);
        let doc = super::Doc::load(&project.folder).unwrap();
        assert!(doc.assets[doc.find("Walk").unwrap()].pin.is_none());
        assert!(lock.asset("After").is_none_or(|after| after.versions.is_empty()));
        let runs = store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0;
        assert_eq!(runs.len(), 1, "{:?}", runs.iter().map(|run| &run.target).collect::<Vec<_>>());
        api.down().await.unwrap();
    });
}

/// Encrypted vault test (J8): extracting `<seg1:last>` / `<Video1:2.0s>` uses `Mp4Reader::read_video_frames_at`
/// strictly inside `private_io::cache`, respects `content_offset_frames`, and creates zero stray canvas PNG boxes.
#[test]
fn encrypted_vault_frame_extraction_stays_in_private_cache_with_zero_stray_assets() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping vault frame extraction test, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, _vault) = stage(root.path(), 64 << 30);
        let clip_path = root.path().join("seg.mp4");
        filmed(&clip_path, "testsrc2=", 5);
        let video_sha = project.folder.keep(&clip_path).unwrap();
        let before_assets = project.folder.lock().unwrap().assets.len();

        let _access = vault::admit_work(&project).await.unwrap();
        let resolved_path = project
            .folder
            .path(&project.folder.lock().unwrap().files[&video_sha].path)
            .unwrap();
        let home = api.machines.hubs.home();
        let (png_sha, png_path) = super::video_timeline::extract_frame_ref(
            &project.folder,
            home,
            &resolved_path,
            &video_sha,
            48,
        )
        .unwrap();
        assert!(png_sha.starts_with("sha256:"));
        assert!(png_path.is_file());
        // Must reside inside encrypted project's private cache (never system `/tmp` or unencrypted `~/.cache`).
        assert!(
            !png_path.starts_with(home.cache_dir()),
            "extracted frame escaped private vault cache: {}",
            png_path.display()
        );
        let bytes = std::fs::read(&png_path).unwrap();
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        // Zero stray canvas assets created!
        assert_eq!(project.folder.lock().unwrap().assets.len(), before_assets);
        api.down().await.unwrap();
    });
}

/// Applying a cyclic v2 timeline via `POST /apply` refuses cleanly with structured
/// `code = "timeline_dependency_cycle"` and field-level path/remedy for Qwen-4 self-correction.
#[test]
fn apply_refuses_cyclic_v2_timeline_with_structured_cycle_error() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let cyclic = json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 240,
            "shots": [
                { "id": "s1", "frames": 120, "prompt": "Match <s2:last>" },
                { "id": "s2", "frames": 120, "prompt": "Match <s1:last>" }
            ],
            "clips": [
                { "id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 120 },
                { "id": "c2", "shot_id": "s2", "track": "V1", "at": 120, "in": 0, "out": 120 }
            ]
        });
        let body = json!({"nodes": {"Film": {"kind": "video", "video_timeline": cyclic}}});
        let applied = apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(body.to_string())),
        )
        .await
        .unwrap()
        .0;
        assert!(!applied.applied);
        let cycle_err = applied
            .errors
            .iter()
            .find(|e| e.code == "timeline_dependency_cycle")
            .unwrap_or_else(|| panic!("expected timeline_dependency_cycle, got {:?}", applied.errors));
        assert!(cycle_err.path.starts_with("Film.video_timeline."), "{}", cycle_err.path);
        assert!(!cycle_err.remedy.is_empty());
        api.down().await.unwrap();
    });
}

/// Multi-shot DAG wave execution + single-shot regeneration cache reuse (`cl-1845` §6.1):
/// `cu_open` (at 0:00–0:05) references `<master:2.0s>` and `<master:last>` where `master` plays
/// later (0:05–0:15), and `broll_rain` plays on V2 (0:08–0:13, muted).
/// Wave 0 dispatches `master` FIRST; Wave 1 dispatches `cu_open` & `broll_rain` concurrently;
/// regenerating only `cu_open` (`video_shot: "cu_open"`) runs 1 GPU job (skipping cached `master` & `broll_rain`).
#[test]
fn multi_shot_dag_executes_in_wave_order_and_caches_unchanged_shots_on_single_shot_regen() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping multi-shot DAG test, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        // Connect an in-process `FakeMachine` for `"rental"` so `host.holding` observes remote
        // `stays` latents (`Reach::There("rental")`) cleanly on Wave 1 pickup!
        let told = vault::locking_tests::silent_machine(&api, "rental", root.path().join("rental.key")).await;

        let master_mp4 = root.path().join("master.mp4");
        let cu_mp4 = root.path().join("cu.mp4");
        let broll_mp4 = root.path().join("broll.mp4");
        filmed(&master_mp4, "testsrc2=", 10);
        filmed(&cu_mp4, "color=c=blue:", 5);
        filmed(&broll_mp4, "color=c=red:", 5);

        let timeline = json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 360,
            "shots": [
                {
                    "id": "cu_open",
                    "frames": 120,
                    "prompt": "Close-up matching lighting of <master:2.0s>.",
                    "keyframes": [{ "image": "<master:last>", "at_s": 4.95 }]
                },
                {
                    "id": "master",
                    "frames": 240,
                    "prompt": "Wide diner establishing shot."
                },
                {
                    "id": "broll_rain",
                    "frames": 120,
                    "prompt": "Neon reflections on wet asphalt.",
                    "refs": [{ "kind": "shot_frame", "shot_id": "master", "selector": { "by": "frame", "frame": 24 } }]
                }
            ],
            "clips": [
                { "id": "c1", "shot_id": "cu_open",    "track": "V1", "at": 0,   "in": 0, "out": 120 },
                { "id": "c2", "shot_id": "master",     "track": "V1", "at": 120, "in": 0, "out": 240 },
                { "id": "c3", "shot_id": "broll_rain", "track": "V2", "at": 192, "in": 0, "out": 120, "audio_mode": "mute" }
            ]
        });
        let nodes = json!({"nodes": {"Movie": {"kind": "video", "video_timeline": timeline}}});
        let applied = apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(nodes.to_string())),
        )
        .await
        .unwrap()
        .0;
        assert!(applied.errors.is_empty(), "{applied:?}");

        let store = api.projects.store(&api, &project.id).await.unwrap();
        let complete_run = async |run_num: u64, src_file: &std::path::Path| {
            let run = tokio::time::timeout(Duration::from_secs(60), async {
                loop {
                    if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                        panic!("timeline render failed before run {run_num} accepted: {}", error.message);
                    }
                    if let Some(run) = store.run_by_number(run_num).unwrap()
                        && run.state == crate::store::State::Accepted
                    {
                        return run;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("run {run_num} was never accepted by FakeMachine"));
            let bytes = std::fs::read(src_file).unwrap();
            let digest = super::folder::hash(src_file).unwrap();
            told.made.lock().unwrap().insert(
                (run.sent_id().as_str().to_owned(), "video".to_owned()),
                bytes.clone().into(),
            );
            let product = json!({
                "output": "video", "index": 0, "rev": 1,
                "length": bytes.len(),
                "digest": digest, "media_type": "video/mp4"
            });
            let events = store
                .settle(
                    run.id.as_str(),
                    &serde_json::from_value(json!({"status": "succeeded", "outputs": [product]})).unwrap(),
                    1,
                )
                .unwrap();
            assert!(!events.is_empty(), "expected settle events for accepted run {run_num}");
            api.calcifer.publish(&run.id, events);
            api.calcifer.wake(&run.id);
        };

        let wait_for_runs = async |expected: usize| {
            tokio::time::timeout(Duration::from_secs(60), async {
                loop {
                    if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                        panic!("timeline render failed: {}", error.message);
                    }
                    let count = store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len();
                    if count >= expected {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .unwrap();
        };

        // Start full multi-shot render.
        let ask = json!({"names": ["Movie"], "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(ask).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));

        // Wave 0: ONLY `master` dispatches first (even though `cu_open` is at frame 0!).
        wait_for_runs(1).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        let wave0_runs = store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0;
        assert_eq!(wave0_runs.len(), 1, "Wave 0 should dispatch only `master`");
        let master_payload: Value =
            serde_json::from_str(wave0_runs[0].spec.payload.as_ref().unwrap().get()).unwrap();
        assert!(
            master_payload["prompt"].to_string().contains("Wide diner establishing shot"),
            "Wave 0 must run `master`, got {master_payload}"
        );
        complete_run(1, &master_mp4).await;

        // Wave 1: BOTH `cu_open` and `broll_rain` dispatch concurrently!
        wait_for_runs(3).await;
        for num in [2u64, 3u64] {
            let r = store.run_by_number(num).unwrap().unwrap();
            let p: Value = serde_json::from_str(r.spec.payload.as_ref().unwrap().get()).unwrap();
            let is_cu = p["prompt"].to_string().contains("Close-up");
            if is_cu {
                // Verify `<master:last>` resolved to a staged keyframe PNG and `<master:2.0s>` to an inline ref!
                assert!(p["keyframes"].as_array().is_some_and(|k| k.len() == 1), "{p}");
                complete_run(num, &cu_mp4).await;
            } else {
                complete_run(num, &broll_mp4).await;
            }
        }

        // Wait for take #1 to assemble and land.
        tokio::time::timeout(Duration::from_secs(60), async {
            while project.folder.lock().unwrap().asset("Movie").map_or(0, |a| a.versions.len()) < 1 {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("render failed: {}", error.message);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();

        let lock = project.folder.lock().unwrap();
        let take1 = &lock.asset("Movie").unwrap().versions[0];
        let v1_sha = take1.files["video"].clone();
        let v1_path = project.folder.path(&lock.files[&v1_sha].path).unwrap();
        let decoded = strassen_media::Mp4Reader::read_video_frames_rgb8(&v1_path, 0, None).unwrap();
        assert_eq!(decoded.frame_count, 360, "assembled composite movie must be 360 frames");
        drop(lock);

        // Each shot's film is kept with its box, and is no take of it.
        let films = |shot: &str| project.folder.lock().unwrap().asset("Movie").unwrap().films_of(shot).len();
        assert_eq!((films("master"), films("cu_open"), films("broll_rain")), (1, 1, 1));

        // Now regenerate ONLY `cu_open` via `video_shot: "cu_open"`:
        // `master` and `broll_rain` MUST be skipped (0 GPU runs); ONLY 1 new run (#4) executes!
        let regen = json!({"names": ["Movie"], "video_shot": "cu_open", "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(regen).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));
        wait_for_runs(4).await;
        let run4 = store.run_by_number(4).unwrap().unwrap();
        let p4: Value = serde_json::from_str(run4.spec.payload.as_ref().unwrap().get()).unwrap();
        assert!(p4["prompt"].to_string().contains("Close-up"), "expected cu_open regen, got {p4}");
        complete_run(4, &cu_mp4).await;

        tokio::time::timeout(Duration::from_secs(60), async {
            while project.folder.lock().unwrap().asset("Movie").map_or(0, |a| a.versions.len()) < 2 {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("regen failed: {}", error.message);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(
            store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len(),
            4,
            "cached master & broll_rain must NOT re-run on isolated cu_open regen"
        );

        // Now `master` alone: the two that show it keep their films until the video is rendered again, and it isn't put together of old and new.
        let regen_master = json!({"names": ["Movie"], "video_shot": "master", "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(regen_master).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));
        wait_for_runs(5).await;
        let master_anew = root.path().join("master-anew.mp4");
        filmed(&master_anew, "testsrc=", 10);
        complete_run(5, &master_anew).await;
        let is_over = async || {
            tokio::time::timeout(Duration::from_secs(60), async {
                while !project.folder.walk_now().unwrap().walk.asks.is_empty() { tokio::time::sleep(Duration::from_millis(20)).await; }
            }).await.expect("the render is over");
        };
        is_over().await;
        let made = || (store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len(), project.folder.lock().unwrap().asset("Movie").unwrap().versions.len());
        assert_eq!(made(), (5, 2));

        // The whole video: Wave 1 makes `cu_open` & `broll_rain` (#6, #7) from `master`'s new film.
        let whole = || super::render(&api, &project.id, serde_json::from_value(json!({"names": ["Movie"], "on": ["rental"]})).unwrap());
        whole().await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        wait_for_runs(7).await;
        for num in [6u64, 7u64] {
            let r = store.run_by_number(num).unwrap().unwrap();
            let p: Value = serde_json::from_str(r.spec.payload.as_ref().unwrap().get()).unwrap();
            complete_run(num, if p["prompt"].to_string().contains("Close-up") { &cu_mp4 } else { &broll_mp4 }).await;
        }
        is_over().await;
        assert_eq!(made(), (7, 3));

        // Rendered once more, nothing is made, and the same video is no new take.
        whole().await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        is_over().await;
        assert_eq!(made(), (7, 3));
        api.down().await.unwrap();
    });
}

/// Remote `latents` (`stays: true`) returned by a remote GPU run in Wave 0 MUST be registered via
/// `lock.away(...)` into `lock.files` so Wave 1 `continue_from` picks up the remote latent handle,
/// `check_media` passes, and follow-up renders recognize Wave 0 & Wave 1 as fresh.
#[test]
fn remote_stays_latents_register_in_lock_and_enable_wave1_latent_pickup() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping remote stays latents test, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        // Connect an in-process `FakeMachine` for `"rental"` so `host.holding` observes remote
        // `stays` latents (`Reach::There("rental")`) cleanly on Wave 1 pickup!
        let told = vault::locking_tests::silent_machine(&api, "rental", root.path().join("rental.key")).await;

        let shot1_mp4 = root.path().join("shot1.mp4");
        let shot2_mp4 = root.path().join("shot2.mp4");
        // 124 frames @ 24fps (~5.17s) so `shot1.frames == 124 == model_frames` for latent fast-path!
        let make_frames = |at: &std::path::Path, pattern: &str, frames: u32| {
            let source = format!("{pattern}s=128x72:r=24");
            let made = std::process::Command::new("ffmpeg")
                .args([
                    "-v", "error", "-f", "lavfi", "-i", &source,
                    "-frames:v", &frames.to_string(),
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "1",
                ])
                .arg(at)
                .output()
                .unwrap();
            assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
        };
        make_frames(&shot1_mp4, "testsrc2=", 124);
        make_frames(&shot2_mp4, "color=c=blue:", 120);

        let timeline = json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 244,
            "shots": [
                { "id": "s1", "frames": 124, "prompt": "Opening dolly across the pier." },
                {
                    "id": "s2",
                    "frames": 120,
                    "prompt": "Camera rises to the lighthouse.",
                    "continue_from": { "shot_id": "s1", "carried_frames": 22 }
                }
            ],
            "clips": [
                { "id": "c1", "shot_id": "s1", "track": "V1", "at": 0,   "in": 0, "out": 124 },
                { "id": "c2", "shot_id": "s2", "track": "V1", "at": 124, "in": 0, "out": 120 }
            ]
        });
        let nodes = json!({"nodes": {"Film": {"kind": "video", "video_timeline": timeline}}});
        let applied = apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(nodes.to_string())),
        )
        .await
        .unwrap()
        .0;
        assert!(applied.errors.is_empty(), "{applied:?}");

        let store = api.projects.store(&api, &project.id).await.unwrap();
        let wait_for_runs = async |expected: usize| {
            tokio::time::timeout(Duration::from_secs(60), async {
                loop {
                    if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                        panic!("timeline render failed: {}", error.message);
                    }
                    let count = store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len();
                    if count >= expected {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .unwrap();
        };

        let ask = json!({"names": ["Film"], "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(ask).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));

        // Wave 0 (`s1`): settle with local `video` AND remote `latents` (`stays: true`, NOT downloaded locally).
        wait_for_runs(1).await;
        let run1 = tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("timeline render failed before run 1 accepted: {}", error.message);
                }
                if let Some(run) = store.run_by_number(1).unwrap()
                    && run.state == crate::store::State::Accepted
                {
                    return run;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("run 1 was never accepted by FakeMachine");
        let id1 = run1.id.as_str();
        let vid1_bytes = std::fs::read(&shot1_mp4).unwrap();
        let vid1_sha = super::folder::hash(&shot1_mp4).unwrap();
        told.made.lock().unwrap().insert(
            (run1.sent_id().as_str().to_owned(), "video".to_owned()),
            vid1_bytes.clone().into(),
        );
        let latents_bytes = b"remote-h3-tail-latents";
        let latents_sha = api::ids::Digest::of(latents_bytes).to_string();
        let vid1_prod = json!({
            "output": "video", "index": 0, "rev": 1,
            "length": vid1_bytes.len(),
            "digest": vid1_sha, "media_type": "video/mp4"
        });
        let lat1_prod = json!({
            "output": "latents", "index": 0, "rev": 1,
            "length": latents_bytes.len(),
            "digest": latents_sha, "media_type": "application/octet-stream"
        });
        let events1 = store
            .settle(
                id1,
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [vid1_prod, lat1_prod]})).unwrap(),
                1,
            )
            .unwrap();
        assert!(!events1.is_empty(), "expected settle events for accepted run 1");
        let ended1 = api.calcifer.record(&store.run(id1).unwrap().unwrap()).unwrap();
        assert!(
            ended1.output.iter().any(|o| o.name == "latents" && o.stays && o.path.is_none()),
            "expected remote stays latents output without local path: {:?}",
            ended1.output
        );
        api.calcifer.publish(&run1.id, events1);
        api.calcifer.wake(&run1.id);

        // Wave 1 (`s2`): must dispatch using the remote `latents` handle registered via `lock.away`!
        wait_for_runs(2).await;
        {
            let lock = project.folder.lock().unwrap();
            let away_latents = lock
                .files
                .get(&latents_sha)
                .expect("remote stays latents must be registered in lock.files via lock.away");
            assert_eq!(away_latents.machine, "rental");
            assert!(!away_latents.here);
            assert_eq!(away_latents.length, latents_bytes.len() as u64);
        }
        let run2 = store.run_by_number(2).unwrap().unwrap();
        let p2: Value = serde_json::from_str(run2.spec.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!(
            p2["pickup"]["take"]["latents"],
            json!(latents_sha),
            "Wave 1 must use latent fast-path with remote latents sha: {p2}"
        );
        assert!(
            run2.spec.inputs.iter().any(|inp| inp.digest == latents_sha),
            "tools::files_in must stage/hold remote latents input: {:?}",
            run2.spec.inputs
        );
        let dur2 = p2["duration_s"].as_f64().unwrap();
        assert!(
            (5.0..=15.0).contains(&dur2),
            "continued shot duration_s must satisfy H3 5.0..=15.0, got {dur2}"
        );

        // Complete Wave 1 (`s2`).
        let run2 = tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("timeline render failed before run 2 accepted: {}", error.message);
                }
                if let Some(run) = store.run_by_number(2).unwrap()
                    && run.state == crate::store::State::Accepted
                {
                    return run;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("run 2 was never accepted by FakeMachine");
        let id2 = run2.id.as_str();
        let vid2_bytes = std::fs::read(&shot2_mp4).unwrap();
        let vid2_sha = super::folder::hash(&shot2_mp4).unwrap();
        told.made.lock().unwrap().insert(
            (run2.sent_id().as_str().to_owned(), "video".to_owned()),
            vid2_bytes.clone().into(),
        );
        let vid2_prod = json!({
            "output": "video", "index": 0, "rev": 1,
            "length": vid2_bytes.len(),
            "digest": vid2_sha, "media_type": "video/mp4"
        });
        let events2 = store
            .settle(
                id2,
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [vid2_prod]})).unwrap(),
                1,
            )
            .unwrap();
        assert!(!events2.is_empty(), "expected settle events for accepted run 2");
        api.calcifer.publish(&run2.id, events2);
        api.calcifer.wake(&run2.id);

        tokio::time::timeout(Duration::from_secs(60), async {
            while project.folder.lock().unwrap().asset("Film").map_or(0, |a| a.versions.len()) < 1 {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("render failed: {}", error.message);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();

        // Its latents stay on their machine, and its film is here.
        let lock = project.folder.lock().unwrap();
        assert_eq!(lock.asset("Film").unwrap().films_of("s1")[0].files.get("latents"), Some(&latents_sha));
        drop(lock);

        // Follow-up full render MUST hit 100% cache (0 new GPU runs).
        let ask_again = json!({"names": ["Film"], "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(ask_again).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));
        tokio::time::timeout(Duration::from_secs(60), async {
            while !project.folder.walk_now().unwrap().walk.asks.is_empty() { tokio::time::sleep(Duration::from_millis(20)).await; }
        }).await.expect("the render is over");
        assert_eq!(
            store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len(),
            2,
            "follow-up render with remote stays latents must reuse both cached takes (0 GPU runs)"
        );
        api.down().await.unwrap();
    });
}

/// Unit invariants for H3 wire handoff (`latents_carry_frames == cf.carried_frames`), pinned canvas
/// keyframe resolution (`stand[j].files`), and pre-sliced per-shot audio omitting `began_s`.
#[test]
fn pickup_handoff_carry_match_and_pinned_canvas_keyframe_resolution() {
    use strassen_media::timeline::{ContinueFrom, Shot, ShotTake};

    let make_shot = |id: &str, frames: u32| Shot {
        id: id.into(),
        label: None,
        color: None,
        frames,
        prompt: "p".into(),
        continue_from: None,
        refs: vec![],
        keyframes: vec![],
        edit_mode: None,
        hear_source_audio: None,
        generate_audio: None,
        seed: None,
        quality: None,
        turbo: None,
        take: None,
    };
    let prev_shot = make_shot("s1", 124);
    let next_shot = make_shot("s2", 120);
    let prev_take = ShotTake {
        take_id: "t1".into(),
        video_sha256: format!("sha256:{}", "a".repeat(64)),
        latents_sha256: Some(format!("sha256:{}", "b".repeat(64))),
        model_frames: 124,
        content_offset_frames: 0,
        latents_carry_frames: 56,
        seed: None,
    };

    // Carry mismatch (56 exported != 22 requested) MUST fall back to video pickup (never latent fast-path).
    let cf_22 = ContinueFrom {
        shot_id: "s1".into(),
        carried_frames: 22,
        out_frame: None,
    };
    let mismatch = super::video_timeline::resolve_pickup_handoff(&prev_shot, &prev_take, &cf_22, &next_shot, true).unwrap();
    assert_eq!(mismatch.wire_pickup["take"]["file"], json!(prev_take.video_sha256));
    assert!(mismatch.wire_pickup["take"].get("latents").is_none());
    assert_eq!(mismatch.expected_content_offset, 124);

    // Exact carry match (56 == 56) takes the latent fast-path with offset 0 when latents are reachable.
    let cf_56 = ContinueFrom {
        shot_id: "s1".into(),
        carried_frames: 56,
        out_frame: None,
    };
    let exact = super::video_timeline::resolve_pickup_handoff(&prev_shot, &prev_take, &cf_56, &next_shot, true).unwrap();
    assert_eq!(exact.wire_pickup["take"]["latents"], json!(prev_take.latents_sha256));
    assert_eq!(exact.expected_content_offset, 0);

    // When remote latents are unreachable (`allow_latents = false`), even an exact carry match falls back to video pickup.
    let fallback = super::video_timeline::resolve_pickup_handoff(&prev_shot, &prev_take, &cf_56, &next_shot, false).unwrap();
    assert_eq!((&fallback.wire_pickup["take"]["file"], &fallback.wire_pickup["take"]["own"]), (&json!(prev_take.video_sha256), &json!(true)), "the shot's film holds what's before it, as its offset says");
    assert!(fallback.wire_pickup["take"].get("latents").is_none());
    assert_eq!(fallback.expected_content_offset, 124);

    // Pinned canvas asset (`stand[j].files`) overrides `latest_succeeded` in `resolve_canvas_keyframe_image`.
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let png1 = root.path().join("v1.png");
        let png2 = root.path().join("v2.png");
        let bytes1 = strassen_media::encode_png_rgb(&[255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0], 2, 2).unwrap();
        let bytes2 = strassen_media::encode_png_rgb(&[0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255], 2, 2).unwrap();
        std::fs::write(&png1, &bytes1).unwrap();
        std::fs::write(&png2, &bytes2).unwrap();
        let sha1 = project.folder.keep(&png1).unwrap();
        let sha2 = project.folder.keep(&png2).unwrap();

        let made = json!({"name": "Hero", "exact": true, "kind": "image"});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        project
            .folder
            .update_lock(|lock| {
                let held = lock.asset_mut("Hero", "image");
                held.versions.push(Version {
                    number: 1,
                    files: [("image".to_owned(), sha1.clone())].into(),
                    ..Default::default()
                });
                held.versions.push(Version {
                    number: 2,
                    files: [("image".to_owned(), sha2.clone())].into(),
                    ..Default::default()
                });
            })
            .unwrap();
        // Select/pin Hero to version 1 while version 2 is latest_succeeded!
        project
            .folder
            .edit(|written| written.selected_version("Hero", 1, Some("hero-v1"), &sha1))
            .unwrap();

        let tl = super::video_timeline::parse(&json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 124,
            "shots": [{
                "id": "s1",
                "frames": 124,
                "prompt": "Portrait shot.",
                "keyframes": [{ "image": "<Hero>", "at_s": 0.0 }]
            }],
            "clips": [{ "id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 124 }]
        }))
        .unwrap()
        .unwrap();
        let goes = super::video_timeline::h3_goes();
        let assembly = tl.compile_assembly(&goes).unwrap();
        let prepared = super::video_timeline::prepare_assembly(&project.folder, &assembly).unwrap();
        let asking = super::Asking::of(&api, &project.folder).unwrap();
        let lock = project.folder.lock().unwrap();
        let frame_plan = *assembly.shot_plans.get("s1").unwrap();
        let inputs = super::video_timeline::prepare_shot_inputs(
            &project.folder,
            api.machines.hubs.home(),
            &tl,
            &assembly,
            &prepared,
            tl.shot("s1").unwrap(),
            frame_plan,
            &serde_json::Map::new(),
            &asking.doc,
            &lock,
            &asking.stand,
            None,
            true,
            &Default::default(),
        )
        .unwrap();
        assert_eq!(
            inputs.first_frame.as_deref(),
            Some(sha1.as_str()),
            "keyframe resolution must prefer pinned v1 (`stand[j].files`) over latest v2"
        );
        drop(lock);

        // Verify pre-sliced per-shot audio on a `continue_from` shot omits `began_s` and pads
        // leading silence when `ov_start > shot_start_s`.
        if strassen_media::ffmpeg_available() && strassen_media::ffprobe_available() {
            let song_wav = root.path().join("song.wav");
            let made = std::process::Command::new("ffmpeg")
                .args([
                    "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                ])
                .arg(&song_wav)
                .output()
                .unwrap();
            assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
            let song_sha = project.folder.keep(&song_wav).unwrap();
            let s1_vid = root.path().join("s1.mp4");
            filmed(&s1_vid, "color=c=black:", 5);
            let s1_sha = project.folder.keep(&s1_vid).unwrap();

            let mut tl_audio = super::video_timeline::parse(&json!({
                "version": 2,
                "fps": { "num": 24, "den": 1 },
                "frames": 240,
                "shots": [
                    { "id": "s1", "frames": 120, "prompt": "Shot 1." },
                    {
                        "id": "s2",
                        "frames": 120,
                        "prompt": "Shot 2.",
                        "generate_audio": false,
                        "continue_from": { "shot_id": "s1", "carried_frames": 22 }
                    }
                ],
                "clips": [
                    { "id": "c1", "shot_id": "s1", "track": "V1", "at": 0,   "in": 0, "out": 120 },
                    { "id": "c2", "shot_id": "s2", "track": "V1", "at": 120, "in": 0, "out": 120 }
                ],
                "audio_tracks": [{
                    "id": "music",
                    "lane": 0,
                    "at": 144,
                    "in_s": 0.0,
                    "out_s": 6.0,
                    "sha256": song_sha,
                    "feed_to_model": true
                }]
            }))
            .unwrap()
            .unwrap();
            tl_audio.shot_mut("s1").unwrap().take = Some(ShotTake {
                take_id: "t1".into(),
                video_sha256: s1_sha,
                latents_sha256: None,
                model_frames: 120,
                content_offset_frames: 0,
                latents_carry_frames: 0,
                seed: None,
            });
            let asm2 = tl_audio.compile_assembly(&goes).unwrap();
            let prep2 = super::video_timeline::prepare_assembly(&project.folder, &asm2).unwrap();
            let lock2 = project.folder.lock().unwrap();
            let fp2 = *asm2.shot_plans.get("s2").unwrap();
            let inp2 = super::video_timeline::prepare_shot_inputs(
                &project.folder,
                api.machines.hubs.home(),
                &tl_audio,
                &asm2,
                &prep2,
                tl_audio.shot("s2").unwrap(),
                fp2,
                &serde_json::Map::new(),
                &asking.doc,
                &lock2,
                &asking.stand,
                None,
                true,
                &Default::default(),
            )
            .unwrap();
            let audio_ref = inp2
                .extra_prompt_refs
                .iter()
                .find(|r| r.get("type").and_then(Value::as_str) == Some("audio"))
                .expect("expected sliced audio reference for s2");
            assert!(
                audio_ref.get("began_s").is_none(),
                "pre-sliced per-shot WAV on continue_from must NOT set began_s: {audio_ref}"
            );
            // A shot without a sound of its own hears the song under it.
            assert_eq!((&inp2.fields["generate_audio"], &inp2.fields["hear_source_audio"]), (&json!(false), &json!(true)));
            let (_, wav_path) = inp2
                .extra_clips
                .iter()
                .find(|(sha, _)| Some(sha.as_str()) == audio_ref.get("file").and_then(Value::as_str))
                .expect("expected materialized WAV clip");
            // WAV size for 5.0 s (1.0 s leading silence + 4.0 s audio) @ 48 kHz 16-bit stereo = 960,000 B + 44 B
            let wav_len = std::fs::metadata(wav_path).unwrap().len();
            assert!(
                wav_len >= 950_000,
                "expected 1.0 s leading silence + 4.0 s audio (~960 KB WAV), got {wav_len} bytes"
            );
        }
        api.down().await.unwrap();
    });
}

/// Regression: when Wave 0 (`s1`) ran on `"rental-a"` leaving remote `stays` latents, and `"rental-a"`
/// terminates (`MachineState::Ended`), regenerating downstream `continue_from` shot `s2` on `"rental-b"`
/// MUST NOT crash with `Reach::Gone` in `self.ready(...)` — it MUST skip fresh `s1` and fall back
/// cleanly to local video pickup (`pickup.take.file == s1.video_sha256`, `content_offset_frames == 124`).
#[test]
fn continue_from_falls_back_to_video_pickup_when_latents_rental_ends() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping rental termination fallback test, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let told_a = vault::locking_tests::silent_machine(
            &api,
            "rental-a",
            root.path().join("rental-a.key"),
        )
        .await;
        api.calcifer
            .maintenance_store()
            .put_machine(&MachineRow {
                name: "rental-b".into(),
                kind: api::calcifer::MachineKind::Rental,
                trust: crate::store::Trust::Own,
                hub: String::new(),
                rental_id: None,
                endpoint: None,
                key: root.path().join("rental-b.key"),
                state: api::calcifer::MachineState::Booting,
                served: true,
                reason: None,
                tier: None,
            })
            .unwrap();

        let shot1_mp4 = root.path().join("shot1.mp4");
        let shot2_unjoined_mp4 = root.path().join("shot2_unjoined.mp4");
        let shot2_joined_mp4 = root.path().join("shot2_joined.mp4");
        let make_frames = |at: &std::path::Path, pattern: &str, frames: u32| {
            let source = format!("{pattern}s=128x72:r=24");
            let made = std::process::Command::new("ffmpeg")
                .args([
                    "-v", "error", "-f", "lavfi", "-i", &source,
                    "-frames:v", &frames.to_string(),
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "1",
                ])
                .arg(at)
                .output()
                .unwrap();
            assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
        };
        make_frames(&shot1_mp4, "testsrc2=", 124);
        make_frames(&shot2_unjoined_mp4, "color=c=blue:", 120);
        // Joined video pickup delivers `content_offset_frames (124) + 120 = 244` frames.
        make_frames(&shot2_joined_mp4, "color=c=green:", 244);

        let timeline = json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 244,
            "shots": [
                { "id": "s1", "frames": 124, "prompt": "Opening dolly across the pier." },
                {
                    "id": "s2",
                    "frames": 120,
                    "prompt": "Camera rises to the lighthouse.",
                    "continue_from": { "shot_id": "s1", "carried_frames": 22 }
                }
            ],
            "clips": [
                { "id": "c1", "shot_id": "s1", "track": "V1", "at": 0,   "in": 0, "out": 124 },
                { "id": "c2", "shot_id": "s2", "track": "V1", "at": 124, "in": 0, "out": 120 }
            ]
        });
        let nodes = json!({"nodes": {"Film": {"kind": "video", "video_timeline": timeline}}});
        let applied = apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(nodes.to_string())),
        )
        .await
        .unwrap()
        .0;
        assert!(applied.errors.is_empty(), "{applied:?}");

        let store = api.projects.store(&api, &project.id).await.unwrap();
        let wait_for_runs = async |expected: usize| {
            tokio::time::timeout(Duration::from_secs(60), async {
                loop {
                    if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                        panic!("timeline render failed: {}", error.message);
                    }
                    let count = store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len();
                    if count >= expected {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .unwrap();
        };

        // Render 1 on `rental-a`: Wave 0 (`s1`) leaves remote `stays` latents on `rental-a`;
        // Wave 1 (`s2`) uses the latent fast-path while `rental-a` is still live.
        let ask1 = json!({"names": ["Film"], "on": ["rental-a"]});
        super::render(&api, &project.id, serde_json::from_value(ask1).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));

        wait_for_runs(1).await;
        let run1 = tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("timeline render failed before run 1 accepted: {}", error.message);
                }
                if let Some(run) = store.run_by_number(1).unwrap()
                    && run.state == crate::store::State::Accepted
                {
                    return run;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("run 1 was never accepted by FakeMachine");
        let id1 = run1.id.as_str();
        let vid1_bytes = std::fs::read(&shot1_mp4).unwrap();
        let vid1_sha = super::folder::hash(&shot1_mp4).unwrap();
        told_a.made.lock().unwrap().insert(
            (run1.sent_id().as_str().to_owned(), "video".to_owned()),
            vid1_bytes.clone().into(),
        );
        let latents_bytes = b"remote-h3-tail-latents-on-rental-a";
        let latents_sha = api::ids::Digest::of(latents_bytes).to_string();
        let vid1_prod = json!({
            "output": "video", "index": 0, "rev": 1,
            "length": vid1_bytes.len(),
            "digest": vid1_sha, "media_type": "video/mp4"
        });
        let lat1_prod = json!({
            "output": "latents", "index": 0, "rev": 1,
            "length": latents_bytes.len(),
            "digest": latents_sha, "media_type": "application/octet-stream"
        });
        let events1 = store
            .settle(
                id1,
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [vid1_prod, lat1_prod]})).unwrap(),
                1,
            )
            .unwrap();
        assert!(!events1.is_empty(), "expected settle events for accepted run 1");
        api.calcifer.publish(&run1.id, events1);
        api.calcifer.wake(&run1.id);

        // Wave 1 on `rental-a` picks up the live remote latents.
        wait_for_runs(2).await;
        let run2 = tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("timeline render failed before run 2 accepted: {}", error.message);
                }
                if let Some(run) = store.run_by_number(2).unwrap()
                    && run.state == crate::store::State::Accepted
                {
                    return run;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("run 2 was never accepted by FakeMachine");
        let p2: Value = serde_json::from_str(run2.spec.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!(p2["pickup"]["take"]["latents"], json!(latents_sha), "{p2}");

        let id2 = run2.id.as_str();
        let vid2_bytes = std::fs::read(&shot2_unjoined_mp4).unwrap();
        let vid2_sha = super::folder::hash(&shot2_unjoined_mp4).unwrap();
        told_a.made.lock().unwrap().insert(
            (run2.sent_id().as_str().to_owned(), "video".to_owned()),
            vid2_bytes.clone().into(),
        );
        let vid2_prod = json!({
            "output": "video", "index": 0, "rev": 1,
            "length": vid2_bytes.len(),
            "digest": vid2_sha, "media_type": "video/mp4"
        });
        let events2 = store
            .settle(
                id2,
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [vid2_prod]})).unwrap(),
                1,
            )
            .unwrap();
        assert!(!events2.is_empty(), "expected settle events for accepted run 2");
        api.calcifer.publish(&run2.id, events2);
        api.calcifer.wake(&run2.id);

        tokio::time::timeout(Duration::from_secs(60), async {
            while project.folder.lock().unwrap().asset("Film").map_or(0, |a| a.versions.len()) < 1 {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("render 1 failed: {}", error.message);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();

        // Terminate `rental-a`: its remote `stays` latents are now `Reach::Gone`.
        api.calcifer
            .machine_ended("rental-a", "rental-a terminated")
            .unwrap();

        // Regenerate `s2` on `rental-b`: `s1` is fresh (local video), `s1.latents` is `Reach::Gone`,
        // so Wave 1 MUST fall back to local video pickup (`pickup.take.file == vid1_sha`) instead of crashing!
        let ask2 = json!({"names": ["Film"], "video_shot": "s2", "on": ["rental-b"]});
        super::render(&api, &project.id, serde_json::from_value(ask2).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));

        wait_for_runs(3).await;
        let run3 = store.run_by_number(3).unwrap().unwrap();
        let p3: Value = serde_json::from_str(run3.spec.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!(
            p3["pickup"]["take"]["file"],
            json!(vid1_sha),
            "expected graceful fallback to local video pickup when latents rental ended, got {p3}"
        );
        assert!(
            p3["pickup"]["take"].get("latents").is_none(),
            "unreachable latents must be omitted from pickup handoff: {p3}"
        );
        assert_eq!(p3["pickup"]["out_frame"], json!(124), "{p3}");
        assert!(
            run3.spec.inputs.iter().any(|inp| inp.digest == vid1_sha),
            "expected s1 local video staged for video pickup: {:?}",
            run3.spec.inputs
        );
        assert!(
            !run3.spec.inputs.iter().any(|inp| inp.digest == latents_sha),
            "unreachable latents must NOT be staged in run inputs: {:?}",
            run3.spec.inputs
        );

        // Complete Wave 1 (`s2`) on `rental-b` with a joined 244-frame output (`124` prefix + `120` new).
        let id3 = run3.id.as_str();
        let vid3_sha = super::folder::hash(&shot2_joined_mp4).unwrap();
        let vid3_prod = json!({
            "output": "video", "index": 0, "rev": 1,
            "length": shot2_joined_mp4.metadata().unwrap().len(),
            "digest": vid3_sha, "media_type": "video/mp4"
        });
        let _ = store.mark_sent(id3, "rental-b");
        let _ = store.accept(
            id3,
            "rental-b",
            &serde_json::from_value(json!({"id": id3, "number": 3, "state": "running"})).unwrap(),
        );
        store
            .settle(
                id3,
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [vid3_prod]})).unwrap(),
                1,
            )
            .unwrap();
        let dest3 = super::landing(&project.root).join("3-video.mp4");
        std::fs::copy(&shot2_joined_mp4, &dest3).unwrap();
        let landed3 = Landed {
            run_id: &run3.id,
            run: run3.number,
            target: &run3.target,
            output: "video",
            index: 0,
            digest: &vid3_sha,
            measured: None,
        };
        let (kept3, ..) = super::landed(&project.root, &landed3, &dest3).unwrap();
        store.exported(id3, "video", 0, 1, &kept3.unwrap(), Default::default()).unwrap();
        let ended3 = api.calcifer.record(&store.run(id3).unwrap().unwrap()).unwrap();
        api.calcifer.publish(
            &run3.id,
            vec![api::calcifer::Event::Completed { sequence_number: 1, run: ended3 }],
        );

        tokio::time::timeout(Duration::from_secs(60), async {
            while project.folder.lock().unwrap().asset("Film").map_or(0, |a| a.versions.len()) < 2 {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("render 2 on rental-b failed: {}", error.message);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();

        // Only 3 total runs executed (`s1` stayed fresh; `s2` fell back cleanly to video pickup).
        assert_eq!(
            store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len(),
            3
        );
        let offset = project.folder.lock().unwrap().asset("Film").unwrap().films_of("s2")[0].of_shot.as_ref().unwrap().offset;
        assert_eq!(offset, 124, "what's picked up from a film comes joined to it");
        let lock = project.folder.lock().unwrap();
        let take2 = &lock.asset("Film").unwrap().versions[1];
        let v2_path = project.folder.path(&lock.files[&take2.files["video"]].path).unwrap();
        let decoded = strassen_media::Mp4Reader::read_video_frames_rgb8(&v2_path, 0, None).unwrap();
        assert_eq!(decoded.frame_count, 244, "assembled take #2 must be 244 frames");
        drop(lock);

        api.down().await.unwrap();
    });
}

/// Legacy v1 divided video timelines stored in a project are always served as canonical v2 across
/// both project/box reads (`Doc::flat_fields`) and `GET /nodes` (`nodes_of`) without losing any
/// `same` or per-segment authored fields (`cl-1845`).
#[test]
fn calcifer_serves_legacy_v1_divided_timeline_as_lossless_v2() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let v1 = json!({
            "version": 1,
            "fps": {"num": 24, "den": 1},
            "frames": 480,
            "generate": [
                {
                    "id": "long_shot",
                    "start": 0,
                    "end": 480,
                    "cut": true,
                    "prompt": "Rough summary",
                    "same": {
                        "look": "35mm Kodak Portra film grain",
                        "people": [
                            "Maya: tall woman in a red trench coat",
                            "Koji: silver-haired violinist"
                        ],
                        "place": "Rain-slicked Kyoto alleyway at dusk",
                        "light": "Warm sodium streetlamps reflecting off wet cobblestones",
                        "camera": "Handheld 50mm anamorphic tracking shot",
                        "sound": "Steady rain and distant tram bells",
                        "music": "Solo cello arpeggio in D minor"
                    },
                    "segments": [
                        {
                            "start": 0,
                            "end": 240,
                            "prompt": "Maya opens her umbrella and glances over her shoulder.",
                            "ends": "Maya pauses beneath the lantern archway.",
                            "in_picture": ["Maya"],
                            "place_in_picture": true
                        },
                        {
                            "start": 240,
                            "end": 480,
                            "prompt": "Koji steps out from the doorway holding a violin case.",
                            "ends": "Both stand face to face as rain pours down.",
                            "in_picture": ["Maya", "Koji"],
                            "place_in_picture": false
                        }
                    ]
                }
            ]
        });
        let applied = apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(
                json!({"nodes": {"Scene": {"kind": "video", "video_timeline": v1}}}).to_string(),
            )),
        )
        .await
        .unwrap()
        .0;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");

        let doc = super::format::Doc::load(&project.folder).unwrap();
        let idx = doc.find("Scene").expect("Scene exists");
        let flat = doc.flat_fields(idx);
        let served_flat = flat.get(super::format::VIDEO_TIMELINE).expect("flat_fields has video_timeline");

        let nodes_resp = super::nodes::nodes_of(
            &api,
            &project,
            &["Scene".to_owned()],
            super::nodes::Shown::Some,
        )
        .await
        .unwrap();
        let served_node = nodes_resp
            .nodes
            .get("Scene")
            .and_then(|v| v.get(super::format::VIDEO_TIMELINE))
            .expect("nodes_of has video_timeline");

        for (label, served) in [("flat_fields", served_flat), ("nodes_of", served_node)] {
            assert_eq!(served.get("version").and_then(Value::as_u64), Some(2), "{label}: {served}");
            let parsed = super::video_timeline::parse(served).unwrap().unwrap();
            assert_eq!(parsed.shots.len(), 2, "{label}");
            let combined = format!("{}\n---\n{}", parsed.shots[0].prompt, parsed.shots[1].prompt);
            for expected in [
                "35mm Kodak Portra film grain",
                "Maya: tall woman in a red trench coat",
                "Koji: silver-haired violinist",
                "Rain-slicked Kyoto alleyway at dusk",
                "Warm sodium streetlamps reflecting off wet cobblestones",
                "Handheld 50mm anamorphic tracking shot",
                "Steady rain and distant tram bells",
                "Solo cello arpeggio in D minor",
                "Maya opens her umbrella and glances over her shoulder.",
                "Maya pauses beneath the lantern archway.",
                "Koji steps out from the doorway holding a violin case.",
                "Both stand face to face as rain pours down.",
            ] {
                assert!(combined.contains(expected), "{label} missing `{expected}` in:\n{combined}");
            }
        }

        api.down().await.unwrap();
    });
}

/// An old plan's one plain shot goes the ordinary way with its box's `seed`, `steps`, `first_frame` and `last_frame`, and Qwen4 rewrites it.
/// A shot of a new plan gets the same settings, and its words as they stand: its film is kept by its shot, so that a second shot doesn't make it again.
#[test]
fn one_shot_timeline_without_edit_source_matches_rc_direct_render_path() {
    deep(async {
        let v1_plan = json!({
            "version": 1,
            "fps": { "num": 24, "den": 1 },
            "frames": 144,
            "generate": [
                { "id": "s1", "start": 0, "end": 144, "cut": true, "prompt": "A red sailboat crosses the harbor." }
            ]
        });
        let v2_plan = json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 144,
            "shots": [
                { "id": "s1", "frames": 144, "prompt": "A red sailboat crosses the harbor." }
            ],
            "clips": [
                { "id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 144 }
            ]
        });

        for (label, timeline) in [("v1", v1_plan), ("v2", v2_plan)] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, sha1) = plain_tests::stage(root.path()).await;

            let png2 = root.path().join("end.png");
            let bytes2 =
                strassen_media::encode_png_rgb(&[0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255], 2, 2)
                    .unwrap();
            std::fs::write(&png2, &bytes2).unwrap();
            let sha2 = project.folder.keep(&png2).unwrap();
            let ending = json!({"name": "Ending", "exact": true, "kind": "image"});
            let _ = assets::create(
                State(api.clone()),
                Path(project.id.clone()),
                Ok(Bytes::from(ending.to_string())),
            )
            .await
            .unwrap();
            project
                .folder
                .update_lock(|lock| {
                    lock.asset_mut("Ending", "image").versions.push(Version {
                        number: 1,
                        files: [("image".to_owned(), sha2.clone())].into(),
                        ..Default::default()
                    });
                })
                .unwrap();

            let scene = json!({
                "name": "Scene",
                "exact": true,
                "tool": "minimax-h3/generate",
                "fields": {
                    "prompt": "ignored box prompt",
                    "duration_s": 5,
                    "seed": 424242,
                    "steps": 36,
                    "turbo": false,
                    "first_frame": "<Performer>",
                    "last_frame": "<Ending>",
                    "rewriter": "qwen4",
                    "video_timeline": timeline
                }
            });
            let _ = assets::create(
                State(api.clone()),
                Path(project.id.clone()),
                Ok(Bytes::from(scene.to_string())),
            )
            .await
            .unwrap();

            let ask = json!({"names": ["Scene"], "on": ["rental"]});
            super::render(&api, &project.id, serde_json::from_value(ask).unwrap())
                .await
                .unwrap_or_else(|refused| panic!("{label}: {:?}", refused.0));

            let (target1, payload1) =
                tokio::time::timeout(Duration::from_secs(60), plain_tests::first_run(&api, &project))
                    .await
                    .unwrap_or_else(|_| panic!("{label}: no enhance run recorded"));
            if label == "v2" {
                assert!(target1.contains("minimax-h3/generate"), "{target1}");
                let text = payload1["prompt"]["text"].as_str().or_else(|| payload1["prompt"].as_str());
                assert_eq!(text, Some("A red sailboat crosses the harbor."), "{payload1}");
                assert_eq!((&payload1["seed"], &payload1["steps"]), (&json!(424242), &json!(36)), "{payload1}");
                // H3 makes 158 frames for its 144: the last picture is pinned on the last one that's shown.
                assert_eq!(payload1["duration_s"], json!(158.0 / 24.0), "{payload1}");
                assert_eq!(payload1["keyframes"], json!([{"image": sha1, "at_s": 0.0}, {"image": sha2, "at_s": 143.0 / 24.0}]), "{payload1}");
                assert!(project.folder.walk_now().unwrap().pending.values().all(|p| p.version.of_shot.is_some()));
                api.down().await.unwrap();
                continue;
            }
            assert!(
                target1.contains("prompt-enhancer/enhance"),
                "{label}: expected prompt-enhancer/enhance, got {target1} ({payload1})"
            );
            assert_eq!(
                payload1["prompt"],
                json!("A red sailboat crosses the harbor."),
                "{label}: {payload1}"
            );
            assert_eq!(payload1["mode"], json!("qwen4"), "{label}: {payload1}");

            // Settle Qwen-4 rewrite so the direct H3 render dispatches as run #2.
            let store = api.projects.store(&api, &project.id).await.unwrap();
            let run1 = store.run_by_number(1).unwrap().unwrap();
            let enhanced_text = "A wooden red sailboat glides across the sunlit harbor.";
            store.place(run1.id.as_str(), "rental").unwrap();
            store.mark_sent(run1.id.as_str(), "rental").unwrap();
            let running = api::machine::RunState {
                id: run1.id.to_string(),
                number: run1.number,
                state: "running".into(),
                ..Default::default()
            };
            store.accept(run1.id.as_str(), "rental", &running).unwrap();
            api.calcifer.ended_here(
                &run1.id,
                Ok(json!({
                    "prompt": enhanced_text,
                    "rewriter": "qwen4",
                    "rewriter_label": "Qwen-4",
                    "checkpoint": "openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1"
                })),
            );

            let run2 = tokio::time::timeout(Duration::from_secs(60), async {
                loop {
                    if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                        panic!("{label}: render failed before run 2: {}", error.message);
                    }
                    if let Some(run) = store.run_by_number(2).unwrap() {
                        return run;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{label}: run 2 never recorded"));

            assert!(
                run2.target.contains("minimax-h3/generate"),
                "{label}: expected minimax-h3/generate, got {}",
                run2.target
            );
            let p2: Value =
                serde_json::from_str(run2.spec.payload.as_ref().unwrap().get()).unwrap();
            assert_eq!(p2["seed"], json!(424242), "{label}: {p2}");
            assert_eq!(p2["steps"], json!(36), "{label}: {p2}");
            assert_eq!(p2["first_frame"], json!(sha1), "{label}: {p2}");
            assert_eq!(p2["last_frame"], json!(sha2), "{label}: {p2}");
            assert_eq!(p2["duration_s"], json!(6.0), "{label}: {p2}");
            let prompt_text = p2["prompt"]["text"]
                .as_str()
                .or_else(|| p2["prompt"].as_str())
                .unwrap_or_default();
            assert!(
                prompt_text.contains(enhanced_text),
                "{label}: expected enhanced prompt in {p2}"
            );
            assert!(
                project
                    .folder
                    .walk_now()
                    .unwrap()
                    .pending
                    .values()
                    .all(|p| p.version.of_shot.is_none()),
                "{label}: 1-shot direct render must not spawn timeline shot runs"
            );

            api.down().await.unwrap();
        }
    });
}

/// R2: A saved v1 character-swap edit upgraded via `into_v2` leaves `edit_mode` open (`None`) so
/// the box's own `edit: "character_swap"` field is sent (NOT hardcoded `"vfx_edit"`).
#[test]
fn upgraded_v1_character_swap_preserves_box_edit_mode() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping v1 character_swap edit_mode test, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let src_mp4 = root.path().join("src.mp4");
        filmed(&src_mp4, "testsrc2=", 10);
        let src_sha = project.folder.keep(&src_mp4).unwrap();

        let v1_edit = json!({
            "version": 1,
            "fps": { "num": 24, "den": 1 },
            "frames": 240,
            "source": { "at": 0, "in": 0, "out": 240, "sha256": src_sha },
            "generate": [
                { "id": "swap_1", "start": 0, "end": 120, "cut": true, "prompt": "Replace with <Performer>." }
            ]
        });
        let box_def = json!({
            "name": "Swap",
            "exact": true,
            "tool": "minimax-h3/edit",
            "fields": {
                "edit": "character_swap",
                "video_timeline": v1_edit
            }
        });
        let _ = assets::create(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(box_def.to_string())),
        )
        .await
        .unwrap();

        // Served v2 must keep `edit_mode` omitted so the box's `edit` field stands.
        let doc = super::Doc::load(&project.folder).unwrap();
        let idx = doc.find("Swap").unwrap();
        let served = doc.flat_fields(idx).remove(super::format::VIDEO_TIMELINE).unwrap();
        assert_eq!(served["version"], json!(2));
        assert!(
            served["shots"][0].get("edit_mode").is_none(),
            "v1->v2 upgrade must leave shot edit_mode unset: {served}"
        );

        // By the timeline's own button: Render elsewhere goes by the box's own fields while its plan is an old one.
        let ask = json!({"names": ["Swap"], "video_makes": ["swap_1"], "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(ask).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let (target, payload) =
            tokio::time::timeout(Duration::from_secs(60), plain_tests::first_run(&api, &project))
                .await
                .unwrap();
        assert!(target.contains("minimax-h3/edit"), "{target}");
        assert_eq!(
            payload["edit"],
            json!("character_swap"),
            "upgraded v1 edit must preserve box's `edit: character_swap`: {payload}"
        );

        // Changing the box's `edit` mode from `character_swap` to `head_swap` invalidates the shot digest.
        let lock = project.folder.lock().unwrap();
        let stand = doc.stand(&lock);
        let tl = super::video_timeline::parse(&served).unwrap().unwrap();
        let order = tl.schedule().unwrap().order;
        let says_char = super::video_timeline::shots_now(
            &tl,
            &order,
            &doc,
            &lock,
            &stand,
            idx,
            &Default::default(), None,
        );
        drop(lock);
        assets::patch(
            State(api.clone()),
            Path((project.id.clone(), "Swap".to_owned())),
            Ok(Bytes::from(json!({"fields": {"edit": "head_swap"}}).to_string())),
        )
        .await
        .unwrap();
        let doc2 = super::Doc::load(&project.folder).unwrap();
        let lock2 = project.folder.lock().unwrap();
        let stand2 = doc2.stand(&lock2);
        let idx2 = doc2.find("Swap").unwrap();
        let says_head = super::video_timeline::shots_now(
            &tl,
            &order,
            &doc2,
            &lock2,
            &stand2,
            idx2,
            &Default::default(), None,
        );
        assert_ne!(
            says_char.says["swap_1"].inputs, says_head.says["swap_1"].inputs,
            "changing box `edit` mode must invalidate film digest when shot `edit_mode` is None"
        );
        api.down().await.unwrap();
    });
}

/// A draft that says what it goes on from is sent with it, and the take made of it says so.
#[test]
fn a_draft_goes_on_from_the_take_it_names() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping a draft that goes on, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let film = root.path().join("take1.mp4");
        filmed(&film, "testsrc2=", 5);
        let film = project.folder.keep(&film).unwrap();
        project.folder.measure(&mut project.folder.lock().unwrap()).unwrap();
        let fields = json!({"prompt": "The ferry turns out to sea.", "duration_s": 5, "pickup": {"take": "<Film.1>", "out_frame": 96}});
        let applied = async |fields: Value| {
            let nodes = json!({"nodes": {"Film": {"kind": "video", "minimax-h3/generate": fields}}});
            super::apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap().0.errors
        };
        assert_eq!(applied(json!({"pickup": "<Film.1>"})).await.len(), 1);
        let errors = applied(fields).await;
        assert!(errors.is_empty(), "{errors:?}");
        project.folder.update_lock(|lock| {
            lock.asset_mut("Film", "video").versions.push(Version { number: 1, files: [("video".to_owned(), film.clone())].into(), ..Default::default() });
        }).unwrap();

        let asked = serde_json::from_value(json!({"names": ["Film"], "on": ["rental"], "no_enhance": true})).unwrap();
        super::render(&api, &project.id, asked).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let (_, sent) = tokio::time::timeout(Duration::from_secs(60), plain_tests::first_run(&api, &project)).await.unwrap();
        assert_eq!((&sent["pickup"]["take"]["file"], &sent["pickup"]["take"]["own"], &sent["pickup"]["out_frame"]), (&json!(film), &json!(true), &json!(96)), "{sent}");
        let walk = project.folder.walk_now().unwrap();
        let picked = walk.pending.values().find_map(|pending| pending.version.pickup.clone()).expect("its take says what it goes on from");
        assert_eq!((picked.take.as_str(), picked.out_frame), ("<Film.1>", 96));
        api.down().await.unwrap();
    });
}

/// R3: Rendering a box that has a v2 timeline with `"Pick up from here"` (`take.pickup`) bypasses
/// the timeline executor and dispatches the pickup continuation request directly (zero shot runs),
/// with the box's own words and length, whether the render says it or the draft does.
#[test]
fn pickup_on_box_with_v2_timeline_bypasses_timeline_executor() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping timeline pickup bypass test, requires ffmpeg and ffprobe.");
        return;
    }
    let shot = |id: &str, frames: u32| json!({ "id": id, "frames": frames, "prompt": "Timeline shot one." });
    let clip = |id: &str, at: u32, frames: u32| json!({ "id": format!("c-{id}"), "shot_id": id, "track": "V1", "at": at, "in": 0, "out": frames });
    let plan = |frames: u32, shots: Vec<Value>, clips: Vec<Value>| json!({ "version": 2, "fps": { "num": 24, "den": 1 }, "frames": frames, "shots": shots, "clips": clips });
    let several = plan(240, vec![shot("s1", 120), shot("s2", 120)], vec![clip("s1", 0, 120), clip("s2", 120, 120)]);
    let long = plan(480, vec![shot("s1", 480)], vec![clip("s1", 0, 480)]);
    assert!(super::video_timeline::is_plain(Some(&long)) && !super::video_timeline::is_plain(Some(&several)));
    for (plan, in_draft) in [(&several, false), (&several, true), (&long, false), (&long, true)] {
        goes_on_beside_its_plan(plan.clone(), in_draft);
    }
}

fn goes_on_beside_its_plan(v2_timeline: Value, in_draft: bool) {
    deep(async move {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let clip_mp4 = root.path().join("take1.mp4");
        filmed(&clip_mp4, "testsrc2=", 5);
        let clip_sha = project.folder.keep(&clip_mp4).unwrap();
        {
            let mut lock = project.folder.lock().unwrap();
            project.folder.measure(&mut lock).unwrap();
        }

        let pickup = json!({ "take": "<Film.1>", "out_frame": 120 });
        let box_def = json!({
            "name": "Film",
            "exact": true,
            "tool": "minimax-h3/generate",
            "fields": {
                "prompt": "The ferry sails on into the fog.",
                "duration_s": 5,
                "video_timeline": v2_timeline,
                "pickup": in_draft.then_some(&pickup)
            }
        });
        let _ = assets::create(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(box_def.to_string())),
        )
        .await
        .unwrap();
        project
            .folder
            .update_lock(|lock| {
                lock.asset_mut("Film", "video").versions.push(Version {
                    number: 1,
                    files: [("video".to_owned(), clip_sha.clone())].into(),
                    ..Default::default()
                });
            })
            .unwrap();

        let ask = json!({
            "names": ["Film"],
            "on": ["rental"],
            "pickup": (!in_draft).then_some(&pickup),
            "rewriter": "off"
        });
        super::render(&api, &project.id, serde_json::from_value(ask).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));

        let (target, payload) =
            tokio::time::timeout(Duration::from_secs(60), plain_tests::first_run(&api, &project))
                .await
                .unwrap();
        assert!(target.contains("minimax-h3/generate"), "{target}");
        assert_eq!(payload["pickup"]["take"]["file"], json!(clip_sha), "{payload}");
        assert_eq!((&payload["pickup"]["out_frame"], &payload["pickup"]["take"]["own"]), (&json!(120), &json!(true)), "it holds the take before it: {payload}");
        let prompt_text = payload["prompt"]["text"]
            .as_str()
            .or_else(|| payload["prompt"].as_str())
            .unwrap_or_default();
        assert!(
            prompt_text.contains("The ferry sails on into the fog."),
            "pickup must send the box's prompt directly, not timeline shots: {payload}"
        );
        assert_eq!(payload["duration_s"].as_f64(), Some(5.0), "{payload}");
        let asked = project.folder.walk_now().unwrap().pending.values().filter_map(|pending| pending.take.clone()).collect::<Vec<_>>();
        assert!(asked.len() == 1 && !asked[0].no_enhance && asked[0].pickup.is_some(), "its own words are rewritten as any: {asked:?}");
        assert!(
            project
                .folder
                .walk_now()
                .unwrap()
                .pending
                .values()
                .all(|p| p.version.of_shot.is_none()),
            "pickup render must create zero timeline shot runs"
        );
        assert!(
            project.folder.lock().unwrap().asset("Film").unwrap().films.is_empty(),
            "pickup render must create zero timeline shot films"
        );
        api.down().await.unwrap();
    });
}

/// R6: Mentions inside `video_timeline` shots (`prompt`, `refs`, `keyframes`, `edit_sources`,
/// `audio_tracks`) are real reads of the video box (`Doc::resolve`): rendering `<Hero>` and the
/// video box together waits for `<Hero>` and delivers the newly rendered Hero to the timeline shot.
#[test]
fn timeline_mentions_register_as_reads_and_wait_for_upstream_box() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping timeline reads ordering test, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let told =
            vault::locking_tests::silent_machine(&api, "rental", root.path().join("rental.key"))
                .await;

        let sidekick_png = root.path().join("sidekick.png");
        let start_png = root.path().join("start.png");
        let hero_png = root.path().join("hero.png");
        std::fs::write(
            &sidekick_png,
            strassen_media::encode_png_rgb(&[0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0], 2, 2)
                .unwrap(),
        )
        .unwrap();
        std::fs::write(
            &start_png,
            strassen_media::encode_png_rgb(&[255, 255, 0, 255, 255, 0, 255, 255, 0, 255, 255, 0], 2, 2)
                .unwrap(),
        )
        .unwrap();
        let hero_bytes =
            strassen_media::encode_png_rgb(&[255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0], 2, 2)
                .unwrap();
        std::fs::write(&hero_png, &hero_bytes).unwrap();
        let sidekick_sha = project.folder.keep(&sidekick_png).unwrap();
        let start_sha = project.folder.keep(&start_png).unwrap();
        let hero_sha = super::folder::hash(&hero_png).unwrap();

        for (name, tool, prompt) in [
            ("Hero", Some("minimax-h3-image/generate"), Some("A silver-armored knight.")),
            ("Sidekick", None, None),
            ("StartImg", None, None),
        ] {
            let mut obj = json!({"name": name, "exact": true, "kind": "image"});
            if let Some(t) = tool {
                obj["tool"] = json!(t);
            }
            if let Some(p) = prompt {
                obj["fields"] = json!({"prompt": p});
            }
            let _ = assets::create(
                State(api.clone()),
                Path(project.id.clone()),
                Ok(Bytes::from(obj.to_string())),
            )
            .await
            .unwrap();
        }
        project
            .folder
            .update_lock(|lock| {
                lock.asset_mut("Sidekick", "image").versions.push(Version {
                    number: 1,
                    files: [("image".to_owned(), sidekick_sha.clone())].into(),
                    ..Default::default()
                });
                lock.asset_mut("StartImg", "image").versions.push(Version {
                    number: 1,
                    files: [("image".to_owned(), start_sha.clone())].into(),
                    ..Default::default()
                });
            })
            .unwrap();

        let timeline = json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 240,
            "shots": [
                {
                    "id": "s1",
                    "frames": 120,
                    "prompt": "<Hero> stands on the pier.",
                    "refs": [{ "kind": "mention", "mention": "<Sidekick>" }],
                    "keyframes": [{ "image": "<StartImg>", "at_s": 0.0 }]
                },
                {
                    "id": "s2",
                    "frames": 120,
                    "prompt": "Match <s1:last> as fog rolls in."
                }
            ],
            "clips": [
                { "id": "c1", "shot_id": "s1", "track": "V1", "at": 0, "in": 0, "out": 120 },
                { "id": "c2", "shot_id": "s2", "track": "V1", "at": 120, "in": 0, "out": 120 }
            ]
        });
        let applied = apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(
                json!({"nodes": {"Movie": {"kind": "video", "video_timeline": timeline}}}).to_string(),
            )),
        )
        .await
        .unwrap()
        .0;
        assert!(applied.errors.is_empty(), "{applied:?}");

        // Static dependency graph (`Doc::resolve`): Hero, Sidekick, StartImg are all upstream reads,
        // while local shot mention `<s1:last>` is NOT flagged as an unread canvas mention.
        let doc = super::Doc::load(&project.folder).unwrap();
        let (hero_i, sidekick_i, start_i, movie_i) = (
            doc.find("Hero").unwrap(),
            doc.find("Sidekick").unwrap(),
            doc.find("StartImg").unwrap(),
            doc.find("Movie").unwrap(),
        );
        assert!(doc.upstream[movie_i].contains(&hero_i), "{:?}", doc.upstream[movie_i]);
        assert!(doc.upstream[movie_i].contains(&sidekick_i), "{:?}", doc.upstream[movie_i]);
        assert!(doc.upstream[movie_i].contains(&start_i), "{:?}", doc.upstream[movie_i]);
        let lock = project.folder.lock().unwrap();
        let stand = doc.stand(&lock);
        let reads = doc.reads_of(movie_i, &stand[movie_i].reads);
        for (name, place) in [
            ("Hero", "video_timeline.shots[0].prompt"),
            ("Sidekick", "video_timeline.shots[0].refs[0].mention"),
            ("StartImg", "video_timeline.shots[0].keyframes[0].image"),
        ] {
            assert!(
                reads.iter().any(|r| r.name == name && r.at.iter().any(|p| p == place)),
                "expected read {name} at {place}, got {reads:?}"
            );
        }
        assert!(
            doc.missing_names(movie_i, &[], &lock).is_empty(),
            "local shot ref <s1:last> must not appear missing: {:?}",
            doc.missing_names(movie_i, &[], &lock)
        );
        drop(lock);

        // Render `Hero` and `Movie` in the same go: `Movie` MUST wait for `Hero`!
        let ask = json!({"names": ["Hero", "Movie"], "on": ["rental"], "no_enhance": true});
        super::render(&api, &project.id, serde_json::from_value(ask).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));

        let store = api.projects.store(&api, &project.id).await.unwrap();
        let run1 = tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("render failed before Hero accepted: {}", error.message);
                }
                if let Some(run) = store.run_by_number(1).unwrap()
                    && run.state == crate::store::State::Accepted
                {
                    return run;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("Hero run #1 never accepted");
        tokio::time::sleep(Duration::from_millis(120)).await;
        let active_runs = store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0;
        assert_eq!(
            active_runs.len(),
            1,
            "Movie must wait for Hero before dispatching any timeline shot: {:?}",
            active_runs.iter().map(|r| &r.target).collect::<Vec<_>>()
        );
        assert!(run1.target.contains("minimax-h3-image/generate"), "{}", run1.target);

        // Complete `Hero` with the freshly rendered PNG.
        told.made.lock().unwrap().insert(
            (run1.sent_id().as_str().to_owned(), "image".to_owned()),
            hero_bytes.clone().into(),
        );
        let hero_prod = json!({
            "output": "image", "index": 0, "rev": 1,
            "length": hero_bytes.len(),
            "digest": hero_sha, "media_type": "image/png"
        });
        let events = store
            .settle(
                run1.id.as_str(),
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [hero_prod]})).unwrap(),
                1,
            )
            .unwrap();
        api.calcifer.publish(&run1.id, events);
        api.calcifer.wake(&run1.id);

        // Once Hero lands, Movie's Wave 0 shot `s1` dispatches and receives the newly rendered Hero!
        let run2 = tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("render failed before Movie shot 1 dispatched: {}", error.message);
                }
                if let Some(run) = store.run_by_number(2).unwrap() {
                    return run;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("Movie shot 1 never dispatched after Hero landed");
        assert!(run2.target.contains("minimax-h3/generate"), "{}", run2.target);
        let p2: Value = serde_json::from_str(run2.spec.payload.as_ref().unwrap().get()).unwrap();
        assert!(
            p2.to_string().contains(&hero_sha),
            "Movie shot s1 must receive newly rendered Hero {hero_sha}: {p2}"
        );
        assert!(
            p2.to_string().contains(&sidekick_sha),
            "Movie shot s1 must receive Sidekick ref {sidekick_sha}: {p2}"
        );
        assert!(
            p2.to_string().contains(&start_sha),
            "Movie shot s1 must receive StartImg keyframe {start_sha}: {p2}"
        );
        api.down().await.unwrap();
    });
}

/// R7: Upgrading an undivided 30s v1 shot keeps it undivided without duplicating the full story,
/// and upgrading a v1 draft whose span crosses an edit-source edge splits cleanly so both upgraded
/// plans validate and save back cleanly (e.g. when switching the box's tool).
#[test]
fn v1_undivided_long_shot_and_source_edge_crossing_upgrade_and_save_cleanly() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping R7 save round-trip test, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;

        // 1. Undivided 30-second v1 shot stays a single undivided shot and saves back cleanly.
        let story = "A lone traveler crosses the bridge, meets an owl, and enters the castle.";
        let v1_undivided = json!({
            "version": 1,
            "fps": { "num": 24, "den": 1 },
            "frames": 720,
            "generate": [
                { "id": "long", "start": 0, "end": 720, "cut": true, "prompt": story }
            ]
        });
        let applied = apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(
                json!({"nodes": {"LongScene": {"kind": "video", "video_timeline": v1_undivided}}}).to_string(),
            )),
        )
        .await
        .unwrap()
        .0;
        assert!(applied.errors.is_empty(), "{applied:?}");

        let doc = super::Doc::load(&project.folder).unwrap();
        let served_long = doc
            .flat_fields(doc.find("LongScene").unwrap())
            .remove(super::format::VIDEO_TIMELINE)
            .unwrap();
        assert_eq!(served_long["version"], json!(2));
        assert_eq!(served_long["shots"].as_array().unwrap().len(), 1, "{served_long}");
        assert_eq!(served_long["shots"][0]["frames"], json!(720), "{served_long}");
        assert_eq!(served_long["shots"][0]["prompt"], json!(story), "{served_long}");
        assets::patch(
            State(api.clone()),
            Path((project.id.clone(), "LongScene".to_owned())),
            Ok(Bytes::from(
                json!({"fields": {"tool": "minimax-h3/generate", "video_timeline": served_long}})
                    .to_string(),
            )),
        )
        .await
        .unwrap_or_else(|refused| panic!("saving upgraded undivided 30s shot failed: {:?}", refused.0));

        // 2. Old v1 draft whose shot runs past the edge of its edit source upgrades & saves cleanly.
        let src_mp4 = root.path().join("src10.mp4");
        filmed(&src_mp4, "testsrc2=", 10);
        let src_sha = project.folder.keep(&src_mp4).unwrap();
        let v1_crossing = json!({
            "version": 1,
            "fps": { "num": 24, "den": 1 },
            "frames": 300,
            "source": { "at": 0, "in": 0, "out": 240, "sha256": src_sha },
            "generate": [
                { "id": "s1", "start": 120, "end": 260, "cut": true, "prompt": "Fog rolls across the harbor." }
            ]
        });
        let applied2 = apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(
                json!({"nodes": {"CrossScene": {"kind": "video", "video_timeline": v1_crossing}}}).to_string(),
            )),
        )
        .await
        .unwrap()
        .0;
        assert!(applied2.errors.is_empty(), "{applied2:?}");

        let doc2 = super::Doc::load(&project.folder).unwrap();
        let served_cross = doc2
            .flat_fields(doc2.find("CrossScene").unwrap())
            .remove(super::format::VIDEO_TIMELINE)
            .unwrap();
        assert_eq!(served_cross["version"], json!(2));
        let parsed = super::video_timeline::parse(&served_cross).unwrap().unwrap();
        assert_eq!(parsed.shots.len(), 2, "{served_cross}");
        assert_eq!(
            parsed.clips.iter().map(|c| (c.at, c.end_at())).collect::<Vec<_>>(),
            vec![(120, 240), (240, 260)]
        );
        assets::patch(
            State(api.clone()),
            Path((project.id.clone(), "CrossScene".to_owned())),
            Ok(Bytes::from(
                json!({"fields": {"tool": "minimax-h3/edit", "video_timeline": served_cross}})
                    .to_string(),
            )),
        )
        .await
        .unwrap_or_else(|refused| panic!("saving upgraded crossing draft failed: {:?}", refused.0));

        api.down().await.unwrap();
    });
}

/// R8: `edit_plate` compares shot IDs canonically (case- and `_`/`-`-insensitive), so a shot
/// `Seg_1` whose clip references `seg-1` over an edit source invalidates its film when the source changes.
#[test]
fn edit_plate_matches_shot_ids_canonically_for_film_invalidation() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let sha_a = format!("sha256:{}", "a".repeat(64));
        let sha_b = format!("sha256:{}", "b".repeat(64));
        let vid_sha = format!("sha256:{}", "c".repeat(64));

        let make_plan = |source_sha: &str| {
            super::video_timeline::parse(&json!({
                "version": 2,
                "fps": { "num": 24, "den": 1 },
                "frames": 120,
                "edit_sources": [
                    { "id": "es1", "at": 0, "in": 0, "out": 120, "sha256": source_sha }
                ],
                "shots": [
                    { "id": "Seg_1", "frames": 120, "prompt": "Add rain." }
                ],
                "clips": [
                    { "id": "c1", "shot_id": "seg-1", "track": "V1", "at": 0, "in": 0, "out": 120 }
                ]
            }))
            .unwrap()
            .unwrap()
        };

        let made = json!({"name": "Movie", "exact": true, "kind": "video", "fields": {}});
        let _ = assets::create(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(made.to_string())),
        )
        .await
        .unwrap();

        let tl_a = make_plan(&sha_a);
        let tl_b = make_plan(&sha_b);
        let order = tl_a.schedule().unwrap().order;
        let doc = super::Doc::load(&project.folder).unwrap();
        let idx = doc.find("Movie").unwrap();
        let lock0 = project.folder.lock().unwrap();
        let stand = doc.stand(&lock0);
        let first = super::video_timeline::shots_now(
            &tl_a,
            &order,
            &doc,
            &lock0,
            &stand,
            idx,
            &Default::default(), None,
        );
        let says_a = first.says["Seg_1"].clone();
        drop(lock0);

        project
            .folder
            .update_lock(|lock| {
                let held = lock.asset_mut("Movie", "video");
                held.list(Version {
                    id: super::new_key(),
                    number: super::folder::FILMS + 1,
                    files: [("video".to_owned(), vid_sha.clone())].into(),
                    of_shot: Some(super::folder::OfShot {
                        shot: "Seg_1".into(),
                        made_for: std::collections::BTreeMap::from([(says_a.key(), says_a.clone())]),
                        seq: 1,
                        frames: 120,
                        holds: 120,
                        offset: 0,
                        carry: 0,
                        asked: "ask-1".into(),
                    }),
                    ..Default::default()
                });
            })
            .unwrap();

        // A film of it is made, and its render still owes the others: it's begun.
        let owes = |key: &str| {
            let take = super::folder::Take { key: key.into(), ..Default::default() };
            project.folder.update_walk(|walk| { walk.walk.asks.clear(); walk.walk.asks.push(super::folder::Ask { takes: vec![take.clone()].into(), ..Default::default() }) }).unwrap();
            project.folder.lock().unwrap().has_a_film_begun(&["waits".to_owned()].into(), &|name| name == "rental")
        };
        assert!(owes("ask-1") && !owes("ask-2"));
        // Or its first shot is on its way, and not only in line.
        for (key, run, begun) in [("unsent", 0, false), ("waits", 7, false), ("goes", 7, true)] {
            let version = Version { of_shot: Some(super::folder::OfShot { asked: "ask-2".into(), ..Default::default() }), ..Default::default() };
            let sent = super::folder::Pending { kind: "video".into(), job: String::new(), ask: String::new(), asset: "Movie".into(), version, run, take: None, words: None, target: Default::default(), stopped: false, box_id: String::new() };
            project.folder.update_walk(|walk| { walk.pending.insert(key.into(), sent); }).unwrap();
            assert_eq!(owes("ask-2"), begun, "{key}");
        }
        // One that goes to another machine, by its name, isn't this one's.
        let elsewhere = |on: &str| {
            let target = super::folder::Target { on: vec![::api::calcifer::On::Machine(on.into())], ..Default::default() };
            let take = super::folder::Take { key: "ask-1".into(), target, ..Default::default() };
            project.folder.update_walk(|walk| { walk.walk.asks.clear(); walk.walk.asks.push(super::folder::Ask { takes: vec![take].into(), ..Default::default() }) }).unwrap();
            !project.folder.lock().unwrap().has_a_film_begun(&Default::default(), &|name| name == "rental")
        };
        assert!(elsewhere("local") && !elsewhere("rental"));
        project.folder.update_walk(|walk| walk.pending.clear()).unwrap();
        project.folder.update_walk(|walk| walk.walk.asks.clear()).unwrap();

        let lock1 = project.folder.lock().unwrap();
        let same_src = super::video_timeline::shots_now(
            &tl_a,
            &order,
            &doc,
            &lock1,
            &stand,
            idx,
            &Default::default(), None,
        );
        assert!(
            same_src.plays.contains_key("Seg_1"),
            "unchanged source must reuse film for Seg_1"
        );
        let changed_src = super::video_timeline::shots_now(
            &tl_b,
            &order,
            &doc,
            &lock1,
            &stand,
            idx,
            &Default::default(), None,
        );
        assert_ne!(
            says_a.inputs, changed_src.says["Seg_1"].inputs,
            "changing edit source must change film digest for Seg_1/seg-1"
        );
        assert!(
            !changed_src.plays.contains_key("Seg_1"),
            "changing edit source must invalidate cached film and trigger re-render"
        );
        api.down().await.unwrap();
    });
}

/// A box whose words say `<pickup:Quay>` goes on from the end of Quay's take, and its own take holds the new part alone. What the assistant wrote in
/// full beside them is sent as it stands.
#[test]
fn a_box_goes_on_from_the_one_its_words_name() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipped, as it needs ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let clip = root.path().join("quay.mp4");
        filmed(&clip, "testsrc2=", 5);
        let sha = project.folder.keep(&clip).unwrap();
        project.folder.measure(&mut project.folder.lock().unwrap()).unwrap();
        for (name, prompt) in [("Quay", "A quay."), ("Walk", "<pickup:Quay> She walks on.")] {
            let held = json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": prompt, "duration_s": 5}});
            assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(held.to_string()))).await.unwrap();
        }
        project.folder.update_lock(|lock| lock.asset_mut("Quay", "video").versions.push(Version { number: 1, files: [("video".to_owned(), sha.clone())].into(), ..Default::default() })).unwrap();
        // Written in full by the assistant before Quay had a take.
        assert!(super::vlm_routes::keep_expansion(&project.folder, "Walk", "<pickup:Quay> She walks on.", "summary:\n[video continuation] She walks on.\n\ndetailed_description:\n[Shot 1] The same take goes on without a cut.").unwrap());
        super::render(&api, &project.id, serde_json::from_value(json!({"names": ["Walk"], "on": ["rental"]})).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let (target, payload) = tokio::time::timeout(Duration::from_secs(60), plain_tests::first_run(&api, &project)).await.unwrap();
        assert!(target.contains("minimax-h3/generate"), "it's written in full already, so nothing rewrites it: {target}");
        assert_eq!((&payload["pickup"]["take"]["file"], &payload["pickup"]["take"]["own"], &payload["pickup"]["out_frame"]), (&json!(sha), &json!(false), &json!(120)), "{payload}");
        let said = payload["prompt"]["text"].as_str().or(payload["prompt"].as_str()).unwrap();
        assert!(said.trim().starts_with("summary:") && !said.contains("Quay"), "{said}");
        api.down().await.unwrap();
    });
}
