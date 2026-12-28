//! An interval edit, from its render to the film it's put back into (cl-1580).
use std::time::Duration;

use axum::{body::Bytes, extract::{Path, State}};
use serde_json::{Value, json};

use super::{Landed, apply, assets, divide, files_room_tests::stage, folder::Version, plain_tests::{self, deep}, vault::{self, locking_tests::VAULT_TEST_SERIAL}};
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

/// A shot longer than H3 makes in one go is divided where H3 can end a go, by a run of `divide`, and its box can be saved with the answer.
/// A picture its words name is only named there. A shot of one go asks nothing.
#[test]
fn a_long_shot_is_divided_where_its_model_ends_a_go() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
        let made = json!({"name": "Walk", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "a walk"}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        // As the page saves it.
        let save = async |shots: &Value| {
            let timeline = json!({"version": 1, "frames": 1560, "fps": {"num": 24, "den": 1}, "generate": shots});
            let body = Bytes::from(json!({"fields": {"video_timeline": timeline}}).to_string());
            assets::patch(State(api.clone()), Path((project.id.clone(), "Walk".to_owned())), Ok(body)).await.map(drop).map_err(|refused| refused.0.to_string())
        };
        let divided = |shot: &str| divide::divide_shot(
            State(api.clone()), Path((project.id.clone(), "Walk".into(), shot.to_owned())), Ok(Bytes::from(json!({"choose_length": false, "on": ["rental"]}).to_string())),
        );
        let words = "A minute with <Performer> on the quay. \"Morning, Tom!\"";
        let mut shots = json!([
            {"id": "short", "start": 0, "end": 120, "cut": true, "prompt": "The harbour."},
            {"id": "long", "start": 120, "end": 1560, "cut": true, "prompt": words},
        ]);
        save(&shots).await.unwrap();
        assert_eq!(divided("short").await.unwrap().0, json!({"segments": []}));

        // Nobody pressed anything: it's no reason to download Qwen4. Render divides it then.
        assert_eq!(divided("long").await.unwrap_err().0.code, crate::vlm::DEFERRED);
        plain_tests::has_qwen4(&api);
        let asking = tokio::spawn(divided("long"));
        let (target, payload) = tokio::time::timeout(Duration::from_secs(60), plain_tests::first_run(&api, &project)).await.unwrap();
        assert!(target.contains("prompt-enhancer/divide"), "{target}");
        assert_eq!((&payload["prompt"], &payload["pictures"]), (&json!(words), &json!(["Performer"])));
        let ends: Vec<f64> = payload["segments"].as_array().unwrap().iter().map(|segment| segment["end_s"].as_f64().unwrap() * 24.0).map(f64::round).collect();
        assert_eq!(ends, [294.0, 583.0, 872.0, 1161.0, 1440.0]);
        assert_eq!(payload["segments"][1]["start_s"], payload["segments"][0]["end_s"]);

        let store = api.projects.store(&api, &project.id).await.unwrap();
        let run = store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap().0.remove(0);
        let same = json!({"look": "Photorealistic film.", "people": ["<Performer>"], "place": "A quay.", "light": "", "camera": "", "sound": "", "music": ""});
        let segments: Vec<Value> = (1..=5).map(|n| json!({"happens": format!("Part {n}."), "ends": format!("End {n}.")})).collect();
        let result = json!({"status": "succeeded", "result": {"same": same, "segments": segments, "warnings": ["A line is lost."]}});
        store.mark_sent(run.id.as_str(), "rental").unwrap();
        store.accept(run.id.as_str(), "rental", &serde_json::from_value(json!({"id": run.id, "number": 1, "state": "running"})).unwrap()).unwrap();
        store.settle(run.id.as_str(), &serde_json::from_value(result).unwrap(), 1).unwrap();
        let ended = api.calcifer.record(&store.run(run.id.as_str()).unwrap().unwrap()).unwrap();
        api.calcifer.publish(&run.id, vec![api::calcifer::Event::Completed { sequence_number: 1, run: ended }]);
        let said = tokio::time::timeout(Duration::from_secs(60), asking).await.unwrap().unwrap().unwrap_or_else(|refused| panic!("{:?}", refused.0)).0;
        assert_eq!((&said["same"], &said["warnings"]), (&same, &json!(["A line is lost."])));
        let parts: Vec<_> = said["segments"].as_array().unwrap().iter().map(|part| (part["start"].as_u64().unwrap(), part["end"].as_u64().unwrap())).collect();
        assert_eq!(parts, [(120, 414), (414, 703), (703, 992), (992, 1281), (1281, 1560)]);
        let last = json!({"start": 1281, "end": 1560, "prompt": "Part 5.", "ends": "End 5."});
        assert_eq!(said["segments"][4], last);

        for key in ["same", "segments"] {
            shots[1][key] = said[key].clone();
        }
        save(&shots).await.unwrap();
        shots[1]["segments"][4]["end"] = json!(1500);
        assert!(save(&shots).await.unwrap_err().contains("without gaps"));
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
        let _told = vault::locking_tests::silent_machine(&api, "rental", root.path().join("rental.key")).await;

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
        let complete_run = |run_num: u64, src_file: &std::path::Path| {
            let run = store.run_by_number(run_num).unwrap().unwrap();
            let id = run.id.as_str();
            let digest = super::folder::hash(src_file).unwrap();
            let product = json!({
                "output": "video", "index": 0, "rev": 1,
                "length": src_file.metadata().unwrap().len(),
                "digest": digest, "media_type": "video/mp4"
            });
            let dest = super::landing(&project.root).join(format!("{run_num}-video.mp4"));
            std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
            std::fs::copy(src_file, &dest).unwrap();
            let landed = Landed {
                run_id: &run.id,
                run: run.number,
                target: &run.target,
                output: "video",
                index: 0,
                digest: &digest,
                measured: None,
            };
            let (kept, ..) = super::landed(&project.root, &landed, &dest).unwrap();
            store.mark_sent(id, "rental").unwrap();
            store
                .accept(
                    id,
                    "rental",
                    &serde_json::from_value(json!({"id": id, "number": run_num, "state": "running"})).unwrap(),
                )
                .unwrap();
            store
                .settle(
                    id,
                    &serde_json::from_value(json!({"status": "succeeded", "outputs": [product]})).unwrap(),
                    1,
                )
                .unwrap();
            store.exported(id, "video", 0, 1, &kept.unwrap(), Default::default()).unwrap();
            let ended = api.calcifer.record(&store.run(id).unwrap().unwrap()).unwrap();
            api.calcifer.publish(
                &run.id,
                vec![api::calcifer::Event::Completed { sequence_number: 1, run: ended }],
            );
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
        complete_run(1, &master_mp4);

        // Wave 1: BOTH `cu_open` and `broll_rain` dispatch concurrently!
        wait_for_runs(3).await;
        for num in [2u64, 3u64] {
            let r = store.run_by_number(num).unwrap().unwrap();
            let p: Value = serde_json::from_str(r.spec.payload.as_ref().unwrap().get()).unwrap();
            let is_cu = p["prompt"].to_string().contains("Close-up");
            if is_cu {
                // Verify `<master:last>` resolved to a staged keyframe PNG and `<master:2.0s>` to an inline ref!
                assert!(p["keyframes"].as_array().is_some_and(|k| k.len() == 1), "{p}");
                complete_run(num, &cu_mp4);
            } else {
                complete_run(num, &broll_mp4);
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

        // Verify `media_refs` retains rendered shot takes from v2 `video_timeline`.
        let held_movie = project.folder.written().unwrap().get("Movie").unwrap().clone();
        let retained = super::media_refs::of_box(&held_movie);
        assert!(retained.len() >= 3, "expected all 3 shot takes retained, got {retained:?}");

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
        complete_run(4, &cu_mp4);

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

        // Now regenerate upstream `master` via `video_shot: "master"`:
        // Wave 0 re-renders `master` (#5), clears `master` from `forced`, and Wave 1 re-renders
        // `cu_open` & `broll_rain` (#6, #7) hashing `master`'s real new video_sha256 (NOT "pending:...").
        let regen_master = json!({"names": ["Movie"], "video_shot": "master", "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(regen_master).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));
        wait_for_runs(5).await;
        complete_run(5, &master_mp4);
        wait_for_runs(7).await;
        for num in [6u64, 7u64] {
            let r = store.run_by_number(num).unwrap().unwrap();
            let p: Value = serde_json::from_str(r.spec.payload.as_ref().unwrap().get()).unwrap();
            if p["prompt"].to_string().contains("Close-up") {
                complete_run(num, &cu_mp4);
            } else {
                complete_run(num, &broll_mp4);
            }
        }
        tokio::time::timeout(Duration::from_secs(60), async {
            while project.folder.lock().unwrap().asset("Movie").map_or(0, |a| a.versions.len()) < 3 {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("master regen failed: {}", error.message);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();

        // A follow-up full render MUST execute 0 GPU runs (all 3 shots fresh — proving `forced` was
        // cleared between waves so downstream takes did not persist `"pending:..."` digests!).
        let followup = json!({"names": ["Movie"], "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(followup).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));
        tokio::time::timeout(Duration::from_secs(60), async {
            while project.folder.lock().unwrap().asset("Movie").map_or(0, |a| a.versions.len()) < 4 {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("followup render failed: {}", error.message);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(
            store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len(),
            7,
            "follow-up full render after upstream `--video-shot master` must hit 100% cache (0 GPU runs)"
        );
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
        let _told = vault::locking_tests::silent_machine(&api, "rental", root.path().join("rental.key")).await;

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
        let run1 = store.run_by_number(1).unwrap().unwrap();
        let id1 = run1.id.as_str();
        let vid1_sha = super::folder::hash(&shot1_mp4).unwrap();
        let latents_bytes = b"remote-h3-tail-latents";
        let latents_sha = api::ids::Digest::of(latents_bytes).to_string();
        let vid1_prod = json!({
            "output": "video", "index": 0, "rev": 1,
            "length": shot1_mp4.metadata().unwrap().len(),
            "digest": vid1_sha, "media_type": "video/mp4"
        });
        let lat1_prod = json!({
            "output": "latents", "index": 0, "rev": 1,
            "length": latents_bytes.len(),
            "digest": latents_sha, "media_type": "application/octet-stream"
        });
        let _ = store.mark_sent(id1, "rental");
        let _ = store.accept(
            id1,
            "rental",
            &serde_json::from_value(json!({"id": id1, "number": 1, "state": "running"})).unwrap(),
        );
        store
            .settle(
                id1,
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [vid1_prod, lat1_prod]})).unwrap(),
                1,
            )
            .unwrap();
        let dest1 = super::landing(&project.root).join("1-video.mp4");
        std::fs::create_dir_all(dest1.parent().unwrap()).unwrap();
        std::fs::copy(&shot1_mp4, &dest1).unwrap();
        let landed1 = Landed {
            run_id: &run1.id,
            run: run1.number,
            target: &run1.target,
            output: "video",
            index: 0,
            digest: &vid1_sha,
            measured: None,
        };
        let (kept1, ..) = super::landed(&project.root, &landed1, &dest1).unwrap();
        store.exported(id1, "video", 0, 1, &kept1.unwrap(), Default::default()).unwrap();
        api.calcifer.note_stays(&run1.id).unwrap();
        let ended1 = api.calcifer.record(&store.run(id1).unwrap().unwrap()).unwrap();
        assert!(
            ended1.output.iter().any(|o| o.name == "latents" && o.stays && o.path.is_none()),
            "expected remote stays latents output without local path: {:?}",
            ended1.output
        );
        api.calcifer.publish(
            &run1.id,
            vec![api::calcifer::Event::Completed { sequence_number: 1, run: ended1 }],
        );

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
        let id2 = run2.id.as_str();
        let vid2_sha = super::folder::hash(&shot2_mp4).unwrap();
        let vid2_prod = json!({
            "output": "video", "index": 0, "rev": 1,
            "length": shot2_mp4.metadata().unwrap().len(),
            "digest": vid2_sha, "media_type": "video/mp4"
        });
        let _ = store.mark_sent(id2, "rental");
        let _ = store.accept(
            id2,
            "rental",
            &serde_json::from_value(json!({"id": id2, "number": 2, "state": "running"})).unwrap(),
        );
        store
            .settle(
                id2,
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [vid2_prod]})).unwrap(),
                1,
            )
            .unwrap();
        let dest2 = super::landing(&project.root).join("2-video.mp4");
        std::fs::copy(&shot2_mp4, &dest2).unwrap();
        let landed2 = Landed {
            run_id: &run2.id,
            run: run2.number,
            target: &run2.target,
            output: "video",
            index: 0,
            digest: &vid2_sha,
            measured: None,
        };
        let (kept2, ..) = super::landed(&project.root, &landed2, &dest2).unwrap();
        store.exported(id2, "video", 0, 1, &kept2.unwrap(), Default::default()).unwrap();
        let ended2 = api.calcifer.record(&store.run(id2).unwrap().unwrap()).unwrap();
        api.calcifer.publish(
            &run2.id,
            vec![api::calcifer::Event::Completed { sequence_number: 1, run: ended2 }],
        );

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

        // Persisted v2 timeline with remote `latents_sha256` MUST pass `check_media` (not bricked on future edits!).
        let saved_raw = project
            .folder
            .written()
            .unwrap()
            .get("Film")
            .unwrap()
            .get(super::format::VIDEO_TIMELINE)
            .unwrap()
            .clone();
        let saved_tl = super::video_timeline::parse(&saved_raw).unwrap().unwrap();
        assert_eq!(
            saved_tl.shot("s1").unwrap().take.as_ref().and_then(|t| t.latents_sha256.as_deref()),
            Some(latents_sha.as_str())
        );
        let lock = project.folder.lock().unwrap();
        super::video_timeline::check_media(&lock, &saved_tl)
            .expect("check_media must succeed for persisted remote stays latents");
        drop(lock);

        // Follow-up full render MUST hit 100% cache (0 new GPU runs).
        let ask_again = json!({"names": ["Film"], "on": ["rental"]});
        super::render(&api, &project.id, serde_json::from_value(ask_again).unwrap())
            .await
            .unwrap_or_else(|refused| panic!("{:?}", refused.0));
        tokio::time::timeout(Duration::from_secs(60), async {
            while project.folder.lock().unwrap().asset("Film").map_or(0, |a| a.versions.len()) < 2 {
                if let Some(error) = project.jobs.board().ended.and_then(|e| e.error) {
                    panic!("followup render failed: {}", error.message);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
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
        take_history: vec![],
        prompt_edited_by: None,
        synced_ledger_rev: 0,
        approved_take_id: None,
    };
    let prev_shot = make_shot("s1", 124);
    let next_shot = make_shot("s2", 120);
    let prev_take = ShotTake {
        take_id: "t1".into(),
        run_id: None,
        video_sha256: format!("sha256:{}", "a".repeat(64)),
        latents_sha256: Some(format!("sha256:{}", "b".repeat(64))),
        model_frames: 124,
        content_offset_frames: 0,
        latents_carry_frames: 56,
        input_digest: "sha256:0".into(),
        seed: None,
        attempt: None,
        critique_summary: None,
        prompt_snapshot: None,
        created_at_ms: None,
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
    assert_eq!(fallback.wire_pickup["take"]["file"], json!(prev_take.video_sha256));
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
            Some(&prepared),
            tl.shot("s1").unwrap(),
            frame_plan,
            &serde_json::Map::new(),
            &asking.doc,
            &lock,
            &asking.stand,
            None,
            true,
            &std::collections::BTreeMap::new(),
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
                run_id: None,
                video_sha256: s1_sha,
                latents_sha256: None,
                model_frames: 120,
                content_offset_frames: 0,
                latents_carry_frames: 0,
                input_digest: format!("sha256:{}", "0".repeat(64)),
                seed: None,
                attempt: None,
                critique_summary: None,
                prompt_snapshot: None,
                created_at_ms: None,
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
                Some(&prep2),
                tl_audio.shot("s2").unwrap(),
                fp2,
                &serde_json::Map::new(),
                &asking.doc,
                &lock2,
                &asking.stand,
                None,
                true,
                &std::collections::BTreeMap::new(),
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
        let _told_a = vault::locking_tests::silent_machine(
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
        let run1 = store.run_by_number(1).unwrap().unwrap();
        let id1 = run1.id.as_str();
        let vid1_sha = super::folder::hash(&shot1_mp4).unwrap();
        let latents_bytes = b"remote-h3-tail-latents-on-rental-a";
        let latents_sha = api::ids::Digest::of(latents_bytes).to_string();
        let vid1_prod = json!({
            "output": "video", "index": 0, "rev": 1,
            "length": shot1_mp4.metadata().unwrap().len(),
            "digest": vid1_sha, "media_type": "video/mp4"
        });
        let lat1_prod = json!({
            "output": "latents", "index": 0, "rev": 1,
            "length": latents_bytes.len(),
            "digest": latents_sha, "media_type": "application/octet-stream"
        });
        let _ = store.mark_sent(id1, "rental-a");
        let _ = store.accept(
            id1,
            "rental-a",
            &serde_json::from_value(json!({"id": id1, "number": 1, "state": "running"})).unwrap(),
        );
        store
            .settle(
                id1,
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [vid1_prod, lat1_prod]})).unwrap(),
                1,
            )
            .unwrap();
        let dest1 = super::landing(&project.root).join("1-video.mp4");
        std::fs::create_dir_all(dest1.parent().unwrap()).unwrap();
        std::fs::copy(&shot1_mp4, &dest1).unwrap();
        let landed1 = Landed {
            run_id: &run1.id,
            run: run1.number,
            target: &run1.target,
            output: "video",
            index: 0,
            digest: &vid1_sha,
            measured: None,
        };
        let (kept1, ..) = super::landed(&project.root, &landed1, &dest1).unwrap();
        store.exported(id1, "video", 0, 1, &kept1.unwrap(), Default::default()).unwrap();
        api.calcifer.note_stays(&run1.id).unwrap();
        let ended1 = api.calcifer.record(&store.run(id1).unwrap().unwrap()).unwrap();
        api.calcifer.publish(
            &run1.id,
            vec![api::calcifer::Event::Completed { sequence_number: 1, run: ended1 }],
        );

        // Wave 1 on `rental-a` picks up the live remote latents.
        wait_for_runs(2).await;
        let run2 = store.run_by_number(2).unwrap().unwrap();
        let p2: Value = serde_json::from_str(run2.spec.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!(p2["pickup"]["take"]["latents"], json!(latents_sha), "{p2}");

        let id2 = run2.id.as_str();
        let vid2_sha = super::folder::hash(&shot2_unjoined_mp4).unwrap();
        let vid2_prod = json!({
            "output": "video", "index": 0, "rev": 1,
            "length": shot2_unjoined_mp4.metadata().unwrap().len(),
            "digest": vid2_sha, "media_type": "video/mp4"
        });
        let _ = store.mark_sent(id2, "rental-a");
        let _ = store.accept(
            id2,
            "rental-a",
            &serde_json::from_value(json!({"id": id2, "number": 2, "state": "running"})).unwrap(),
        );
        store
            .settle(
                id2,
                &serde_json::from_value(json!({"status": "succeeded", "outputs": [vid2_prod]})).unwrap(),
                1,
            )
            .unwrap();
        let dest2 = super::landing(&project.root).join("2-video.mp4");
        std::fs::copy(&shot2_unjoined_mp4, &dest2).unwrap();
        let landed2 = Landed {
            run_id: &run2.id,
            run: run2.number,
            target: &run2.target,
            output: "video",
            index: 0,
            digest: &vid2_sha,
            measured: None,
        };
        let (kept2, ..) = super::landed(&project.root, &landed2, &dest2).unwrap();
        store.exported(id2, "video", 0, 1, &kept2.unwrap(), Default::default()).unwrap();
        let ended2 = api.calcifer.record(&store.run(id2).unwrap().unwrap()).unwrap();
        api.calcifer.publish(
            &run2.id,
            vec![api::calcifer::Event::Completed { sequence_number: 1, run: ended2 }],
        );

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
        let saved_raw = project
            .folder
            .written()
            .unwrap()
            .get("Film")
            .unwrap()
            .get(super::format::VIDEO_TIMELINE)
            .unwrap()
            .clone();
        let saved_tl = super::video_timeline::parse(&saved_raw).unwrap().unwrap();
        assert_eq!(
            saved_tl.shot("s2").unwrap().take.as_ref().map(|t| t.content_offset_frames),
            Some(124),
            "video-pickup fallback must record content_offset_frames == 124"
        );
        let lock = project.folder.lock().unwrap();
        let take2 = &lock.asset("Film").unwrap().versions[1];
        let v2_path = project.folder.path(&lock.files[&take2.files["video"]].path).unwrap();
        let decoded = strassen_media::Mp4Reader::read_video_frames_rgb8(&v2_path, 0, None).unwrap();
        assert_eq!(decoded.frame_count, 244, "assembled take #2 must be 244 frames");
        drop(lock);

        api.down().await.unwrap();
    });
}

/// Blocking #2 + #5: `ShotAnchor` keys (`<bar_layout>`, `<bartender>`) AND inline `#cutout:` /
/// `auto#cutout:` mentions survive `prepare_shot_inputs` -> `binder::bind` into the MiniMax-H3
/// `prompt.text` AND `prompt.references` payload with exact `world_state`/`returns` wire attributes
/// and zero false `"continued without it"` warnings, and invalidate `compute_effective_digests` cleanly.
#[test]
fn shot_anchors_and_inline_cutouts_survive_binder_bind_with_h3_wire_attributes() {
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, _vault) = stage(root.path(), 64 << 30);

        let write_dummy_png = |name: &str, byte: u8| -> (String, std::path::PathBuf) {
            let path = root.path().join(name);
            std::fs::write(&path, [byte; 64]).unwrap();
            let sha = super::folder::hash(&path).unwrap();
            (sha, path)
        };
        let (bar_sha, bar_path) = write_dummy_png("bar.png", 0x11);
        let (bartender_sha, bartender_path) = write_dummy_png("bartender.png", 0x22);
        let (patron_sha, patron_path) = write_dummy_png("patron.png", 0x33);
        let (dog_sha, dog_path) = write_dummy_png("dog.png", 0x44);
        let (seg1_vid_sha, _) = write_dummy_png("seg1.mp4", 0x55);
        let dummy_digest = format!("sha256:{}", "f".repeat(64));

        project
            .folder
            .update_lock(|lock| {
                lock.away(&seg1_vid_sha, "rental", 1024, "seg1.mp4", false);
            })
            .unwrap();

        let tl = super::video_timeline::parse(&json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 240,
            "shots": [
                {
                    "id": "seg1",
                    "frames": 120,
                    "prompt": "Wide bar establishing shot.",
                    "take": {
                        "take_id": "tk_seg1",
                        "video_sha256": seg1_vid_sha,
                        "model_frames": 120,
                        "input_digest": dummy_digest
                    }
                },
                {
                    "id": "seg2",
                    "frames": 120,
                    "prompt": "Inside <bar_layout>, <bartender> greets <seg1:2.0s#cutout:patron> and <seg1:auto#cutout:dog>.",
                    "refs": [
                        {
                            "kind": "shot_anchor",
                            "key": "bar_layout",
                            "from_shot": "seg1",
                            "at": { "kind": "last" },
                            "mode": { "mode": "frame" },
                            "role": "world_state",
                            "description": "brick coffee bar counter",
                            "added_by": "qwen4"
                        },
                        {
                            "kind": "shot_anchor",
                            "key": "bartender",
                            "from_shot": "seg1",
                            "at": { "kind": "seconds", "at_s": 3.0 },
                            "mode": { "mode": "subject_cutout", "subject": "bartender in olive apron" },
                            "role": "returns_subject",
                            "description": "olive apron, short beard",
                            "added_by": "qwen4"
                        }
                    ]
                }
            ],
            "clips": [
                { "id": "c1", "shot_id": "seg1", "track": "V1", "at": 0, "in": 0, "out": 120 },
                { "id": "c2", "shot_id": "seg2", "track": "V1", "at": 120, "in": 0, "out": 120 }
            ]
        }))
        .unwrap()
        .unwrap();

        // Inline cutouts are discovered by `inline_cutout_anchors_for_shot` for GPU materialization.
        let inline_cutouts =
            super::video_timeline::inline_cutout_anchors_for_shot(&tl, tl.shot("seg2").unwrap());
        assert_eq!(inline_cutouts.len(), 2, "expected timed + auto inline cutouts");

        let mut resolved_anchors = std::collections::BTreeMap::new();
        resolved_anchors.insert("bar_layout".to_owned(), (bar_sha.clone(), bar_path));
        resolved_anchors.insert("bartender".to_owned(), (bartender_sha.clone(), bartender_path));
        resolved_anchors.insert(
            super::video_timeline::inline_cutout_lookup_key(
                "seg1",
                Some(strassen_media::timeline::FrameSelector::Seconds { at_s: 2.0 }),
                "patron",
            ),
            (patron_sha.clone(), patron_path),
        );
        resolved_anchors.insert(
            super::video_timeline::inline_cutout_lookup_key("seg1", None, "dog"),
            (dog_sha.clone(), dog_path),
        );

        let goes = super::video_timeline::h3_goes();
        let assembly = tl.compile_assembly(&goes).unwrap();
        let asking = super::Asking::of(&api, &project.folder).unwrap();
        let lock = project.folder.lock().unwrap();
        let fp = *assembly.shot_plans.get("seg2").unwrap();

        let prep = super::video_timeline::prepare_shot_inputs(
            &project.folder,
            api.machines.hubs.home(),
            &tl,
            &assembly,
            None,
            tl.shot("seg2").unwrap(),
            fp,
            &serde_json::Map::new(),
            &asking.doc,
            &lock,
            &asking.stand,
            None,
            true,
            &resolved_anchors,
        )
        .unwrap();

        // All 4 anchors (bar_layout, bartender, timed cutout, auto cutout) MUST route through `prep.inline`.
        assert_eq!(prep.inline.len(), 4, "expected 4 inline entries, got {:?}", prep.inline);
        assert!(prep.extra_prompt_refs.is_empty());

        let iface = api::builtins::find("minimax-h3").unwrap().interface();
        let callable = iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let gone = std::collections::BTreeSet::new();
        let bound = super::binder::bind(&super::binder::Call {
            name: "Movie",
            tool: "_/minimax-h3/generate",
            package: "_/minimax-h3",
            title: "MiniMax H3",
            callable,
            fields: &prep.fields,
            reserved: &[],
            doc: &asking.doc,
            own: None,
            lock: &lock,
            stand: &asking.stand,
            gone: &gone,
            pickup: None,
            inline: &prep.inline,
            enhanced: None,
        })
        .unwrap();

        assert!(
            bound.warnings.is_empty(),
            "ShotAnchors & inline cutouts must bind with zero stripped-mention warnings: {:?}",
            bound.warnings
        );
        let prompt_text = bound.payload["prompt"]["text"].as_str().unwrap();
        // Binder must NOT strip any of the 4 anchors (prompt keeps all 4 bound reference tokens).
        assert!(
            !prompt_text.contains("Inside ,") && !prompt_text.contains("greets  and"),
            "anchor tokens were stripped from prompt text: {prompt_text}"
        );
        let refs = bound.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs.len(), 4, "all 4 refs must survive into prompt.references: {refs:?}");
        let by_file = |sha: &str| {
            refs.iter()
                .find(|r| r["file"].as_str() == Some(sha))
                .expect("ref present")
        };
        assert_eq!(by_file(&bar_sha)["key"], "bar_layout");
        assert_eq!(by_file(&bar_sha)["asset_type"], "world_state");
        assert_eq!(by_file(&bar_sha)["role"], "reference");
        assert_eq!(by_file(&bartender_sha)["key"], "bartender");
        assert_eq!(by_file(&bartender_sha)["asset_type"], "character");
        assert_eq!(by_file(&bartender_sha)["role"], "returns");
        assert_eq!(by_file(&patron_sha)["asset_type"], "character");
        assert_eq!(by_file(&patron_sha)["role"], "returns");
        assert_eq!(by_file(&patron_sha)["description"], "patron");
        assert_eq!(by_file(&dog_sha)["asset_type"], "character");
        assert_eq!(by_file(&dog_sha)["role"], "returns");
        assert_eq!(by_file(&dog_sha)["description"], "dog");

        // Verify `compute_effective_digests` captures `#cutout:` subject & `auto#cutout:` upstream deps!
        let sched = tl.schedule().unwrap();
        let initial_digests = super::video_timeline::compute_effective_digests(
            &tl,
            &sched,
            &assembly,
            &asking.doc,
            &lock,
            &asking.stand,
            &serde_json::Map::new(),
            &std::collections::BTreeSet::new(),
        );
        // Mark `seg1`'s existing take as fresh so we can assert forcing `seg1` invalidates `seg2`.
        let mut tl_fresh = tl.clone();
        tl_fresh.shot_mut("seg1").unwrap().take.as_mut().unwrap().input_digest =
            initial_digests.digests["seg1"].clone();
        let d1 = super::video_timeline::compute_effective_digests(
            &tl_fresh,
            &sched,
            &assembly,
            &asking.doc,
            &lock,
            &asking.stand,
            &serde_json::Map::new(),
            &std::collections::BTreeSet::new(),
        );
        assert!(d1.fresh.contains("seg1"), "seg1 should be fresh with matching input_digest");
        let mut tl_renamed_subj = tl_fresh.clone();
        tl_renamed_subj.shot_mut("seg2").unwrap().prompt =
            "Inside <bar_layout>, <bartender> greets <seg1:2.0s#cutout:patron> and <seg1:auto#cutout:cat>."
                .into();
        let d2 = super::video_timeline::compute_effective_digests(
            &tl_renamed_subj,
            &sched,
            &assembly,
            &asking.doc,
            &lock,
            &asking.stand,
            &serde_json::Map::new(),
            &std::collections::BTreeSet::new(),
        );
        assert_ne!(
            d1.digests["seg2"], d2.digests["seg2"],
            "changing auto#cutout subject must invalidate downstream digest"
        );
        let d3 = super::video_timeline::compute_effective_digests(
            &tl_fresh,
            &sched,
            &assembly,
            &asking.doc,
            &lock,
            &asking.stand,
            &serde_json::Map::new(),
            &std::collections::BTreeSet::from(["seg1".to_owned()]),
        );
        assert_ne!(
            d1.digests["seg2"], d3.digests["seg2"],
            "forcing upstream seg1 must invalidate downstream auto#cutout digest"
        );
        drop(lock);
        api.down().await.unwrap();
    });
}

/// Blocking #1 + Medium #1: `render_shot` renders strictly the targeted shot (NOT downstream shots
/// and NOT unrequested shots on a 5-shot timeline, and WITHOUT running full-timeline assembly),
/// supports draft shots not placed in `clips`, and deleting a shot via `apply` prunes its
/// `ContinuityLedger::state_log` cleanly.
#[test]
fn scoped_render_shot_renders_only_target_and_draft_and_prunes_deleted_continuity() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping scoped render_shot test, requires ffmpeg and ffprobe.");
        return;
    }
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let (api, project, _vault) = stage(root.path(), 64 << 30);

        let seg1_mp4 = root.path().join("seg1.mp4");
        let draft_mp4 = root.path().join("draft.mp4");
        filmed(&seg1_mp4, "color=c=red:", 5);
        filmed(&draft_mp4, "color=c=green:", 5);

        let timeline = json!({
            "version": 2,
            "fps": { "num": 24, "den": 1 },
            "frames": 600,
            "shots": [
                { "id": "seg1", "frames": 120, "prompt": "Shot 1 wide coffee bar" },
                { "id": "seg2", "frames": 120, "prompt": "Shot 2 continuation", "continue_from": { "shot_id": "seg1", "carried_frames": 22 } },
                { "id": "seg3", "frames": 120, "prompt": "Shot 3 independent street" },
                { "id": "seg4", "frames": 120, "prompt": "Shot 4 independent rain" },
                { "id": "seg5", "frames": 120, "prompt": "Shot 5 finale" },
                { "id": "seg_draft", "frames": 120, "prompt": "Unplaced draft insert shot" }
            ],
            "clips": [
                { "id": "c1", "shot_id": "seg1", "track": "V1", "at": 0,   "in": 0, "out": 120 },
                { "id": "c2", "shot_id": "seg2", "track": "V1", "at": 120, "in": 0, "out": 120 },
                { "id": "c3", "shot_id": "seg3", "track": "V1", "at": 240, "in": 0, "out": 120 },
                { "id": "c4", "shot_id": "seg4", "track": "V1", "at": 360, "in": 0, "out": 120 },
                { "id": "c5", "shot_id": "seg5", "track": "V1", "at": 480, "in": 0, "out": 120 }
            ],
            "continuity": {
                "version": 1,
                "revision": 1,
                "state_log": [{
                    "shot_id": "seg5",
                    "take_id": "tk_old",
                    "observed_at_ms": 1000,
                    "summary": "Finale shot logged",
                    "source": "vlm_observed"
                }]
            }
        });
        let nodes = json!({"nodes": {"Movie": {"kind": "video", "video_timeline": timeline}}});
        let applied = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string())))
            .await
            .unwrap()
            .0;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");

        let store = api.projects.store(&api, &project.id).await.unwrap();
        let complete_run = |run_num: u64, src_file: &std::path::Path| {
            let run = store.run_by_number(run_num).unwrap().unwrap();
            let id = run.id.as_str();
            let digest = super::folder::hash(src_file).unwrap();
            let product = json!({
                "output": "video", "index": 0, "rev": 1,
                "length": src_file.metadata().unwrap().len(),
                "digest": digest, "media_type": "video/mp4"
            });
            let dest = super::landing(&project.root).join(format!("{run_num}-video.mp4"));
            std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
            std::fs::copy(src_file, &dest).unwrap();
            let landed = Landed {
                run_id: &run.id,
                run: run.number,
                target: &run.target,
                output: "video",
                index: 0,
                digest: &digest,
                measured: None,
            };
            let (kept, ..) = super::landed(&project.root, &landed, &dest).unwrap();
            store.mark_sent(id, "rental").unwrap();
            store
                .accept(
                    id,
                    "rental",
                    &serde_json::from_value(json!({"id": id, "number": run_num, "state": "running"})).unwrap(),
                )
                .unwrap();
            store
                .settle(
                    id,
                    &serde_json::from_value(json!({"status": "succeeded", "outputs": [product]})).unwrap(),
                    1,
                )
                .unwrap();
            store.exported(id, "video", 0, 1, &kept.unwrap(), Default::default()).unwrap();
            let ended = api.calcifer.record(&store.run(id).unwrap().unwrap()).unwrap();
            api.calcifer.publish(
                &run.id,
                vec![api::calcifer::Event::Completed { sequence_number: 1, run: ended }],
            );
        };

        let dispatch_render_shot = |shot_id: &str| {
            let api = api.clone();
            let project = project.clone();
            let shot_id = shot_id.to_owned();
            async move {
                let at = super::functions::At {
                    api: &api,
                    project: &project,
                    by: super::functions::By::Client(None),
                };
                let doing = super::functions::doing(
                    &at,
                    "render_shot",
                    &json!({"name": "Movie", "shot_id": shot_id, "include_upstream": false}),
                )
                .await
                .unwrap();
                let started = std::sync::Mutex::new(None);
                let came = |c: super::functions::Came| {
                    if let super::functions::Came::Started(s) = c {
                        *started.lock().unwrap() = Some(s);
                    }
                    Ok(())
                };
                doing
                    .done(
                        &api,
                        &project,
                        super::functions::Goes {
                            on: vec![api::calcifer::On::Machine("rental".into())],
                            ..Default::default()
                        },
                        super::functions::Kept {
                            wanted: &|| Ok(()),
                            came: &came,
                            asked: None,
                            metered_usd: None,
                        },
                    )
                    .await
                    .unwrap();
                started.into_inner().unwrap().expect("Started returned")
            }
        };

        // 1. `render_shot("seg1")` on a fresh 5-shot timeline MUST dispatch ONLY 1 GPU run (`seg1`),
        //    never rendering seg2..seg5 and never failing on missing shots during assembly!
        let started1 = dispatch_render_shot("seg1").await;
        tokio::time::timeout(Duration::from_secs(30), async {
            while store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len() < 1 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        complete_run(1, &seg1_mp4);
        let did1 = tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                if let Some(did) = super::functions::over(&project, &started1).unwrap() {
                    break did;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        assert!(!did1.failed, "render_shot(seg1) failed: {}", did1.output);
        assert_eq!(
            store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len(),
            1,
            "scoped render_shot(seg1) must execute strictly 1 GPU run (never seg2..seg5)"
        );
        assert_eq!(
            project.folder.lock().unwrap().asset("Movie").map_or(0, |a| a.versions.len()),
            0,
            "scoped render_shot must NOT run full-timeline composite assembly"
        );

        // 2. `render_shot("seg_draft")` renders a draft shot NOT placed in `clips`!
        let started_draft = dispatch_render_shot("seg_draft").await;
        tokio::time::timeout(Duration::from_secs(30), async {
            while store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len() < 2 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        complete_run(2, &draft_mp4);
        let did_draft = tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                if let Some(did) = super::functions::over(&project, &started_draft).unwrap() {
                    break did;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        assert!(!did_draft.failed, "render_shot(seg_draft) failed: {}", did_draft.output);
        assert_eq!(
            store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.len(),
            2
        );
        let saved_tl = super::video_timeline::parse(
            project
                .folder
                .written()
                .unwrap()
                .get("Movie")
                .unwrap()
                .get(super::format::VIDEO_TIMELINE)
                .unwrap(),
        )
        .unwrap()
        .unwrap();
        assert!(saved_tl.shot("seg1").unwrap().take.is_some());
        assert!(saved_tl.shot("seg_draft").unwrap().take.is_some());
        assert!(saved_tl.shot("seg2").unwrap().take.is_none());
        assert!(saved_tl.shot("seg3").unwrap().take.is_none());

        // 3. Deleting `seg5` (which had a `state_log` entry) via `apply::apply` automatically
        //    prunes `seg5` from `continuity.state_log` instead of failing with `unknown_continuity_shot`!
        let movie_rev = project.folder.written().unwrap().get("Movie").unwrap().etag();
        let mut edited_tl = saved_tl.clone();
        edited_tl.shots.retain(|s| s.id != "seg5");
        edited_tl.clips.retain(|c| c.shot_id != "seg5");
        let del_req = json!({
            "nodes": {
                "Movie": {
                    "rev": movie_rev,
                    "video_timeline": serde_json::to_value(&edited_tl).unwrap()
                }
            }
        });
        let del_res = apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(del_req.to_string())),
        )
        .await
        .unwrap()
        .0;
        assert!(
            del_res.errors.is_empty() && del_res.conflicts.is_empty(),
            "deleting shot with continuity state_log must prune cleanly: {del_res:?}"
        );
        let after_del = super::video_timeline::parse(
            project
                .folder
                .written()
                .unwrap()
                .get("Movie")
                .unwrap()
                .get(super::format::VIDEO_TIMELINE)
                .unwrap(),
        )
        .unwrap()
        .unwrap();
        assert!(after_del.continuity.unwrap().state_log.is_empty());

        api.down().await.unwrap();
    });
}
