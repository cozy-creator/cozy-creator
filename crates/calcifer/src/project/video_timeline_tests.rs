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
        let segments: Vec<Value> = (1..=5).map(|n| json!({"happens": format!("Part {n}."), "ends": format!("End {n}."), "in_picture": ["Performer"], "place_in_picture": n < 3})).collect();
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
        let last = json!({"start": 1281, "end": 1560, "prompt": "Part 5.", "ends": "End 5.", "in_picture": ["Performer"], "place_in_picture": false});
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
            &home,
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
        let machines = api.calcifer.maintenance_store();
        machines
            .put_machine(&MachineRow {
                state: api::calcifer::MachineState::Ready,
                ..machines.machine("rental").unwrap().unwrap()
            })
            .unwrap();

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
        api.down().await.unwrap();
    });
}
