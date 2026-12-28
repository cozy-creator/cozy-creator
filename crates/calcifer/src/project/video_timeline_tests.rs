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

/// Shot division (`divide.rs`) remains strictly idle-machine-only (matching RC): when the only
/// ready machine holding Qwen-4 is busy running another render, `divide_shot` refuses immediately
/// with `DEFERRED` rather than piling up queued Batch runs on busy GPUs (`cl-1855`).
#[test]
fn divide_shot_refuses_immediately_when_no_machine_is_idle() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
        plain_tests::has_qwen4(&api);

        let made = json!({"name": "Walk", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "a walk"}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let shots = json!([
            {"id": "long", "start": 120, "end": 1560, "cut": true, "prompt": "A minute walk on the quay."}
        ]);
        let timeline = json!({"version": 1, "frames": 1560, "fps": {"num": 24, "den": 1}, "generate": shots});
        let body = Bytes::from(json!({"fields": {"video_timeline": timeline}}).to_string());
        assets::patch(State(api.clone()), Path((project.id.clone(), "Walk".to_owned())), Ok(body))
            .await
            .unwrap();

        // Mark `rental` busy with an active running render.
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let busy_id = api::ids::RunId::mint([21; 12]);
        store
            .submit(
                "busy-render",
                "busy-render",
                crate::store::NewRun {
                    project: Some(project.id.clone()),
                    id: busy_id.clone(),
                    kind: api::calcifer::Kind::Call,
                    target: "minimax-h3/generate".into(),
                    hub: None,
                    machine: Some("rental".into()),
                    pinned: true,
                    spec: api::machine::RunSpec { priority: api::machine::Priority::Normal, ..Default::default() },
                    out_dir: super::landing(&project.root),
                    warnings: vec![],
                    inputs: vec![],
                    wants: None,
                    agreed: None,
                    stays: vec![],
                    batch: String::new(),
                    job: None,
                    task: crate::store::Task::None,
                },
            )
            .unwrap();
        store.mark_sent(busy_id.as_str(), "rental").unwrap();
        store
            .accept(
                busy_id.as_str(),
                "rental",
                &serde_json::from_value(json!({"id": busy_id, "number": 1, "state": "running"})).unwrap(),
            )
            .unwrap();
        assert!(api.machines.ready("rental") && !api.machines.idle("rental"));

        let err = divide::divide_shot(
            State(api.clone()),
            Path((project.id.clone(), "Walk".into(), "long".into())),
            Ok(Bytes::from(json!({"on": ["rental"]}).to_string())),
        )
        .await
        .expect_err("divide_shot must refuse immediately when no ready machine is idle");
        assert_eq!(err.0.code, crate::vlm::DEFERRED);

        let divide_runs = store
            .runs(&RunFilter { limit: 10, ..Default::default() })
            .unwrap()
            .0
            .into_iter()
            .filter(|r| r.target.contains("prompt-enhancer/divide"))
            .count();
        assert_eq!(divide_runs, 0, "divide_shot must not queue onto a busy machine");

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
        save(json!([{"id": "a", "start": 0, "end": 360, "cut": true, "prompt": "One"}, {"id": "b", "start": 360, "end": 720, "cut": true, "prompt": "Two"}])).await;
        assert!(render().await.err().unwrap().0.message.contains("Only one shot"));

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
