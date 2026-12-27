//! An interval edit, from its render to the film it's put back into (cl-1580).
use std::time::Duration;

use axum::{body::Bytes, extract::{Path, State}};
use serde_json::json;

use super::{Landed, apply, files_room_tests::stage, folder::Version, plain_tests::deep, vault::{self, locking_tests::VAULT_TEST_SERIAL}};
use crate::store::RunJournal as _;

/// A clip of `seconds` that shows `pattern`.
fn filmed(at: &std::path::Path, pattern: &str, seconds: u32) {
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
        let (kept, _) = super::landed(&project.root, &landed, &dest).unwrap();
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
