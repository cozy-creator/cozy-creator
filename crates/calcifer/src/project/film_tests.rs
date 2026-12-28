//! The films at a project's root as an approval leaves them, over the handlers the page and the CLI ask.
use axum::{body::Bytes, extract::{Path, State}};
use serde_json::json;
use sha2::{Digest as _, Sha256};

use super::{apply, assets, nodes, folder::{self, File, Files, Version}, plain_tests::stage};

/// An approval reads its own box's film, and no other's: a project's films may be many and long.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_approval_reads_only_its_own_boxs_film() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = stage(root.path()).await;
    let dir = project.folder.dir.clone();
    let film = |name: &str, number: u32| format!("{name}, film {number}").into_bytes();
    let boxes = ["Harvest", "Regatta", "Snowfall"];
    for name in boxes {
        let made = json!({"name": name, "exact": true, "kind": "video", "tool": "cozy/edit", "fields": {}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let versions: Vec<Version> = [1, 2].map(|number| {
            let kept = [("video", "mp4", film(name, number)), ("timeline", "otio", format!("{name}, cut {number}").into_bytes())].map(|(field, ext, bytes)| {
                let hash = hex::encode(Sha256::digest(&bytes));
                let (sha256, path) = (format!("sha256:{hash}"), format!("{}/{hash}.{ext}", folder::FILES));
                std::fs::write(dir.join(&path), bytes).unwrap();
                project.folder.update_lock(|lock| { lock.files.insert(sha256.clone(), File { sha256: sha256.clone(), path, here: true, ..Default::default() }); }).unwrap();
                (field.to_owned(), sha256)
            });
            Version { number, files: Files::from(kept), ..Default::default() }
        }).into();
        project.folder.update_lock(|lock| lock.asset_mut(name, "video").versions.extend(versions)).unwrap();
        std::fs::write(dir.join(format!("{name}.mp4")), film(name, 2)).unwrap();
        std::fs::write(dir.join(format!("{name}.otio")), format!("{name}, cut 2")).unwrap();
    }
    let read = || {
        let mut read = folder::HASHED.lock().unwrap();
        let ours = read.iter().filter(|path| path.parent() == Some(&dir)).map(|path| path.file_name().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>();
        read.retain(|path| !path.starts_with(&dir));
        ours
    };
    let approve = async |name: &str, version: &str| {
        let asked = Bytes::from(json!({"name": name, "version": version}).to_string());
        let _ = super::approve(State(api.clone()), Path(project.id.clone()), Ok(asked)).await.map_err(|refused| refused.0).unwrap();
        read()
    };
    let unpin = async |name: &str| {
        let _ = super::unpin(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"name": name}).to_string()))).await.map_err(|refused| refused.0).unwrap();
        read()
    };
    let applied = async |name: &str, approved: u32| {
        let held = serde_json::to_value(nodes::nodes_of(&api, &project, &[name.to_owned()], nodes::Shown::Some).await.unwrap()).unwrap();
        let asked = json!({"nodes": {name: {"rev": held["nodes"][name]["rev"], "approved": approved}}});
        let answer = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(asked.to_string()))).await.map_err(|refused| refused.0).unwrap().0;
        assert!(answer.applied, "{answer:?}");
        read()
    };
    let at_root = |name: &str| std::fs::read(dir.join(format!("{name}.mp4"))).unwrap();
    read();

    assert_eq!(approve("Performer", "1").await, Vec::<String>::new(), "a picture's approval");
    assert_eq!(unpin("Performer").await, Vec::<String>::new());

    assert_eq!(approve("Regatta", "1").await, ["Regatta.mp4"]);
    assert_eq!(boxes.map(at_root), [film("Harvest", 2), film("Regatta", 1), film("Snowfall", 2)]);
    assert_eq!(std::fs::read(dir.join("Regatta.otio")).unwrap(), b"Regatta, cut 1");
    assert_eq!(unpin("Regatta").await, ["Regatta.mp4"]);
    assert_eq!(boxes.map(at_root), boxes.map(|name| film(name, 2)));

    assert_eq!(applied("Snowfall", 1).await, ["Snowfall.mp4"]);
    assert_eq!(boxes.map(at_root), [film("Harvest", 2), film("Regatta", 2), film("Snowfall", 1)]);
}
