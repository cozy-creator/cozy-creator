//! `cozy status --check-files`, and a run whose input is damaged (cl-1771).
use super::*;
use super::{brought_tests::Away, copied_tests::{asked_as, computer, off, project, until}};
use ::api::calcifer::project::{CheckFiles, DamagedFile, FilesToCheck};
use ::api::machine as v1;

/// `bytes` saved in the project as take `number` of `name`: the file.
fn take(open: &Project, name: &str, number: u32, bytes: &[u8]) -> PathBuf {
    let made = tempfile::Builder::new().suffix(".png").tempfile().unwrap();
    std::fs::write(made.path(), bytes).unwrap();
    let sha256 = open.folder.keep(made.path()).unwrap();
    open.folder.update_lock(|lock| {
        lock.asset_mut(name, "image").versions.push(Version { number, files: Files::from([("image".to_owned(), sha256.clone())]), ..Default::default() });
    }).unwrap();
    open.folder.path(&open.folder.lock().unwrap().files[&sha256].path).unwrap()
}

/// `bytes` written into the file at `path`, whatever its names, as nothing of Cozy's does.
fn damage(path: &FsPath, bytes: &[u8]) {
    platform::durable::set_mode(path, 0o600).unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// Another file in the place of the one at `path`.
fn replace(path: &FsPath, bytes: &[u8]) {
    std::fs::remove_file(path).unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// Every file checked, as the command asks: how many there were, how many requests it took, and what's damaged.
async fn checked(api: &Arc<Api>, open: &Project) -> (Option<FilesToCheck>, u64, u32, Vec<DamagedFile>) {
    let (mut asked, mut all, mut files, mut requests, mut damaged) = (CheckFiles::default(), None, 0, 0, vec![]);
    loop {
        let some = check_files::check(State(api.clone()), Path(open.id.clone()), Query(asked)).await.map_err(|refused| refused.0).unwrap().0;
        (files, requests) = (files + some.files, requests + 1);
        all = all.or(some.all);
        damaged.extend(some.damaged);
        if some.done { return (all, files, requests, damaged) }
        asked = CheckFiles { after: some.after };
    }
}

/// Every file is read, some with each request, and those that don't hold what they were saved with are named with their take.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_projects_damaged_files_are_found() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "damaged-files");
    let api = computer(temp.path());
    let open = api.projects.open(&api, &root).unwrap();
    let files: Vec<PathBuf> = ["one1", "two2", "three3", "four4", "five5"].iter().enumerate().map(|(i, bytes)| take(&open, "shot", i as u32 + 1, bytes.as_bytes())).collect();
    let all = Some(FilesToCheck { files: 5, bytes: 24 });
    let (whole, read, requests, damaged) = checked(&api, &open).await;
    assert_eq!((whole, read, damaged), (all, 5, vec![]));
    assert!(requests > 1, "one request read them all");

    damage(&files[1], b"\0\0\0\0");
    damage(&files[3], b"fo");
    let (_, read, _, mut damaged) = checked(&api, &open).await;
    damaged.sort_by(|a, b| a.of.cmp(&b.of));
    assert_eq!(read, 5);
    assert_eq!(damaged.iter().map(|file| (file.of.concat(), open.folder.path(&file.path).unwrap(), file.machine.clone())).collect::<Vec<_>>(), [("shot.2".to_owned(), files[1].clone(), None), ("shot.4".to_owned(), files[3].clone(), None)]);
    assert_eq!(std::fs::read(&files[1]).unwrap(), b"\0\0\0\0", "it changes nothing");
    off(&api).await;
}

/// One that a machine made and still has is said to be there too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_damaged_file_says_which_machine_may_still_have_it() {
    let away = Away::of("still-there", "text/plain", b"what it wrote".to_vec()).await;
    away.sends().send(away.bytes(0..13)).unwrap();
    assert_eq!(away.brings().await.unwrap(), Ok(()));
    let here = away.open.folder.path(&away.open.folder.lock().unwrap().files[&away.digest].path).unwrap();
    damage(&here, b"what it wr\0\0\0");
    let (.., damaged) = checked(&away.api, &away.open).await;
    assert_eq!(damaged.iter().map(|file| file.machine.as_deref()).collect::<Vec<_>>(), [Some("away")]);
    off(&away.api).await;
}

/// Runs whose input is damaged end, all that read it, and their reason names the take: the file isn't sent again and again. Once a sound copy is
/// in its place, the next run goes; and if only the staged one is damaged or gone, a run puts it right by itself.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn runs_whose_input_is_damaged_end() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "a-damaged-input");
    let api = computer(temp.path());
    let open = api.projects.open(&api, &root).unwrap();
    let bytes = vec![7; 300];
    let made = take(&open, "shot", 1, &bytes);
    let digest = ::api::ids::Digest::of(&bytes);
    let store = RunOwner::of(&open, &api.calcifer).store().unwrap();
    let inputs = store.input_root().unwrap();
    let stage = || crate::stage(&inputs, &v1::RunSpec::default(), &[crate::StagedInput { path: made.clone(), digest, length: 300 }], &[]).unwrap();
    vault::locking_tests::silent_machine(&api, "away", temp.path().join("away.key")).await;
    // As every engine does, it takes small files together.
    let node = v1::NodeStatus { phase: v1::NodePhase::Ready, version: ::api::release().into(), capabilities: vec![v1::node_cap::OBJECTS_BATCH.into()], ..Default::default() };
    api.machines.stream_test_frame("away", v1::StatusFrame { node, ..Default::default() });
    let send = async |objects: Vec<(::api::ids::Digest, u64)>| {
        let run = asked_as(&api, &root, Some("away"), None, objects);
        drop(api.projects.store(&api, &open.id).await.unwrap());
        run
    };
    let comes_to = async |run: crate::RunId, state: crate::store::State| {
        let row = || store.run(run.as_str()).unwrap().unwrap();
        until(|| row().state == state).await;
        row().reason.clone()
    };
    use crate::store::State::{Accepted, Settled};
    let objects = stage();
    damage(&made, &[0; 300]);
    // The first of them finds it damaged, the others find nothing there.
    let takes = [send(objects.clone()).await, send(objects.clone()).await, send(objects.clone()).await];
    for run in takes {
        let reason = comes_to(run, Settled).await.unwrap();
        assert!(reason.code == "input_damaged" && reason.message.contains("shot.1"), "{reason:?}");
    }
    let staged = inputs.join(hex::encode(digest.bytes()));
    assert!(!staged.exists());
    replace(&made, &bytes);
    comes_to(send(stage()).await, Accepted).await;
    // Only the staged one is damaged, then gone.
    replace(&staged, &[0; 300]);
    comes_to(send(objects.clone()).await, Accepted).await;
    assert_eq!(std::fs::read(&staged).unwrap(), bytes);
    std::fs::remove_file(&staged).unwrap();
    comes_to(send(objects).await, Accepted).await;
    assert_eq!(std::fs::read(&staged).unwrap(), bytes);
    assert_eq!(std::fs::read_dir(&inputs).unwrap().count(), 1, "nothing is left beside it");
    drop(store);
    off(&api).await;
}

/// `cozy run` with a project's file by its hash takes a sound one, and says the same of a damaged one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_by_hand_takes_no_damaged_file() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "damaged-by-hand");
    let api = computer(temp.path());
    let open = api.projects.open(&api, &root).unwrap();
    let file = take(&open, "shot", 4, b"what it was");
    let sha256 = ::api::ids::Digest::of(b"what it was");
    let holding = Holding::new(api.calcifer.clone(), root.clone());
    let memo = temp.path().join("digests");
    let ask = || async { holding.sound_file("image", &sha256.to_string(), Some(&memo)).await };
    assert_eq!(ask().await.unwrap().unwrap(), (file.clone(), sha256));
    damage(&file, b"what is it?");
    let why = ask().await.unwrap_err();
    assert!(why.code == "input_damaged" && why.message.starts_with("image can't be used: the file of shot.4 is damaged on this computer (files/"), "{why:?}");
    off(&api).await;
}

/// It's found out whether the files go together or alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_damaged_file_is_told_from_one_that_didnt_arrive() {
    let away = Away::of("damaged-input", "text/plain", b"x".to_vec()).await;
    let api = &away.api;
    let (sound, broken) = (take(&away.open, "shot", 1, b"a sound one"), take(&away.open, "shot", 2, b"a broken one"));
    damage(&broken, b"a br\0\0\0\0 one");
    let link = crate::link::Link::from_machine(Arc::new(crate::compute_machine::tests::FakeMachine::new("in-process://away")));
    let inputs = RunOwner::of(&away.open, &api.calcifer).store().unwrap().input_root().unwrap();
    for capabilities in [vec![], vec![v1::node_cap::OBJECTS_BATCH.to_owned()]] {
        api.machines.stream_test_frame("away", v1::StatusFrame { node: v1::NodeStatus { capabilities, ..Default::default() }, ..Default::default() });
        let send = |path: &FsPath, bytes: &[u8]| {
            let digest = ::api::ids::Digest::of(bytes);
            let length = bytes.len() as u64;
            crate::stage(&inputs, &v1::RunSpec::default(), &[crate::StagedInput { path: path.to_owned(), digest, length }], &[]).unwrap();
            let object = crate::Lacking { digest, length, path: inputs.join(hex::encode(digest.bytes())), name: "image".into(), held: vec![], staged: true };
            async { api.calcifer.lacking_to(&link, "away", vec![object], 1, crate::RUN, &|_| (), &|_| ()).await }
        };
        send(&sound, b"a sound one").await.unwrap();
        let ended = send(&broken, b"a broken one").await.unwrap_err();
        let crate::link::LinkError::Refused { code, message, remedy, next } = ended else { panic!("{ended:?}") };
        assert_eq!((code.as_str(), remedy.as_deref()), ("input_damaged", Some("Render shot.2 again, or put a sound copy of the file in its place.")));
        assert!(message.starts_with("image can't be used: the file of shot.2 is damaged on this computer (files/") && next == ["cozy status --check-files"], "{message}");
    }
    off(api).await;
}
