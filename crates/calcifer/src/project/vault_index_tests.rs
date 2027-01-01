//! What the index's files hold of an encrypted project, searched as plain bytes: its folder, and nothing else (cl-1598).
use super::*;
use super::super::db;
use locking_tests::{CleanupRoot, VAULT_TEST_SERIAL, hold, make_api, open_test_vault};

/// How often each of `texts` is in the files of the index in `folder`.
fn found<const N: usize>(folder: &FsPath, texts: &[String; N]) -> [usize; N] {
    let files = ["state.db", "state.db-wal", "state.db-shm"].map(|file| fs::read(folder.join(file)).unwrap_or_default());
    texts.each_ref().map(|text| files.iter().map(|file| file.windows(text.len()).filter(|part| *part == text.as_bytes()).count()).sum())
}

/// What a kill now leaves of the index in `folder`.
fn killed(folder: &FsPath, to: PathBuf) -> PathBuf {
    fs::create_dir(&to).unwrap();
    for file in ["state.db", "state.db-wal"] { fs::copy(folder.join(file), to.join(file)).unwrap(); }
    to
}

/// Three hundred other projects, plain ones, in the index.
fn crowded(api: &Api, base: &FsPath) {
    let store = api.calcifer.store();
    for name in (0..300).map(|n| format!("clip {n}")) {
        let (id, folder) = (fresh(), base.join("others").join(&name));
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join(db::DB), b"").unwrap();
        store.project_opened(&id, &name, &folder, None, None).unwrap();
        store.project_keyed(&id, &folder, &[], &[], false, crate::project::key::proposed(&name)).unwrap();
    }
}

fn row(api: &Api, root: &FsPath) -> crate::state::KnownProject {
    api.calcifer.store().known_projects().unwrap().into_iter().find(|entry| entry.path == root).unwrap()
}

/// A run of project `id` in `root`, submitted and ended.
async fn ran(api: &Arc<Api>, id: &str, root: &FsPath) {
    let store = api.projects.store(api, id).await.unwrap();
    let mut number = [0u8; 12];
    getrandom::fill(&mut number).unwrap();
    let run = crate::store::NewRun {
        project: Some(id.to_owned()), id: crate::RunId::mint(number), kind: ::api::calcifer::Kind::Here, target: "test/op".into(), hub: None,
        machine: None, pinned: true, spec: Default::default(), out_dir: crate::project::landing(root), warnings: vec![], inputs: vec![],
        wants: None, agreed: None, stays: vec![], batch: String::new(), job: None, task: crate::store::Task::None,
    };
    let (run, _) = store.submit("run", "digest", run).unwrap();
    store.settle(run.id.as_str(), &::api::machine::Outcome { status: "succeeded".into(), ..Default::default() }, 1).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_index_holds_nothing_of_an_encrypted_project() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = make_api(&base);
    crowded(&api, &base);
    let (index, store) = (api.machines.hubs.home().calcifer(), api.calcifer.store());
    let owner = async |key: &str| crate::api::keyed_project(&api, key).await.map_err(|refusal| refusal.0.into_code()).unwrap();
    for (n, locks) in [true, true, true, true, false].into_iter().enumerate() {
        let vault = open_test_vault(&api, &base, &format!("q w z r t y u x {n}"), "a passphrase of some length");
        let (before, key) = (row(&api, &vault.root), format!("HARBOUR{n}"));
        ran(&api, &vault.id, &vault.root).await;
        store.project_key_changed(&vault.id, &key).unwrap();
        assert_eq!((&before.id, owner(&before.key).await.as_ref(), owner(&key).await.as_ref()), (&vault.id, Some(&vault.id), Some(&vault.id)));
        assert_eq!(store.former_keys(&vault.id).unwrap(), std::slice::from_ref(&before.key));
        let texts = [vault.id.clone(), before.code, before.key, key];
        assert_eq!(found(&index, &texts), [0; 4], "unlocked, {n}");
        if locks {
            let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
            tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).unwrap();
            // What was still under way as it locked.
            store.project_key_changed(&vault.id, &texts[3]).unwrap();
            store.keep_purge_due(&vault.id, Some(1)).unwrap();
            assert_eq!((found(&index, &texts), owner(&texts[3]).await), ([0; 4], None), "locked, {n}");
        } else {
            let index = killed(&index, base.join("killed"));
            let next = crate::store::Store::open(&index.join("state.db")).unwrap();
            let known = next.known_projects().unwrap().into_iter().find(|entry| entry.path == vault.root).unwrap();
            assert_eq!((found(&index, &texts), known.id.starts_with(crate::project::LOCKED), next.key_owner(&texts[3]).unwrap()), ([0; 4], true, None));
        }
    }
}

/// A plain project with a run is encrypted while Calcifer runs: the index forgets what it knew of it, and has its folder once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_index_forgets_a_project_that_is_encrypted() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = make_api(&base);
    crowded(&api, &base);
    let (index, root) = (api.machines.hubs.home().calcifer(), base.join("q w z r t y u x"));
    let id = start_tests::made(&api, std::slice::from_ref(&root)).await.remove(0);
    ran(&api, &id, &root).await;
    let known = |entry: crate::state::KnownProject| [entry.id, entry.code, entry.key];
    let texts = known(row(&api, &root));
    assert!(texts[0] == id && !found(&index, &texts).contains(&0));

    // As its conversion leaves it: what was in its folder is in its view, and its keybag in its folder.
    start_tests::closed(&api);
    api.calcifer.retire_project(&id);
    let (view, _ended) = (base.join("view"), CleanupRoot { id: id.clone(), root: root.clone(), views: api.machines.hubs.home().vault_views().unwrap() });
    fs::rename(&root, &view).unwrap();
    fs::create_dir_all(root.join(BACKING)).unwrap();
    let created = Keybag::create(&id, SecretString::from("a passphrase of some length".to_owned())).unwrap();
    created.keybag.save(&root.join(KEYBAG_FILE)).unwrap();
    hold(&api, &root, &view, created.keybag, created.secret);
    let _open = api.projects.open(&api, &root).unwrap();
    assert_eq!((known(row(&api, &root)), found(&index, &texts)), (texts, [0; 3]));

    let whole = killed(&index, base.join("whole"));
    rusqlite::Connection::open(whole.join("state.db")).unwrap().query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(())).unwrap();
    assert_eq!(found(&whole, &[root.to_string_lossy().into_owned()]), [1]);
}

/// Closed, a project is known by its folder alone, also when it isn't locked: an unencrypted copy is still in its folder, or a change of
/// its storage failed once it was closed.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_closed_project_is_known_by_its_folder_alone() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = make_api(&base);
    // A provider that mounts nothing.
    let provider = api.machines.hubs.home().tools().join("securefs").join(project_mount::PROVIDER_VERSION).join("securefs");
    fs::create_dir_all(provider.parent().unwrap()).unwrap();
    fs::write(&provider, format!("#!/bin/sh\n[ \"$1\" = version ] && echo 'securefs v{}'\n", project_mount::PROVIDER_VERSION)).unwrap();
    platform::durable::set_mode(&provider, 0o700).unwrap();
    for (action, state) in [("lock", "storage_update_required"), ("decrypt", "locked"), ("rotate", "locked")] {
        let vault = open_test_vault(&api, &base, &format!("q w z r t {action}"), "a passphrase of some length");
        locking_tests::clocks_off(&vault.root);
        let known = row(&api, &vault.root);
        assert_eq!((&known.id, known.key.is_empty()), (&vault.id, false));
        if action == "lock" { locking_tests::change_left(&vault.root, None); }
        let mut ask = VaultAsk { action: action.into(), passphrase: Some("another of some length".into()), recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        let refused = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).map(|changed| changed.vault).unwrap_err();
        assert_eq!((held(&vault.root).is_none(), status(&vault.root).state.as_str()), (true, state), "{action}: {refused:?}");
        let now = row(&api, &vault.root);
        assert!(now.id.starts_with(crate::project::LOCKED) && now.code.is_empty() && now.key.is_empty(), "{action}: {now:?}");
    }
}

/// A project that moved with the folder above it, a link left in its place, has one row in the index and is found by its name: one opened
/// where it is now, and one that moved while it closed. A plain project's row stays, whatever else is at its path.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_moved_project_has_one_row() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for opened in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        let base = platform::durable::canonical(temp.path()).unwrap();
        let (was, now) = (base.join("was"), base.join("now/q w z r t"));
        fs::create_dir(&was).unwrap();
        let api = make_api(&base);
        let vault = open_test_vault(&api, &was, "q w z r t", "a passphrase of some length");
        let store = api.calcifer.store();
        let moved = || { fs::rename(&was, base.join("now")).unwrap(); std::os::unix::fs::symlink(base.join("now"), &was).unwrap(); };
        let rows = || store.known_projects().unwrap().into_iter().map(|known| known.path).collect::<Vec<_>>();
        let session = SESSIONS.lock().unwrap().remove(&vault.root).unwrap();
        let view = ROOTS.lock().unwrap().iter().find(|(_, root)| **root == vault.root).unwrap().0.clone();
        if opened {
            store.project_locked(&vault.id, &vault.root).unwrap();
            moved();
            SESSIONS.lock().unwrap().insert(now.clone(), session);
            ROOTS.lock().unwrap().insert(view.clone(), now.clone());
            crate::project::identify(&api, &view).unwrap();
        } else {
            moved();
            assert_eq!(rows(), [now.clone()]);
            store.project_locked(&vault.id, &vault.root).unwrap();
        }
        for _ in 0..2 { assert_eq!(rows(), [now.clone()], "opened: {opened}"); }
        assert_eq!(store.project_roots().unwrap().len(), 1, "opened: {opened}");
        assert_eq!(crate::project::named(&api, "q w z r t").unwrap(), now, "opened: {opened}");
        SESSIONS.lock().unwrap().remove(&now);
        ROOTS.lock().unwrap().remove(&view);

        let plain = ["clip one", "clip two"].map(|name| base.join(name));
        for folder in &plain {
            fs::create_dir(folder).unwrap();
            fs::write(folder.join(db::DB), b"").unwrap();
            store.project_opened(&fresh(), "clip", folder, None, None).unwrap();
        }
        store.project_moved(&plain[0], &plain[1]).unwrap();
        assert_eq!(rows().iter().filter(|path| **path == plain[1]).count(), 2);
    }
}

/// However many handles its folder had, an encrypted project has one row once it's opened.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_encrypted_project_has_one_row() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = make_api(&base);
    let store = api.calcifer.store();
    let root = base.join("q w z r t");
    store.write(|tx| {
        for id in ["locked-a", "locked-b"] { tx.execute("INSERT INTO projects (id, path) VALUES (?1, ?2)", [id, &root.to_string_lossy()])?; }
        Ok(())
    }).unwrap();
    let vault = open_test_vault(&api, &base, "q w z r t", "a passphrase of some length");
    let ids = || store.known_projects().unwrap().into_iter().map(|known| known.id).collect::<Vec<_>>();
    assert_eq!(ids(), [vault.id.clone()]);
    store.project_locked(&vault.id, &root).unwrap();
    assert_eq!(ids().len(), 1);
}

/// The view of an open project is its folder to the letter. With a slash more, a landed video's thumbnail was two jobs, drawn and put in place twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_open_view_is_its_project_to_the_letter() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let vault = open_test_vault(&make_api(&base), &base, "film", "a passphrase of some length");
    let views: Vec<_> = ROOTS.lock().unwrap().iter().filter(|(_, root)| **root == vault.root).map(|(view, _)| view.clone()).collect();
    assert!(!views.is_empty());
    for view in views {
        assert_eq!(logical(&view).as_os_str(), vault.root.as_os_str());
        assert_eq!(logical(&view.join("files")).as_os_str(), vault.root.join("files").as_os_str());
    }
}

/// Projects whose drive is away stay listed as they are, whoever looks: nothing passes for them, and nothing takes their place. Back, they
/// are what they were. Only a person takes one off the list, and only one that's away. One whose folder was deleted leaves it by itself.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn projects_out_of_reach_stay_listed() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = make_api(&base);
    let (drive, aside) = (base.join("drive"), base.join("aside"));
    let film = drive.join("film");
    fs::create_dir_all(&film).unwrap();
    crate::project::made_new(&api, &film, "film", false).unwrap();
    let vault = open_test_vault(&api, &drive, "diary", "a passphrase of some length");
    let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
    tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).map(drop).unwrap();

    let listed = async || {
        let list = crate::project::list(State(api.clone()), axum::extract::Query(serde_json::from_str("{}").unwrap())).await.map_err(|refused| refused.0).unwrap().0;
        let mut rows: Vec<_> = list.projects.into_iter().map(|one| (one.path, one.away, one.id, one.code, one.key)).collect();
        rows.sort();
        rows
    };
    let asked = async |named: &str| crate::project::address(State(api.clone()), Path(named.to_owned())).await.map(|found| found.0.id).map_err(|refused| refused.0.code.clone());
    let unlist = async |named: &str| crate::project::unlist(State(api.clone()), Path(named.to_owned())).await.map(drop).map_err(|refused| refused.0.code.clone());
    let away = || Err("project_out_of_reach".to_owned());
    let before = listed().await;
    let id = before[1].2.clone();
    assert_eq!((before.len(), &before[0].0, &before[1].0), (2, &vault.root, &film));
    assert_eq!(unlist("film").await, Err("project_reachable".to_owned()));

    // Not mounted: an empty folder is there, looked at more than once.
    fs::rename(&drive, &aside).unwrap();
    fs::create_dir(&drive).unwrap();
    for _ in 0..2 {
        let now = listed().await;
        assert!(now.len() == 2 && now.iter().all(|row| row.1) && now[1].2 == id && now[1].3 == before[1].3, "{now:?}");
        for named in [&id, &before[1].3, "film", &*film.to_string_lossy(), "diary", &*vault.root.to_string_lossy()] { assert_eq!(asked(named).await, away(), "{named}"); }
        assert_eq!(super::super::gone(&api, &id), Some(film.clone()));
        assert!(!super::super::nowhere(api.calcifer.store(), &id) && !super::super::nowhere(api.calcifer.store(), &vault.id));
        let new = serde_json::json!({ "path": film, "unencrypted": true }).to_string();
        let made = crate::project::open(State(api.clone()), Default::default(), None, Ok(new.into())).await.map(drop).map_err(|refused| refused.0.code.clone());
        assert_eq!(made.unwrap_err(), "project_out_of_reach");
        assert!(!film.exists());
    }
    fs::remove_dir(&drive).unwrap();
    fs::rename(&aside, &drive).unwrap();
    assert_eq!((listed().await, asked("film").await), (before.clone(), Ok(id.clone())));

    // Mounted, and not to be read.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |mode| fs::set_permissions(&drive, fs::Permissions::from_mode(mode)).unwrap();
        mode(0o000);
        // Root reads it all the same.
        if fs::read_dir(&drive).is_err() {
            assert!(listed().await.iter().all(|row| row.1));
            assert_eq!((asked("film").await, asked("diary").await), (away(), away()));
        }
        mode(0o700);
        assert_eq!(listed().await, before);
    }

    // Off the list, and back once it's opened from its folder.
    fs::rename(&drive, &aside).unwrap();
    fs::create_dir(&drive).unwrap();
    assert_eq!(unlist("film").await, Ok(()));
    assert_eq!(listed().await.into_iter().map(|row| row.0).collect::<Vec<_>>(), [vault.root.clone()]);
    assert_eq!(asked("film").await, Err("project_unknown".to_owned()));
    // The locked one may be it, for all that can be told now.
    assert!(!super::super::nowhere(api.calcifer.store(), &id));
    fs::remove_dir(&drive).unwrap();
    fs::rename(&aside, &drive).unwrap();
    assert_eq!(asked(&film.to_string_lossy()).await, Ok(id.clone()));
    assert_eq!(listed().await, before);

    fs::remove_dir_all(&film).unwrap();
    assert_eq!(listed().await, before[..1]);
    assert!(super::super::nowhere(api.calcifer.store(), &id));
}

/// Who knew a project's folder from before it was encrypted writes nothing there any more: a crop, a clip, or any other that asks for its
/// place. In the open view it's written.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_place_from_before_an_encryption_takes_nothing() {
    use crate::{private_io, runs::clip::{Clips, Range}};
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let (api, root) = (make_api(&base), base.join("harbour"));
    let id = start_tests::made(&api, std::slice::from_ref(&root)).await.remove(0);
    let before = api.projects.get(&api, &id).map_err(|refusal| refusal.0).unwrap();
    let clips = Clips { dir: before.folder.dir.join(private_io::OWN).join("clips"), home: api.machines.hubs.home().clone() };
    let (ffmpeg, film) = (clips.ffmpeg().await.unwrap(), base.join("film.mkv"));
    assert!(std::process::Command::new(&ffmpeg.ffmpeg).args(["-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=8:duration=1"]).arg(&film).status().unwrap().success());

    // As its conversion leaves it: what was in its folder is in its view, and its keybag in its folder.
    start_tests::closed(&api);
    let (view, _ended) = (base.join("view"), CleanupRoot { id: id.clone(), root: root.clone(), views: api.machines.hubs.home().vault_views().unwrap() });
    fs::rename(&root, &view).unwrap();
    fs::create_dir_all(root.join(BACKING)).unwrap();
    let created = Keybag::create(&id, SecretString::from("a passphrase of some length".to_owned())).unwrap();
    created.keybag.save(&root.join(KEYBAG_FILE)).unwrap();
    hold(&api, &root, &view, created.keybag, created.secret);
    let _open = api.projects.open(&api, &root).unwrap();
    let lies = || fs::read_dir(&root).unwrap().map(|entry| entry.unwrap().file_name()).collect::<BTreeSet<_>>();
    let was = lies();

    let cropped = crate::project::crop::Cropped { bytes: vec![1; 9], width: 1, height: 1, transparent: 0.0 };
    assert!(crate::project::crop::persist_cropped(&before.folder, "lantern", cropped).is_err());
    let access = admit_root(&root).await.unwrap();
    assert!(clips.cut("start", &film, Range::Frame(3), 8.0, &mut vec![], ffmpeg, access).await.is_err());
    assert!(private_io::place(&root.join("made-up/deeper")).is_err());
    assert_eq!(lies(), was);
    // Where the project is now it's written, and no change of its storage comes before that's done.
    let place = private_io::place(&view.join("made-up")).unwrap();
    assert!(view.join("made-up").is_dir());
    let other = root.clone();
    assert!(std::thread::spawn(move || try_transition(&other).is_none()).join().unwrap());
    drop(place);
    let other = root.clone();
    assert!(std::thread::spawn(move || try_transition(&other).is_some()).join().unwrap());
}
