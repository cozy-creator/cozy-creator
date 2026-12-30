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

/// A locked project from another computer is found by its folder: its page asks for the passphrase, and it's listed once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_locked_project_that_was_never_opened_here_is_found_by_its_folder() {
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = make_api(&base);
    let root = base.join("brought along");
    fs::create_dir_all(root.join(BACKING)).unwrap();
    let mut created = Keybag::create("project-brought-along", SecretString::from("a passphrase of some length".to_owned())).unwrap();
    let code = crate::project::code::derived("project-brought-along");
    created.keybag.set_code(&code).unwrap();
    created.keybag.save(&root.join(KEYBAG_FILE)).unwrap();
    for _ in 0..2 {
        let found = crate::project::address(State(api.clone()), Path(root.to_string_lossy().into_owned())).await.map_err(|refused| refused.0).unwrap().0;
        assert_eq!((found.id.as_str(), found.code.as_str(), found.vault.unwrap().state.as_str()), ("project-brought-along", code.as_str(), "locked"));
        assert_eq!(api.calcifer.store().known_projects().unwrap().iter().filter(|entry| entry.path == root).count(), 1);
        assert!(row(&api, &root).id.starts_with(crate::project::LOCKED));
    }
    // A folder without a project is refused: nothing is made in it, and it isn't listed.
    let empty = base.join("holiday pictures");
    fs::create_dir(&empty).unwrap();
    assert!(crate::project::address(State(api.clone()), Path(empty.to_string_lossy().into_owned())).await.is_err());
    assert!(fs::read_dir(&empty).unwrap().next().is_none() && api.calcifer.store().known_projects().unwrap().len() == 1);
}

/// A backup's folder never takes the place of the project it's a copy of, whether that's open, locked or decrypted here: it's refused with
/// where the project is, and opens once that's moved away.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_s_folder_leaves_the_project_it_was_made_of() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = make_api(&base);
    let asked = async |root: &FsPath| crate::project::address(State(api.clone()), Path(root.to_string_lossy().into_owned())).await.map(|found| found.0.id).map_err(|refused| refused.0);
    let copied = |root: &FsPath, name: &str| {
        let copy = base.join(name);
        fs::create_dir_all(copy.join(BACKING)).unwrap();
        fs::copy(root.join(KEYBAG_FILE), copy.join(KEYBAG_FILE)).unwrap();
        copy
    };
    let refused = async |copy: &FsPath, original: &FsPath| {
        let before: Vec<_> = api.calcifer.store().known_projects().unwrap().into_iter().map(|entry| (entry.id, entry.path)).collect();
        for _ in 0..2 {
            let error = asked(copy).await.unwrap_err();
            assert!(error.code == "vault_project_copy" && error.message.contains(&*original.to_string_lossy()), "{error:?}");
        }
        assert_eq!(api.calcifer.store().known_projects().unwrap().into_iter().map(|entry| (entry.id, entry.path)).collect::<Vec<_>>(), before);
    };

    let vault = open_test_vault(&api, &base, "diary", "a passphrase of some length");
    locking_tests::clocks_off(&vault.root);
    let copy = copied(&vault.root, "diary, backup");
    refused(&copy, &vault.root).await;
    // Kept by its folder all the same, it takes nothing from the one that's open.
    api.calcifer.store().project_locked(&vault.id, &copy).unwrap();
    let known = api.calcifer.store().known_projects().unwrap();
    assert!(known.len() == 2 && known.iter().any(|entry| entry.id == vault.id && entry.path == vault.root), "{known:?}");
    refused(&copy, &vault.root).await;
    assert!(held(&vault.root).is_some() && location(&api, &vault.id).unwrap() == vault.root);
    let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
    let root = location(&api, &vault.id).unwrap();
    tokio::task::block_in_place(|| operate(&api, &root, &mut ask, &mut Progress::quiet())).map(drop).unwrap();
    assert!(held(&vault.root).is_none());

    // Locked, it's still the one that's known, until it's moved away.
    refused(&copy, &vault.root).await;
    assert_eq!(asked(&vault.root).await.unwrap(), vault.id);
    fs::rename(&vault.root, base.join("elsewhere")).unwrap();
    assert_eq!(asked(&copy).await.unwrap(), vault.id);
    assert!(api.calcifer.store().known_projects().unwrap().iter().all(|entry| entry.path == copy));

    // One decrypted here since the copy was made.
    let (id, root) = ("project-decrypted-since", base.join("letters"));
    fs::create_dir(&root).unwrap();
    db::create(&root.join(db::DB), &db::Stored { written: super::super::written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    db::set_identity(&mut db::open(&root.join(db::DB)).unwrap(), &root.join(db::DB), id, "letters", Some(&crate::project::code::derived(id))).unwrap();
    api.calcifer.store().project_opened(id, "letters", &root, None, None).unwrap();
    let copy = base.join("letters, backup");
    fs::create_dir_all(copy.join(BACKING)).unwrap();
    let mut created = Keybag::create(id, SecretString::from("a passphrase of some length".to_owned())).unwrap();
    created.keybag.set_code(&crate::project::code::derived(id)).unwrap();
    created.keybag.save(&copy.join(KEYBAG_FILE)).unwrap();
    refused(&copy, &root).await;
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
