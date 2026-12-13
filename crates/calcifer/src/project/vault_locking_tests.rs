//! Unit tests for the vault locking & `POST /v1/down` / `SIGTERM` state machine.
use super::*;
use super::super::{db, written};

static VAULT_TEST_SERIAL: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

struct TestVault {
    id: String,
    root: PathBuf,
    passphrase: String,
    mount: TestMount,
    _guard: CleanupRoot,
}

struct CleanupRoot {
    id: String,
    root: PathBuf,
}

impl Drop for CleanupRoot {
    fn drop(&mut self) {
        SESSIONS.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        ROOTS.lock().unwrap_or_else(PoisonError::into_inner).retain(|_, logical| logical != &self.root);
        HOLDING.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        LOCK_NEXT.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        TRUSTED_KEYS.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        KEY_ROOTS.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.id);
        LOCKING.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        ASKED.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        OWED_SAID.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        INDEX_SAID.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        forget_said(&self.root);
    }
}

fn make_api(base: &FsPath) -> Arc<Api> {
    let home = platform::paths::Home::under(&base.join("cozy-home"));
    home.open().unwrap();
    fs::create_dir_all(home.calcifer()).unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config {
        hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(),
        ..Default::default()
    };
    let machines = crate::machines::Machines::start(calcifer.clone(), home, base, &config);
    Api::new(calcifer, machines, "vault-locking-test")
}

fn open_test_vault(api: &Arc<Api>, base: &FsPath, name: &str, passphrase: &str) -> TestVault {
    let root = platform::durable::canonical(base).unwrap().join(name);
    fs::create_dir_all(root.join(BACKING)).unwrap();
    let id = format!("vault-test-{name}-{}", fresh());
    let created = Keybag::create(&id, SecretString::from(passphrase.to_owned())).unwrap();
    created.keybag.save(&root.join(KEYBAG_FILE)).unwrap();

    // Runtime dir has an empty `view` subdir so `retire_runtime` removes it cleanly on unmount,
    // while `view` holds the live test SQLite project database across the session.
    let runtime = project_runtime(&root).unwrap();
    fs::create_dir_all(runtime.join("view")).unwrap();
    let view = platform::durable::canonical(base).unwrap().join(format!("mounted-{name}-{}", fresh()));
    fs::create_dir_all(&view).unwrap();
    let db_path = view.join(db::DB);
    db::create(&db_path, &db::Stored { written: written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    {
        let mut conn = db::open(&db_path).unwrap();
        let code = super::super::code::derived(&id);
        db::set_identity(&mut conn, &db_path, &id, name, Some(&code)).unwrap();
        conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);").unwrap();
    }

    let mount = TestMount {
        view: view.clone(),
        mounted: Arc::new(AtomicBool::new(true)),
        busy_unmount: Arc::new(AtomicBool::new(false)),
        forced_end: Arc::new(AtomicBool::new(false)),
    };
    ROOTS.lock().unwrap().insert(view.clone(), root.clone());
    TRUSTED_KEYS.lock().unwrap().insert(root.clone(), created.keybag.clone());
    KEY_ROOTS.lock().unwrap().insert(id.clone(), root.clone());
    let now = super::super::now_ms();
    let session = Session {
        identity: MountIdentity(Arc::new(())),
        mount: SessionMount::Test(mount.clone()),
        secret: created.secret,
        keybag: created.keybag,
        idle: DEFAULT_IDLE,
        maximum: 0,
        timer: timer(DEFAULT_IDLE, 0),
        active_ms: now,
        began_ms: now,
        closing: false,
        readable: Arc::new(AtomicBool::new(true)),
        runtime,
        _folder: None,
    };
    SESSIONS.lock().unwrap().insert(root.clone(), Arc::new(Mutex::new(session)));
    api.calcifer.store().project_opened(&id, name, &root, None, None).unwrap();
    let opened = api.projects.open(api, &root).unwrap();
    let owner = super::super::RunOwner::of(&opened, &api.calcifer);
    let store = owner.store().unwrap();
    api.calcifer.attach_project(&store).unwrap();
    TestVault {
        id: id.clone(),
        root: root.clone(),
        passphrase: passphrase.to_owned(),
        mount,
        _guard: CleanupRoot { id, root },
    }
}

fn insert_active_here_run(api: &Arc<Api>, vault: &TestVault) -> (crate::RunId, u64, crate::Driving) {
    let project = api.projects.open(api, &vault.root).unwrap();
    let owner = super::super::RunOwner::of(&project, &api.calcifer);
    let store = owner.store().unwrap();
    let mut bytes = [0u8; 12];
    getrandom::fill(&mut bytes).unwrap();
    let run_id = crate::RunId::mint(bytes);
    let new = crate::store::NewRun {
        project: Some(vault.id.clone()),
        id: run_id.clone(),
        kind: api::calcifer::Kind::Here,
        target: "test/op".into(),
        hub: None,
        machine: None,
        pinned: true,
        spec: api::machine::RunSpec::default(),
        out_dir: super::super::landing(&vault.root),
        warnings: vec![],
        inputs: vec![],
        wants: None,
        agreed: None,
        stays: vec![],
        batch: String::new(),
        job: None,
        task: crate::store::Task::None,
    };
    let key = format!("idem-{}", run_id.as_str());
    let (row, fresh) = store.submit(&key, "digest-1", new).unwrap();
    assert!(fresh);
    api.calcifer.attach_project(&store).unwrap();
    let driving = api.calcifer.test_driving(&run_id);
    (run_id, row.number, driving)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn down_refuses_busy_vault_without_marking_closing() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "busy-single", "secret-passphrase-1");
    let (_run_id, _num, _driving) = insert_active_here_run(&api, &vault);

    let err = api.down().await.expect_err("down must refuse while a run is active");
    assert_eq!(err.kind, Kind::Conflict);
    assert_eq!(err.code, "project_busy");
    assert!(!err.message.contains("it locks once that's done"), "abortable down must not lie that it will lock: {}", err.message);

    // Session must remain cleanly unlocked with no closing/holding/lock_next pollution.
    assert_eq!(status(&vault.root).state, "unlocked");
    assert!(view(&vault.root).is_ok());
    assert!(readable_token(&vault.root).is_some_and(|t| t.load(Ordering::Acquire)));
    assert!(!HOLDING.lock().unwrap().contains_key(&vault.root));
    assert!(!LOCK_NEXT.lock().unwrap().contains_key(&vault.root));
    assert!(!api.is_stopping().await, "abortable down must re-open admission on refusal");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn down_preflight_is_all_or_nothing_across_multiple_vaults() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    // "a-idle" sorts before "b-busy" in BTreeMap SESSIONS.
    let idle_vault = open_test_vault(&api, temp.path(), "a-idle", "secret-passphrase-a");
    let busy_vault = open_test_vault(&api, temp.path(), "b-busy", "secret-passphrase-b");
    let (_run_id, _num, _driving) = insert_active_here_run(&api, &busy_vault);

    let err = api.down().await.expect_err("down must refuse if any vault is busy");
    assert_eq!(err.kind, Kind::Conflict);
    assert_eq!(err.code, "project_busy");

    // Neither the earlier idle vault nor the busy vault may be closed or marked closing.
    assert!(held(&idle_vault.root).is_some(), "earlier idle vault must not have been closed");
    assert!(held(&busy_vault.root).is_some(), "busy vault must still be open");
    assert_eq!(status(&idle_vault.root).state, "unlocked");
    assert_eq!(status(&busy_vault.root).state, "unlocked");
    assert!(view(&idle_vault.root).is_ok());
    assert!(view(&busy_vault.root).is_ok());
    assert!(!HOLDING.lock().unwrap().contains_key(&idle_vault.root));
    assert!(!HOLDING.lock().unwrap().contains_key(&busy_vault.root));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn down_abortable_restores_session_on_late_unmount_busy() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "late-busy", "secret-passphrase-late");
    let old_readable = readable_token(&vault.root).unwrap();
    // Preflight sees no active runs/uploads/tools, then try_unmount() fails late with Busy.
    vault.mount.busy_unmount.store(true, Ordering::Release);

    let err = api.down().await.expect_err("down must fail when try_unmount reports Busy");
    assert_eq!(err.kind, Kind::Conflict);
    assert_eq!(err.code, "project_busy");

    // Still-mounted session must be restored to unlocked (not stranded in "locking"), with a fresh readable token.
    assert_eq!(status(&vault.root).state, "unlocked");
    assert!(view(&vault.root).is_ok(), "restored vault must be readable again");
    assert!(!old_readable.load(Ordering::Acquire), "old revoked token stays revoked");
    let new_readable = readable_token(&vault.root).expect("restored session has a fresh readable token");
    assert!(new_readable.load(Ordering::Acquire));
    assert!(!Arc::ptr_eq(&old_readable, &new_readable));
    assert!(!HOLDING.lock().unwrap().contains_key(&vault.root));
    assert!(!LOCK_NEXT.lock().unwrap().contains_key(&vault.root));
    assert!(!api.is_stopping().await);

    // Once the external file handle clears, down succeeds cleanly.
    vault.mount.busy_unmount.store(false, Ordering::Release);
    api.down().await.expect("down should succeed after external busy handle closes");
    assert!(held(&vault.root).is_none());
    assert_eq!(status(&vault.root).state, "locked");
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_commit_still_marks_closing_for_sigterm() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "sigterm-commit", "secret-passphrase-term");
    vault.mount.busy_unmount.store(true, Ordering::Release);

    let err = api.shutdown().await.expect_err("shutdown fails while mount is busy");
    assert_eq!(err.kind, Kind::Conflict);
    assert_eq!(err.code, "project_busy");

    // Commit-mode shutdown (SIGTERM) MUST mark closing and keep admission closed so shutdown_after_signal can await CLOSED.
    assert_eq!(status(&vault.root).state, "locking");
    assert!(held(&vault.root).unwrap().lock().unwrap().closing);
    assert!(api.is_stopping().await, "shutdown must keep admission closed");

    let mut closed = std::pin::pin!(CLOSED.notified());
    closed.as_mut().enable();
    vault.mount.busy_unmount.store(false, Ordering::Release);
    api.shutdown().await.expect("second shutdown succeeds once mount frees");
    tokio::time::timeout(Duration::from_secs(2), closed).await.expect("CLOSED must be notified when session closes");
    assert!(held(&vault.root).is_none());
    assert_eq!(status(&vault.root).state, "locked");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unlock_preempts_lock_lapsed_without_waiting_for_lock_force() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "preempt-lapsed", "secret-passphrase-preempt");
    // Busy unmount drives lock_lapsed into the FILES wait branch (which previously held operating(root)
    // and blocked on std::future::pending() for the entire 60s LOCK_FORCE).
    vault.mount.busy_unmount.store(true, Ordering::Release);
    // Mark in LOCKING before mark_closing so the background vault-clock doesn't spawn a duplicate lock_lapsed.
    LOCKING.lock().unwrap().insert(vault.root.clone());
    {
        let session = held(&vault.root).unwrap();
        mark_closing(&mut session.lock().unwrap());
    }
    assert_eq!(status(&vault.root).state, "locking");

    let api_lapsed = api.clone();
    let root_lapsed = vault.root.clone();
    let lapsed_task = tokio::task::spawn_blocking(move || {
        lock_lapsed(&api_lapsed, &root_lapsed, false);
        LOCKING.lock().unwrap().remove(&root_lapsed);
    });

    // Wait until lock_lapsed has attempted close(), observed Busy -> HOLDING[root] = FILES, and dropped operating(root).
    let wait_began = Instant::now();
    loop {
        if HOLDING.lock().unwrap().get(&vault.root) == Some(&FILES) {
            break;
        }
        assert!(wait_began.elapsed() < Duration::from_secs(5), "lock_lapsed did not enter FILES hold");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let unlock_began = Instant::now();
    let mut unlock_ask = VaultAsk {
        action: "unlock".into(),
        passphrase: Some(vault.passphrase.clone()),
        recovery_secret: None,
        idle_timeout_s: Some(DEFAULT_IDLE),
        max_duration_s: None,
    };
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut unlock_ask, &mut Progress::quiet()))
        .expect("unlock must preempt lock_lapsed cleanly");
    assert!(unlock_began.elapsed() < Duration::from_secs(20), "unlock blocked behind LOCK_FORCE: {:?}", unlock_began.elapsed());
    assert_eq!(changed.vault.state, "unlocked");

    // lock_lapsed must exit promptly without waiting for 60s LOCK_FORCE and without calling force_close().
    tokio::time::timeout(Duration::from_secs(5), lapsed_task)
        .await
        .expect("lock_lapsed must abort immediately after unlock")
        .expect("lock_lapsed task panicked");
    assert!(!vault.mount.forced_end.load(Ordering::Acquire), "force_close must NOT run after in-place unlock");
    assert_eq!(status(&vault.root).state, "unlocked");
    assert!(view(&vault.root).is_ok());
    assert!(!HOLDING.lock().unwrap().contains_key(&vault.root));
    assert!(!LOCK_NEXT.lock().unwrap().contains_key(&vault.root));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_lock_cancels_active_runs_and_drains_to_locked() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "explicit-lock", "secret-passphrase-lock");
    let (run_id, run_number, driving) = insert_active_here_run(&api, &vault);

    // Simulate a live in-process run driver (already holding its RunOwner) that observes cancel_requested,
    // takes ~100ms to finish, settles the run as canceled, publishes the event, and drops its Driving guard.
    let project = api.projects.open(&api, &vault.root).unwrap();
    let owner = super::super::RunOwner::of(&project, &api.calcifer);
    let api_driver = api.clone();
    let run_id_driver = run_id.clone();
    let driver = tokio::spawn(async move {
        let _driving = driving;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let cancel_requested = owner.store().unwrap().run(run_id_driver.as_str()).unwrap().unwrap().cancel_requested;
            if cancel_requested {
                break;
            }
            assert!(Instant::now() < deadline, "explicit lock never requested cancel on active run");
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        let outcome = api::machine::Outcome { status: "canceled".into(), ..Default::default() };
        let events = owner.store().unwrap().settle(run_id_driver.as_str(), &outcome, 1).unwrap();
        api_driver.calcifer.publish(&run_id_driver, events);
        drop(_driving);
    });

    let mut lock_ask = VaultAsk {
        action: "lock".into(),
        passphrase: None,
        recovery_secret: None,
        idle_timeout_s: None,
        max_duration_s: None,
    };
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut lock_ask, &mut Progress::quiet()))
        .expect("explicit lock must succeed cleanly");
    driver.await.unwrap();

    assert_eq!(changed.ended, vec![run_number], "explicit lock must report the cancelled run");
    assert_eq!(changed.vault.state, "locked", "explicit lock must wait for cancelled runs to settle and finish locked");
    assert!(held(&vault.root).is_none());
    assert_eq!(status(&vault.root).state, "locked");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unlock_preempts_lock_lapsed_while_gate_reader_held() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "preempt-gate-reader", "secret-passphrase-gate");
    let before_identity = mount_identity(&vault.root).unwrap();

    // Hold a Gate read on a distinct task (different Gate Holder than the unlock task) until signaled.
    let (held_tx, held_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
    let root_reader = vault.root.clone();
    let reader_task = tokio::spawn(async move {
        let _gate_read = read_gate(&root_reader).await.unwrap();
        let _ = held_tx.send(());
        let _ = release_rx.await;
    });
    held_rx.await.unwrap();

    // Mark in LOCKING before mark_closing so the background vault-clock doesn't spawn a duplicate lock_lapsed.
    LOCKING.lock().unwrap().insert(vault.root.clone());
    {
        let session = held(&vault.root).unwrap();
        mark_closing(&mut session.lock().unwrap());
    }
    assert_eq!(status(&vault.root).state, "locking");

    let api_lapsed = api.clone();
    let root_lapsed = vault.root.clone();
    let lapsed_task = tokio::task::spawn_blocking(move || {
        lock_lapsed(&api_lapsed, &root_lapsed, false);
        LOCKING.lock().unwrap().remove(&root_lapsed);
    });

    // Wait until lock_lapsed has acquired operating(root) and entered transition() behind the Gate read.
    let wait_op = Instant::now();
    while operating_now(&vault.root).is_some() {
        assert!(wait_op.elapsed() < Duration::from_secs(5), "lock_lapsed did not acquire operating(root)");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // Queue operate("unlock") while lock_lapsed is blocked inside transition() on its 250ms slice.
    let (unlock_started_tx, unlock_started_rx) = tokio::sync::oneshot::channel();
    let unlock_began = Instant::now();
    let api_unlock = api.clone();
    let root_unlock = vault.root.clone();
    let passphrase = vault.passphrase.clone();
    let unlock_task = tokio::task::spawn_blocking(move || {
        let mut unlock_ask = VaultAsk {
            action: "unlock".into(),
            passphrase: Some(passphrase),
            recovery_secret: None,
            idle_timeout_s: Some(DEFAULT_IDLE),
            max_duration_s: None,
        };
        let _ = unlock_started_tx.send(());
        operate(&api_unlock, &root_unlock, &mut unlock_ask, &mut Progress::quiet())
    });
    unlock_started_rx.await.unwrap();

    // Wait until lock_lapsed's first 250ms slice times out (recording LOCK_NEXT) and hands operating(root)
    // to unlock_task, THEN release the Gate read. Without slice bounding, LOCK_NEXT would not appear for 60s.
    let wait_slice = Instant::now();
    while !LOCK_NEXT.lock().unwrap().contains_key(&vault.root) {
        assert!(wait_slice.elapsed() < Duration::from_secs(5), "lock_lapsed did not yield after its short slice");
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    tokio::time::sleep(Duration::from_millis(30)).await;
    let _ = release_tx.send(());
    reader_task.await.unwrap();

    let changed = tokio::time::timeout(Duration::from_secs(20), unlock_task)
        .await
        .expect("unlock timed out behind lock_lapsed")
        .expect("unlock task panicked")
        .expect("unlock must preempt lock_lapsed in-place even while a Gate reader was held");

    assert!(unlock_began.elapsed() < Duration::from_secs(20), "unlock waited behind LOCK_FORCE: {:?}", unlock_began.elapsed());
    assert_eq!(changed.vault.state, "unlocked");

    tokio::time::timeout(Duration::from_secs(5), lapsed_task)
        .await
        .expect("lock_lapsed must exit promptly after unlock")
        .expect("lock_lapsed task panicked");

    assert!(!vault.mount.forced_end.load(Ordering::Acquire), "force_close must NOT run");
    assert!(vault.mount.mounted.load(Ordering::Acquire), "session should have been reopened in-place without unmounting");
    assert!(mount_identity(&vault.root).is_some_and(|id| id == before_identity));
    assert_eq!(status(&vault.root).state, "unlocked");
    assert!(view(&vault.root).is_ok());
    assert!(!HOLDING.lock().unwrap().contains_key(&vault.root));
    assert!(!LOCK_NEXT.lock().unwrap().contains_key(&vault.root));
}
