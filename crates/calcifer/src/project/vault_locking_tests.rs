//! Unit tests for the vault locking & `POST /v1/down` / `SIGTERM` state machine.
use super::*;
use super::super::{db, written};

pub(crate) static VAULT_TEST_SERIAL: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

#[derive(Clone)]
pub(super) struct FakeMount {
    view: PathBuf,
    mounted: Arc<AtomicBool>,
    busy_unmount: Arc<AtomicBool>,
    /// Whether it's mounted can't be read.
    unread: Arc<AtomicBool>,
    /// How often it was looked at.
    looks: Arc<std::sync::atomic::AtomicUsize>,
    /// A look at it panics, with its session held.
    breaks: Arc<AtomicBool>,
    forced_end: Arc<AtomicBool>,
    detached: Arc<AtomicBool>,
    /// Its unmount waits for this. The view stays, unless `gone_first`: then what served it hasn't ended, which is an error the first time.
    held_up: Arc<Mutex<()>>,
    gone_first: Arc<AtomicBool>,
    /// What its keeper was told: the end of its maximum, and what holds it. A `reauth` says that nothing does.
    told: Arc<Mutex<Vec<(Option<i64>, u8)>>>,
}

impl MountHandle for FakeMount {
    fn view(&self) -> &FsPath {
        &self.view
    }

    fn is_mounted(&self) -> project_mount::Result<bool> {
        if self.unread.load(Ordering::Acquire) { return Err(project_mount::Error::Invalid("the mount table can't be read")); }
        Ok(self.mounted.load(Ordering::Acquire))
    }

    fn reconcile(&mut self) -> project_mount::Result<()> {
        self.looks.fetch_add(1, Ordering::AcqRel);
        assert!(!self.breaks.load(Ordering::Acquire), "this look breaks off");
        Ok(())
    }

    fn try_unmount(&mut self) -> project_mount::Result<()> {
        if self.busy_unmount.load(Ordering::Acquire) {
            return Err(project_mount::Error::Busy(self.view.clone()));
        }
        drop(self.held_up.lock().unwrap());
        self.mounted.store(false, Ordering::Release);
        if self.gone_first.swap(false, Ordering::AcqRel) { return Err(project_mount::Error::StillRunning); }
        Ok(())
    }

    fn end(&mut self) -> project_mount::Result<()> {
        self.forced_end.store(true, Ordering::Release);
        self.mounted.store(false, Ordering::Release);
        Ok(())
    }

    fn detach(self: Box<Self>) -> Box<dyn MountHandle> {
        self.detached.store(true, Ordering::Release);
        Box::new(DetachedMount(self.view))
    }

    fn touch(
        &self,
        _idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
        held: u8,
    ) -> project_mount::Result<()> {
        self.told.lock().unwrap().push((hard_deadline_ms, held));
        Ok(())
    }

    fn reauth(
        &self,
        _idle_timeout_s: u64,
        _idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
    ) -> project_mount::Result<()> {
        self.told.lock().unwrap().push((hard_deadline_ms, 0));
        Ok(())
    }
}

pub(crate) struct TestVault {
    pub(crate) id: String,
    pub(crate) root: PathBuf,
    passphrase: String,
    mount: FakeMount,
    _guard: CleanupRoot,
}

pub(super) struct CleanupRoot {
    pub(super) id: String,
    pub(super) root: PathBuf,
    pub(super) views: PathBuf,
}

/// The closed folders in a test's `views` would keep its own from being deleted.
pub(super) fn remove_outsides(views: &FsPath) {
    for outside in fs::read_dir(views).into_iter().flatten().flatten() { let _ = remove_outside(&outside.path()); }
}

impl Drop for CleanupRoot {
    fn drop(&mut self) {
        SESSIONS.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        forget_views(&self.root);
        remove_outsides(&self.views);
        HOLDING.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        LOCK_NEXT.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        TRUSTED_KEYS.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        KEY_ROOTS.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.id);
        LOCKING.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        ASKED.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        OWED_SAID.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.root);
        forget_said(&self.root);
    }
}

pub(in crate::project) fn make_api(base: &FsPath) -> Arc<Api> {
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

/// Keeps the vault clocks from the project at `root`: each test's has one, and they all look at every test's sessions.
pub(in crate::project) fn clocks_off(root: &FsPath) { LOCKING.lock().unwrap().insert(root.to_owned()); }

/// Locks it as its clock would.
pub(in crate::project) fn lapse(api: &Arc<Api>, root: &FsPath) { lock_lapsed(api, root, false); }

/// The encrypted project at `root` unlocked, its mount stood in for by the directory `view`.
pub(super) fn hold(api: &Api, root: &FsPath, view: &FsPath, keybag: Keybag, secret: ProjectSecret) -> FakeMount {
    // The place of its mount is there, as on unmount, while `view` holds the live test SQLite project database across the session.
    let runtime = project_runtime(api, root).unwrap();
    fs::create_dir_all(view_path(&runtime).unwrap()).unwrap();
    let mount = FakeMount {
        view: view.to_owned(),
        mounted: Arc::new(AtomicBool::new(true)),
        busy_unmount: Arc::new(AtomicBool::new(false)),
        unread: Arc::default(),
        looks: Arc::default(),
        breaks: Arc::default(),
        forced_end: Arc::new(AtomicBool::new(false)),
        detached: Arc::new(AtomicBool::new(false)),
        held_up: Arc::default(),
        gone_first: Arc::default(),
        told: Arc::default(),
    };
    ROOTS.lock().unwrap().insert(view.to_owned(), root.to_owned());
    RUNTIMES.lock().unwrap().insert(root.to_owned(), (runtime.clone(), outside(&runtime)));
    TRUSTED_KEYS.lock().unwrap().insert(root.to_owned(), keybag.clone());
    KEY_ROOTS.lock().unwrap().insert(keybag.info().project_id, root.to_owned());
    let worker_scope = ProjectWorkerScope::derive(&secret);
    let sync_keys = project_vault::sync::SyncKeys::derive(&secret).ok();
    if let Some(ref scope) = worker_scope {
        persist_remote_scope(view, &keybag, scope, sync_keys.as_ref()).unwrap();
    }
    let now = super::super::now_ms();
    let session = Session {
        identity: MountIdentity::fresh(),
        mount: Box::new(mount.clone()),
        secret: Some(secret),
        worker_scope,
        sync_keys,
        unlocked_remote_scopes: BTreeMap::new(),
        keybag,
        idle: DEFAULT_IDLE,
        maximum: 0,
        timer: timer(DEFAULT_IDLE, 0),
        active_ms: now,
        began_ms: now,
        closing: false,
        let_go: BTreeMap::new(),
        readable: Arc::new(AtomicBool::new(true)),
        runtime,
        record_path: None,
        socket_path: None,
        ctl_token: None,
        supervisor_birth: None,
        last_touch: None,
        _folder: None,
    };
    SESSIONS.lock().unwrap().insert(root.to_owned(), Arc::new(Mutex::new(session)));
    mount
}

pub(crate) fn open_test_vault(api: &Arc<Api>, base: &FsPath, name: &str, passphrase: &str) -> TestVault {
    let root = platform::durable::canonical(base).unwrap().join(name);
    fs::create_dir_all(root.join(BACKING)).unwrap();
    let id = format!("vault-test-{name}-{}", fresh());
    let created = Keybag::create(&id, SecretString::from(passphrase.to_owned())).unwrap();
    created.keybag.save(&root.join(KEYBAG_FILE)).unwrap();

    let view = platform::durable::canonical(&api.machines.hubs.home().calcifer()).unwrap().join(platform::paths::VAULT_VIEWS).join(fresh()).join("view");
    fs::create_dir_all(&view).unwrap();
    let db_path = view.join(db::DB);
    db::create(&db_path, &db::Stored { written: written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    {
        let mut conn = db::open(&db_path).unwrap();
        let code = super::super::code::derived(&id);
        db::set_identity(&mut conn, &db_path, &id, name, Some(&code)).unwrap();
        conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);").unwrap();
    }

    let mount = hold(api, &root, &view, created.keybag, created.secret);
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
        _guard: CleanupRoot { id, root, views: api.machines.hubs.home().vault_views().unwrap() },
    }
}

pub(in crate::project) fn insert_active_here_run(api: &Arc<Api>, vault: &TestVault) -> (crate::RunId, u64, crate::Driving) {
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

// Owner decision (2026-12-13): #4398 — live vault mounts are owned by detached supervisors
// and stay mounted across Calcifer restarts/shutdowns instead of closing on `POST /v1/down`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn down_succeeds_while_vault_is_busy_and_leaves_mount_detached() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "busy-single", "secret-passphrase-1");
    let (_run_id, _num, _driving) = insert_active_here_run(&api, &vault);

    api.down().await.expect("down must succeed without closing detached vaults while a run is active");
    assert!(api.is_stopping().await);
    assert_eq!(status(&vault.root).state, "unlocked");
    assert!(vault.mount.mounted.load(Ordering::Acquire));
    assert!(!HOLDING.lock().unwrap().contains_key(&vault.root));
    assert!(!LOCK_NEXT.lock().unwrap().contains_key(&vault.root));

    // Shutdown detaches Calcifer from the live mount without unmounting or killing it.
    detach_all();
    assert!(vault.mount.detached.load(Ordering::Acquire));
    assert!(vault.mount.mounted.load(Ordering::Acquire));
    assert!(!vault.mount.forced_end.load(Ordering::Acquire));
    assert!(held(&vault.root).is_none());
}

// Owner decision (2026-12-13): #4398 — `POST /v1/down` detaches all unlocked vaults without
// locking or unmounting any of them, whether idle or busy.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn down_detaches_multiple_vaults_without_unmounting_any() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let idle_vault = open_test_vault(&api, temp.path(), "a-idle", "secret-passphrase-a");
    let busy_vault = open_test_vault(&api, temp.path(), "b-busy", "secret-passphrase-b");
    let (_run_id, _num, _driving) = insert_active_here_run(&api, &busy_vault);

    api.down().await.expect("down must succeed across multiple unlocked vaults");
    assert!(held(&idle_vault.root).is_some());
    assert!(held(&busy_vault.root).is_some());

    detach_all();
    assert!(idle_vault.mount.detached.load(Ordering::Acquire));
    assert!(idle_vault.mount.mounted.load(Ordering::Acquire));
    assert!(busy_vault.mount.detached.load(Ordering::Acquire));
    assert!(busy_vault.mount.mounted.load(Ordering::Acquire));
    assert!(held(&idle_vault.root).is_none());
    assert!(held(&busy_vault.root).is_none());
}

// Owner decision (2026-12-13): #4398 — external file handles never block `POST /v1/down`
// because Calcifer detaches rather than unmounting on shutdown.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn down_succeeds_when_external_reader_holds_mount_busy() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "late-busy", "secret-passphrase-late");
    vault.mount.busy_unmount.store(true, Ordering::Release);

    api.down().await.expect("down must succeed without unmounting when an external reader holds the mount");
    assert_eq!(status(&vault.root).state, "unlocked");
    assert!(vault.mount.mounted.load(Ordering::Acquire));
    assert!(!HOLDING.lock().unwrap().contains_key(&vault.root));
    assert!(!LOCK_NEXT.lock().unwrap().contains_key(&vault.root));

    detach_all();
    assert!(vault.mount.detached.load(Ordering::Acquire));
    assert!(vault.mount.mounted.load(Ordering::Acquire));
}

// Owner decision (2026-12-13): #4398 — `SIGTERM` (`api.shutdown()`) does not lock or block on
// busy mounts; Calcifer exits cleanly while the detached supervisor keeps serving the mount.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_sigterm_succeeds_without_locking_busy_mount() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "sigterm-commit", "secret-passphrase-term");
    vault.mount.busy_unmount.store(true, Ordering::Release);

    api.shutdown().await.expect("SIGTERM shutdown must succeed immediately without locking vaults");
    assert!(api.is_stopping().await);
    assert_eq!(status(&vault.root).state, "unlocked");
    assert!(!held(&vault.root).unwrap().lock().unwrap().closing);

    detach_all();
    assert!(vault.mount.detached.load(Ordering::Acquire));
    assert!(vault.mount.mounted.load(Ordering::Acquire));
    assert!(!vault.mount.forced_end.load(Ordering::Acquire));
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
        if holding_now(&vault.root).0 == FILES {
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

/// What Cozy itself has open for a moment as the view is to be unmounted, its database read by a page, say, is never taken for another program's:
/// neither while it's open nor as it closes. The lock goes on.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_goes_on_past_what_cozy_reads_for_a_moment() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    for n in 0..10u64 {
        let vault = open_test_vault(&api, temp.path(), &format!("read-{n}"), "secret-passphrase-read");
        let (database, busy) = (vault.mount.view.join(db::DB), vault.mount.busy_unmount.clone());
        busy.store(true, Ordering::Release);
        let reads = std::thread::spawn(move || {
            let until = Instant::now() + Duration::from_millis(1_200);
            while Instant::now() < until {
                let open = fs::File::open(&database).unwrap();
                std::thread::sleep(Duration::from_millis(7 + 3 * n));
                drop(open);
                std::thread::sleep(Duration::from_millis(5));
            }
            busy.store(false, Ordering::Release);
        });
        let changed = operated(&api, &vault, "lock", None).and_then(|changed| tokio::task::block_in_place(|| once_locked(&vault.root, changed)));
        reads.join().unwrap();
        assert_eq!(changed.unwrap_or_else(|refused| panic!("try {n}: {}", refused.message)).vault.state, "locked");
    }
}

/// A request of Cozy's own that waits for something slow, a Hub that doesn't answer, say, holds the project longer than a lock waits its turn. The lock
/// isn't refused: it goes on once that's over.
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn a_lock_goes_on_past_a_request_that_waits() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "asks", "secret-passphrase-asks");
    let (has, holds) = tokio::sync::oneshot::channel();
    let root = vault.root.clone();
    let asks = tokio::spawn(async move {
        let _read = admit_root(&root).await.unwrap();
        has.send(()).unwrap();
        tokio::time::sleep(LOCK_DRAIN + Duration::from_secs(2)).await;
    });
    holds.await.unwrap();
    let began = Instant::now();
    let changed = operated(&api, &vault, "lock", None).and_then(|changed| tokio::task::block_in_place(|| once_locked(&vault.root, changed)));
    assert_eq!(changed.unwrap_or_else(|refused| panic!("{refused:?}")).vault.state, "locked");
    assert!(began.elapsed() > LOCK_DRAIN && began.elapsed() < LOCK_FORCE && !vault.mount.forced_end.load(Ordering::Acquire), "{:?}", began.elapsed());
    asks.await.unwrap();
}

/// A project that nothing else holds stays open till a request to it is answered (cl-1915), and a lock goes past that request at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn a_lock_goes_past_a_request_that_keeps_its_project_open() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "answers", "secret-passphrase-answers");
    let open = || api.projects.now_open().iter().any(|project| project.id == vault.id);
    let (asked, answer) = (Arc::new(tokio::sync::Notify::new()), Arc::new(tokio::sync::Notify::new()));
    let (asks, waits) = (asked.clone(), answer.clone());
    let route = axum::Router::new()
        .route("/v1/projects/{id}/slow", axum::routing::get(move || async move { asks.notify_one(); waits.notified().await; "said" }))
        .route_layer(axum::middleware::from_fn_with_state(api.clone(), super::super::keyed::answered));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1/projects/{}/slow", listener.local_addr().unwrap(), vault.id);
    let served = tokio::spawn(async move { axum::serve(listener, route).await });
    assert!(!open());
    let slow = tokio::spawn(async move { reqwest::get(url).await.unwrap().text().await.unwrap() });
    asked.notified().await;
    assert!(open(), "it's open while the request is answered");
    let began = Instant::now();
    let changed = operated(&api, &vault, "lock", None).and_then(|changed| tokio::task::block_in_place(|| once_locked(&vault.root, changed)));
    assert_eq!(changed.unwrap_or_else(|refused| panic!("{refused:?}")).vault.state, "locked");
    assert!(began.elapsed() < LOCK_DRAIN / 2 && !vault.mount.forced_end.load(Ordering::Acquire), "{:?}", began.elapsed());
    assert!(!open() && !slow.is_finished());
    answer.notify_one();
    assert_eq!(slow.await.unwrap(), "said");
    served.abort();
}

/// After an update a project is read from another build's rows. What a lock writes down of the work it ends needs nothing of the document, which
/// takes seconds to read in a large project.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_never_reads_the_document() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "unread", "secret-passphrase-unread");
    let at = vault.mount.view.join(db::DB);
    let read = || db::DECODED.lock().unwrap().iter().filter(|its| **its == at).count();
    let project = api.projects.open(&api, &vault.root).unwrap();
    project.folder.document().unwrap();
    assert!(read() > 0);
    drop(project);
    while api.projects.now_open().iter().any(|project| project.id == vault.id) { tokio::time::sleep(Duration::from_millis(20)).await; }
    let theirs = "UPDATE meta SET value = json_set(value, '$.by', substr(json_extract(value, '$.by'), 1, 17) || 'another build') WHERE key = 'rows_at'";
    assert_eq!(rusqlite::Connection::open(&at).unwrap().execute(theirs, []).unwrap(), 1);
    let before = read();
    let _open = api.projects.open(&api, &vault.root).unwrap();
    let changed = operated(&api, &vault, "lock", None).and_then(|changed| tokio::task::block_in_place(|| once_locked(&vault.root, changed)));
    assert_eq!(changed.unwrap_or_else(|refused| panic!("{refused:?}")).vault.state, "locked");
    assert_eq!(read(), before);
}

/// A run that a lock ended may land only once the lock has the project, as in a large one: the walk ends then, as the lock waits for that, and the
/// landing stays owed to the next one (cl-1940).
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn a_walk_ends_as_a_lock_has_its_project() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "walks", "one");
    clocks_off(&vault.root);
    let (run, number, driving) = insert_active_here_run(&api, &vault);
    let project = api.projects.open(&api, &vault.root).unwrap();
    super::super::chat_tests::make(&api, &project, serde_json::json!({"name": "shot", "exact": true, "kind": "image", "tool": "qwen-image-2/image", "fields": {"prompt": "A fox"}})).await;
    let key = format!("idem-{}", run.as_str());
    let pending = super::super::folder::Pending {
        kind: "image".into(), job: key.clone(), ask: String::new(), asset: "shot".into(), version: super::super::folder::Version { id: key.clone(), number: 1, ..Default::default() }, run: number,
        take: None, words: None, target: Default::default(), stopped: false, box_id: String::new(),
    };
    project.folder.update_walk(|walk| drop(walk.pending.insert(key.clone(), pending))).unwrap();
    super::super::walk_under(&api, &project, &mut project.walking.lock().unwrap());
    while !project.jobs.board().jobs.iter().any(|job| job.asset == "shot") { tokio::time::sleep(Duration::from_millis(10)).await; }

    let ended = tokio::task::block_in_place(|| {
        let turn = transition(&api, &vault.root, Closing::Closes, Instant::now() + LOCK_DRAIN).unwrap_or_else(|why| panic!("{why:?}"));
        let store = api.projects.transition_store(&api, &vault.id, &turn).unwrap();
        let outcome = api::machine::Outcome { status: "canceled".into(), ..Default::default() };
        api.calcifer.publish(&run, store.settle(run.as_str(), &outcome, 1).unwrap());
        drop(driving);
        stirred_until(Instant::now() + LOCK_DRAIN / 2, || project.walking.try_lock().is_ok_and(|walking| !*walking))
    });
    assert!(ended, "the walk goes on under a lock that waits for its end");
    let owed = || project.folder.walk_now().unwrap().pending.contains_key(&key);
    assert!(owed());

    // The lock let go before it was through, and the project is unlocked again: the next walk takes up what's owed (cl-1941).
    super::super::resume_unlocked(&api, &vault.root).await;
    let took_up = async { while owed() { tokio::time::sleep(Duration::from_millis(20)).await; } };
    tokio::time::timeout(LOCK_DRAIN, took_up).await.expect("what's owed waits for the next render");
}

/// Whatever had the view in use as it was to be unmounted has let go by the time Cozy looks who it is. The lock goes on.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_goes_on_once_nobody_has_a_file_open() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "let-go", "secret-passphrase-let-go");
    clocks_off(&vault.root);
    vault.mount.busy_unmount.store(true, Ordering::Release);
    let busy = vault.mount.busy_unmount.clone();
    let letting_go = std::thread::spawn(move || { std::thread::sleep(Duration::from_millis(400)); busy.store(false, Ordering::Release); });
    let locked = operated(&api, &vault, "lock", None);
    letting_go.join().unwrap();
    assert_eq!(locked.unwrap().vault.state, "locked");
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

/// A machine called `name`, which takes a run and says nothing more of it; and what it's told.
pub(in crate::project) async fn silent_machine(api: &Arc<Api>, name: &str, key: PathBuf) -> Arc<crate::compute_machine::tests::Told> {
    use api::calcifer::{MachineKind, MachineState};
    if name == "local" && !api.machines.local_runs() { api.machines.local_up().await.unwrap(); } // the driver starts it if it isn't up
    let address = format!("in-process://{name}");
    let machine = crate::compute_machine::tests::FakeMachine::serving(&address);
    let told = machine.told.clone();
    api.calcifer.put_machine_with_link(&crate::store::MachineRow {
        name: name.into(), kind: if name == "local" { MachineKind::Local } else { MachineKind::Rental }, trust: crate::store::Trust::Own,
        hub: String::new(), rental_id: None, endpoint: Some(crate::store::Endpoint { worker_id: name.into(), address, addresses: vec![], pin: [0; 32] }),
        key, state: MachineState::Ready, served: true, reason: None, tier: None,
    }, crate::link::Link::from_machine(Arc::new(machine))).unwrap();
    told
}

/// A run of `vault`'s project on `silent_machine`.
async fn runs_silently(api: &Arc<Api>, vault: &TestVault, name: &str, key: PathBuf) -> (crate::RunId, Arc<crate::compute_machine::tests::Told>) {
    let told = silent_machine(api, name, key).await;
    let run = super::super::copied_tests::asked_of(api, &vault.root, Some(name));
    drop(api.projects.store(api, &vault.id).await.unwrap());
    let until = Instant::now() + Duration::from_secs(20);
    while run_row(api, vault, &run).state != crate::store::State::Accepted {
        assert!(Instant::now() < until && run_row(api, vault, &run).reason.is_none(), "{name}: {:?}", run_row(api, vault, &run).reason);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    (run, told)
}

fn run_row(api: &Arc<Api>, vault: &TestVault, run: &crate::RunId) -> crate::store::RunRow {
    let project = api.projects.open(api, &vault.root).unwrap();
    super::super::RunOwner::of(&project, &api.calcifer).store().unwrap().run(run.as_str()).unwrap().unwrap()
}

/// Why `vault` wouldn't lock by itself now, idle.
pub(crate) fn kept_open_by(api: &Arc<Api>, vault: &TestVault) -> Option<&'static str> { at_work(api, &vault.root).map(|work| work.why) }

/// `vault` locked as a person does it, whatever goes on there, and opened again.
pub(crate) fn locked_and_opened(api: &Arc<Api>, vault: &TestVault) {
    locks(api, vault);
    opened_again(api, vault);
}

pub(crate) fn locks(api: &Arc<Api>, vault: &TestVault) {
    let locked = tokio::task::block_in_place(|| operated(api, vault, "lock", None).and_then(|changed| once_locked(&vault.root, changed)));
    assert_eq!(locked.unwrap().vault.state, "locked");
}

/// `vault` locked as the longest it may be open is over, whatever goes on there, and opened again.
pub(crate) async fn lapsed_and_opened(api: &Arc<Api>, vault: &TestVault) {
    clocks_off(&vault.root);
    held(&vault.root).unwrap().lock().unwrap().timer = timer(DEFAULT_IDLE, 1);
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    let (locks, root) = (api.clone(), vault.root.clone());
    tokio::task::spawn_blocking(move || lapse(&locks, &root)).await.unwrap();
    assert_eq!(status(&vault.root).state, "locked");
    opened_again(api, vault);
}

pub(crate) fn opened_again(api: &Arc<Api>, vault: &TestVault) {
    let keybag = Keybag::load(&vault.root.join(KEYBAG_FILE)).unwrap();
    let secret = keybag.unlock(Credential::Passphrase(SecretString::from(vault.passphrase.clone()))).unwrap();
    hold(api, &vault.root, &vault.mount.view, keybag, secret);
}

/// `operate` as a person asks it.
fn operated(api: &Arc<Api>, vault: &TestVault, action: &str, passphrase: Option<&str>) -> Result<VaultChanged, Error> {
    tokio::task::block_in_place(|| operate(api, &vault.root, &mut asked(action, passphrase), &mut Progress::quiet()))
}

/// How a prompt was rewritten is kept for its own project, until that's locked.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_forgets_how_the_projects_prompts_were_rewritten() {
    use crate::enhance::{EnhanceOutcome, EnhancerPackageReply};
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    let reused = async |project: &str| {
        let rewrites = || async { Ok(EnhancerPackageReply { prompt: "a boat at sea".into(), ..Default::default() }) };
        match api.enhancer.enhance_with_params(project, "a boat".into(), &::api::canonical_prompt::EnhancerMode::Qwen4, "Qwen4".into(), vec![], false, true, None, |_, _| rewrites()).await.unwrap() {
            EnhanceOutcome::Enhanced(done) => done.reused,
            _ => panic!("not rewritten"),
        }
    };
    assert_eq!([reused(&vault.id).await, reused("another").await, reused(&vault.id).await], [false, false, true]);
    operated(&api, &vault, "lock", None).unwrap();
    assert_eq!([reused(&vault.id).await, reused("another").await], [false, true]);
}

/// A lock waits for no machine: neither for a rental that takes a run and says nothing more of it, nor for this computer's own in the middle
/// of a step. The view closes all the same, and the run is canceled, which the project says once it's open again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_waits_for_no_machine() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for name in ["silent", "local"] {
        if name == "local" && !cfg!(target_os = "linux") { continue; } // only there it's known whose files are open
        let temp = tempfile::tempdir().unwrap();
        let api = super::super::copied_tests::computer(temp.path());
        let vault = open_test_vault(&api, temp.path(), &format!("busy-on-{name}"), "one");
        clocks_off(&vault.root);
        let (run, _) = runs_silently(&api, &vault, name, temp.path().join("pod.key")).await;

        let began = Instant::now();
        let changed = operated(&api, &vault, "lock", None).unwrap();
        assert_eq!((changed.vault.state.as_str(), changed.ended.len()), ("locked", 1), "{name}");
        assert!(held(&vault.root).is_none() && began.elapsed() < Duration::from_secs(4), "{name}: {:?}", began.elapsed());

        let keybag = Keybag::load(&vault.root.join(KEYBAG_FILE)).unwrap();
        let secret = keybag.unlock(Credential::Passphrase(SecretString::from(vault.passphrase.clone()))).unwrap();
        hold(&api, &vault.root, &vault.mount.view, keybag, secret);
        let ended = run_row(&api, &vault, &run);
        assert_eq!((ended.state, ended.reason.map(|reason| reason.message).as_deref()), (crate::store::State::Settled, Some("canceled: the project was locked")), "{name}");
        super::super::copied_tests::off(&api).await;
    }
}

/// A rewrite made ahead that its machine has begun, but which has no GPU, only stands in line there: it holds neither of the project's
/// clocks, however long the films before it take, and as the project locks its machine hears that it's over (cl-1855).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rewrite_that_stands_in_line_keeps_no_project_open() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = super::super::copied_tests::computer(temp.path());
    let vault = open_test_vault(&api, temp.path(), "stands-in-line", "one");
    clocks_off(&vault.root);
    let (run, told) = runs_silently(&api, &vault, "silent", temp.path().join("pod.key")).await;
    let project = api.projects.open(&api, &vault.root).unwrap();
    let begun = api::machine::RunState { id: run.to_string(), number: 1, state: "running".into(), started_at_ms: super::super::now_ms() as _, ..Default::default() };
    super::super::RunOwner::of(&project, &api.calcifer).store().unwrap().accept(run.as_str(), "silent", &begun).unwrap();
    drop(project);
    let holds = || at_work(&api, &vault.root).map(|work| hold_code(work.held));
    let gpu = |has: bool| crate::lock(&api.calcifer.live).entry(run.clone()).or_default().had_gpu = has;
    assert_eq!(holds(), Some(hold_code(Hold::Working)), "a run like any other");
    api.calcifer.mark_speculative_rewrite(&run);
    assert_eq!(holds(), None);
    gpu(true);
    assert_eq!(holds(), Some(hold_code(Hold::Working)), "Qwen4 is at it");
    gpu(false);
    let began = Instant::now();
    lapsed_and_opened(&api, &vault).await;
    assert!(began.elapsed() < Duration::from_secs(10), "it waits for no machine: {:?}", began.elapsed());
    assert_eq!(run_row(&api, &vault, &run).state, crate::store::State::Settled);
    assert!(told.canceled.lock().unwrap().iter().any(|id| id == run.as_str()), "its machine goes on with it");
    super::super::copied_tests::off(&api).await;
}

/// A render that was just being sent as its project locks says that the lock ended it, as those in line do, and its box hasn't failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_render_being_sent_as_its_project_locks_says_so() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "sending", "one");
    clocks_off(&vault.root);
    let project = api.projects.open(&api, &vault.root).unwrap();
    super::super::chat_tests::make(&api, &project, serde_json::json!({"name": "shot", "exact": true, "kind": "image", "tool": "qwen-image-2/image", "fields": {"prompt": "A fox"}})).await;
    mark_closing(&mut entered(&held(&vault.root).unwrap()));
    let mut first = None;
    super::super::Walk::new(&api, &project).failed_of(None, "shot", "image", None, None, locked(&vault.root), &mut first);
    let ended: Vec<_> = project.jobs.board().jobs.into_iter().map(|job| (job.asset, job.state, job.why)).collect();
    assert_eq!(ended, [("shot".into(), ::api::calcifer::project::JobState::Canceled, Some("shot: the project was locked".into()))]);
    assert!(first.is_none() && project.folder.lock().unwrap().asset("shot").is_none_or(|held| held.failed.is_none()));
}

/// Who tells of a change may have to wait for the project's session, which a lock has. What the lock tells of itself with is free meanwhile.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn telling_of_a_change_holds_nothing_a_lock_needs() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "told", "one");
    clocks_off(&vault.root);
    // Open, its id is known without its session, but its revision isn't.
    for (open, tells) in [(false, crate::events::project_settled as fn(&FsPath)), (false, crate::events::project_opened), (true, crate::events::project_changed)] {
        let _open = open.then(|| api.projects.open(&api, &vault.root).unwrap());
        let session = held(&vault.root).unwrap();
        let locking = session.lock().unwrap();
        let view = vault.mount.view.clone();
        let telling = std::thread::spawn(move || tells(&view));
        std::thread::sleep(Duration::from_millis(300));
        assert!(!telling.is_finished());
        let (told, heard) = std::sync::mpsc::channel();
        let id = vault.id.clone();
        std::thread::spawn(move || {
            crate::events::project_vault(&id, "locking");
            told.send(()).unwrap();
        });
        let free = heard.recv_timeout(Duration::from_secs(10));
        drop(locking);
        telling.join().unwrap();
        free.unwrap();
    }
}

/// A save that begins as its project closes has nothing open there and waits for a turn it doesn't get: it keeps no project from closing. In
/// one that isn't closing it's work to wait for.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_save_that_begins_as_a_project_closes_doesn_t_keep_it_open() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "a-late-save", "one");
    clocks_off(&vault.root);
    let (run, _, driving) = insert_active_here_run(&api, &vault);
    let owner = super::super::RunOwner::of(&api.projects.open(&api, &vault.root).unwrap(), &api.calcifer);
    owner.store().unwrap().settle(run.as_str(), &api::machine::Outcome { status: "succeeded".into(), ..Default::default() }, 1).unwrap();
    drop(driving);
    tokio::task::block_in_place(|| {
        // Queued behind this turn, not refused, so it's there for as long as the turn is.
        let turn = transition(&api, &vault.root, Closing::Stays, Instant::now() + LOCK_DRAIN).unwrap();
        api.calcifer.export(&run);
        assert_eq!(forget_with(&api, &vault.root, &turn, false).err().map(|busy| busy.code.to_string()).as_deref(), Some("project_busy"));
        mark_closing(&mut entered(&held(&vault.root).unwrap()));
        assert!(saving(&api, &vault.root).is_none());
        forget_with(&api, &vault.root, &turn, false).unwrap();
        assert!(api.calcifer.exporting_into(&vault.id).is_some());
    });
}

/// cl-1733: a lock waits for no disk either. If that refuses to take down that the project's work ended, the view closes at once all the same,
/// the machine is told and what was ordered buys nothing more. As the project opens next its run is canceled, for the machine to end, and what
/// waited goes. One that the machine had finished keeps its result. If Calcifer can't keep that the work ended either, the lock says so.
///
/// While the project can't take it down then, whatever the reason or while another is at it, it opens to be read: nothing of it goes on, and
/// nothing new is taken or rented for. It's tried again by itself. What's asked for after it is no more ended by that lock, though Calcifer
/// can't cross off its note.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_waits_for_no_disk() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for case in ["", "calcifer keeps no note", "the run had finished", "the disk refuses on", "the project can't for another reason", "calcifer's note stays", "calcifer started again"] {
        let (kept, finished) = (case != "calcifer keeps no note", case == "the run had finished");
        let temp = tempfile::tempdir().unwrap();
        let api = super::super::copied_tests::computer(temp.path());
        let vault = open_test_vault(&api, temp.path(), "refused", "one");
        clocks_off(&vault.root);
        let (run, told) = runs_silently(&api, &vault, "silent", temp.path().join("pod.key")).await;
        let project = api.projects.open(&api, &vault.root).unwrap();
        let mut boxes = written::Written::default();
        boxes.boxes.push(written::Boxed { name: "Shot".into(), fields: vec![("node_kind".into(), serde_json::json!("image"))], ..Default::default() });
        let (digest, asked) = boxes.snapshot();
        let project_db = |sql: &str| rusqlite::Connection::open(vault.mount.view.join(db::DB)).unwrap().execute_batch(sql).unwrap();
        let state_db = |sql: &str| rusqlite::Connection::open(temp.path().join("cozy-home/.cozy/calcifer/state.db")).unwrap().execute_batch(sql).unwrap();
        rusqlite::Connection::open(vault.mount.view.join(db::DB)).unwrap().execute("INSERT INTO asked (digest, text) VALUES (?1, ?2)", (&digest, asked)).unwrap();
        let take = super::super::folder::Take { key: "waits".into(), asset: "Shot".into(), number: 1, ..Default::default() };
        let waits = super::super::folder::Ask { id: "waits".into(), digest, takes: vec![take].into(), ..Default::default() };
        project.folder.act(|| project.folder.update_walk(|walk| walk.walk.asks.push(waits))).unwrap();
        let rents = super::super::copied_tests::asked_of(&api, &vault.root, None);
        project_db(&format!("UPDATE runs SET wants = 'new:rtx-5090' WHERE id = '{rents}'"));
        match case {
            "calcifer keeps no note" => state_db("CREATE TRIGGER refuses BEFORE INSERT ON ended_by_lock BEGIN SELECT RAISE(ABORT, 'for a test'); END"),
            "calcifer's note stays" => state_db("CREATE TRIGGER refuses BEFORE DELETE ON ended_by_lock BEGIN SELECT RAISE(ABORT, 'for a test'); END"),
            "the project can't for another reason" => project_db("CREATE TRIGGER refuses BEFORE INSERT ON meta WHEN NEW.key = 'unsaved-lock' BEGIN SELECT RAISE(ABORT, 'for a test'); END"),
            _ => {}
        }
        project.folder.durable().refuse(true);
        assert!(project.folder.act(|| project.folder.update_walk(|walk| walk.unread.push(serde_json::json!("refused")))).is_err());
        if finished {
            let done = api::machine::Outcome { status: "succeeded".into(), result: Some(api::machine::Json::parse(r#"{"text":"done"}"#).unwrap()), ..Default::default() };
            *told.ended.lock().unwrap() = Some(done);
        }

        let began = Instant::now();
        let changed = operated(&api, &vault, "lock", None).unwrap();
        assert_eq!((changed.vault.state.as_str(), changed.ended.len(), changed.owed.is_none()), ("locked", 2, kept), "{case}");
        assert!(held(&vault.root).is_none() && began.elapsed() < Duration::from_secs(20), "{:?}", began.elapsed());
        assert!(!told.canceled.lock().unwrap().is_empty(), "its machine goes on with it");
        let order = crate::machines::Machines::project_run_order_key(&rents);
        assert!(api.machines.renders.lock().unwrap().get(&order).is_some_and(|over| over()), "what it ordered is still bought");
        project.folder.durable().refuse(false);
        drop(project);

        let keybag = Keybag::load(&vault.root.join(KEYBAG_FILE)).unwrap();
        let secret = keybag.unlock(Credential::Passphrase(SecretString::from(vault.passphrase.clone()))).unwrap();
        hold(&api, &vault.root, &vault.mount.view, keybag, secret);
        if case == "calcifer started again" {
            api.calcifer.ended_by_lock.lock().unwrap().clear();
            api.calcifer.project_owners.lock().unwrap().clear();
        }
        let project = api.projects.open(&api, &vault.root).unwrap();
        assert!(api.calcifer.ends_by_lock(&vault.id), "{case}: it isn't known before its first request");
        let waiting = || project.folder.walk_now().unwrap().walk.asks.into_iter().flat_map(|ask| ask.takes).map(|take| take.key).collect::<Vec<_>>();
        let opens = || async { api.projects.store(&api, &vault.id).await.unwrap().admit_new_work() };
        let to_be_read = |admitted: crate::store::Result<()>| {
            assert!(matches!(&admitted, Err(crate::store::StoreError::Locked(code)) if code == super::super::UNSAID), "{case}: {admitted:?}");
            assert!(api.calcifer.ends_by_lock(&vault.id) && api.calcifer.unplaced().unwrap().is_empty() && project.unsaid.lock().unwrap().is_some(), "{case}");
            assert_eq!((*project.walking.lock().unwrap(), api.calcifer.settling_into(&vault.id)), (false, None), "{case}");
        };
        {
            let _another = project.making_up.lock().unwrap();
            to_be_read(opens().await);
            assert_eq!((waiting(), run_row(&api, &vault, &run).cancel_requested), (vec!["waits".into()], false));
        }
        let until = Instant::now() + Duration::from_secs(30);
        if matches!(case, "the disk refuses on" | "the project can't for another reason") {
            project.folder.durable().refuse(case == "the disk refuses on");
            for _ in 0..2 {
                to_be_read(opens().await);
                assert!(project.unsaid.lock().unwrap().as_ref().is_some_and(|why| !why.is_empty()), "it doesn't say why");
            }
            project.folder.durable().refuse(false);
            if case != "the disk refuses on" { project_db("DROP TRIGGER refuses"); }
            while api.calcifer.ends_by_lock(&vault.id) {
                assert!(Instant::now() < until, "it isn't tried again");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        } else {
            // What waited says why it goes, until the next walk's board. Once taken down, it isn't again as the project opens.
            super::super::end_locked(&api, &project, &api.calcifer.lock_owes(&vault.id).unwrap().unwrap()).unwrap();
            let row = project.jobs.board().jobs.into_iter().find(|job| job.id == "waits").map(|job| (job.state, job.why));
            assert_eq!(row, Some((api::calcifer::project::JobState::Canceled, Some("Shot: the project was locked".into()))), "{case}");
        }
        if case.is_empty() {
            // A page asks for much at once: a request that comes late, held up as it takes up the project's runs, doesn't warn again once
            // another has put it right.
            let held_up = api.calcifer.run_owners.lock().unwrap();
            let (computer, id) = (api.clone(), vault.id.clone());
            let late = tokio::spawn(async move { computer.projects.store(&computer, &id).await.map(drop) });
            std::thread::sleep(Duration::from_secs(1));
            assert!(!late.is_finished());
            api.calcifer.lock_said(&vault.id);
            *project.unsaid.lock().unwrap() = None;
            drop(held_up);
            late.await.unwrap().unwrap();
            assert!(project.unsaid.lock().unwrap().is_none(), "it still says that its last lock isn't saved");
        }
        opens().await.unwrap();
        assert!(project.unsaid.lock().unwrap().is_none() && run_row(&api, &vault, &rents).state == crate::store::State::Settled, "{case}");
        assert!(waiting().is_empty(), "{case}: what waited goes on");

        let since = super::super::copied_tests::asked_of(&api, &vault.root, Some("silent"));
        assert_eq!(api.calcifer.store().lock_owes(&vault.id).unwrap().is_some(), case == "calcifer's note stays");
        for started_again in [false, true] {
            if started_again { api.calcifer.ended_by_lock.lock().unwrap().clear(); }
            opens().await.unwrap();
            assert!(!run_row(&api, &vault, &since).cancel_requested, "{case}: the lock ended a run that was asked for after it");
        }
        while finished && run_row(&api, &vault, &run).state != crate::store::State::Settled {
            assert!(Instant::now() < until, "{:?}", run_row(&api, &vault, &run));
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let ended = run_row(&api, &vault, &run);
        assert!(ended.cancel_requested, "{ended:?}");
        assert_eq!(ended.status == Some(api::calcifer::Status::Completed), finished, "{ended:?}");
        assert_eq!(told.sent.lock().unwrap().iter().filter(|sent| *sent == run.as_str()).count(), 1, "it was sent again");
        super::super::copied_tests::off(&api).await;
    }
}

/// A lock that this computer's machine can't hear of yet is told to it later, by the project's id: when it answers again, though the
/// lock was noted by a Cozy that kept no id; and at once if only the view is gone.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_machine_hears_later_which_project_was_locked() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for case in ["away", "noted before", "view gone"] {
        let temp = tempfile::tempdir().unwrap();
        let api = super::super::copied_tests::computer(temp.path());
        let vault = open_test_vault(&api, temp.path(), "later", "one");
        clocks_off(&vault.root);
        let key = temp.path().join("pod.key");
        let told = if case == "view gone" { silent_machine(&api, "local", key).await } else { runs_silently(&api, &vault, "local", key).await.1 };
        let gone = held(&vault.root).map(|session| api::machine::ViewGone { project: vault.id.clone(), view: session.lock().unwrap().mount.view().to_owned() }).unwrap();

        // As the machine makes it with a project's first run: else a lock has nothing to tell.
        if case != "view gone" { fs::create_dir_all(gone.view.join(".vault-machine")).unwrap(); }
        told.away.send_replace(case != "view gone");
        vault.mount.mounted.store(case != "view gone", Ordering::Release);
        assert_eq!(operated(&api, &vault, "lock", None).unwrap().vault.state, "locked", "{case}");
        if case != "view gone" {
            assert_eq!((api.machines.owed_projects(), told.gone.lock().unwrap().len()), (vec![vault.id.clone()], 0), "{case}");
            if case == "noted before" {
                let index = rusqlite::Connection::open(temp.path().join("cozy-home/.cozy/calcifer/state.db")).unwrap();
                assert_eq!(index.execute("UPDATE machine_owed SET project=''", []).unwrap(), 1);
                assert_eq!(api.machines.owed_projects(), [vault.id.clone()], "its folder says which it is");
            }
            told.away.send_replace(false);
            assert!(api.machines.answers_now("local").await && api.machines.pay_owed().await, "{case}");
        }
        start_tests::until("the machine to hear of it", || !told.gone.lock().unwrap().is_empty()).await;
        assert_eq!(*told.gone.lock().unwrap(), [gone], "{case}");
        start_tests::until("the end of the debt", || api.calcifer.store().owed_to("local").unwrap().is_empty()).await;
        super::super::copied_tests::off(&api).await;
    }
}

/// A lock that doesn't wait for a run on this computer takes no file from another program: it's refused, names the program, and the view
/// stays. Asked again once the file is closed, the project locks.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_takes_no_file_from_another_program() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = super::super::copied_tests::computer(temp.path());
    let vault = open_test_vault(&api, temp.path(), "a-file-open", "one");
    clocks_off(&vault.root);
    runs_silently(&api, &vault, "local", temp.path().join("pod.key")).await;
    let open = platform::durable::canonical(&vault.mount.view).unwrap().join("open");
    fs::write(&open, "open").unwrap();
    // No child of this process: those are Cozy's own.
    let other = std::process::Command::new("sh").args(["-c", "sleep 60 < \"$0\" > /dev/null 2>&1 & echo $!"]).arg(&open).output().unwrap();
    let other: u32 = String::from_utf8(other.stdout).unwrap().trim().parse().unwrap();

    let busy = operated(&api, &vault, "lock", None).err().unwrap();
    assert!(busy.code == "project_busy" && busy.message.contains(&format!("sleep ({other})")), "{busy:?}");
    assert!(held(&vault.root).is_some() && !vault.mount.forced_end.load(Ordering::Acquire));
    assert!(std::process::Command::new("kill").arg(other.to_string()).status().unwrap().success());
    while fs::read_link(format!("/proc/{other}/fd/0")).is_ok() { std::thread::sleep(Duration::from_millis(5)); }

    assert_eq!(operated(&api, &vault, "lock", None).unwrap().vault.state, "locked");
    assert!(vault.mount.forced_end.load(Ordering::Acquire));
    super::super::copied_tests::off(&api).await;
}

/// Another program that reads the project's database keeps that from being closed. The lock is refused and names it: it isn't Cozy's own work, which
/// would end by itself.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_names_the_program_that_reads_the_database() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "its-database", "one");
    clocks_off(&vault.root);
    let database = platform::durable::canonical(&vault.mount.view).unwrap().join(db::DB);
    // Its read, and it: a program with the file open that's no child of this process.
    let reads = rusqlite::Connection::open(&database).unwrap();
    reads.execute_batch("CREATE TABLE IF NOT EXISTS of_a_test (n); INSERT INTO of_a_test VALUES (1); BEGIN").unwrap();
    assert_eq!(reads.query_row("SELECT count(*) FROM of_a_test", [], |row| row.get::<_, i64>(0)).unwrap(), 1);
    let other = std::process::Command::new("sh").args(["-c", "sleep 60 < \"$0\" > /dev/null 2>&1 & echo $!"]).arg(&database).output().unwrap();
    let other: u32 = String::from_utf8(other.stdout).unwrap().trim().parse().unwrap();

    let busy = operated(&api, &vault, "lock", None).err().expect("it says that it locks by itself");
    assert!(busy.code == "project_busy" && busy.message.contains(&format!("sleep ({other})")) && !busy.message.contains(&format!("({})", std::process::id())), "{busy:?}");
    drop(reads);
    assert!(std::process::Command::new("kill").arg(other.to_string()).status().unwrap().success());
    while fs::read_link(format!("/proc/{other}/fd/0")).is_ok() { std::thread::sleep(Duration::from_millis(5)); }
    assert_eq!(operated(&api, &vault, "lock", None).unwrap().vault.state, "locked");
}

/// A program that reads the project's database where Cozy can't see whose files are open, as on macOS and Windows: the lock is refused at once all the
/// same, and doesn't take it for Cozy's own work. Once the read is over the project locks by itself, long before it would be forced to.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_is_refused_over_a_reader_it_cant_see() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "read-unseen", "one");
    // In this process, whose own files the look leaves out.
    let reads = rusqlite::Connection::open(vault.mount.view.join(db::DB)).unwrap();
    reads.execute_batch("CREATE TABLE IF NOT EXISTS of_a_test (n); INSERT INTO of_a_test VALUES (1); BEGIN").unwrap();
    assert_eq!(reads.query_row("SELECT count(*) FROM of_a_test", [], |row| row.get::<_, i64>(0)).unwrap(), 1);

    let busy = operated(&api, &vault, "lock", None).err().expect("it says that it locks by itself");
    let whose = if cfg!(target_os = "linux") { "a program that Cozy can't see still has" } else { "another program still has" };
    assert!(busy.code == "project_busy" && busy.message.contains(whose), "{busy:?}");
    drop(reads);
    let over = Instant::now();
    while held(&vault.root).is_some() {
        assert!(over.elapsed() < LOCK_FORCE / 3, "it doesn't lock by itself");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(status(&vault.root).state == "locked" && !vault.mount.forced_end.load(Ordering::Acquire));
}

/// What Cozy itself still has open in a project is never the program to close: the lock waits for it, and says what it is if it stays. A program
/// that only works in the view's folder is named.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_never_names_cozy_as_the_program_to_close() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "its-own-file", "one");
    clocks_off(&vault.root);
    let files = platform::durable::canonical(&vault.mount.view).unwrap().join("files");
    fs::create_dir_all(&files).unwrap();
    fs::write(files.join("open.png"), "open").unwrap();
    let open = fs::File::open(files.join("open.png")).unwrap();
    vault.mount.busy_unmount.store(true, Ordering::Release);

    let now = operated(&api, &vault, "lock", None).unwrap().vault;
    assert_eq!((now.state.as_str(), now.holding.as_str(), now.held_by.as_str()), ("locking", "view", ""));
    assert_eq!(now.next, ["wait: Cozy ends what it still does in the project, then it locks"]);
    assert_eq!(used_by(&vault.root).unwrap(), "Cozy itself still works on the project: a take's file. It ends that, and then the project locks by itself.");
    drop(open);
    // No child of this process.
    let other = std::process::Command::new("sh").args(["-c", "cd \"$0\"; sleep 60 > /dev/null 2>&1 & echo $!"]).arg(&vault.mount.view).output().unwrap();
    let other = String::from_utf8(other.stdout).unwrap().trim().to_owned();
    let busy = operated(&api, &vault, "lock", None).err().unwrap();
    assert!(busy.code == "project_busy" && busy.message.contains(&format!("sleep ({other})")), "{busy:?}");
    assert!(std::process::Command::new("kill").arg(&other).status().unwrap().success());
    while fs::read_link(format!("/proc/{other}/cwd")).is_ok() { std::thread::sleep(Duration::from_millis(5)); }
    vault.mount.busy_unmount.store(false, Ordering::Release);
    assert_eq!(operated(&api, &vault, "lock", None).unwrap().vault.state, "locked");
}

/// A project whose database can't be read opens nowhere. It locks all the same (cl-1535).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_that_stays_shut_locks_as_it_is() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "stays-shut", "secret-passphrase-shut");
    // As after a restart of Calcifer: nothing has it open.
    api.projects.open.lock().unwrap().remove(&vault.id);
    api.calcifer.retire_project(&vault.id);
    let closed = || !super::super::folder::closing(&vault.root);
    assert!(tokio::task::block_in_place(|| stirred_until(Instant::now() + Duration::from_secs(10), closed)));
    let database = vault.mount.view.join(db::DB);
    fs::write(&database, [0xee; 8192]).unwrap();
    api.projects.open(&api, &vault.root).err().expect("it stays shut");

    let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).expect("it locks");
    assert_eq!(changed.vault.state, "locked");
    assert_eq!(fs::read(&database).unwrap(), [0xee; 8192]);
}

fn asked(action: &str, passphrase: Option<&str>) -> VaultAsk {
    VaultAsk { action: action.into(), passphrase: passphrase.map(str::to_owned), recovery_secret: None, idle_timeout_s: None, max_duration_s: None }
}

/// A folder with an unencrypted project of `vault`'s id: a backup from before it was encrypted.
fn plain_backup(vault: &TestVault, name: &str) -> PathBuf {
    let backup = vault.root.with_file_name(name);
    fs::create_dir(&backup).unwrap();
    let at = backup.join(db::DB);
    db::create(&at, &db::Stored { written: written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    db::set_identity(&mut db::open(&at).unwrap(), &at, &vault.id, "film", Some(&super::super::code::derived(&vault.id))).unwrap();
    backup
}

/// As after a restart of Calcifer: nothing has it open.
fn let_go(api: &Arc<Api>, vault: &TestVault) {
    api.projects.open.lock().unwrap().remove(&vault.id);
    api.calcifer.retire_project(&vault.id);
    assert!(tokio::task::block_in_place(|| stirred_until(Instant::now() + Duration::from_secs(10), || !super::super::folder::closing(&vault.root))));
}

/// While its original is locked too: the index has only that one's folder, whose keybag says the id. An encrypted copy opens as it is.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_of_a_locked_project_gets_an_id_of_its_own() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for viewed in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
        let vault = open_test_vault(&api, temp.path(), "film", "one");
        let (backup, sealed) = (plain_backup(&vault, "backup"), vault.root.with_file_name("sealed"));
        fs::create_dir_all(sealed.join(BACKING)).unwrap();
        fs::copy(vault.root.join(KEYBAG_FILE), sealed.join(KEYBAG_FILE)).unwrap();
        // Its files copied out of the open view, or a backup from before its keys.
        if viewed {
            crate::private_io::descriptor_for_mounted(&vault.mount.view, &vault.id, 1).unwrap();
            fs::copy(vault.mount.view.join(api::machine::LOCAL_PRIVATE_MARKER), backup.join(api::machine::LOCAL_PRIVATE_MARKER)).unwrap();
        } else {
            crate::private_io::descriptor_for_mounted(&backup, &vault.id, 1).unwrap();
        }
        tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("lock", None), &mut Progress::quiet())).unwrap();
        if !viewed {
            let keys = Keybag::create_generation(&vault.id, 2, SecretString::from("one".to_owned())).unwrap();
            keys.keybag.save(&vault.root.join(KEYBAG_FILE)).unwrap();
        }
        let store = api.calcifer.store();
        assert!(super::super::original(store, &vault.id, &sealed).is_none());

        let (id, code) = { let copy = api.projects.open(&api, &backup).unwrap(); (copy.id.clone(), store.known_project(&copy.id).unwrap().unwrap().code) };
        assert!(id != vault.id && code != super::super::code::derived(&vault.id), "{id} {code}");
        assert!(super::super::copy_told(&backup).unwrap().contains(vault.root.to_str().unwrap()));
        assert_eq!(api.projects.open(&api, &backup).unwrap().id, id);
        assert!(store.known_project(&vault.id).unwrap().is_none());
        // The locked one is as it was, and opens.
        assert_eq!(status(&location(&api, &vault.id).unwrap()).state, "locked");
        let keybag = Keybag::load(&vault.root.join(KEYBAG_FILE)).unwrap();
        let secret = keybag.unlock(Credential::Passphrase(SecretString::from("one".to_owned()))).unwrap();
        hold(&api, &vault.root, &vault.mount.view, keybag, secret);
        assert_eq!(api.projects.open(&api, &vault.root).unwrap().id, vault.id);
    }
}

/// Of two encrypted folders with one id, the one that's decrypted keeps it, also where it's moved to: it's no copy of the other.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_decrypted_project_keeps_its_id() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    let (plain, sealed) = (plain_backup(&vault, "plain"), vault.root.with_file_name("sealed"));
    fs::create_dir_all(sealed.join(BACKING)).unwrap();
    fs::copy(vault.root.join(KEYBAG_FILE), sealed.join(KEYBAG_FILE)).unwrap();
    tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("lock", None), &mut Progress::quiet())).unwrap();
    let store = api.calcifer.store();
    // Used last, so listed first.
    store.project_opened(&vault.id, "sealed", &sealed, Some(i64::MAX), None).unwrap();
    store.project_locked(&vault.id, &sealed).unwrap();
    assert_eq!(store.project_roots().unwrap().len(), 2);

    fs::remove_dir_all(&vault.root).unwrap();
    fs::rename(&plain, &vault.root).unwrap();
    crate::private_io::descriptor_for_mounted(&vault.root, &vault.id, 1).unwrap();
    let opened = |at: &FsPath| { let project = api.projects.open(&api, at).unwrap(); (project.id.clone(), project.code.clone()) };
    let before = opened(&vault.root);
    assert_eq!(before.0, vault.id);
    let_go(&api, &vault);
    let moved = vault.root.with_file_name("moved");
    fs::rename(&vault.root, &moved).unwrap();
    super::super::indexed(&api).unwrap();
    assert!(store.known_project(&vault.id).unwrap().is_none());
    assert_eq!(opened(&moved), before);
    assert_eq!(super::super::copy_told(&moved), None);

    // Its id and code name it, not the locked one that has them too, which doesn't open beside it.
    let names = || [&before.0, &before.1].map(|name| location(&api, name).unwrap());
    assert_eq!(names(), [moved.clone(), moved.clone()]);
    let refused = tokio::task::block_in_place(|| operate(&api, &sealed, &mut asked("unlock", Some("one")), &mut Progress::quiet())).err().unwrap();
    assert!(refused.code == "vault_project_copy" && refused.message.contains(moved.to_str().unwrap()), "{refused:?}");
    assert_eq!(names(), [moved.clone(), moved]);
}

/// Calcifer's log names what's known to be unencrypted. A folder that's gone or empty, as a drive's is once it's out, doesn't tell, and gets
/// no log of its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_log_names_only_what_is_known_to_be_unencrypted() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    clocks_off(&vault.root);
    let (plain, view) = (plain_backup(&vault, "plain"), vault.root.join(RUNTIME_DIR).join("one").join("view"));
    let named = |dir: &FsPath| {
        let named = crate::prefetch::named(dir);
        assert_eq!(nameable(&dir.join(super::super::folder::RUNS)), named, "{}", dir.display());
        named
    };
    assert!(named(&plain) && nameable(plain.parent().unwrap()));
    assert!(!named(&vault.root) && !named(&vault.mount.view) && !named(&view), "open");
    let logs = |storage: &FsPath| crate::private_io::own_log(storage).is_some();
    assert!(logs(&plain) && logs(&vault.mount.view) && !logs(&vault.root));

    let_go(&api, &vault);
    tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("lock", None), &mut Progress::quiet())).unwrap();
    assert!(!named(&vault.root) && !named(&view), "locked");
    for gone in [&vault.root, &plain] {
        fs::remove_dir_all(gone).unwrap();
        assert!(!named(gone) && !named(&view), "removed: {}", gone.display());
        assert!(!logs(gone) && !logs(&view) && !gone.exists(), "it stays gone: {}", gone.display());
        fs::create_dir(gone).unwrap();
        assert!(!named(gone) && !logs(gone), "empty: {}", gone.display());
        assert!(fs::read_dir(gone).unwrap().next().is_none());
    }
}

/// What an unlock opened goes again if it fails: nothing mounted, no keys. One that was open before stays so.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_unlock_leaves_the_project_locked() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for (was_open, busy, passphrase) in [(false, false, "one"), (false, true, "one"), (true, false, "one"), (true, false, "wrong")] {
        let temp = tempfile::tempdir().unwrap();
        let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
        let vault = open_test_vault(&api, temp.path(), "film", "one");
        clocks_off(&vault.root);
        let_go(&api, &vault);
        // It can't open: another folder goes by its id.
        let backup = plain_backup(&vault, "backup");
        api.calcifer.store().project_opened(&vault.id, "backup", &backup, None, None).unwrap();
        // Its view was about to close: unlocking takes it back first.
        if !was_open { mark_closing(&mut held(&vault.root).unwrap().lock().unwrap()); }
        vault.mount.busy_unmount.store(busy, Ordering::Release);
        let failed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("unlock", Some(passphrase)), &mut Progress::quiet())).err().unwrap();
        let what = format!("open before: {was_open}, a file of it open: {busy}, {passphrase}: {}", failed.message);
        assert_eq!(failed.code == "vault_copy", passphrase == "one", "{what}");
        let state = if was_open { "unlocked" } else if busy { "locking" } else { "locked" };
        assert_eq!((status(&vault.root).state.as_str(), vault.mount.mounted.load(Ordering::Acquire), held(&vault.root).is_some()), (state, state != "locked", state != "locked"), "{what}");
        assert_eq!(failed.message.contains(". The project isn't locked again yet"), busy, "{what}");
        if busy { assert!(view(&vault.root).is_err(), "{what}"); }
        vault.mount.busy_unmount.store(false, Ordering::Release);
        if !was_open && !busy {
            // Asked again, now that it's locked: refused before anything is mounted.
            api.calcifer.store().project_opened(&vault.id, "backup", &backup, None, None).unwrap();
            let refused = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("unlock", Some(passphrase)), &mut Progress::quiet())).err().unwrap();
            assert_eq!((refused.code.as_str(), refused.message.contains(backup.to_str().unwrap()), status(&vault.root).state.as_str()), ("vault_project_copy", true, "locked"), "{}", refused.message);
        }
    }
}

/// The disk refuses each save of a project: it's unlocked all the same, to be read, and says so. It locks too. So does one whose decryption
/// was interrupted, and it also names that one's folder if it can't go.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_is_unlocked_while_the_disk_refuses_its_saves() {
    use std::os::unix::fs::PermissionsExt as _;
    if rustix::process::geteuid().is_root() {
        return eprintln!("skipped: root writes to every folder");
    }
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for (decrypted, stays) in [(false, false), (true, false), (true, true)] {
        let temp = tempfile::tempdir().unwrap();
        let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
        let vault = open_test_vault(&api, temp.path(), "film", "one");
        clocks_off(&vault.root);
        let view = vault.mount.view.clone();
        let of = [db::DB, "project.db-wal", "project.db-shm"].map(|name| view.join(name));
        // Open until its files are read: the last connection to close takes its log with it.
        let open = db::open(&of[0]).unwrap();
        db::set_meta(&open, &of[0], "beside", Some("1")).unwrap();
        let left = of.each_ref().map(|path| fs::read(path).unwrap());
        drop(open);
        let_go(&api, &vault);
        // As a Calcifer that was killed left them. No new file can be made beside them, as on a full disk.
        for (path, bytes) in of.iter().zip(left) { fs::write(path, bytes).unwrap(); }
        let mode = |mode| fs::set_permissions(&view, fs::Permissions::from_mode(mode)).unwrap();
        mode(0o555);
        let ask = |action: &str, id: &str| {
            let (events, _) = tokio::sync::watch::channel(::api::calcifer::project::VaultEvent::Accepted { action: action.into() });
            tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked(action, Some("one")), &mut Progress::with_operation(events, id.into(), "binding".into())))
        };
        let staged = decrypted.then(|| decryption_left(&vault).staged);
        if stays { decrypt_tests::undeletable(staged.as_ref().unwrap(), false); }
        mark_closing(&mut held(&vault.root).unwrap().lock().unwrap());
        let opened = ask("unlock", "first").unwrap();
        let said = opened.unfinished.unwrap();
        assert!(opened.vault.state == "unlocked" && said.contains("can't save anything now"), "{said}");
        assert_eq!(staged.as_ref().map(|staged| (staged.exists(), said.contains(staged.to_str().unwrap()))), decrypted.then_some((stays, stays)), "{said}");
        assert_eq!(api.projects.open(&api, &vault.root).unwrap().folder.refusal().unwrap().code, super::super::folder::DISK_FAILED);
        let locked = ask("lock", "second").map_or_else(|why| why.code.to_string(), |changed| changed.vault.state);
        assert_eq!(locked, if stays { "project_storage_pending" } else { "locked" });
        mode(0o755);
    }
}

/// A run that still writes into the project holds up its closing after an unlock that failed. Nothing reads it from then on, and it locks as
/// the run ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_unlock_locks_the_project_once_its_run_has_written() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    clocks_off(&vault.root);
    let (run, _number, driving) = insert_active_here_run(&api, &vault);
    let project = api.projects.open(&api, &vault.root).unwrap();
    let owner = super::super::RunOwner::of(&project, &api.calcifer);
    drop(project);
    mark_closing(&mut held(&vault.root).unwrap().lock().unwrap());
    // What this unlock is to finish can't be: the project's database isn't there.
    change_left(&vault.root, None);
    let (db, aside) = (vault.mount.view.join(db::DB), temp.path().join("aside.db"));
    fs::rename(&db, &aside).unwrap();
    let failed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("unlock", Some("one")), &mut Progress::quiet())).err().unwrap();
    assert!(failed.code == "vault_identity" && failed.message.contains("isn't locked again yet: a run is still writing"), "{failed:?}");
    assert_eq!((view(&vault.root).is_err(), held(&vault.root).map(|session| session.lock().unwrap().closing)), (true, Some(true)));
    fs::rename(&aside, &db).unwrap();
    let clock = tokio::task::spawn_blocking({ let (api, root) = (api.clone(), vault.root.clone()); move || lapse(&api, &root) });
    owner.store().unwrap().settle(run.as_str(), &api::machine::Outcome { status: "succeeded".into(), ..Default::default() }, 1).unwrap();
    drop((owner, driving));
    clock.await.unwrap();
    assert!(held(&vault.root).is_none() && !vault.mount.mounted.load(Ordering::Acquire));
}

/// A folder that the last storage change left and that can't go doesn't keep the project shut: it's named, with what to do.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_a_storage_change_left_keeps_no_project_shut() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    // An earlier build kept it; or it was never checked and its place beside the project gets taken.
    for left in ["kept", "unchecked"] {
        let temp = tempfile::tempdir().unwrap();
        let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
        let vault = open_test_vault(&api, temp.path(), "film", "one");
        clocks_off(&vault.root);
        let saved = change_left(&vault.root, None);
        let mut record = conversion(&vault.root).unwrap().unwrap();
        (record.remove_source, record.verified) = (left != "kept", left != "unchecked");
        save_conversion(&record).unwrap();
        let taken = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let unlock = || tokio::task::block_in_place(|| {
            let (root, taken) = (vault.root.clone(), taken.clone());
            let take = move || {
                let taken = taken.fetch_add(1, Ordering::Relaxed) + 1;
                let name = if taken == 1 { "film-unencrypted-copy".to_owned() } else { format!("film-unencrypted-copy-{taken}") };
                fs::create_dir_all(root.with_file_name(name).join("in it")).unwrap();
            };
            if left == "unchecked" { decrypt_tests::EACH.set(Some(Box::new(take))); }
            let unlocked = operate(&api, &vault.root, &mut asked("unlock", Some("one")), &mut Progress::quiet());
            decrypt_tests::EACH.set(None);
            unlocked.unwrap()
        });
        for _ in 0..2 {
            mark_closing(&mut held(&vault.root).unwrap().lock().unwrap());
            let unlocked = unlock();
            let named = |line: &String| line.contains(saved.to_str().unwrap());
            assert!(unlocked.unfinished.as_ref().is_some_and(|said| named(said) && said.contains("delete it")), "{left}: {:?}", unlocked.unfinished);
            let kept = unlocked.vault.kept.iter().find(|line| named(line)).unwrap();
            assert_eq!(kept.contains("you can delete it"), left != "unchecked", "{kept}");
            assert_eq!((unlocked.vault.state.as_str(), unlocked.vault.view.is_some(), saved.exists()), ("unlocked", true, true), "{left}");
            assert_eq!(api.projects.open(&api, &vault.root).unwrap().id, vault.id);
        }
        // Once it's gone, the next unlock has nothing to say.
        fs::remove_dir_all(&saved).unwrap();
        record.verified = true;
        save_conversion(&record).unwrap();
        let unlocked = unlock();
        assert_eq!((unlocked.unfinished, unlocked.vault.state.as_str(), receipt_path(&vault.root).exists()), (None, "unlocked", false), "{left}");
    }
}

/// Nor does the storage change's work folder, which holds nothing the project lacks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_storage_change_s_work_folder_keeps_no_project_shut() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for verified in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
        let vault = open_test_vault(&api, temp.path(), "film", "one");
        clocks_off(&vault.root);
        change_left(&vault.root, None);
        let mut record = conversion(&vault.root).unwrap().unwrap();
        (record.remove_source, record.verified) = (true, verified);
        save_conversion(&record).unwrap();
        // Another writer's mark keeps it.
        fs::create_dir(record.staged.join(RUNTIME_DIR)).unwrap();
        fs::write(record.staged.join(RUNTIME_DIR).join("owner"), "someone's").unwrap();
        let unlock = || {
            mark_closing(&mut held(&vault.root).unwrap().lock().unwrap());
            tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("unlock", Some("one")), &mut Progress::quiet())).unwrap()
        };
        for _ in 0..2 {
            let unlocked = unlock();
            let named = |said: &String| said.contains(record.staged.to_str().unwrap()) && said.contains("delete it");
            assert!(unlocked.unfinished.as_ref().is_some_and(named), "verified {verified}: {:?}", unlocked.unfinished);
            assert_eq!((unlocked.vault.state.as_str(), unlocked.vault.view.is_some(), record.staged.exists()), ("unlocked", true, true));
            assert_eq!(api.projects.open(&api, &vault.root).unwrap().id, vault.id);
        }
        fs::remove_dir_all(&record.staged).unwrap();
        let unlocked = unlock();
        assert_eq!((unlocked.unfinished, unlocked.vault.state.as_str(), receipt_path(&vault.root).exists()), (None, "unlocked", false));
    }
}

/// Nor does that of a change that was undone. A decryption's holds readable files. It never leaves the project's folder, and the project
/// doesn't count as locked while it's there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_undone_change_s_work_folder_keeps_no_project_shut() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for (decrypts, &closed) in [false, true].into_iter().flat_map(|decrypts| decrypt_tests::ways().iter().map(move |closed| (decrypts, closed))) {
        let temp = tempfile::tempdir().unwrap();
        let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
        let vault = open_test_vault(&api, temp.path(), "film", "one");
        clocks_off(&vault.root);
        let mut record = decryption_left(&vault);
        if !decrypts {
            record.plain = None;
            fs::remove_file(record.staged.join("clip.mp4")).unwrap();
            record.source_key = Some(std::mem::replace(&mut record.key_id, "another".into()));
            fs::create_dir(record.staged.join(BACKING)).unwrap();
            save_conversion(&record).unwrap();
        }
        decrypt_tests::undeletable(&record.staged, closed);
        let (staged, beside) = (record.staged.to_str().unwrap(), fs::read_dir(vault.root.parent().unwrap()).unwrap().count());
        for _ in 0..2 {
            mark_closing(&mut held(&vault.root).unwrap().lock().unwrap());
            let unlocked = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("unlock", Some("one")), &mut Progress::quiet())).unwrap_or_else(|why| panic!("decrypts {decrypts}: {}", why.message));
            let said = unlocked.unfinished.unwrap_or_default();
            assert_eq!((unlocked.vault.state.as_str(), said.contains(staged), said.contains("can be read without")), ("unlocked", true, decrypts), "{said}");
            assert_eq!(unlocked.vault.kept.iter().filter(|said| said.contains(staged)).count(), usize::from(decrypts), "{:?}", unlocked.vault.kept);
        }
        let locked = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("lock", None), &mut Progress::quiet()).and_then(|changed| once_locked(&vault.root, changed)));
        match locked {
            Ok(locked) => assert_eq!((decrypts, locked.vault.state.as_str()), (false, "locked")),
            Err(why) => assert_eq!((decrypts, &*why.code, why.message.contains(staged)), (true, "project_storage_pending", true), "{}", why.message),
        }
        assert_eq!((record.staged.exists(), fs::read_dir(vault.root.parent().unwrap()).unwrap().count()), (true, beside), "nothing moves out beside it");
        #[cfg(unix)]
        if closed { fs::set_permissions(record.staged.join("closed"), std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap(); }
        if !closed { fs::remove_dir_all(&record.staged).unwrap(); }
        recover_conversion(&vault.root).unwrap();
        assert_eq!((status(&vault.root).state.as_str(), record.staged.exists(), receipt_path(&vault.root).exists()), ("locked", false, false));
    }
}

/// A lock keeps a record of itself in the project. It locks one whose record can't be written too, as here, where the index leads elsewhere.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_locks_whatever_the_index_says() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(&platform::durable::canonical(temp.path()).unwrap());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    let_go(&api, &vault);
    let backup = plain_backup(&vault, "backup");
    api.calcifer.store().project_opened(&vault.id, "backup", &backup, None, None).unwrap();
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut asked("lock", None), &mut Progress::quiet())).unwrap();
    assert_eq!((changed.vault.state.as_str(), vault.mount.mounted.load(Ordering::Acquire)), ("locked", false));
    // The index knows it by its folder again, and the other one gets an id of its own once it's opened.
    assert_ne!(api.projects.open(&api, &backup).unwrap().id, vault.id);
    assert_eq!(status(&location(&api, &vault.id).unwrap()).state, "locked");
}

/// A project that is still open or mounted is never called locked: until its view is gone it's locking, said at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_project_is_locking_until_its_view_is_gone() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "slow-unmount", "secret-passphrase-slow");
    clocks_off(&vault.root);
    // On a thread of its own, so what waits for the session fails here instead of holding up the test.
    fn beside<T: Send + 'static>(ask: impl FnOnce() -> T + Send + 'static) -> impl FnOnce() -> T {
        let (say, said) = std::sync::mpsc::channel();
        let runtime = tokio::runtime::Handle::current();
        std::thread::spawn(move || { let _runtime = runtime.enter(); say.send(ask()) });
        move || tokio::task::block_in_place(|| said.recv_timeout(Duration::from_secs(20))).expect("an answer")
    }
    let lock = || {
        let (api, root) = (api.clone(), vault.root.clone());
        beside(move || {
            let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
            operate(&api, &root, &mut ask, &mut Progress::quiet()).map(|changed| (changed.vault, changed.owed))
        })
    };
    let held_up = vault.mount.held_up.lock().unwrap();
    vault.mount.gone_first.store(true, Ordering::Release);
    let locking = lock();
    assert!(tokio::task::block_in_place(|| (0..1000).any(|_| { std::thread::sleep(Duration::from_millis(10)); view_goes(&vault.root) })));
    let root = vault.root.clone();
    let (now, refused) = beside(move || (status(&root), view(&root).unwrap_err()))();
    assert_eq!((now.state.as_str(), now.holding.as_str()), ("locking", "view"));
    assert!(now.view.is_none() && now.next[0].starts_with("wait"), "{now:?}");
    assert!(refused.code == "project_locked" && refused.message.contains("the project is locking"), "{refused:?}");
    drop(held_up);
    locking().unwrap_err();
    assert_eq!(status(&vault.root).state, "locking");

    // The view went, though its unmount failed: asked again, the lock is done at once.
    let (now, owed) = lock()().unwrap();
    assert_eq!((now.state.as_str(), now.holding.as_str(), owed), ("locked", "", None));
    assert!(view(&vault.root).unwrap_err().message == "the project is locked");
}

/// Its view gone before the lock, there's nothing to ask the project's machine, and no word that it didn't answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_whose_view_had_gone_says_nothing_of_the_machine() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "gone-before", "secret-passphrase-gone");
    clocks_off(&vault.root);
    crate::private_io::descriptor_for_mounted(&vault.mount.view, &vault.id, 1).unwrap();
    vault.mount.mounted.store(false, Ordering::Release);
    let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).unwrap();
    assert_eq!((changed.vault.state.as_str(), changed.owed), ("locked", None));
}

/// A machine free for a run while the run's project was locked doesn't get it. The run is placed once the project is unlocked.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_without_a_machine_is_placed_once_its_project_is_unlocked() {
    use super::super::copied_tests::{asked_of, computer, machines_quiet, off, placing};
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = computer(temp.path());
    let vault = open_test_vault(&api, temp.path(), "unplaced", "one");
    clocks_off(&vault.root);
    asked_of(&api, &vault.root, None);
    let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
    tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).unwrap();
    assert_eq!(status(&vault.root).state, "locked");
    machines_quiet(&api).await;

    let keybag = Keybag::load(&vault.root.join(KEYBAG_FILE)).unwrap();
    let secret = keybag.unlock(Credential::Passphrase(SecretString::from(vault.passphrase.clone()))).unwrap();
    hold(&api, &vault.root, &vault.mount.view, keybag, secret);
    api.projects.open(&api, &vault.root).unwrap();
    drop(api.projects.store(&api, &vault.id).await.unwrap());
    assert!(placing(&api).await);
    off(&api).await;
}

/// A project's choice of machines counts also when nothing has it open, and for what's made ahead. While it can't be read, nothing goes
/// anywhere.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_closed_projects_choice_of_machines_counts() {
    use crate::placement::{Work, candidates};
    use api::calcifer::{MachineKind, MachineState, On};
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    for (name, state) in [("chosen", MachineState::Booting), ("idle", MachineState::Ready)] {
        api.calcifer.maintenance_store().put_machine(&crate::store::MachineRow {
            name: name.into(), kind: MachineKind::Rental, trust: crate::store::Trust::Own, hub: String::new(), rental_id: None, endpoint: None,
            key: temp.path().join("pod.key"), state, served: true, reason: None, tier: None,
        }).unwrap();
    }
    let vault = open_test_vault(&api, temp.path(), "chooses", "one");
    clocks_off(&vault.root);
    let choose = |machines: &[String]| api.projects.open(&api, &vault.root).unwrap().folder.set_machines(machines).unwrap();
    let goes = |named: &str| {
        assert!(api.projects.open_now(&vault.id).is_none(), "something has it open");
        candidates(&api, &Work::for_project(Some(named))).map(|placed| placed.machines)
    };
    let id = vault.id.as_str();
    assert!(goes(id).unwrap().contains(&On::Machine("idle".into())));

    choose(&["chosen".into()]);
    for named in [id, vault.root.to_str().unwrap()] {
        assert_eq!(goes(named).unwrap(), [On::Machine("chosen".into())]);
    }
    let ahead = crate::enhance::Place { project: Some(id.into()), priority: ::api::machine::Priority::Batch, ..Default::default() };
    let ahead = tokio::time::timeout(Duration::from_secs(20), crate::vlm::run_json_call(&api, ahead, "qwen4/ask", Default::default()));
    assert_eq!(ahead.await.expect("sent somewhere").unwrap_err().code, "speculative_deferred");

    rusqlite::Connection::open(vault.mount.view.join(db::DB)).unwrap().execute("UPDATE meta SET value = 'chosen' WHERE key = 'machines'", []).unwrap();
    assert_eq!(goes(id).unwrap_err().code, "project_machines");
    choose(&["chosen".into()]);
    let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
    tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).unwrap();
    assert_eq!(goes(id).unwrap_err().code, "project_locked");
}

/// What a storage change leaves in the open project at `root` if its original can't be removed: that, and its receipt. The original was
/// unencrypted, or had other keys. No later look removes it either, as with a change that was to keep it.
pub(in crate::project) fn change_left(root: &FsPath, source_key: Option<String>) -> PathBuf {
    let (staged, saved) = (root.join(".cozy-vault-stage-left"), root.join(".cozy-project-source-left"));
    for part in [&staged, &saved] { fs::create_dir(part).unwrap(); }
    fs::write(saved.join("film.txt"), "the original").unwrap();
    let id = |at: &FsPath| Some(directory_id(at).unwrap());
    save_conversion(&Conversion { root: root.to_owned(), staged: staged.clone(), saved: saved.clone(), key_id: Keybag::load(&root.join(KEYBAG_FILE)).unwrap().info().key_id,
        remove_source: false, source_id: id(&saved), root_id: id(root), staged_id: id(&staged), ready: true, internal: true, source_key, backing_id: id(&root.join(BACKING)),
        verified: true, plain: None, source_files: vec![], target_files: vec![], copied: false, switched: None, settled: None, forms: false }).unwrap();
    saved
}

/// What a decryption leaves that was interrupted as it copied.
fn decryption_left(vault: &TestVault) -> Conversion {
    fs::remove_file(change_left(&vault.root, None).join("film.txt")).unwrap();
    let mut record = conversion(&vault.root).unwrap().unwrap();
    (record.remove_source, record.verified, record.ready) = (true, false, false);
    let generation = Keybag::load(&vault.root.join(KEYBAG_FILE)).unwrap().info().generation;
    record.plain = Some(PlainConversion { project_id: vault.id.clone(), generation, ready: false, source_id: record.root_id.unwrap(), staged_id: record.staged_id.unwrap(), cleanup_started: false });
    fs::write(record.staged.join("clip.mp4"), "a clip").unwrap();
    save_conversion(&record).unwrap();
    record
}

/// A project isn't locked while it's open, nor closed with an unencrypted copy in its folder, whatever became of its last storage change.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_project_with_an_unencrypted_copy_in_its_folder_is_not_locked() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "copy-left", "secret-passphrase-copy");
    clocks_off(&vault.root);
    let root = &vault.root;
    let lock = || {
        let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        tokio::task::block_in_place(|| operate(&api, root, &mut ask, &mut Progress::quiet()).and_then(|changed| once_locked(root, changed))).map(|changed| changed.vault.state)
    };
    let left = change_left(root, None);
    let now = status(root);
    assert!(view(root).is_ok() && now.state == "unlocked" && now.kept.iter().any(|line| line.contains(left.to_str().unwrap())), "{now:?}");
    // Closing it, and closed.
    for _ in 0..2 {
        let refused = lock().unwrap_err();
        assert!(refused.code == "project_storage_pending" && refused.message.contains(left.to_str().unwrap()), "{refused:?}");
        let now = status(root);
        assert!(held(root).is_none() && now.state == "storage_update_required" && now.kept.iter().any(|line| line.contains(left.to_str().unwrap())), "{now:?}");
    }
    // Removed by hand, its files' names go too.
    fs::remove_dir_all(&left).unwrap();
    let named = Conversion { source_files: vec![("film.txt".into(), [0; 32])], ..conversion(root).unwrap().unwrap() };
    save_conversion(&named).unwrap();
    assert_eq!(status(root).state, "storage_update_required");
    recover_conversion(root).unwrap();
    assert!(!receipt_path(root).exists() && !named.staged.exists());
    assert_eq!((status(root).state.as_str(), lock().unwrap().as_str()), ("locked", "locked"));
    // The one from before a change of its keys is encrypted.
    let left = change_left(root, Some("key-before".into()));
    assert_eq!((status(root).state.as_str(), lock().unwrap().as_str()), ("locked", "locked"));
    assert!(status(root).kept.iter().any(|line| line.contains(left.to_str().unwrap())));
    let _changing = Converting::begin(root).unwrap();
    assert_eq!(status(root).state, "storage_update_required");
}

/// Files copied with a project's folder while it was open can be read there, and so can an unencrypted part of a storage change. A lock
/// takes them in while the project is open. Closed, it can't without the keys: it leaves them, says what they are and where, and doesn't
/// succeed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_project_with_readable_files_copied_into_its_folder_is_not_locked() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "copied-in", "secret-passphrase-copied");
    clocks_off(&vault.root);
    let root = &vault.root;
    let lock = || {
        let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        tokio::task::block_in_place(|| operate(&api, root, &mut ask, &mut Progress::quiet()).and_then(|changed| once_locked(root, changed))).map(|changed| changed.vault.state)
    };
    let copied = |at: &FsPath| {
        let clip = at.join(RUNTIME_DIR).join("copied/view/clip.txt");
        fs::create_dir_all(clip.parent().unwrap()).unwrap();
        fs::write(at.join(RUNTIME_DIR).join("owner"), RUNTIME_MARKER).unwrap();
        fs::write(&clip, "a clip").unwrap();
        clip
    };
    let named = |at: &FsPath, clip: &FsPath| {
        let (refused, at) = (lock().unwrap_err(), at.to_str().unwrap());
        assert!(refused.code == "project_storage_pending" && refused.message.contains(at), "{refused:?}");
        let now = status(root);
        assert!(now.state == "storage_update_required" && now.kept.iter().any(|line| line.contains(at)) && clip.is_file(), "{now:?}");
        assert!(view(root).unwrap_err().message.contains("not everything in its folder is encrypted"));
    };
    let (clip, part, view_of_it) = (copied(root), root.join(".cozy-project-source-part"), work_view(root).unwrap());
    let note = part.join("note.txt");
    fs::create_dir(&part).unwrap();
    fs::write(&note, "a note").unwrap();
    // One with a link in it can't go in.
    let linked = root.join(".cozy-project-source-linked");
    fs::create_dir(&linked).unwrap();
    fs::write(linked.join("clip.txt"), "another clip").unwrap();
    platform::durable::symlink(&view_of_it.join(db::DB), &linked.join("link")).unwrap();
    // Open already, opening it again leaves them where they are.
    drop(tokio::task::block_in_place(|| api.projects.open(&api, root)).unwrap());
    assert!(clip.is_file() && note.is_file());
    let now = status(root);
    assert!(now.state == "unlocked" && now.kept.iter().filter(|line| line.contains("Lock the project and Cozy takes it in")).count() == 3, "{now:?}");
    let first = lock().unwrap_err();
    let beside: Vec<_> = fs::read_dir(root.parent().unwrap()).unwrap().map(|entry| entry.unwrap().path()).filter(|path| path.to_string_lossy().contains("-unencrypted-copy")).collect();
    assert!(beside.len() == 1 && beside[0].join("clip.txt").is_file(), "{beside:?}");
    let left = beside[0].to_str().unwrap();
    for refused in [first, lock().unwrap_err()] {
        assert!(refused.code == "project_storage_pending" && refused.message.contains("is locked, but") && refused.message.contains(left), "{refused:?}");
    }
    let now = status(root);
    assert!(now.state == "locked" && now.kept.iter().any(|line| line.contains(left)), "{now:?}");
    let elsewhere = root.with_file_name("elsewhere");
    fs::rename(left, &elsewhere).unwrap();
    assert_eq!(lock().unwrap(), "locked");
    fs::rename(&elsewhere, left).unwrap();
    // Known by this project's id, nobody has made it one of its own.
    api.calcifer.store().project_opened(&vault.id, "copied-in", &beside[0], None, None).unwrap();
    assert!(lock().is_err());
    // Opened as a project of its own, it's no leftover any more.
    api.calcifer.store().project_opened("another", "film", &beside[0], None, None).unwrap();
    assert_eq!(lock().unwrap(), "locked");
    let now = status(root).kept;
    assert_eq!(now.iter().filter(|line| line.contains(left)).collect::<Vec<_>>(), [&format!("{left} is an unencrypted project with files of this one.")]);
    assert!(copies_left_by_deleting(root).iter().all(|line| !line.contains(left)));
    let taken: BTreeSet<_> = fs::read_dir(view_of_it.join(TAKEN_IN)).unwrap().flat_map(|copy| fs::read_dir(copy.unwrap().path()).unwrap()).map(|file| fs::read_to_string(file.unwrap().path()).unwrap()).collect();
    assert_eq!(taken, ["a clip", "a note"].map(String::from).into());
    assert!(!clip.exists() && !note.exists());

    let clip = copied(root);
    for _ in 0..2 { named(clip.parent().unwrap(), &clip); }
    fs::remove_dir_all(root.join(RUNTIME_DIR)).unwrap();
    let is_locked = || assert_eq!((status(root).state.as_str(), lock().unwrap().as_str()), ("locked", "locked"));
    is_locked();
    fs::create_dir_all(&part).unwrap();
    is_locked();
    let clip = part.join("clip.txt");
    fs::write(&clip, "a clip").unwrap();
    named(&part, &clip);
    // One from a change of its keys is encrypted, but not what was open in it.
    fs::remove_file(clip).unwrap();
    fs::create_dir(part.join(BACKING)).unwrap();
    fs::write(part.join(BACKING).join("sealed"), "sealed").unwrap();
    is_locked();
    let clip = copied(&part);
    named(&part, &clip);
}

/// The views a test has on the mount table, and those it lets end.
pub(super) static ON_TABLE: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
pub(super) static ENDS: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
/// Those of them that a program has in use.
pub(super) static IN_USE: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

/// A view that Calcifer couldn't take over as it started is still served: the project isn't locked, and no second view of it opens.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_project_with_a_view_nobody_took_over_is_not_locked() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "left-open", "secret-passphrase-left");
    let root = &vault.root;
    let ask = |action: &str, passphrase: Option<String>| {
        let mut ask = VaultAsk { action: action.into(), passphrase, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        tokio::task::block_in_place(|| operate(&api, root, &mut ask, &mut Progress::quiet())).map(|changed| changed.vault)
    };
    assert_eq!(ask("lock", None).unwrap().state, "locked");
    let other_home = make_api(&temp.path().join("other-home"));
    for whose in ["its own", "another home's", "an earlier build's"] {
        let runtime = match whose {
            "its own" => project_runtime(&api, root).unwrap(),
            "another home's" => project_runtime(&other_home, root).unwrap(),
            _ => root.join(RUNTIME_DIR).join("one"),
        };
        fs::create_dir_all(&runtime).unwrap();
        let at = view_path(&runtime).unwrap();
        let served = platform::lock::LockFile::new(runtime.join("supervisor.lock")).try_lock(platform::lock::Kind::Exclusive).unwrap().unwrap();
        assert_eq!(status(root).state, "locked", "off the mount table, it is mounted no more");
        ON_TABLE.lock().unwrap().insert(at.clone());
        let left = || { let now = status(root); (now.state, now.holding, now.next) };
        let expected = ("locking".to_owned(), "left".to_owned(), vec!["cozy vault lock".to_owned()]);
        assert_eq!(left(), expected);
        assert!(view(root).unwrap_err().message.contains("isn't locked yet"));
        let refused = ask("unlock", Some(vault.passphrase.clone())).unwrap_err();
        assert!(refused.message.contains("isn't locked yet") && held(root).is_none(), "{refused:?}");
        // A copy of the folder isn't what is open, though it came with the same.
        if whose != "an earlier build's" {
            let (copy, said) = (root.with_file_name("copied-open"), FsPath::new(RUNTIME_DIR).join(runtime.file_name().unwrap()));
            fs::create_dir_all(copy.join(&said)).unwrap();
            for file in [AT, "supervisor.lock"] { fs::copy(root.join(&said).join(file), copy.join(&said).join(file)).unwrap(); }
            assert!(left_open(&copy).is_empty(), "{whose}");
            retire_orphaned_views(&copy).unwrap();
            assert!(!copy.join(&said).exists() && view_path(&runtime).unwrap() == at && at.parent().unwrap().read_dir().is_ok(), "{whose}");
        }
        // This one can't be ended here, so the lock doesn't say that it is.
        ask("lock", None).unwrap_err();
        assert_eq!(left(), expected);
        // In use, it's no work of Cozy's that ends by itself: nothing takes this view up later, so the lock says so at once.
        IN_USE.lock().unwrap().insert(at.clone());
        let refused = ask("lock", None).unwrap_err();
        IN_USE.lock().unwrap().remove(&at);
        assert_eq!((refused.code.as_str(), left()), ("project_busy", expected.clone()), "{refused:?}");
        // Once it can, its end is announced as what the project is then.
        let copy = change_left(root, None);
        let mut heard = crate::events::heard();
        for state in ["storage_update_required", "locked"] {
            ON_TABLE.lock().unwrap().insert(at.clone());
            ENDS.lock().unwrap().insert(at.clone());
            assert_eq!(left(), expected);
            ask("lock", None).unwrap();
            let id = project_id(root).unwrap();
            let said = std::iter::from_fn(|| heard.try_recv().ok()).filter_map(|event| match event { api::calcifer::StreamEvent::ProjectVault { id: of, state } if of == id => Some(state), _ => None }).collect::<Vec<_>>();
            assert_eq!((said, status(root).state.as_str()), (vec![state.to_owned()], state));
            let _ = fs::remove_dir_all(&copy);
            // The lock removed the view's folder, as nothing serves it.
            fs::create_dir_all(&at).unwrap();
        }
        ENDS.lock().unwrap().remove(&at);
        drop(served);
    }
    remove_outsides(&other_home.machines.hubs.home().vault_views().unwrap());
}

/// The clock gives way to an operation that's going at a project's deadline, however short, and looks again as it ends: the project
/// locks then, with nothing else going on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_past_its_limit_locks_as_what_the_clock_gave_way_to_ends() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "past-its-limit", "one");
    clocks_off(&vault.root);
    past_its_limit(&vault.root);
    let going = operating_now(&vault.root).unwrap();
    LOCKING.lock().unwrap().remove(&vault.root);
    stir();
    // The clock's look comes to nothing meanwhile.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(status(&vault.root).state, "unlocked");
    drop(going);
    start_tests::until("locked", || status(&vault.root).state == "locked").await;
}

fn past_its_limit(root: &FsPath) {
    let session = held(root).unwrap();
    let mut session = entered(&session);
    (session.idle, session.maximum, session.active_ms) = (1, 0, super::super::now_ms() - 60_000);
    session.timer = timer(1, 0);
}

/// A deadline's lock that broke off is begun again: the clock looks at the project once that one has ended, however it did.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deadline_s_lock_that_broke_off_is_begun_again() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "broke-off", "one");
    clocks_off(&vault.root);
    past_its_limit(&vault.root);
    lock_aside(&tokio::runtime::Handle::current(), vault.root.clone(), |_| panic!("this lock breaks off"));
    start_tests::until("locked", || status(&vault.root).state == "locked").await;
}

/// A look at one project that panics ends neither the clock nor the looks at the others, brings no looks of its own, and is said once.
/// Once it works again, that project locks at its limit too, though the panic held its session. In a process of its own: another test's
/// clock would look at these as well.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_look_that_panics_keeps_no_project_open() {
    if std::env::var_os("COZY_LOOK_BREAKS_FIXTURE").is_none() {
        let name = "project::vault::locking_tests::a_look_that_panics_keeps_no_project_open";
        let ran = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"])
            .env("COZY_LOOK_BREAKS_FIXTURE", "1").output().unwrap();
        return assert!(ran.status.success(), "{}{}", String::from_utf8_lossy(&ran.stdout), String::from_utf8_lossy(&ran.stderr));
    }
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let home = api.machines.hubs.home();
    crate::health::install(home, false, None).unwrap();
    let shown = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| { crate::health::panicked(panic); shown(panic); }));
    // Looked at in this order.
    let breaks = open_test_vault(&api, temp.path(), "a", "one");
    let other = open_test_vault(&api, temp.path(), "b", "two");
    breaks.mount.breaks.store(true, Ordering::Release);
    stir();
    start_tests::until("a look that breaks off", || breaks.mount.looks.load(Ordering::Acquire) > 0 && held(&breaks.root).unwrap().is_poisoned()).await;
    past_its_limit(&other.root);
    stir();
    start_tests::until("the other one locks", || status(&other.root).state == "locked").await;

    // Short of its limit nobody looks unless something stirs, and past it only now and then.
    let looks = async || {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let before = breaks.mount.looks.load(Ordering::Acquire);
        tokio::time::sleep(Duration::from_secs(5)).await;
        breaks.mount.looks.load(Ordering::Acquire) - before
    };
    assert_eq!(looks().await, 0);
    past_its_limit(&breaks.root);
    stir();
    let past = looks().await;
    assert!(past <= 1, "{past} looks in 5 s");
    let said = fs::read_to_string(home.calcifer_health()).unwrap().lines().filter(|line| line.contains("panicked")).count();
    assert!(breaks.mount.looks.load(Ordering::Acquire) > 1 && said == 1, "said {said} times");

    breaks.mount.breaks.store(false, Ordering::Release);
    let stands = status(&breaks.root);
    assert_eq!((stands.state.as_str(), stands.next), ("locking", vec!["cozy vault lock".to_owned()]));
    stir();
    start_tests::until("it locks too", || status(&breaks.root).state == "locked").await;
}

/// While a run goes on past its project's limit, the clock looks at it now and then, not without a pause. As the run ends, it looks at once.
/// In a process of its own: another test's clock doesn't know of the run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_past_its_project_s_limit_is_asked_for_now_and_then() {
    if std::env::var_os("COZY_RUNS_ON_FIXTURE").is_none() {
        let name = "project::vault::locking_tests::a_run_past_its_project_s_limit_is_asked_for_now_and_then";
        let ran = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"])
            .env("COZY_RUNS_ON_FIXTURE", "1").output().unwrap();
        return assert!(ran.status.success(), "{}{}", String::from_utf8_lossy(&ran.stdout), String::from_utf8_lossy(&ran.stderr));
    }
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "runs-on", "one");
    clocks_off(&vault.root);
    let open = tokio::task::block_in_place(|| api.projects.open(&api, &vault.root)).unwrap();
    let (end, ends) = tokio::sync::oneshot::channel::<()>();
    let work = |_| async move {
        let _ = ends.await;
        Err(error("ended", "it ends"))
    };
    api.calcifer.here(Some(&open.id), "own", "digest", "test/own".into(), Default::default(), &Default::default(), vec![], work).await.unwrap();
    past_its_limit(&vault.root);
    LOCKING.lock().unwrap().remove(&vault.root);
    stir();
    // The first ask is through by then: no machine answers here, so it's made three times, and the run isn't on one.
    tokio::time::sleep(Duration::from_secs(3)).await;
    let before = vault.mount.looks.load(Ordering::Acquire);
    assert!(before > 0);
    tokio::time::sleep(Duration::from_secs(1)).await;
    let looks = vault.mount.looks.load(Ordering::Acquire) - before;
    assert!(looks < 20, "{looks} looks in a second");
    assert_eq!(status(&vault.root).state, "unlocked");
    drop(open);
    end.send(()).unwrap();
    let ended = Instant::now();
    start_tests::until("locked", || status(&vault.root).state == "locked").await;
    // Sooner than by the next ask, which is due 8 s from here.
    assert!(ended.elapsed() < Duration::from_secs(7), "{:?}", ended.elapsed());
}

/// The clock's one thread looks at every open project. It asks for no other project's folder there, though it can't read this one: a folder
/// that doesn't answer would keep them all from locking.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_clock_s_look_at_a_project_asks_for_no_other() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "unread", "one");
    clocks_off(&vault.root);
    let _open = tokio::task::block_in_place(|| api.projects.open(&api, &vault.root)).unwrap();
    // Its folder is gone: whoever looks through the known projects lets go of it, as opening one does.
    let store = api.calcifer.store();
    let known = || store.known_project("elsewhere").unwrap().is_some();
    store.project_opened("elsewhere", "elsewhere", &temp.path().join("gone"), None, None).unwrap();
    vault.mount.unread.store(true, Ordering::Release);
    assert!(known());
    assert_eq!(working(&api, &vault.root).map(|work| work.why), Some("a journal it cannot read"));
    assert!(known());
    vault.mount.unread.store(false, Ordering::Release);
    assert_eq!(working(&api, &vault.root).map(|work| work.why), None);
}

/// A lock past its deadline too: its session goes before its view does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_forced_lock_is_locking_until_its_view_is_gone() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "forced-lock", "secret-passphrase-forced");
    clocks_off(&vault.root);
    // Ending the view waits for this.
    let enders = ENDERS.lock().unwrap();
    let forced = { let (api, root) = (api.clone(), vault.root.clone()); tokio::task::spawn_blocking(move || force_close(&api, &root, "a test")) };
    tokio::task::block_in_place(|| while held(&vault.root).is_some() { std::thread::sleep(Duration::from_millis(5)); });
    let now = status(&vault.root);
    drop(enders);
    assert_eq!((now.state.as_str(), now.holding.as_str()), ("locking", "view"));
    forced.await.unwrap();
    assert_eq!(status(&vault.root).state, "locked");
}

/// A project that's let go of stops what goes on for it (cl-1833).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_project_let_go_of_stops_its_walk() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for other in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let api = make_api(temp.path());
        let vault = open_test_vault(&api, temp.path(), "let-go", "secret-passphrase-let-go");
        clocks_off(&vault.root);
        let open = tokio::task::block_in_place(|| api.projects.open(&api, &vault.root)).unwrap();
        let goes_on = open.spawn(std::future::pending());
        let (at, root) = (api.clone(), vault.root.clone());
        if other { fs::rename(&vault.root, temp.path().join("elsewhere")).unwrap(); }
        tokio::task::spawn_blocking(move || if other { assert!(end_if_gone(&at, &root)) } else { force_close(&at, &root, "a test") }).await.unwrap();
        let ended = tokio::time::timeout(Duration::from_secs(20), goes_on).await;
        assert!(ended.is_ok_and(|ended| ended.is_err_and(|error| error.is_cancelled())), "{other}");
    }
}

/// Which program holds a project is said where the lock was asked for, and in its status.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lock_names_the_program_with_a_file_open() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "named-holder", "secret-passphrase-named");
    clocks_off(&vault.root);
    vault.mount.busy_unmount.store(true, Ordering::Release);
    let open = platform::durable::canonical(&vault.mount.view).unwrap().join("open");
    fs::write(&open, "open").unwrap();
    let mut other = std::process::Command::new("sleep").arg("60").stdin(fs::File::open(&open).unwrap()).spawn().unwrap();
    let lock = || {
        let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).map(|changed| changed.vault)
    };
    let (busy, now, name) = (lock().unwrap_err(), status(&vault.root), format!("sleep ({})", other.id()));
    assert!(busy.code == "project_busy" && busy.message.contains(&name), "{busy:?}");
    assert!(now.state == "locking" && now.held_by.contains(&name) && now.next[0].contains(&name), "{now:?}");
    other.kill().unwrap();
    other.wait().unwrap();
    vault.mount.busy_unmount.store(false, Ordering::Release);
    assert_eq!(lock().unwrap().state, "locked");
}

/// A run that settled just before a lock is none the lock ends, and its driver still writes a moment: the lock waits for it (cl-1481).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_lock_waits_for_the_driver_of_a_run_already_settled() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "lock-after-settle", "secret-passphrase-settle");
    let (run_id, _number, driving) = insert_active_here_run(&api, &vault);
    let project = api.projects.open(&api, &vault.root).unwrap();
    let outcome = api::machine::Outcome { status: "succeeded".into(), ..Default::default() };
    super::super::RunOwner::of(&project, &api.calcifer).store().unwrap().settle(run_id.as_str(), &outcome, 1).unwrap();
    drop(project);
    let driver = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        drop(driving);
    });

    let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).expect("a lock waits for a driver that's ending");
    driver.await.unwrap();
    assert!(changed.ended.is_empty());
    assert_eq!(changed.vault.state, "locked");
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
    let began = Instant::now();
    let lapsed_task = tokio::task::spawn_blocking(move || {
        lock_lapsed(&api_lapsed, &root_lapsed, false);
        LOCKING.lock().unwrap().remove(&root_lapsed);
    });

    // Once lock_lapsed waits for the gate behind that read, no other read gets in.
    while try_read_gate(&vault.root).is_some() { tokio::time::sleep(Duration::from_millis(10)).await; }

    // An unlock gets the project's operation after one slice of that wait, though the read goes on: what `operate` does, in its steps.
    // Without slices it would wait until the lock is forced, and find the project closed.
    let (turn_tx, turn_rx) = tokio::sync::oneshot::channel();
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
        let operation = operating(&root_unlock);
        let _ = turn_tx.send(());
        let transition = transition(&api_unlock, &operation.root, Closing::Stays, Instant::now() + LOCK_DRAIN)?;
        change(&api_unlock, &operation.root, &mut unlock_ask, &mut Progress::quiet(), &transition)
    });
    turn_rx.await.unwrap();
    assert!(began.elapsed() < LOCK_FORCE, "the lock kept the operation until it was to be forced");
    let _ = release_tx.send(());
    reader_task.await.unwrap();

    let changed = unlock_task.await.unwrap().expect("unlock must preempt lock_lapsed in-place even while a Gate reader was held");
    assert_eq!(changed.vault.state, "unlocked");

    lapsed_task.await.unwrap();

    assert!(!vault.mount.forced_end.load(Ordering::Acquire), "force_close must NOT run");
    assert!(vault.mount.mounted.load(Ordering::Acquire), "session should have been reopened in-place without unmounting");
    assert!(mount_identity(&vault.root).is_some_and(|id| id == before_identity));
    assert_eq!(status(&vault.root).state, "unlocked");
    assert!(view(&vault.root).is_ok());
    assert!(!HOLDING.lock().unwrap().contains_key(&vault.root));
    assert!(!LOCK_NEXT.lock().unwrap().contains_key(&vault.root));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mount_record_has_zero_keys_and_adopted_session_requires_reauth_for_key_mutations() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "adopted-reauth", "super-secret-passphrase-xyz");
    let before_identity = mount_identity(&vault.root).unwrap();

    // Capture the plaintext secret bytes, persist a MountRecord, and verify ZERO secret material
    // or passphrase reaches disk.
    let secret_str: String = {
        let session = held(&vault.root).unwrap();
        let mut session = session.lock().unwrap();
        let leaked_check = session
            .secret
            .as_ref()
            .unwrap()
            .with_bytes(|b| String::from_utf8(b.to_vec()).unwrap());
        let mounts_dir = api.machines.hubs.home().vault_mounts();
        fs::create_dir_all(&mounts_dir).unwrap();
        let record_path = mounts_dir.join(format!("{}.json", session.identity.nonce()));
        session.record_path = Some(record_path.clone());
        session.socket_path = Some(mounts_dir.join(format!("{}.sock", session.identity.nonce())));
        session.ctl_token = Some(Zeroizing::new("a".repeat(64)));
        session.supervisor_birth = Some(platform::process::Birth::own().unwrap());
        persist_mount_record(&vault.root, &session, true).unwrap();
        let raw_json = fs::read_to_string(&record_path).unwrap();
        assert!(!raw_json.contains(&leaked_check), "MountRecord must NEVER contain plaintext secret bytes");
        assert!(!raw_json.contains("super-secret-passphrase-xyz"), "MountRecord must NEVER contain passphrase");
        // Simulate adoption after Calcifer restart: secret is None while mount remains live.
        session.secret = None;
        leaked_check
    };
    assert_eq!(secret_str.len(), 43);

    // Adopted session stays readable and knows its project_id from keybag.
    assert_eq!(status(&vault.root).state, "unlocked");
    assert!(view(&vault.root).is_ok());
    assert_eq!(project_id(&vault.root).as_deref(), Some(vault.id.as_str()));

    // Key-mutating operations must fail with `vault_reauth_required` and suggest `cozy vault unlock`.
    for action in ["passphrase", "recovery", "decrypt", "rotate"] {
        let mut ask = VaultAsk {
            action: action.into(),
            passphrase: Some("new-passphrase-123".into()),
            recovery_secret: None,
            idle_timeout_s: None,
            max_duration_s: None,
        };
        let err = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet()))
            .err()
            .unwrap_or_else(|| panic!("{action} must require reauth on adopted session"));
        assert_eq!(err.code, "vault_reauth_required", "action {action} returned wrong code: {}", err.code);
        assert!(err.next.iter().any(|n| n.contains("cozy vault unlock")));
    }

    // Reauthenticating in-place via `unlock` preserves MountIdentity and re-enables key operations.
    let mut unlock_ask = VaultAsk {
        action: "unlock".into(),
        passphrase: Some(vault.passphrase.clone()),
        recovery_secret: None,
        idle_timeout_s: Some(DEFAULT_IDLE),
        max_duration_s: None,
    };
    let unlocked = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut unlock_ask, &mut Progress::quiet()))
        .expect("in-place unlock must reauthenticate adopted session");
    assert_eq!(unlocked.vault.state, "unlocked");
    assert_eq!(mount_identity(&vault.root).unwrap(), before_identity);

    let mut recovery_ask = VaultAsk {
        action: "recovery".into(),
        passphrase: None,
        recovery_secret: None,
        idle_timeout_s: None,
        max_duration_s: None,
    };
    let rotated_recovery = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut recovery_ask, &mut Progress::quiet()))
        .expect("recovery replacement must succeed after in-place reauth");
    assert!(rotated_recovery.recovery_secret.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unlocking_an_open_project_again_keeps_the_times_it_was_opened_with() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "keeps-its-times", "a passphrase of some length");
    clocks_off(&vault.root);
    let unlock = |idle, maximum| {
        let mut ask = VaultAsk { action: "unlock".into(), passphrase: Some(vault.passphrase.clone()), recovery_secret: None, idle_timeout_s: idle, max_duration_s: maximum };
        tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).unwrap();
    };
    let times = || { let session = held(&vault.root).unwrap(); let session = session.lock().unwrap(); (session.idle, session.maximum, session.began_ms) };
    unlock(Some(300), Some(3600));

    // Opened 50 minutes ago and in use since, and Calcifer restarted: it no longer has the secret, and work waits for a machine.
    let opened = super::super::now_ms() - 50 * 60_000;
    let ends = {
        let session = held(&vault.root).unwrap();
        let mut session = session.lock().unwrap();
        session.began_ms = opened;
        session.timer = SessionTimer::restore(SessionPolicy { idle_seconds: Some(300), maximum_seconds: Some(3600) }, ms_to_system_time(opened), SystemTime::now());
        session.timer.hold(Hold::Waiting);
        session.secret = None;
        session.timer.deadline().unwrap()
    };
    unlock(None, None);
    assert_eq!(times(), (300, 3600, opened));
    {
        let session = held(&vault.root).unwrap();
        let session = session.lock().unwrap();
        assert!(session.secret.is_some() && session.timer.held() == Hold::Waiting);
        assert!(session.timer.deadline().unwrap() < ends + Duration::from_secs(5), "its hour began anew");
    }

    // A render goes on past its maximum. Its keeper is never told of a maximum that has passed with nothing at work: that ends the project.
    unlock(Some(300), Some(1));
    held(&vault.root).unwrap().lock().unwrap().timer.hold(Hold::Working);
    let (_, _, began) = times();
    std::thread::sleep(Duration::from_millis(1100));
    for (idle, now) in [(None, 300), (Some(600), 600)] {
        vault.mount.told.lock().unwrap().clear();
        unlock(idle, None);
        assert_eq!(times(), (now, 1, began));
        let told = vault.mount.told.lock().unwrap().clone();
        assert!(told.last() == Some(&(Some(began + 1000), 2)) && told.iter().all(|(end, held)| end.is_none() || *held == 2), "{told:?}");
        assert!(held(&vault.root).unwrap().lock().unwrap().timer.held() == Hold::Working && status(&vault.root).state == "unlocked");
    }

    unlock(Some(300), Some(3600));
    // What another key opens it with: its own times unless named, counted from its opening, and none if they're over by then.
    {
        let session = held(&vault.root).unwrap();
        let mut session = session.lock().unwrap();
        let ask = |idle_timeout_s, max_duration_s| VaultAsk { action: "rotate".into(), passphrase: None, recovery_secret: None, idle_timeout_s, max_duration_s };
        let now = super::super::now_ms();
        (session.began_ms, session.timer) = (now - 50 * 60_000, timer(300, 3600));
        let kept = Times::of(Some(&session), &ask(None, None));
        assert_eq!((kept.idle, kept.maximum, kept.began_ms, kept.over()), (300, 3600, Some(session.began_ms), false));
        let left = kept.timer(now).deadline().unwrap().duration_since(SystemTime::now()).unwrap();
        assert!(left <= Duration::from_secs(300));
        assert!(Times { began_ms: Some(now - 70 * 60_000), ..kept }.over());
        let named = Times::of(Some(&session), &ask(Some(900), Some(0)));
        assert_eq!((named.idle, named.maximum, named.began_ms, named.over()), (900, 0, None, false));
        let shut = Times::of(None, &ask(None, None));
        assert_eq!((shut.idle, shut.maximum, shut.began_ms), (DEFAULT_IDLE, 0, None));
        (session.began_ms, session.timer) = (now, timer(300, 3600));
    }

    // Out of a lock it's opened anew, and its limits stay. Times that are named count from then on.
    held(&vault.root).unwrap().lock().unwrap().closing = true;
    unlock(None, None);
    let (idle, maximum, began) = times();
    assert!((idle, maximum) == (300, 3600) && began > opened);
    unlock(Some(900), Some(0));
    assert_eq!((times().0, times().1), (900, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retire_orphaned_views_skips_live_supervisor_lock_and_retires_dead_ones() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let root = platform::durable::canonical(temp.path()).unwrap().join("orphan-lock-proj");
    fs::create_dir_all(&root).unwrap();

    let api = make_api(temp.path());
    let live_rt = project_runtime(&api, &root).unwrap();
    let dead_rt = project_runtime(&api, &root).unwrap();
    fs::create_dir_all(live_rt.join("view")).unwrap();
    fs::create_dir_all(dead_rt.join("view")).unwrap();

    // Hold supervisor.lock exclusively in live_rt (simulating a live detached supervisor).
    let live_lock = platform::lock::LockFile::new(live_rt.join("supervisor.lock"));
    let _held = live_lock.try_lock(platform::lock::Kind::Exclusive).unwrap().unwrap();
    // Create an unlocked stale supervisor.lock in dead_rt (simulating a dead supervisor).
    fs::write(dead_rt.join("supervisor.lock"), b"").unwrap();

    retire_orphaned_views(&root).unwrap();
    assert!(live_rt.exists(), "runtime held by live supervisor.lock must NOT be retired");
    assert!(!dead_rt.exists(), "orphaned runtime with unheld lock must be retired");

    // One a machine owes a clean-up stays until that's done, and then goes only by its own view.
    let owed_rt = project_runtime(&api, &root).unwrap();
    fs::write(owed_rt.join(OWED_MARK), b"").unwrap();
    retire_orphaned_views(&root).unwrap();
    let (view, outside) = (view_path(&owed_rt).unwrap(), outside(&owed_rt));
    assert!(owed_rt.exists() && retire_owed_view(&root, temp.path()).is_err());
    fs::create_dir_all(&view).unwrap();
    retire_owed_view(&root, &view).unwrap();
    assert!(!owed_rt.exists());
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt as _; assert_eq!(fs::metadata(outside.unwrap()).unwrap().permissions().mode() & 0o777, 0); }
    remove_outsides(&api.machines.hubs.home().vault_views().unwrap());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn isolated_homes_do_not_adopt_each_other_and_unadopted_vault_scrubs_state_db() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base_a = temp.path().join("home-a");
    let base_b = temp.path().join("home-b");
    fs::create_dir_all(&base_a).unwrap();
    fs::create_dir_all(&base_b).unwrap();
    let api_a = make_api(&base_a);
    let api_b = make_api(&base_b);

    // Create an encrypted project registered in home A's state.db with a dead MountRecord.
    let proj_root = platform::durable::canonical(temp.path()).unwrap().join("scrub-proj");
    fs::create_dir_all(proj_root.join(BACKING)).unwrap();
    let id = format!("scrub-id-{}", fresh());
    let created = Keybag::create(&id, SecretString::from("pass-scrub-1".to_owned())).unwrap();
    created.keybag.save(&proj_root.join(KEYBAG_FILE)).unwrap();
    api_a.calcifer.store().project_opened(&id, "scrub", &proj_root, None, None).unwrap();

    let mounts_a = api_a.machines.hubs.home().vault_mounts();
    fs::create_dir_all(&mounts_a).unwrap();
    let nonce = fresh();
    let record_a = mounts_a.join(format!("{nonce}.json"));
    let sock_a = mounts_a.join(format!("{nonce}.sock"));
    fs::write(&sock_a, b"").unwrap();
    let dead_rec = MountRecord {
        version: MOUNT_RECORD_VERSION,
        mount_nonce: nonce,
        project_id: id.clone(),
        key_id: created.keybag.info().key_id,
        generation: created.keybag.info().generation,
        root: proj_root.clone(),
        view: if cfg!(windows) { PathBuf::from("Z:\\") } else { proj_root.join(RUNTIME_DIR).join("dead").join("view") },
        runtime: proj_root.join(RUNTIME_DIR).join("dead"),
        socket_path: sock_a.clone(),
        ctl_token: Zeroizing::new("b".repeat(64)),
        supervisor_birth: platform::process::Birth {
            pid: u32::MAX / 2,
            boot_id: String::new(),
            start_ticks: 1,
        },
        idle_timeout_s: 600,
        max_duration_s: 0,
        began_ms: 1000,
        active_ms: 1000,
        idle_deadline_ms: Some(601_000),
        hard_deadline_ms: None,
    };
    fs::write(&record_a, serde_json::to_vec(&dead_rec).unwrap()).unwrap();

    // Home B running adopt_live must never touch Home A's vault-mounts files.
    adopt_live(&api_b);
    assert!(record_a.exists(), "isolated home B must never reap home A's mount record");
    assert!(sock_a.exists(), "isolated home B must never reap home A's socket");

    // Home A running adopt_live reaps the dead record/socket, and what it takes up beside its answers scrubs the un-adopted project
    // back to an opaque `locked-*` row in home A's state.db (cl-984).
    adopt_live(&api_a);
    assert!(!record_a.exists(), "dead mount record must be reaped");
    assert!(!sock_a.exists(), "dead mount socket must be reaped");
    let known = || api_a.calcifer.store().known_projects().unwrap();
    super::super::resume(&api_a);
    start_tests::until("scrubbed", || known()[0].id != id).await;
    let known_a = known();
    assert_eq!(known_a.len(), 1);
    assert!(
        known_a[0].id.starts_with("locked-"),
        "un-adopted encrypted project must be scrubbed to locked-* in state.db, got {}",
        known_a[0].id
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_an_operation_has_at_a_start_is_taken_up_once_that_ends() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = make_api(&base);
    let store = api.calcifer.store();
    // The busy one is looked at first: the last used is.
    let [busy, other] = [("busy", 2), ("other", 1)].map(|(name, used)| {
        let (root, id) = (base.join(name), format!("{name}-{}", fresh()));
        fs::create_dir_all(root.join(BACKING)).unwrap();
        Keybag::create(&id, SecretString::from("a start's passphrase".to_owned())).unwrap().keybag.save(&root.join(KEYBAG_FILE)).unwrap();
        store.project_opened(&id, name, &root, Some(used), None).unwrap();
        store.project_keyed(&id, &root, &[name.to_uppercase()], &[], false, std::iter::empty()).unwrap();
        (root, id)
    });
    let row = |root: &FsPath| store.known_projects().unwrap().into_iter().find(|entry| entry.path == root).unwrap();
    // Not while Calcifer stops: what it let go of may still be unlocked.
    begin_shutdown();
    let stopping = scrub_index(&api, &row(&other.0), true);
    SHUTTING_DOWN.store(false, Ordering::Release);
    assert!(stopping && row(&other.0).id == other.1);

    let operation = operating(&busy.0);
    super::super::resume(&api);
    start_tests::until("past the busy one", || row(&other.0).id != other.1).await;
    assert_eq!(row(&busy.0).id, busy.1);
    assert_eq!(crate::api::keyed_project(&api, "BUSY").await.map_err(|refusal| refusal.0.into_code()).unwrap(), None);
    drop(operation);
    start_tests::until("back at it", || row(&busy.0).id.starts_with(super::super::LOCKED)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adopt_live_never_reaps_live_supervisor_or_out_of_bounds_socket_and_detach_skips_closing() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());

    // 1. Live supervisor whose adoption fails (no provider / no listening socket) must NOT have
    //    its record or socket reaped!
    let proj_root = platform::durable::canonical(temp.path()).unwrap().join("live-sup-proj");
    fs::create_dir_all(proj_root.join(BACKING)).unwrap();
    let id = format!("live-id-{}", fresh());
    let created = Keybag::create(&id, SecretString::from("pass-live-1".to_owned())).unwrap();
    created.keybag.save(&proj_root.join(KEYBAG_FILE)).unwrap();

    let mounts_dir = api.machines.hubs.home().vault_mounts();
    fs::create_dir_all(&mounts_dir).unwrap();
    let live_nonce = fresh();
    let live_rec_path = mounts_dir.join(format!("{live_nonce}.json"));
    let live_sock_path = mounts_dir.join(format!("{live_nonce}.sock"));
    fs::write(&live_sock_path, b"").unwrap();
    let live_rt = project_runtime(&api, &proj_root).unwrap();
    let live_rec = MountRecord {
        version: MOUNT_RECORD_VERSION,
        mount_nonce: live_nonce,
        project_id: id.clone(),
        key_id: created.keybag.info().key_id.clone(),
        generation: created.keybag.info().generation,
        root: proj_root.clone(),
        view: if cfg!(windows) { PathBuf::from("Z:\\") } else { view_path(&live_rt).unwrap() },
        runtime: live_rt,
        socket_path: live_sock_path.clone(),
        ctl_token: Zeroizing::new("c".repeat(64)),
        // Use our own running process's birth to simulate a live supervisor process.
        supervisor_birth: platform::process::Birth::own().unwrap(),
        idle_timeout_s: 600,
        max_duration_s: 0,
        began_ms: 1000,
        active_ms: 1000,
        idle_deadline_ms: Some(601_000),
        hard_deadline_ms: None,
    };
    fs::write(&live_rec_path, serde_json::to_vec(&live_rec).unwrap()).unwrap();

    // 2. Tampered dead record pointing `socket_path` at an arbitrary file outside `vault-mounts`:
    //    adopt_live must reap the dead record WITHOUT unlinking the victim file.
    let victim = temp.path().join("do-not-delete.sock");
    fs::write(&victim, b"precious").unwrap();
    let bad_nonce = fresh();
    let bad_rec_path = mounts_dir.join(format!("{bad_nonce}.json"));
    let bad_rec = MountRecord {
        mount_nonce: bad_nonce,
        socket_path: victim.clone(),
        supervisor_birth: platform::process::Birth {
            pid: u32::MAX / 2,
            boot_id: String::new(),
            start_ticks: 1,
        },
        ..live_rec
    };
    fs::write(&bad_rec_path, serde_json::to_vec(&bad_rec).unwrap()).unwrap();

    adopt_live(&api);
    assert!(live_rec_path.exists(), "adopt_live must NEVER reap a live supervisor's record");
    assert!(live_sock_path.exists(), "adopt_live must NEVER reap a live supervisor's socket");
    assert!(!bad_rec_path.exists(), "dead tampered record should be reaped");
    assert!(victim.exists(), "adopt_live must NEVER unlink a socket_path outside vault-mounts");

    // 3. detach_all skips sessions already marked closing, and DetachedMount::try_unmount errors.
    let vault = open_test_vault(&api, temp.path(), "closing-skip", "pass-closing-1");
    {
        let s = held(&vault.root).unwrap();
        s.lock().unwrap().closing = true;
    }
    detach_all();
    assert!(held(&vault.root).is_some(), "detach_all must skip a session already closing");
    assert!(!vault.mount.detached.load(Ordering::Acquire));

    let mut detached_mount = DetachedMount(PathBuf::from("/tmp/detached"));
    assert!(detached_mount.try_unmount().is_err(), "DetachedMount::try_unmount must refuse");
    assert!(detached_mount.end().is_err(), "DetachedMount::end must refuse");
}

fn rental(name: &str, address: &str, server: &engine::in_process::SealedVaultWorkerServer, key: PathBuf) -> crate::store::MachineRow {
    crate::store::MachineRow {
        name: name.into(),
        kind: api::calcifer::MachineKind::Rental,
        trust: crate::store::Trust::Own,
        hub: String::new(),
        rental_id: Some(format!("r-{name}")),
        endpoint: Some(crate::store::Endpoint {
            address: address.into(),
            addresses: vec![],
            pin: server.cert_pin(),
            worker_id: api::ids::Digest::from_bytes(server.cert_pin()).to_string(),
        }),
        key,
        state: api::calcifer::MachineState::Ready,
        served: true,
        reason: None,
        tier: None,
    }
}

/// Follows the machine `name` as Calcifer does; back once its stream is there.
async fn follow(api: &Arc<Api>, name: &str) {
    api.machines.watch(&api.calcifer.store().machine(name).unwrap().unwrap());
    for _ in 0..1000 {
        if api.machines.seen.lock().unwrap().get(name).is_some_and(|seen| seen.frame.is_some()) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{name} isn't followed");
}

/// The way to a machine. Cut, it's there again at once or later, and the machine doesn't notice: its end of each connection stays open.
struct Way {
    address: String,
    state: tokio::sync::watch::Sender<(u32, bool)>,
}

impl Way {
    async fn to(machine: &str) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let (state, now) = tokio::sync::watch::channel((0, true));
        let machine = machine.to_owned();
        tokio::spawn(async move {
            while let Ok((mut near, _)) = listener.accept().await {
                let (machine, mut now) = (machine.clone(), now.clone());
                tokio::spawn(async move {
                    let Ok(cuts) = now.wait_for(|(_, there)| *there).await.map(|now| now.0) else { return };
                    let mut far = tokio::net::TcpStream::connect(machine).await.unwrap();
                    tokio::select! {
                        _ = tokio::io::copy_bidirectional(&mut near, &mut far) => return,
                        _ = now.wait_for(|now| now.0 != cuts) => drop(near),
                    }
                    std::future::pending::<()>().await;
                });
            }
        });
        Self { address, state }
    }

    fn cut(&self, there: bool) {
        self.state.send_modify(|state| *state = (state.0 + 1, there));
    }

    fn mended(&self) {
        self.state.send_modify(|state| state.1 = true);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_machine_locks_a_project_once_this_computer_has_disconnected() {
    use api::machine::capability::MlDsa65Keypair;
    use crate::machine_client::{Auth, Error, Machine};

    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "comes-back", "secret-pass-comes-back");
    let key_path = temp.path().join("comes-back-key.pem");
    let key = MlDsa65Keypair::from_seed(&[0x5a; 32]).unwrap();
    crate::machines::write_key(&key_path, &key).unwrap();
    let there = tempfile::tempdir().unwrap();
    let server = engine::in_process::SealedVaultWorkerServer::start(there.path(), vec![key.verifying_key()]).await.unwrap();
    let way = Way::to(server.address()).await;
    let row = rental("rental-away", &way.address, &server, key_path);
    api.calcifer.store().put_machine(&row).unwrap();
    follow(&api, "rental-away").await;

    // Whether it's open there, asked past Calcifer.
    let scope = worker_scope_for_project(&vault.root).unwrap().scope_id_for_worker(&server.spki_id()).unwrap();
    let auth = Auth::Key { key: Arc::new(key), pin: server.cert_pin(), legacy_rental_worker: None };
    let asked = Machine::new(server.address(), server.cert_pin(), auth).unwrap().with_project_scope_id(&scope);
    let is_open = async || match asked.held_many(&[]).await {
        Ok(_) => true,
        Err(Error::Refused { status: 423, .. }) => false,
        Err(e) => panic!("{e}"),
    };
    let becomes = async |open: bool| {
        for _ in 0..1000 {
            if is_open().await == open {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("it's {} there", if open { "closed" } else { "open" });
    };
    let file = |name: &str, bytes: &[u8]| {
        let path = temp.path().join(name);
        fs::write(&path, bytes).unwrap();
        (api::ids::Digest::of(bytes), bytes.len() as u64, path)
    };

    let base = api.calcifer.link("rental-away").unwrap().unwrap();
    let link = crate::private_io::existing_run_link(&super::super::Located::named(&vault.id, &vault.root), "rental-away", &base).await.unwrap();
    link.runs(u64::MAX, 1).await.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(is_open().await);

    // Between two renders the connection breaks. What comes next runs: a question, small files in one request, a large one in parts.
    way.cut(true);
    becomes(false).await;
    link.runs(u64::MAX, 1).await.unwrap();
    way.cut(true);
    becomes(false).await;
    let (small, wide) = (file("small", b"a small picture"), file("wide", &[7; 3_000_000]));
    let held = link.write_many(vec![small.clone(), wide.clone()], false).await.unwrap();
    assert_eq!(held.iter().map(|held| api::machine::held_bytes(held)).collect::<Vec<_>>(), [small.1, wide.1]);
    way.cut(true);
    becomes(false).await;
    let (digest, length, path) = file("large", &(0..5_000_000u32).map(|i| (i % 251) as u8).collect::<Vec<_>>());
    let options = crate::compute_machine::WriteOptions { lanes: 4, part: 1 << 20, background: false };
    link.write(&digest, length, &path, vec![], options, |_, _| {}).await.unwrap();
    assert_eq!(link.held(&digest, length).await.unwrap(), length);
    assert_eq!(link.held(&small.0, small.1).await.unwrap(), small.1);
    becomes(true).await;

    // Locked here while it's out of reach.
    way.cut(false);
    let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).unwrap();
    assert_eq!(changed.vault.state, "locked");
    assert!(is_open().await, "it wasn't told, and doesn't know that the connection is gone");
    way.mended();
    becomes(false).await;
    // And that's what this computer says of the machine.
    for _ in 0..1000 {
        if api.machines.picture(&row).unwrap().status.is_some_and(|status| status.locked_projects == 1) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(api.machines.picture(&row).unwrap().status.unwrap().locked_projects, 1);
    assert!(link.runs(u64::MAX, 1).await.is_err(), "a link made before opens it again");
    api.machines.close();
}

/// A project is locked while the rental its run goes on is out of reach. The run ends there once the rental is back, though that has
/// forgotten by then who had the project open, and nobody unlocks it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rental_out_of_reach_ends_the_run_of_a_locked_project() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "out-of-reach", "secret-pass-out-of-reach");
    clocks_off(&vault.root);
    let key_path = temp.path().join("out-of-reach-key.pem");
    let key = api::machine::capability::MlDsa65Keypair::from_seed(&[0x5c; 32]).unwrap();
    crate::machines::write_key(&key_path, &key).unwrap();
    let there = tempfile::tempdir().unwrap();
    let server = engine::in_process::SealedVaultWorkerServer::start(there.path(), vec![key.verifying_key()]).await.unwrap();
    let way = Way::to(server.address()).await;
    let row = rental("rental-out", &way.address, &server, key_path);
    api.calcifer.store().put_machine(&row).unwrap();
    follow(&api, &row.name).await;

    let scope = worker_scope_for_project(&vault.root).unwrap().scope_id_for_worker(&server.spki_id()).unwrap();
    let base = api.calcifer.link(&row.name).unwrap().unwrap();
    crate::private_io::existing_run_link(&super::super::Located::named(&vault.id, &vault.root), &row.name, &base).await.unwrap().runs(u64::MAX, 1).await.unwrap();
    let run = super::super::copied_tests::asked_of(&api, &vault.root, Some(&row.name));
    server.begin(&scope, &key.verifying_key(), run.as_str()).unwrap();
    let project = api.projects.open(&api, &vault.root).unwrap();
    assert!(super::super::RunOwner::of(&project, &api.calcifer).store().unwrap().mark_sent(run.as_str(), &row.name).unwrap());
    drop(project);
    drop(api.projects.store(&api, &vault.id).await.unwrap());

    way.cut(false);
    let changed = operated(&api, &vault, "lock", None).unwrap();
    assert_eq!((changed.vault.state.as_str(), changed.ended.len()), ("locked", 1));
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(server.goes(&scope), "it can't have heard of it");
    way.mended();
    for _ in 0..1000 {
        if !server.goes(&scope) { break; }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(!server.goes(&scope) && status(&vault.root).state == "locked");
    api.machines.close();
}

/// A computer that was joined to this one.
struct Desk {
    name: &'static str,
    server: engine::in_process::SealedVaultWorkerServer,
    key: api::machine::capability::MlDsa65Keypair,
    there: tempfile::TempDir,
}

impl Desk {
    async fn start(name: &'static str) -> Self {
        let there = tempfile::tempdir().unwrap();
        let key = api::machine::capability::MlDsa65Keypair::from_seed(&[0x5d; 32]).unwrap();
        let server = engine::in_process::SealedVaultWorkerServer::start_joined(there.path(), vec![key.verifying_key()]).await.unwrap();
        Self { name, server, key, there }
    }

    /// Joined to `api`'s computer, which reaches it at `address`.
    async fn join(&self, api: &Arc<Api>, address: &str, base: &FsPath) {
        let key_path = base.join(format!("{}-key.pem", self.name));
        crate::machines::write_key(&key_path, &self.key).unwrap();
        let row = crate::store::MachineRow {
            kind: api::calcifer::MachineKind::Peer,
            trust: crate::store::Trust::Peer,
            rental_id: None,
            ..rental(self.name, address, &self.server, key_path)
        };
        api.calcifer.store().put_machine(&row).unwrap();
        follow(api, self.name).await;
    }

    /// A run of the project at `root` that it finished and that made `file`; `became`, what then became of it in the project (`RUN`).
    fn made(&self, api: &Arc<Api>, root: &FsPath, file: Option<(&str, &[u8])>, became: &str) -> crate::RunId {
        let run = super::super::copied_tests::asked_of(api, root, Some(self.name));
        let project = api.projects.open(api, root).unwrap();
        let journal = super::super::RunOwner::of(&project, &api.calcifer).store().unwrap();
        self.server.over(&self.key.verifying_key(), run.as_str(), file).unwrap();
        assert!(journal.mark_sent(run.as_str(), self.name).unwrap());
        journal.accept(run.as_str(), self.name, &api::machine::RunState { state: "running".into(), ..Default::default() }).unwrap();
        assert!(!journal.settle(run.as_str(), &api::machine::Outcome { status: "succeeded".into(), ..Default::default() }, 1).unwrap().is_empty());
        journal.journal_write(|tx| {
            if let Some((name, bytes)) = file {
                tx.execute("INSERT INTO outputs (run, name, idx, rev, length, digest, media_type, done, created_seq, seq) VALUES (?1, ?2, 0, 1, ?3, ?4, 'application/octet-stream', 1, 1, 1)",
                    rusqlite::params![run.as_str(), name, bytes.len() as i64, api::ids::Digest::of(bytes).to_string()])?;
            }
            tx.execute_batch(&became.replace("RUN", run.as_str()))?;
            Ok(())
        }).unwrap();
        run
    }
}

/// A rental that stays the same machine is known from its first answer on. In its place another one gets nothing, whatever it says. One that
/// doesn't stay the same is followed as before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rental_that_is_another_machine_gets_nothing() {
    use engine::in_process::SealedVaultWorkerServer as Server;
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let mine = api::machine::capability::MlDsa65Keypair::from_seed(&[0x5e; 32]).unwrap();
    let key_path = temp.path().join("rented-key.pem");
    crate::machines::write_key(&key_path, &mine).unwrap();
    let folders: Vec<_> = (0..5).map(|_| tempfile::tempdir().unwrap()).collect();
    let is_now = |name: &str, server: &Server| {
        api.calcifer.store().put_machine(&rental(name, server.address(), server, key_path.clone())).unwrap();
        api.calcifer.link(name).unwrap().unwrap()
    };
    let refused = |answer: Result<(), crate::link::LinkError>| matches!(answer, Err(crate::link::LinkError::Refused { code, .. }) if code == "another_machine");
    let asks = async |link: crate::link::Link| link.status().await.map(drop);

    let first = Server::start_hosted(folders[0].path(), [1; 32], vec![mine.verifying_key()]).await.unwrap();
    asks(is_now("rented", &first)).await.unwrap();
    // On another host, with another certificate of the same key.
    let moved = Server::start_hosted(folders[1].path(), [1; 32], vec![mine.verifying_key()]).await.unwrap();
    assert_ne!(moved.cert_pin(), first.cert_pin());
    asks(is_now("rented", &moved)).await.unwrap();

    // Another machine, one of our own kind and one that says nothing of itself.
    let false_one = Server::start_hosted(folders[2].path(), [2; 32], vec![mine.verifying_key()]).await.unwrap();
    assert!(refused(asks(is_now("rented", &false_one)).await));
    let silent = Server::start(folders[3].path(), vec![mine.verifying_key()]).await.unwrap();
    assert!(refused(asks(is_now("rented", &silent)).await));
    asks(is_now("rented", &moved)).await.unwrap();

    // A rental that never said that it stays the same, started anew.
    asks(is_now("elsewhere", &silent)).await.unwrap();
    let again = tempfile::tempdir().unwrap();
    let again = Server::start(again.path(), vec![mine.verifying_key()]).await.unwrap();
    asks(is_now("elsewhere", &again)).await.unwrap();

    // One that is met while it starts is known all the same.
    let starting = Server::start_hosted(folders[4].path(), [4; 32], vec![mine.verifying_key()]).await.unwrap();
    let (address, booting) = Server::booting(folders[4].path(), [4; 32]).unwrap();
    api.calcifer.store().put_machine(&rental("starting", &address, &starting, key_path.clone())).unwrap();
    let link = api.calcifer.link("starting").unwrap().unwrap();
    assert!(link.status().await.unwrap().booting.is_some());
    let rented = crate::hosted::Rented { id: "r-starting".into(), home: api.machines.hubs.home().clone() };
    assert_eq!(rented.known().unwrap(), Some(hex::encode(starting.spki_id())));
    booting.abort();
    api.machines.close();
}

/// What each project opens its files on rentals with. One from before gets its secret as it's opened, and keeps it. The same folder on another
/// computer is the same project with the same secret; a copy beside it is another one, with its own. An encrypted project has none here.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_has_one_secret_of_its_own() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let (api, project, _) = super::super::plain_tests::stage(temp.path()).await;
    let (id, root) = (project.id.clone(), project.root.clone());
    let kept = |root: &FsPath, id: &str| db::store_secret(&db::connect(&root.join(db::DB), true).unwrap(), id).unwrap().map(|secret| hex::encode(*secret));
    project.folder.journal_write(|tx| Ok(tx.execute("DELETE FROM meta WHERE key = 'store_secret'", [])?)).unwrap();
    super::super::stop(&api, &project).unwrap();
    drop(project);
    assert_eq!(kept(&root, &id), None);

    let opened = api.projects.open(&api, &root).unwrap();
    let has = opened.located().store.unwrap().unwrap();
    let given = kept(&root, &id);
    assert!(given.is_some());
    super::super::stop(&api, &opened).unwrap();
    drop(opened);
    let [elsewhere, beside] = ["elsewhere", "beside"].map(|name| temp.path().join(name).join("project"));
    for copy in [&elsewhere, &beside] {
        fs::create_dir_all(copy).unwrap();
        db::connect(&root.join(db::DB), true).unwrap().execute("VACUUM INTO ?1", [copy.join(db::DB).to_str().unwrap()]).unwrap();
    }
    let again = api.projects.open(&api, &root).unwrap();
    assert_eq!((kept(&root, &id), again.located().store.unwrap().unwrap()), (given.clone(), has.clone()));

    let other = make_api(&temp.path().join("another-computer"));
    let there = other.projects.open(&other, &elsewhere).unwrap();
    assert_eq!((&there.id, there.located().store.unwrap().unwrap()), (&id, has.clone()));
    let copied = api.projects.open(&api, &beside).unwrap();
    assert_ne!(copied.id, id);
    assert_ne!(copied.located().store.unwrap().unwrap(), has);
    assert!(kept(&beside, &copied.id).is_some_and(|own| Some(own) != given));

    let vault = open_test_vault(&api, temp.path(), "encrypted", "pass-of-its-own");
    let encrypted = api.projects.open(&api, &vault.root).unwrap();
    assert!(encrypted.located().store.is_none());
    assert!(encrypted.folder.journal_read(|conn| db::store_secret(conn, &encrypted.id)).unwrap().is_none());
}

/// A secret that can't be read is never made anew. The project opens and works; to a machine that keeps projects nothing of it is sent, and it
/// says why, until the secret can be read again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_without_its_key_sends_nothing_to_a_machine_that_keeps_projects() {
    use engine::in_process::SealedVaultWorkerServer as Server;
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let (api, project, _) = super::super::plain_tests::stage(temp.path()).await;
    let (id, root) = (project.id.clone(), project.root.clone());
    let spelled = || -> String { db::connect(&root.join(db::DB), true).unwrap().query_row("SELECT value FROM meta WHERE key = 'store_secret'", [], |row| row.get(0)).unwrap() };
    let whole = spelled();
    let becomes = |project: &super::super::Project, value: &str| project.folder.journal_write(|tx| Ok(tx.execute("UPDATE meta SET value = ?1 WHERE key = 'store_secret'", [value])?)).unwrap();
    let damaged = format!("{id} not hex");
    becomes(&project, &damaged);
    super::super::stop(&api, &project).unwrap();
    drop(project);

    let project = api.projects.open(&api, &root).unwrap();
    assert!(project.located().store.unwrap().unwrap_err().contains("secret"));
    assert_eq!(spelled(), damaged, "it isn't made anew");

    let key = api::machine::capability::MlDsa65Keypair::from_seed(&[0x5e; 32]).unwrap();
    let key_path = temp.path().join("rented-key.pem");
    crate::machines::write_key(&key_path, &key).unwrap();
    let (keeps, ordinary) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let server = Server::start_hosted(keeps.path(), [1; 32], vec![key.verifying_key()]).await.unwrap();
    let plain = Server::start(ordinary.path(), vec![key.verifying_key()]).await.unwrap();
    for (name, server) in [("keeps", &server), ("plain", &plain)] {
        api.calcifer.store().put_machine(&rental(name, server.address(), server, key_path.clone())).unwrap();
        follow(&api, name).await;
    }
    let asks = async |name: &str| {
        let link = api.calcifer.link(name).unwrap().unwrap();
        let link = crate::private_io::existing_run_link(&project.located(), name, &link).await.unwrap();
        link.cancel(&crate::store::Sent::for_test("a-run-it-never-had")).await.map(drop)
    };
    let refused = asks("keeps").await;
    assert!(matches!(&refused, Err(crate::link::LinkError::Refused { code, message, .. }) if code == "project_key_missing" && message.contains("secret")), "{refused:?}");
    assert_eq!(server.open_scopes(), Vec::<String>::new());
    // One that keeps none is asked as ever.
    let ordinary = asks("plain").await;
    assert!(!matches!(&ordinary, Err(crate::link::LinkError::Refused { code, .. }) if code == "project_key_missing"), "{ordinary:?}");

    becomes(&project, &whole);
    let answered = asks("keeps").await;
    assert!(!matches!(&answered, Err(crate::link::LinkError::Refused { code, .. }) if code == "project_key_missing"), "{answered:?}");
    assert_eq!(server.open_scopes().len(), 1);
    api.machines.close();
}

/// What a project has on a rental that keeps projects opens again wherever that runs, and only by the project: its secret isn't on the
/// machine, nor what was made there in the clear, and a copy of the project has another one. It closes as this computer goes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rental_keeps_a_project_that_only_the_project_opens() {
    use engine::in_process::SealedVaultWorkerServer as Server;
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let (api, project, _) = super::super::plain_tests::stage(temp.path()).await;
    let key = api::machine::capability::MlDsa65Keypair::from_seed(&[0x5e; 32]).unwrap();
    let key_path = temp.path().join("rented-key.pem");
    crate::machines::write_key(&key_path, &key).unwrap();
    let there = tempfile::tempdir().unwrap();
    // Followed as Cozy does it: without that nobody is there, and what was opened closes again.
    let is_now = async |server: &Server, name: &str| {
        api.calcifer.store().put_machine(&rental(name, server.address(), server, key_path.clone())).unwrap();
        follow(&api, name).await;
        api.calcifer.link(name).unwrap().unwrap()
    };
    let opens = async |link: &crate::link::Link, project: &Arc<super::super::Project>| {
        let link = crate::private_io::existing_run_link(&project.located(), "rented", link).await.unwrap();
        link.cancel(&crate::store::Sent::for_test("a-run-it-never-had")).await.map(drop)
    };
    let holds = |what: &[u8]| {
        let (mut folders, mut found) = (vec![there.path().to_owned()], vec![]);
        while let Some(folder) = folders.pop() {
            for path in fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path()) {
                match path.is_dir() {
                    true => folders.push(path),
                    false if fs::read(&path).is_ok_and(|bytes| bytes.windows(what.len()).any(|part| part == what)) => found.push(path),
                    false => {}
                }
            }
        }
        found
    };

    let server = Server::start_hosted(there.path(), [1; 32], vec![key.verifying_key()]).await.unwrap();
    let link = is_now(&server, "rented").await;
    opens(&link, &project).await.unwrap();
    let [scope] = &server.open_scopes()[..] else { panic!("{:?}", server.open_scopes()) };
    assert!(scope.starts_with("project:"));
    let made = &b"what was made for the project"[..];
    server.over_in(scope, &key.verifying_key(), "a-run", Some(("latents", made))).unwrap();

    // Its secret and its key are nowhere on the machine, and neither is what was made.
    let db = project.root.join(db::DB);
    let secret = db::store_secret(&db::connect(&db, true).unwrap(), &project.id).unwrap().unwrap();
    let root = project.located().store.unwrap().unwrap();
    let (_, opens_with) = root.0.derive_scope(&server.spki_id()).unwrap();
    for hidden in [&secret[..], hex::encode(*secret).as_bytes(), root.0.as_bytes(), opens_with.as_bytes(), hex::encode(opens_with.as_bytes()).as_bytes(), made] {
        assert_eq!(holds(hidden), Vec::<PathBuf>::new());
    }
    assert!(!format!("{:?}", project.located()).contains(&hex::encode(*secret)[..16]));

    // A copy has its own, and gets nothing of this one's.
    let copy = temp.path().join("copy");
    fs::create_dir(&copy).unwrap();
    db::connect(&db, true).unwrap().execute("VACUUM INTO ?1", [copy.join(db::DB).to_str().unwrap()]).unwrap();
    // It's in one row, and in nothing that a sync sends.
    let rest = temp.path().join("without.db");
    fs::copy(copy.join(db::DB), &rest).unwrap();
    rusqlite::Connection::open(&rest).unwrap().execute_batch("DELETE FROM meta WHERE key = 'store_secret'; VACUUM;").unwrap();
    let hidden = hex::encode(*secret);
    let has = |path: &FsPath| fs::read(path).unwrap().windows(hidden.len()).any(|part| part == hidden.as_bytes());
    assert!(has(&copy.join(db::DB)) && !has(&rest));
    let copied = api.projects.open(&api, &copy).unwrap();
    assert_ne!(copied.id, project.id);
    assert_ne!(*db::store_secret(&db::connect(&copy.join(db::DB), true).unwrap(), &copied.id).unwrap().unwrap(), *secret);
    opens(&link, &copied).await.unwrap();
    assert_eq!(server.open_scopes().len(), 2);
    assert_ne!(copied.located().store.unwrap().unwrap().0.scope_id(&server.spki_id()).unwrap(), *scope);

    // The machine starts on another host with the same folders: closed, until the project opens it.
    let scope = scope.clone();
    api.machines.ended("rented", "it moved");
    drop(server);
    let server = Server::start_hosted(there.path(), [1; 32], vec![key.verifying_key()]).await.unwrap();
    assert_eq!(server.open_scopes(), Vec::<String>::new());
    let link = is_now(&server, "moved").await;
    opens(&link, &project).await.unwrap();
    assert_eq!(server.open_scopes(), [scope]);
    // What was made is there still.
    let link = crate::private_io::existing_run_link(&project.located(), "moved", &link).await.unwrap();
    assert_eq!(link.held(&api::ids::Digest::of(made), made.len() as u64).await.unwrap(), made.len() as u64);
    api.machines.close();
}

/// What belongs to no project is kept on such a rental as a project is: its runs' files are in memory, it closes as this computer goes, and
/// only this computer opens it again. But it isn't counted among the projects that are locked there.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_belongs_to_no_project_is_no_locked_project() {
    use engine::in_process::SealedVaultWorkerServer as Server;
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let (api, project, _) = super::super::plain_tests::stage(temp.path()).await;
    let key = api::machine::capability::MlDsa65Keypair::from_seed(&[0x5e; 32]).unwrap();
    let key_path = temp.path().join("rented-key.pem");
    crate::machines::write_key(&key_path, &key).unwrap();
    let there = tempfile::tempdir().unwrap();
    let server = Server::start_hosted(there.path(), [1; 32], vec![key.verifying_key()]).await.unwrap();
    let way = Way::to(server.address()).await;
    let row = rental("rented", &way.address, &server, key_path);
    api.calcifer.store().put_machine(&row).unwrap();
    follow(&api, "rented").await;
    let link = api.calcifer.link("rented").unwrap().unwrap();
    let of_project = crate::private_io::existing_run_link(&project.located(), "rented", &link).await.unwrap();
    let opens = async |link: &crate::link::Link| link.cancel(&crate::store::Sent::for_test("a-run-it-never-had")).await.map(drop);

    opens(&link).await.unwrap();
    let [none] = &server.open_scopes()[..] else { panic!("{:?}", server.open_scopes()) };
    assert!(none.starts_with(project_vault::wrap::NO_PROJECT), "{none}");
    let files = server.run_root(none).unwrap();
    assert!(files.starts_with("/dev/shm") && files.is_dir(), "{}", files.display());
    opens(&of_project).await.unwrap();
    assert_eq!(server.open_scopes().len(), 2);

    // This computer goes and comes back: both have closed, and it's told of the project alone.
    way.cut(true);
    for _ in 0..1000 {
        if server.open_scopes().is_empty() { break; }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(server.open_scopes(), Vec::<String>::new());
    assert!(!files.exists());
    let frame = link.status().await.unwrap();
    assert_eq!(frame.vault_scopes.iter().filter(|scope| scope.locked).count(), 2);
    api.machines.observe("rented", frame);
    assert_eq!(api.machines.picture(&row).unwrap().status.unwrap().locked_projects, 1);
    opens(&link).await.unwrap();
    assert_eq!(server.open_scopes(), [none.clone()]);
    api.machines.close();
}

/// Before an ordinary project is deleted, its settings can name the joined computers that have runs of it, left ones too: those stay there.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_names_the_joined_computers_with_its_runs() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let (api, project, _) = super::super::plain_tests::stage(temp.path()).await;
    let named = async || {
        let answer = super::read(axum::extract::State(api.clone()), axum::extract::Path(project.id.clone())).await.unwrap();
        let body = axum::body::to_bytes(answer.into_body(), 1 << 20).await.unwrap();
        serde_json::from_slice::<VaultStatus>(&body).unwrap().joined
    };
    let (desk, other) = (Desk::start("desk").await, Desk::start("other").await);
    for one in [&desk, &other] { one.join(&api, one.server.address(), temp.path()).await; }
    assert_eq!(named().await, Vec::<String>::new());
    desk.made(&api, &project.root, None, "");
    assert_eq!(named().await, ["desk"]);
    let ended = crate::store::MachineRow { state: api::calcifer::MachineState::Ended, ..api.calcifer.store().machine("desk").unwrap().unwrap() };
    api.calcifer.store().put_machine(&ended).unwrap();
    assert_eq!(named().await, ["desk"], "left since");
    api.machines.close();
}

/// The way to `machine`, silent for good once `most` bytes came from there: every connection stays open.
async fn silent_after(machine: &str, most: i64) -> String {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let (machine, left) = (machine.to_owned(), Arc::new(std::sync::atomic::AtomicI64::new(most)));
    tokio::spawn(async move {
        while let Ok((near, _)) = listener.accept().await {
            let (machine, left) = (machine.clone(), left.clone());
            tokio::spawn(async move {
                let far = tokio::net::TcpStream::connect(machine).await.unwrap();
                let ((mut near_in, mut near_out), (mut far_in, mut far_out)) = (near.into_split(), far.into_split());
                tokio::spawn(async move { tokio::io::copy(&mut near_in, &mut far_out).await });
                let mut part = vec![0; 16 << 10];
                while let Ok(length @ 1..) = far_in.read(&mut part).await {
                    if left.fetch_sub(length as i64, Ordering::AcqRel) <= 0 { std::future::pending::<()>().await; }
                    if near_out.write_all(&part[..length]).await.is_err() { break; }
                }
            });
        }
    });
    address
}

/// A lock waits for nothing that's being fetched from a joined computer: this one falls silent in the middle of a shot's latents. What was
/// fetching lets the project go at once, and the next opening goes on, also if that comes right after the lock. The silent one holds up no other.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_ends_a_fetch_from_a_joined_computer() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for at_once in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let api = make_api(temp.path());
        let vault = open_test_vault(&api, temp.path(), &format!("silent-{at_once}"), "secret-pass-silent");
        clocks_off(&vault.root);
        let silent = Desk::start("silent").await;
        silent.join(&api, &silent_after(silent.server.address(), 3 << 20).await, temp.path()).await;
        let latents = vec![7; 24 << 20];
        silent.made(&api, &vault.root, Some(("latents", &latents[..])), "UPDATE runs SET stays = '[\"latents\"]' WHERE id = 'RUN'");
        let noted = || {
            let project = api.projects.open(&api, &vault.root).unwrap();
            let journal = super::super::RunOwner::of(&project, &api.calcifer).store().unwrap();
            crate::elsewhere::note(&journal, &api.machines.joined().unwrap(), |name| name.to_owned()).unwrap();
        };
        let opens = async || drop(api.projects.store(&api, &vault.id).await.unwrap());
        noted();
        opens().await;
        let view = vault.mount.view().to_owned();
        let open = || fs::read_dir("/proc/self/fd").unwrap().flatten().filter_map(|fd| fs::read_link(fd.path()).ok())
            .filter(|at| at.starts_with(&view) && at.to_string_lossy().contains(".part")).collect::<Vec<_>>();
        for _ in 0..1500 {
            if !open().is_empty() { break; }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!open().is_empty(), "nothing is fetched");
        let began = Instant::now();
        assert_eq!(operated(&api, &vault, "lock", None).unwrap().vault.state, "locked");
        assert!(began.elapsed() < Duration::from_secs(8), "{:?}", began.elapsed());
        if !at_once {
            for _ in 0..100 {
                if open().is_empty() && api.machines.forgetting.lock().unwrap().is_empty() { break; }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            assert_eq!(open(), Vec::<PathBuf>::new());
            assert!(api.machines.forgetting.lock().unwrap().is_empty() && api.calcifer.owner_of(&vault.id).is_none(), "it still has the project");
        }

        let keybag = Keybag::load(&vault.root.join(KEYBAG_FILE)).unwrap();
        let secret = keybag.unlock(Credential::Passphrase(SecretString::from(vault.passphrase.clone()))).unwrap();
        hold(&api, &vault.root, &vault.mount.view, keybag, secret);
        let other = Desk::start("the_other").await;
        other.join(&api, other.server.address(), temp.path()).await;
        let quick = other.made(&api, &vault.root, None, "");
        noted();
        let _open = api.projects.open(&api, &vault.root).unwrap();
        opens().await;
        let left = || {
            let project = api.projects.open(&api, &vault.root).unwrap();
            crate::elsewhere::left(&super::super::RunOwner::of(&project, &api.calcifer).store().unwrap()).unwrap().len()
        };
        for _ in 0..1000 {
            if left() == 1 { break; }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(left(), 1, "{quick:?} waits for the opening from before the lock ({at_once})");
        api.machines.close();
    }
}

/// While an encrypted project is open, a joined computer forgets the runs it made of it before, as soon as it answers: one with latents
/// that only it had once they're fetched, and one whose result isn't here yet once it is. A run stays there if something it made can't
/// come, and the project's status names it. Outside the project nothing says any of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joined_computer_forgets_a_projects_earlier_runs() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "earlier", "secret-pass-earlier");
    clocks_off(&vault.root);
    let desk = Desk::start("desk").await;
    let way = Way::to(desk.server.address()).await;
    desk.join(&api, &way.address, temp.path()).await;

    let project = api.projects.open(&api, &vault.root).unwrap();
    let journal = || super::super::RunOwner::of(&project, &api.calcifer).store().unwrap();
    let finished = |file: Option<(&str, &[u8])>, became: &str| desk.made(&api, &vault.root, file, became);
    let words = finished(None, "");
    let shot = finished(Some(("latents", &b"the latents of a shot"[..])), "UPDATE runs SET stays = '[\"latents\"]' WHERE id = 'RUN'");
    // Each segment of a long shot was a run of its own there. Two of these made the same file.
    let segment = &b"where a segment ends"[..];
    let long = finished(None, "UPDATE runs SET attempt = 3 WHERE id = 'RUN'");
    for attempt in [2, 3] {
        desk.server.over(&desk.key.verifying_key(), crate::store::Sent::of(long.as_str(), attempt).as_str(), Some(("latents", segment))).unwrap();
    }
    let coming = finished(Some(("image", &b"a picture on its way"[..])), "");
    let never = finished(Some(("image", &b"a picture that never came"[..])), "UPDATE outputs SET failed_rev = 1, export_error = 'why' WHERE run = 'RUN'");
    let gone = finished(None, "UPDATE runs SET stays = '[\"latents\"]' WHERE id = 'RUN';
        INSERT INTO outputs (run, name, idx, rev, length, digest, media_type, done, created_seq, seq) VALUES ('RUN', 'latents', 0, 1, 1, 'd', 'a/b', 1, 1, 1)");
    let left = finished(Some(("image", &b"a picture left there"[..])), "UPDATE runs SET stays = '[\"*\"]' WHERE id = 'RUN'");
    let weights = finished(None, "INSERT INTO outputs (run, name, idx, rev, length, digest, media_type, done, created_seq, seq, checkpoint) VALUES ('RUN', 'lora', 0, 1, 0, '', '', 1, 1, 1, '{}')");
    let both = finished(Some(("latents", &b"latents of a shot whose video never came"[..])), "UPDATE runs SET stays = '[\"latents\"]' WHERE id = 'RUN';
        INSERT INTO outputs (run, name, idx, rev, length, digest, media_type, done, created_seq, seq, failed_rev) VALUES ('RUN', 'video', 0, 1, 1, 'd', 'video/mp4', 1, 1, 1, 1)");

    let within = |root: &FsPath, what: &[u8]| {
        let (mut folders, mut found) = (vec![root.to_owned()], vec![]);
        while let Some(folder) = folders.pop() {
            for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
                match entry.path().is_dir() {
                    true if entry.file_name() == platform::paths::VAULT_VIEWS => {}
                    true => folders.push(entry.path()),
                    false if fs::read(entry.path()).is_ok_and(|bytes| bytes.windows(what.len()).any(|part| part == what)) => found.push(entry.path()),
                    false => {}
                }
            }
        }
        found
    };
    assert!(!within(desk.there.path(), segment).is_empty());
    // In any file of its, a database's log too.
    let knows = |run: &crate::RunId| !within(desk.server.engine_dir(), run.as_str().as_bytes()).is_empty();
    let forgets = async |run: &crate::RunId, what: &str| {
        for _ in 0..3000 {
            if !knows(run) { return; }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("it still has {what} in {:?}; the project says {:?}", within(desk.server.engine_dir(), run.as_str().as_bytes()), status(&vault.root).kept);
    };
    let named = |run: &crate::RunId| project.key() + "-" + &journal().run(run.as_str()).unwrap().unwrap().number.to_string();

    way.cut(false);
    crate::elsewhere::note(&journal(), &api.machines.joined().unwrap(), |name| name.to_owned()).unwrap();
    api.machines.have_forgotten(super::super::RunOwner::of(&project, &api.calcifer));
    for _ in 0..500 {
        if !status(&vault.root).kept.is_empty() { break; }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(status(&vault.root).kept, ["The project's earlier runs are still on desk. They go once it answers while the project is open."]);
    assert!(knows(&words), "it can't have heard of it");
    way.mended();
    forgets(&words, "the run without a file").await;
    forgets(&shot, "the shot").await;
    forgets(&long, "a segment of the long shot").await;
    assert_eq!(within(desk.there.path(), segment), Vec::<PathBuf>::new(), "a file that two runs made");
    let latents = journal().output(shot.as_str(), "latents", 0).unwrap().unwrap();
    assert_eq!((latents.exported_rev, latents.export_error), (Some(1), None));
    assert_eq!(fs::read(resolve_path(&latents.path.unwrap()).unwrap()).unwrap(), b"the latents of a shot");
    assert_eq!(journal().run(gone.as_str()).unwrap().unwrap().status, Some(api::calcifer::Status::Completed), "it isn't said to have failed");

    assert!(knows(&coming));
    api.calcifer.attach_project(&journal()).unwrap();
    forgets(&coming, "the run whose result came late").await;
    let stay = [&gone, &never, &left, &weights, &both];
    let line = format!("Still on desk, as something they made isn't here: {}", stay.map(named).join(", "));
    for _ in 0..1000 {
        if status(&vault.root).kept == [&*line] { break; }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(status(&vault.root).kept, [line]);
    assert!(stay.iter().all(|run| knows(run)));
    assert_eq!(journal().output(both.as_str(), "latents", 0).unwrap().unwrap().exported_rev, None, "fetched for nothing");

    drop(project);
    assert_eq!(operated(&api, &vault, "lock", None).unwrap().vault.state, "locked");
    for _ in 0..1000 {
        if api.machines.forgetting.lock().unwrap().is_empty() { break; }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(api.machines.forgetting.lock().unwrap().is_empty(), "the task goes on in a locked project");
    assert!(ELSEWHERE.lock().unwrap().get(&vault.root).is_none());
    let outside = platform::paths::Home::under(&temp.path().join("cozy-home")).calcifer();
    assert!([&words, &shot, &long, &coming].into_iter().chain(stay).all(|run| within(&outside, run.as_str().as_bytes()).is_empty()));
    api.machines.close();
}

/// What a joined computer still has to forget never opens the project: once closed it stays closed, also when that computer answers again,
/// and the next opening goes on. With nothing left there, an opening doesn't even begin.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_closed_project_stays_closed_with_runs_on_a_joined_computer() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "closed", "secret-pass-closed");
    clocks_off(&vault.root);
    let desk = Desk::start("desk").await;
    let way = Way::to(desk.server.address()).await;
    desk.join(&api, &way.address, temp.path()).await;
    let begun = || !api.machines.forgetting.lock().unwrap().is_empty();
    let opens = async || drop(api.projects.store(&api, &vault.id).await.unwrap());
    let closed = async || {
        for _ in 0..500 {
            if api.projects.open_now(&vault.id).is_none() { return; }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("something has it open");
    };
    opens().await;
    assert!(!begun());
    closed().await;

    let run = desk.made(&api, &vault.root, None, "");
    {
        let project = api.projects.open(&api, &vault.root).unwrap();
        let journal = super::super::RunOwner::of(&project, &api.calcifer).store().unwrap();
        crate::elsewhere::note(&journal, &api.machines.joined().unwrap(), |name| name.to_owned()).unwrap();
    }
    way.cut(false);
    opens().await;
    assert!(begun());
    closed().await;
    way.mended();
    for _ in 0..500 {
        if api.machines.answers_now("desk").await { break; }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    for _ in 0..1500 {
        assert!(api.projects.open_now(&vault.id).is_none(), "it's open again");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert!(!begun(), "it waits for a project that nobody has open");
    let left = || crate::elsewhere::any(&super::super::RunOwner::of(&api.projects.open(&api, &vault.root).unwrap(), &api.calcifer).store().unwrap()).unwrap();
    assert!(left(), "{run:?} was forgotten without it");
    // An opening that first has to say what the last lock ended goes on all the same.
    api.calcifer.store().ended_by_lock(&vault.id, "a lock").unwrap();
    opens().await;
    assert_eq!(api.calcifer.store().lock_owes(&vault.id).unwrap(), None);
    for _ in 0..500 {
        if !left() { break; }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(!left());
    api.machines.close();
}

/// A list that didn't reach its machine, or may not have, goes there with the machine's next Status, as it is then, an empty one too. One
/// that ended gets none.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_list_that_failed_is_sent_again() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let key_path = temp.path().join("lists-key.pem");
    let key = api::machine::capability::MlDsa65Keypair::from_seed(&[0x5b; 32]).unwrap();
    crate::machines::write_key(&key_path, &key).unwrap();
    let there = tempfile::tempdir().unwrap();
    let server = engine::in_process::SealedVaultWorkerServer::start(there.path(), vec![key.verifying_key()]).await.unwrap();
    let way = Way::to(server.address()).await;
    let row = rental("rental-lists", &way.address, &server, key_path);
    api.calcifer.store().put_machine(&row).unwrap();
    follow(&api, &row.name).await;

    let lists = &api.machines.lists;
    let guesses = |guesses: Vec<crate::prefetch::Guess>| lists.guess(&api.machines, "a project's folder", guesses);
    let listed = async |count: usize| {
        for _ in 0..500 {
            if api.machines.frame(&row.name).unwrap().ahead.len() == count { return; }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("it lists {:?}, not {count}", api.machines.frame(&row.name).unwrap().ahead);
    };
    let guess = || crate::prefetch::Guess {
        project: std::sync::Weak::new(),
        asset: "box".into(),
        machine: row.name.clone(),
        hub: "https://hub.invalid".into(),
        item: api::machine::Predicted {
            spec: api::machine::RunSpec {
                source: Some(api::machine::Source::Release(api::machine::Release { package: "author/package".into(), ..Default::default() })),
                entrypoint: "draw".into(),
                ..Default::default()
            },
            connected: true,
            ..Default::default()
        },
        function: "author/package/draw".into(),
        placed: Default::default(),
        draft: 0,
        touched: std::time::Instant::now(),
        files: vec![],
    };
    guesses(vec![guess()]);
    listed(1).await;

    api.calcifer.store().put_machine(&crate::store::MachineRow { endpoint: None, ..row.clone() }).unwrap();
    guesses(vec![]);
    tokio::time::sleep(Duration::from_millis(500)).await;
    api.calcifer.store().put_machine(&row).unwrap();
    listed(1).await;
    lists.seen(&api.machines, &row.name);
    listed(0).await;

    // The project closes while the connection is broken, which the machine doesn't notice.
    guesses(vec![guess()]);
    listed(1).await;
    way.cut(false);
    while api.machines.live_frame(&row.name).is_some() { tokio::time::sleep(Duration::from_millis(20)).await; }
    guesses(vec![]);
    assert_eq!(lists.sent_to(&row.name), Some((0, true)));
    way.mended();
    listed(0).await;

    // One that waited until another took its place doesn't go.
    let link = api.calcifer.link(&row.name).unwrap().unwrap();
    crate::prefetch::put(&api.machines, &row.name, vec![], None, Some(vec![(String::new(), guess().item)])).await.unwrap();
    assert!(link.status().await.unwrap().ahead.is_empty());

    // Cleared while it can't be told.
    guesses(vec![guess()]);
    listed(1).await;
    lists.clear_machine(&row.name);
    lists.seen(&api.machines, &row.name);
    listed(0).await;

    // One that ended gets none.
    lists.unpause_prewarm(&row.name);
    guesses(vec![guess()]);
    listed(1).await;
    api.machines.ended(&row.name, "it was removed");
    guesses(vec![]);
    guesses(vec![guess()]);
    assert_eq!(lists.sent_to(&row.name), None);
    api.machines.close();
}

/// The first warm run after Calcifer's start adds to what the machine kept ready before it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_first_warm_run_adds_to_the_machines_warm_set() {
    use api::machine::{capability::MlDsa65Keypair, RunKind, RunSpec, WarmItem, WarmLevel, WarmSet};
    use crate::{machine_client::{Auth, Machine}, store::RunJournal as _};

    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let key_path = temp.path().join("warm-key.pem");
    let key = MlDsa65Keypair::from_seed(&[0x5b; 32]).unwrap();
    crate::machines::write_key(&key_path, &key).unwrap();
    let there = tempfile::tempdir().unwrap();
    let server = engine::in_process::SealedVaultWorkerServer::start(there.path(), vec![key.verifying_key()]).await.unwrap();
    let store = api.calcifer.maintenance_store();
    store.put_machine(&rental("rental-warm", server.address(), &server, key_path)).unwrap();

    let item = |entrypoint: &str| WarmItem { entrypoint: entrypoint.into(), level: WarmLevel::Installed, ..Default::default() };
    let link = api.calcifer.link("rental-warm").unwrap().unwrap();
    link.held_many(&[]).await.unwrap();
    let scope = link.status().await.unwrap().vault_scopes.remove(0).scope;
    server.keep_warm(&scope, &key.verifying_key(), &[item("draw")]).unwrap();
    // As after a start of the machine, nothing was asked there yet.
    let auth = Auth::Key { key: Arc::new(key), pin: server.cert_pin(), legacy_rental_worker: None };
    assert!(Machine::new(server.address(), server.cert_pin(), auth).unwrap().lock_vault_scope(&scope, &[]).await.unwrap().locked);

    let warm = |at: u8, entrypoint: &str| {
        let key = format!("warm-{at}");
        let spec = RunSpec { kind: RunKind::Warm, set: Some(WarmSet { items: vec![item(entrypoint)] }), ..Default::default() };
        let new = crate::store::NewRun {
            project: None, id: api::ids::RunId::mint([at; 12]), kind: api::calcifer::Kind::Warm, target: entrypoint.into(),
            hub: None, machine: Some("rental-warm".into()), pinned: false, spec, out_dir: temp.path().to_owned(), warnings: vec![],
            inputs: vec![], wants: None, agreed: None, stays: vec![], batch: String::new(), job: None, task: crate::store::Task::None,
        };
        store.submit(&key, &key, new).unwrap().0
    };
    // One this computer sent before, and the first since Calcifer's start.
    let (_, run) = (warm(1, "draw"), warm(2, "paint"));
    api.calcifer.known_warm(&run, "rental-warm", &link).await.unwrap();
    let sent = api.calcifer.sent_spec(&run, "rental-warm", None).await.unwrap();
    assert_eq!(sent.set.unwrap().items, [item("draw"), item("paint")]);
    api.machines.close();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lock_fans_out_remote_project_scope_lock_and_clears_ram_scope() {
    use api::machine::capability::MlDsa65Keypair;
    use sha2::{Digest as _, Sha256};

    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "remote-lock-fanout", "secret-pass-remote-1");

    // Unlocked encrypted project derives a RAM-only ProjectWorkerScope binder (one-way root).
    let scope = worker_scope_for_project(&vault.root)
        .expect("unlocked encrypted project must derive ProjectWorkerScope");
    assert!(worker_scope_for_project(temp.path()).is_none());

    // Boot a real sealed-vault Engine HTTP server and register both it AND an unreachable peer.
    let key_path = temp.path().join("remote-key.pem");
    let signing_key = MlDsa65Keypair::from_seed(&[0x55u8; 32]).unwrap();
    crate::machines::write_key(&key_path, &signing_key).unwrap();

    let server_dir = tempfile::tempdir().unwrap();
    let server = engine::in_process::SealedVaultWorkerServer::start(
        server_dir.path(),
        vec![signing_key.verifying_key()],
    )
    .await
    .expect("start real sealed-vault Engine HTTP server");

    let live_endpoint = crate::store::Endpoint {
        address: server.address().to_owned(),
        addresses: vec![],
        pin: server.cert_pin(),
        worker_id: api::ids::Digest::from_bytes(server.cert_pin()).to_string(),
    };
    api.calcifer
        .store()
        .put_machine(&crate::store::MachineRow {
            name: "rental-live".into(),
            kind: api::calcifer::MachineKind::Rental,
            trust: crate::store::Trust::Own,
            hub: String::new(),
            rental_id: Some("r-live-1".into()),
            endpoint: Some(live_endpoint),
            key: key_path.clone(),
            state: api::calcifer::MachineState::Ready,
            served: true,
            reason: None,
            tier: None,
        })
        .unwrap();

    // Also register a closed-port unreachable remote machine so fan-out proves it never blocks local lock.
    let closed_addr = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().to_string()
    };
    api.calcifer
        .store()
        .put_machine(&crate::store::MachineRow {
            name: "rental-offline".into(),
            kind: api::calcifer::MachineKind::Rental,
            trust: crate::store::Trust::Own,
            hub: String::new(),
            rental_id: Some("r-offline-1".into()),
            endpoint: Some(crate::store::Endpoint {
                address: closed_addr,
                addresses: vec![],
                pin: [0x99u8; 32],
                worker_id: "offline-worker".into(),
            }),
            key: key_path,
            state: api::calcifer::MachineState::Ready,
            served: true,
            reason: None,
            tier: None,
        })
        .unwrap();

    follow(&api, "rental-live").await;
    // Exercise private_io::existing_run_link -> Link::with_project_scope(Some(scope)) -> auto-unlock!
    let base_link = api.calcifer.link("rental-live").unwrap().expect("live remote link");
    let scoped_link = crate::private_io::existing_run_link(&super::super::Located::named(&vault.id, &vault.root), "rental-live", &base_link)
        .await
        .expect("encrypted project remote link should attach Cozy-Project-Scope");

    let payload = b"CANARY_REMOTE_LOCK_FANOUT_BYTES_4242";
    let digest = api::ids::Digest::from_bytes(Sha256::digest(payload).into());
    // Calling held() through the scoped link triggers auto-unlock of `project:<opaque_id>` on 423!
    assert_eq!(
        scoped_link.held(&digest, payload.len() as u64).await.expect("scoped held should auto-unlock"),
        0
    );

    // Upload an object inside the unlocked scope via Machine client.
    let machine = crate::machine_client::Machine::new(
        server.address(),
        server.cert_pin(),
        crate::machine_client::Auth::Key {
            key: Arc::new(signing_key),
            pin: server.cert_pin(),
            legacy_rental_worker: None,
        },
    )
    .unwrap();
    machine
        .with_project_scope(Some(scope.clone()))
        .put_object(&digest.to_string(), bytes::Bytes::from_static(payload))
        .await
        .expect("put_object in unlocked project scope");
    let there = scope.scope_id_for_worker(&server.spki_id()).unwrap();
    assert!(machine.with_project_scope_id(&there).get_object(&digest.to_string()).await.is_ok(), "it stays open while it's followed");

    // Lock the project locally -> must drop ProjectSecret from RAM AND fan-out lock to `rental-live`!
    let mut lock_ask = VaultAsk {
        action: "lock".into(),
        passphrase: None,
        recovery_secret: None,
        idle_timeout_s: None,
        max_duration_s: None,
    };
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut lock_ask, &mut Progress::quiet()))
        .expect("local lock must succeed even when one remote machine is offline");
    assert_eq!(changed.vault.state, "locked");
    assert!(
        worker_scope_for_project(&vault.root).is_none(),
        "locked project must return None from worker_scope_for_project"
    );

    // Verify `rental-live` actually locked its SPKI-bound `scope_id_W`: a header-only handle
    // gets 423 vault_locked!
    let expected_scope_id = scope
        .scope_id_for_worker(&server.spki_id())
        .expect("derive SPKI-bound scope_id_W for rental-live");
    assert!(expected_scope_id.starts_with("project:"));
    let err = machine
        .with_project_scope_id(&expected_scope_id)
        .get_object(&digest.to_string())
        .await
        .expect_err("remote worker scope must be locked after local cozy project lock");
    match err {
        crate::machine_client::Error::Refused { status: 423, error } => {
            assert_eq!(error.code, "vault_locked");
            assert_eq!(
                error.metadata.as_ref().unwrap()["scope"],
                serde_json::json!(expected_scope_id)
            );
        }
        other => panic!("expected 423 vault_locked after local lock fan-out, got {other:?}"),
    }
}

#[test]
fn remote_scope_round_trip_permissions_and_zero_master_secret() {
    let temp = tempfile::tempdir().unwrap();
    let view = platform::durable::canonical(temp.path()).unwrap().join("view");
    fs::create_dir_all(&view).unwrap();

    let passphrase = "vault-restart-passphrase-98765";
    let created = Keybag::create("proj-remote-rt", SecretString::from(passphrase.to_owned())).unwrap();
    let master_secret_str = created
        .secret
        .with_bytes(|b| String::from_utf8(b.to_vec()).unwrap());
    let master_secret_hex = created.secret.with_bytes(|b| hex::encode(b));
    let recovery_str = created.recovery_secret.expose().to_owned();

    let scope = ProjectWorkerScope::derive(&created.secret).expect("derive worker scope");
    let sync_keys = project_vault::sync::SyncKeys::derive(&created.secret).expect("derive sync keys");

    persist_remote_scope(&view, &created.keybag, &scope, Some(&sync_keys))
        .expect("persist remote-scope.json");

    let path = remote_scope_path(&view);
    assert!(path.is_file(), "remote-scope.json must exist inside <view>/.vault-calcifer");

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let file_mode = fs::symlink_metadata(&path).unwrap().mode() & 0o777;
        assert_eq!(file_mode, 0o600, "remote-scope.json must have 0600 permissions");
        let dir_mode = fs::symlink_metadata(view.join(REMOTE_SCOPE_DIR)).unwrap().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, ".vault-calcifer must have 0700 permissions");
    }

    let raw_json = fs::read_to_string(&path).unwrap();
    assert!(!raw_json.contains(&master_secret_str), "remote-scope.json must NEVER contain master ProjectSecret");
    assert!(!raw_json.contains(&master_secret_hex), "remote-scope.json must NEVER contain hex master ProjectSecret");
    assert!(!raw_json.contains(passphrase), "remote-scope.json must NEVER contain passphrase");
    assert!(!raw_json.contains(&recovery_str), "remote-scope.json must NEVER contain recovery secret");

    // Round-trip adoption yields identical per-worker SPKI-bound scopes and SyncKeys.
    let (loaded_scope, loaded_sync) =
        load_remote_scope(&view, &created.keybag).expect("load_remote_scope must succeed");
    let loaded_sync = loaded_sync.expect("sync keys must round-trip");

    for spki in [[0x11u8; 32], [0xA5u8; 32]] {
        let (orig_id, orig_key) = scope.for_worker(&spki).unwrap();
        let (load_id, load_key) = loaded_scope.for_worker(&spki).unwrap();
        assert_eq!(orig_id, load_id);
        assert_eq!(orig_key.as_bytes(), load_key.as_bytes());
    }

    assert_eq!(sync_keys.vault_id(), loaded_sync.vault_id());
    assert_eq!(
        sync_keys.opaque_blob_id("deadbeef"),
        loaded_sync.opaque_blob_id("deadbeef")
    );
    let sealed = sync_keys
        .seal_envelope(project_vault::sync::EnvelopeKind::Delta, b"hello-restarted-sync")
        .unwrap();
    let opened = loaded_sync.open_envelope(&sealed).unwrap();
    assert_eq!(opened, b"hello-restarted-sync");

    // Wrong keybag (different project or generation) must be rejected fail-closed.
    let other = Keybag::create("proj-other", SecretString::from("other-pass".to_owned())).unwrap();
    assert!(
        load_remote_scope(&view, &other.keybag).is_none(),
        "mismatched keybag must reject remote-scope.json"
    );
    let next_gen = created
        .keybag
        .new_generation(SecretString::from("rotated-pass".to_owned()))
        .unwrap();
    assert!(
        load_remote_scope(&view, &next_gen.keybag).is_none(),
        "rotated keybag generation must reject stale remote-scope.json"
    );

    // Non-owner-only permissions must be rejected fail-closed on Unix.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(
            load_remote_scope(&view, &created.keybag).is_none(),
            "world/group-readable remote-scope.json must be ignored"
        );
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(load_remote_scope(&view, &created.keybag).is_some());
    }

    // Cleanup on lock removes the file cleanly.
    remove_remote_scope(&view);
    assert!(!path.exists(), "remove_remote_scope must delete remote-scope.json");
    assert!(load_remote_scope(&view, &created.keybag).is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adopted_session_rehydrates_remote_scope_sync_and_revokes_remote_on_lock() {
    use api::machine::capability::MlDsa65Keypair;
    use sha2::{Digest as _, Sha256};

    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "adopted-remote-scope", "secret-pass-adopted-1");

    let scope_file = remote_scope_path(&vault.mount.view);
    assert!(scope_file.is_file(), "unlocked vault must persist remote-scope.json inside view");

    // Boot a real sealed-vault Engine HTTP server and register it as `rental-adopted`.
    let key_path = temp.path().join("adopted-remote-key.pem");
    let signing_key = MlDsa65Keypair::from_seed(&[0x77u8; 32]).unwrap();
    crate::machines::write_key(&key_path, &signing_key).unwrap();

    let server_dir = tempfile::tempdir().unwrap();
    let server = engine::in_process::SealedVaultWorkerServer::start(
        server_dir.path(),
        vec![signing_key.verifying_key()],
    )
    .await
    .expect("start real sealed-vault Engine HTTP server");

    api.calcifer
        .store()
        .put_machine(&crate::store::MachineRow {
            name: "rental-adopted".into(),
            kind: api::calcifer::MachineKind::Rental,
            trust: crate::store::Trust::Own,
            hub: String::new(),
            rental_id: Some("r-adopted-1".into()),
            endpoint: Some(crate::store::Endpoint {
                address: server.address().to_owned(),
                addresses: vec![],
                pin: server.cert_pin(),
                worker_id: api::ids::Digest::from_bytes(server.cert_pin()).to_string(),
            }),
            key: key_path,
            state: api::calcifer::MachineState::Ready,
            served: true,
            reason: None,
            tier: None,
        })
        .unwrap();

    let orig_scope = worker_scope_for_project(&vault.root).expect("initial worker scope");
    let orig_sync = sync_context(&vault.root).expect("initial sync context");
    let expected_scope_id = orig_scope
        .scope_id_for_worker(&server.spki_id())
        .expect("derive SPKI-bound scope_id_W");
    let base_link = api.calcifer.link("rental-adopted").unwrap().expect("live remote link");
    follow(&api, "rental-adopted").await;

    // 1. Simulate an older adopted mount without remote-scope.json -> accurate error messages.
    {
        let session = held(&vault.root).unwrap();
        let mut session = session.lock().unwrap();
        session.secret = None;
        session.worker_scope = None;
        session.sync_keys = None;
    }
    assert!(worker_scope_for_project(&vault.root).is_none());
    let remote_err = crate::private_io::existing_run_link(&super::super::Located::named(&vault.id, &vault.root), "rental-adopted", &base_link)
        .await
        .err()
        .expect("older adopted mount without remote-scope.json must require reauth");
    assert_eq!(remote_err.code, "vault_reauth_required");
    assert!(
        remote_err.message.contains("remote encrypted execution"),
        "unexpected remote reauth message: {}",
        remote_err.message
    );
    let sync_err = sync_context(&vault.root)
        .err()
        .expect("older adopted mount without sync keys must require reauth");
    assert_eq!(sync_err.code, "vault_reauth_required");
    assert!(
        sync_err.message.contains("encrypted vault sync"),
        "unexpected sync reauth message: {}",
        sync_err.message
    );

    // 2. Simulate Calcifer restart adoption reading `<view>/.vault-calcifer/remote-scope.json`
    //    while keeping master `ProjectSecret` strictly RAM-only (`secret: None`).
    {
        let session = held(&vault.root).unwrap();
        let mut session = session.lock().unwrap();
        let (rehydrated_scope, rehydrated_sync) =
            load_remote_scope(session.mount.view(), &session.keybag)
                .expect("adoption must rehydrate remote-scope.json");
        session.secret = None;
        session.worker_scope = Some(rehydrated_scope);
        session.sync_keys = rehydrated_sync;
    }

    // Adopted session preserves remote worker scope and sync keys without ProjectSecret.
    let adopted_scope = worker_scope_for_project(&vault.root)
        .expect("adopted session must provide ProjectWorkerScope");
    assert_eq!(
        adopted_scope.scope_id_for_worker(&server.spki_id()).as_deref(),
        Some(expected_scope_id.as_str())
    );
    let adopted_sync = sync_context(&vault.root).expect("adopted session must provide SyncContext");
    assert_eq!(adopted_sync.keys.vault_id(), orig_sync.keys.vault_id());
    let sealed = orig_sync
        .keys
        .seal_envelope(project_vault::sync::EnvelopeKind::Delta, b"adopted-sync-payload")
        .unwrap();
    assert_eq!(adopted_sync.keys.open_envelope(&sealed).unwrap(), b"adopted-sync-payload");

    // Master ProjectSecret remains absent: key/storage mutations still require reauth.
    for action in ["passphrase", "recovery", "decrypt", "rotate"] {
        let mut ask = VaultAsk {
            action: action.into(),
            passphrase: Some("new-passphrase-123".into()),
            recovery_secret: None,
            idle_timeout_s: None,
            max_duration_s: None,
        };
        let err = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet()))
            .err()
            .unwrap_or_else(|| panic!("{action} must still require reauth on adopted session"));
        assert_eq!(err.code, "vault_reauth_required");
    }

    // Remote encrypted GPU link works immediately after restart without re-unlocking.
    let scoped_link = crate::private_io::existing_run_link(&super::super::Located::named(&vault.id, &vault.root), "rental-adopted", &base_link)
        .await
        .expect("adopted encrypted project must build scoped remote link without re-unlocking");
    let payload = b"CANARY_ADOPTED_REMOTE_SCOPE_BYTES_9001";
    let digest = api::ids::Digest::from_bytes(Sha256::digest(payload).into());
    assert_eq!(
        scoped_link.held(&digest, payload.len() as u64).await.expect("adopted scoped held should auto-unlock"),
        0
    );

    let machine = crate::machine_client::Machine::new(
        server.address(),
        server.cert_pin(),
        crate::machine_client::Auth::Key {
            key: Arc::new(signing_key),
            pin: server.cert_pin(),
            legacy_rental_worker: None,
        },
    )
    .unwrap();
    machine
        .with_project_scope(Some(adopted_scope))
        .put_object(&digest.to_string(), bytes::Bytes::from_static(payload))
        .await
        .expect("put_object in adopted unlocked project scope");
    assert!(machine.with_project_scope_id(&expected_scope_id).get_object(&digest.to_string()).await.is_ok());

    // 3. Locking the adopted vault deletes `<view>/.vault-calcifer/remote-scope.json` before unmount
    //    AND still sends `POST /v1/vault-scopes/{scope}/lock` to the remote worker!
    let mut lock_ask = VaultAsk {
        action: "lock".into(),
        passphrase: None,
        recovery_secret: None,
        idle_timeout_s: None,
        max_duration_s: None,
    };
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut lock_ask, &mut Progress::quiet()))
        .expect("lock on adopted session must succeed");
    assert_eq!(changed.vault.state, "locked");
    assert!(
        !scope_file.exists(),
        "locking adopted vault must delete <view>/.vault-calcifer/remote-scope.json before unmount"
    );
    assert!(worker_scope_for_project(&vault.root).is_none());

    let err = machine
        .with_project_scope_id(&expected_scope_id)
        .get_object(&digest.to_string())
        .await
        .expect_err("remote worker scope must be locked after locking an adopted vault");
    match err {
        crate::machine_client::Error::Refused { status: 423, error } => {
            assert_eq!(error.code, "vault_locked");
            assert_eq!(
                error.metadata.as_ref().unwrap()["scope"],
                serde_json::json!(expected_scope_id)
            );
        }
        other => panic!("expected 423 vault_locked after adopted vault lock fan-out, got {other:?}"),
    }
}

/// A project whose folder moves while it's unlocked is locking until its view there has ended, then locked where the folder is, by
/// whatever name it's asked for. Nothing opens it in between, or gives it another identity.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_moved_while_it_s_unlocked_locks_where_it_is_now() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for (above, linked, asked) in [(true, true, "its id"), (true, true, "its old path"), (true, true, "its new path"), (false, true, "its new path"), (true, false, "its new path"), (false, false, "its id")] {
        let temp = tempfile::tempdir().unwrap();
        let base = platform::durable::canonical(temp.path()).unwrap();
        let was = base.join("was");
        fs::create_dir(&was).unwrap();
        let api = make_api(&base);
        let vault = open_test_vault(&api, &was, "film", "one");
        let (from, to, now) = if above { (was, base.join("now"), base.join("now/film")) } else { (was.join("film"), base.join("now"), base.join("now")) };
        fs::rename(&from, &to).unwrap();
        if linked { std::os::unix::fs::symlink(&to, &from).unwrap(); }
        let what = format!("{asked}, a folder above: {above}, a link left: {linked}");

        let change = operating(&vault.root);
        let store = api.calcifer.store();
        assert_eq!(status(&vault.root).state, "locking", "{what}");
        assert!(api.projects.open(&api, &vault.root).is_err(), "{what}");
        assert_eq!(store.known_project(&vault.id).unwrap().unwrap().path, vault.root, "{what}");
        drop(change);

        let named = match asked { "its id" => vault.id.clone(), "its old path" => vault.root.display().to_string(), _ => now.display().to_string() };
        match location(&api, &named) {
            Ok(at) => assert_eq!((status(&at).state.as_str(), at), ("locked", now.clone()), "{what}"),
            Err(why) => assert_eq!((linked, asked, why.code.as_str()), (false, "its id", "project_unknown"), "{what}"),
        }
        assert!(held(&vault.root).is_none(), "{what}");
        if linked { assert_eq!(store.known_projects().unwrap().iter().map(|known| known.path.clone()).collect::<Vec<_>>(), [now.clone()], "{what}"); }
        let database = vault.mount.view.join(db::DB);
        assert_eq!(db::identity(&db::open(&database).unwrap()).unwrap().0, vault.id, "{what}");
    }
}

/// A copy of an unlocked project's folder is locked, and leaves the project it was copied from open: their id names that one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_of_an_unlocked_project_leaves_it_open() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    let copy = vault.root.with_file_name("film copy");
    fs::create_dir_all(copy.join(BACKING)).unwrap();
    fs::copy(vault.root.join(KEYBAG_FILE), copy.join(KEYBAG_FILE)).unwrap();
    let store = api.calcifer.store();
    store.project_opened("copy", "film copy", &copy, Some(super::super::now_ms() + 1000), None).unwrap();
    store.project_locked("copy", &copy).unwrap();
    let at = location(&api, copy.to_str().unwrap()).unwrap();
    assert_eq!((status(&at).state.as_str(), at), ("locked", copy));
    assert_eq!(status(&location(&api, &vault.id).unwrap()).state, "unlocked");
}

/// cl-1529: the machine's journal doesn't say where an encrypted project is, so it asks, as it starts, whether a folder still holds it. A
/// locked one's says so in its keybag; one whose keybag can't be read may be it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_encrypted_project_is_nowhere_once_no_folder_holds_it() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    let store = api.calcifer.store();
    let nowhere = || super::super::nowhere(store, &vault.id);
    assert!(!nowhere());
    let locked = vault.root.with_file_name("locked film");
    fs::create_dir_all(locked.join(BACKING)).unwrap();
    fs::copy(vault.root.join(KEYBAG_FILE), locked.join(KEYBAG_FILE)).unwrap();
    store.project_locked(&vault.id, &locked).unwrap();
    assert!(store.known_project(&vault.id).unwrap().is_none() && !nowhere());
    fs::write(locked.join(KEYBAG_FILE), "torn").unwrap();
    assert!(!nowhere());
    fs::remove_dir_all(&locked).unwrap();
    assert!(nowhere());
}

/// Locked, a project is listed by its folder under a stand-in id (`Store::project_locked`). Unlocked, it's still called what it was, with
/// nothing written to its document, and another that has its name is still `film_2`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unlocked_project_keeps_its_name() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let relocked = |vault: &TestVault| {
        let at = vault.mount.view.join(db::DB);
        let heads = || db::document(&db::open(&at).unwrap(), &at).unwrap().heads();
        let before = heads();
        api.calcifer.store().project_locked(&vault.id, &vault.root).unwrap();
        let name = super::super::identify(&api, &vault.mount.view).unwrap().name;
        assert_eq!(heads(), before, "{name}");
        name
    };
    let film = open_test_vault(&api, temp.path(), "film", "one");
    assert_eq!(relocked(&film), "film");
    let elsewhere = temp.path().join("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    let other = open_test_vault(&api, &elsewhere, "film", "two");
    assert_eq!(relocked(&other), "film_2");
}

/// The folder a project was unlocked in, moved, isn't there though another took its place, another project's or a copy of its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_whose_place_another_folder_took_locks() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    let now = vault.root.with_file_name("now");
    fs::rename(&vault.root, &now).unwrap();
    fs::create_dir_all(vault.root.join(BACKING)).unwrap();
    fs::copy(now.join(KEYBAG_FILE), vault.root.join(KEYBAG_FILE)).unwrap();
    assert_eq!(status(&vault.root).state, "locking");
    assert_eq!(status(&location(&api, now.to_str().unwrap()).unwrap()).state, "locked");
    assert!(held(&vault.root).is_none());
}

/// Where an encrypted project is readable is in no project's folder, is its user's alone, and says nothing of the project.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_is_readable_only_outside_its_folder() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "a-secret-film", "one");
    let runtime = held(&vault.root).unwrap().lock().unwrap().runtime.clone();
    let held_in = |at: &FsPath| fs::read_dir(at).unwrap().flatten().map(|entry| entry.file_name()).collect::<BTreeSet<_>>();
    assert_eq!(held_in(&vault.root), [BACKING, KEYBAG_FILE, RUNTIME_DIR].map(Into::into).into());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |at: &FsPath| fs::metadata(at).unwrap().permissions().mode() & 0o777;
        // Of what is there while it's open, one file says where the view is, and no more.
        assert_eq!(held_in(&runtime), [AT.into()].into());
        let outside = outside(&runtime).unwrap();
        assert_eq!(fs::read_to_string(runtime.join(AT)).unwrap(), format!("{outside:?}"));
        assert_eq!(outside.parent().unwrap(), api.machines.hubs.home().vault_views().unwrap());
        assert!(!outside.starts_with(&vault.root) && !outside.to_str().unwrap().contains("film"));
        assert_eq!((mode(&outside), mode(outside.parent().unwrap())), (0o700, 0o700));
        // Locked, that folder is closed and stays there, so a program that saves to the view can't make its path again.
        let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut Progress::quiet())).unwrap();
        assert_eq!((mode(&outside), runtime.exists()), (0, false));
        assert!(platform::process::effective_uid() == 0 || fs::create_dir_all(outside.join("view/clips")).is_err());
    }
}

/// A lock that waits says who has a file of the project open, also where a link leads to Cozy's runtime folder: `/proc` names a file without
/// the link.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn who_has_a_file_open_is_known_behind_a_link() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let (base, link) = (temp.path().join("base"), temp.path().join("link"));
    fs::create_dir(&base).unwrap();
    std::os::unix::fs::symlink(&base, &link).unwrap();
    let api = make_api(&link);
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    let view = view_path(&project_runtime(&api, &vault.root).unwrap()).unwrap();
    fs::create_dir(&view).unwrap();
    assert!(!own_files(&view));
    let _open = fs::File::create(view.join("clip.mp4")).unwrap();
    assert!(own_files(&view));
    assert!(using(&view).contains(&format!("({})", std::process::id())), "{}", using(&view));
}

/// Once a project's view is closed, or its Calcifer has gone, a path in it is a locked project's to all that asks by a path, whatever
/// is there. Which project's can't be told.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_path_in_a_view_that_isn_t_open_is_a_locked_projects() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    let view = vault.mount.view.clone();
    fs::create_dir_all(view.join("clips")).unwrap();
    fs::write(view.join("clips/shot.mp4"), b"a shot").unwrap();
    let inside = [view.clone(), view.join("clips"), view.join("clips/shot.mp4"), view.join("clips/made later.mp4"), view.join(super::super::folder::RUNS)];
    let code = |answer: Result<(), Error>| answer.err().map(|why| why.code.clone());
    for path in &inside {
        assert!(encrypted_within(path) && !ordinary_storage(path) && !hidden(path) && readable_token(path).is_some(), "{}", path.display());
        assert_eq!(resolve_path(path).unwrap(), *path);
        // A project is asked for by a folder.
        if path.is_dir() { for asked in [location(&api, path.to_str().unwrap()), super::super::named(&api, path.to_str().unwrap())] { assert_eq!(asked.unwrap(), vault.root, "{}", path.display()); } }
        assert_eq!(super::super::source_project(path).unwrap(), Some(vault.root.clone()), "{}", path.display());
    }
    SESSIONS.lock().unwrap().remove(&vault.root);
    forget_views(&vault.root);
    for path in &inside {
        let what = path.display();
        assert!(encrypted(path) && encrypted_within(path) && !ordinary_storage(path) && hidden(path) && readable_token(path).is_none(), "{what}");
        let locked = [require_path(path), resolve_path(path).map(drop), seal_payload(path, "test", b"kept").map(drop), crate::private_io::of_path(path).map(drop),
            crate::private_io::of_output(&super::super::landing(path)).map(drop)];
        for (at, answer) in locked.into_iter().enumerate() { assert_eq!(code(answer).as_deref(), Some("project_locked"), "{at}: {what}"); }
        assert!(crate::private_io::scope_for_project(&super::super::Located::named(&vault.id, path)).is_err(), "{what}");
        let asked = path.to_str().unwrap();
        for (at, answer) in [location(&api, asked), super::super::named(&api, asked)].into_iter().enumerate() {
            assert_eq!(code(answer.map(drop)).as_deref(), Some("project_gone"), "{at}: {what}");
        }
    }
    // With the project's own database in it, it isn't taken for a copy of it.
    assert_eq!(code(super::super::identify(&api, &view).map(drop)).as_deref(), Some("project_gone"));
    assert_eq!(db::identity(&db::open(&view.join(db::DB)).unwrap()).unwrap().0, vault.id);
}

/// As Calcifer starts, the folder of a view that has ended is closed. It goes once the computer has restarted, unless a file is in it. One
/// that's still mounted is left alone.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_folder_of_an_ended_view_stays_closed_until_the_computer_restarts() {
    use std::os::unix::fs::PermissionsExt as _;
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let home = api.machines.hubs.home();
    let views = home.vault_views().unwrap();
    let [ended, mounted] = ["ended", "mounted"].map(|name| views.join(format!("{}-{name}", this_boot())));
    let [before, written] = ["before", "written"].map(|name| views.join(name));
    for outside in [&ended, &mounted, &before, &written] { fs::create_dir_all(outside.join("view")).unwrap(); }
    fs::write(written.join("view/clip.mp4"), b"a clip").unwrap();
    ON_TABLE.lock().unwrap().insert(mounted.join("view"));
    let closed = |at: &FsPath| fs::metadata(at).unwrap().permissions().mode() & 0o777 == 0;
    for _ in 0..2 {
        sweep_views(home);
        assert!(closed(&ended) && !closed(&mounted) && !before.exists());
        assert_eq!(fs::read(written.join("view/clip.mp4")).unwrap(), b"a clip");
    }
    ON_TABLE.lock().unwrap().remove(&mounted.join("view"));
    remove_outsides(&views);
}

/// A newer cozy is tried on a copy of the store: once a project is locked, that copy is gone, and it's tried on another.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_ends_the_trial_of_a_newer_cozy() {
    use std::os::unix::fs::PermissionsExt as _;
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "tried", "secret-pass-tried");
    clocks_off(&vault.root);
    let home = api.machines.home.clone();
    let program = temp.path().join("newer cozy");
    fs::write(&program, "#!/bin/sh\ntouch \"$4/runs\"\nexec sleep 600\n").unwrap();
    fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
    let copies = || fs::read_dir(home.root()).unwrap().map(|file| file.unwrap().path()).filter(|path| path.join("runs").exists()).count();
    let trial = { let (api, home) = (api.clone(), home.clone()); std::thread::spawn(move || crate::cozy::try_out(api.calcifer.store(), &home, &program).unwrap()) };
    for _ in 0..1500 {
        if copies() > 0 { break; }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(copies(), 1);
    assert_eq!(operated(&api, &vault, "lock", None).unwrap().vault.state, "locked");
    assert_eq!(copies(), 0, "its copy outlived the lock");
    assert_eq!(trial.join().unwrap(), None);
}
