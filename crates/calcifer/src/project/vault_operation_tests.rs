//! These checks run on cloud runners; they never inspect a user's project or credentials.
use super::*;

fn ask(secret: &str) -> VaultAsk {
    VaultAsk { action: "encrypt".into(), passphrase: Some(secret.into()), recovery_secret: None,
        idle_timeout_s: Some(900), max_duration_s: None }
}

#[test]
fn retry_binding_excludes_credentials_but_binds_project_and_options() {
    assert_eq!(binding("/project", &ask("one")), binding("/project", &ask("another")));
    assert_ne!(binding("/project", &ask("one")), binding("/different", &ask("one")));
    let mut other = ask("one");
    other.idle_timeout_s = Some(0);
    assert_ne!(binding("/project", &ask("one")), binding("/project", &other));
}

#[test]
fn a_locked_project_s_result_says_nothing_of_its_files() {
    let root = PathBuf::from(format!("/tmp/vault-op-locked-test-{}", std::process::id()));
    let (events, _) = watch::channel(VaultEvent::Accepted { action: "encrypt".into() });
    let token = Arc::new(AtomicBool::new(true));
    let operation = Arc::new(Operation { named: "/project".into(), action: "encrypt".into(), root: Mutex::new(Some(root.clone())), binding: String::new(), events,
        finished: Mutex::new(None), readable: Mutex::new(Some(token.clone())), available: AtomicBool::new(true), locked: AtomicBool::new(false) });
    let mut event = VaultEvent::Completed { changed: VaultChanged {
        vault: api::calcifer::project::VaultStatus { encrypted: true, state: "unlocked".into(), path: "/project".into(),
            view: Some("/readable".into()), expires_at_ms: None, idle_timeout_s: 900, next: vec![], holding: String::new(), held_by: String::new(), kept: vec![], joined: vec![] },
        recovery_secret: Some("synthetic recovery".into()), ended: vec![], skipped_files: vec!["private-file.mp4".into()], unsaved: vec![], deferred: vec![], owed: None, unfinished: None, stale_copies: vec![],
    }};
    let only_its_secret = |event: &VaultEvent| {
        let said = serde_json::to_string(event).unwrap();
        matches!(event, VaultEvent::Completed { changed } if changed.recovery_secret.as_deref() == Some("synthetic recovery") && changed.vault.state == "locked")
            && !said.contains("/readable") && !said.contains("private-file.mp4")
    };
    token.store(false, Ordering::Release);
    let mut locked = event.clone();
    sanitize(&mut locked, &operation);
    assert!(only_its_secret(&locked), "nothing else has the new recovery secret");
    let mut other = event.clone();
    if let VaultEvent::Completed { changed } = &mut other { changed.recovery_secret = None; }
    sanitize(&mut other, &operation);
    assert!(matches!(other, VaultEvent::Failed { error } if error.code == "project_locked"));

    // Locked before anyone read it, too.
    let kept = format!("p3_done_encrypt_{}", std::process::id());
    operation.events.send_replace(event.clone());
    OPERATIONS.lock().unwrap().insert(kept.clone(), operation.clone());
    revoke(&root);
    OPERATIONS.lock().unwrap().remove(&kept);
    assert!(operation.available.load(Ordering::Acquire) && only_its_secret(&operation.events.borrow()));

    // A reader that already cloned a reply must also honor acknowledgment/expiry,
    // even while the project remains unlocked and its mount token stays valid.
    token.store(true, Ordering::Release);
    operation.events.send_replace(event.clone());
    retire(&operation);
    sanitize(&mut event, &operation);
    assert!(matches!(event, VaultEvent::Failed { error } if error.code == "vault_operation_result_expired"));
    assert!(matches!(&*operation.events.borrow(), VaultEvent::Failed { error } if error.code == "vault_operation_result_expired"));
}

#[test]
fn a_busy_transition_keeps_its_error_code_without_private_details() {
    let (events, _) = watch::channel(VaultEvent::Accepted { action: "decrypt".into() });
    let operation = Operation { named: "/project".into(), action: "decrypt".into(), root: Mutex::new(None), binding: String::new(), events,
        finished: Mutex::new(None), readable: Mutex::new(None), available: AtomicBool::new(true), locked: AtomicBool::new(true) };
    let mut error = Error::new(Kind::Conflict, "project_busy", "private-file.mp4 is held open");
    error.remedy = Some("close private-file.mp4".into());
    error.metadata = Some(serde_json::json!({"file":"private-file.mp4"}));
    let mut event = VaultEvent::Failed { error };
    sanitize(&mut event, &operation);
    assert!(!serde_json::to_string(&event).unwrap().contains("private-file.mp4"));
    assert!(matches!(event, VaultEvent::Failed { error } if error.kind == Kind::Conflict && error.code == "project_busy"));
}

#[test]
fn revoke_does_not_poison_queued_unlock_error() {
    let root = PathBuf::from(format!("/tmp/vault-op-revoke-test-{}", std::process::id()));
    let queued_unlock_id = format!("p3_queued_unlock_{}", std::process::id());
    let done_unlock_id = format!("p3_done_unlock_{}", std::process::id());
    let queued_decrypt_id = format!("p3_queued_decrypt_{}", std::process::id());

    let make_op = |action: &str, initial: VaultEvent| {
        let (events, _) = watch::channel(initial);
        Arc::new(Operation {
            named: root.to_string_lossy().into_owned(),
            action: action.into(),
            root: Mutex::new(Some(root.clone())),
            binding: String::new(),
            events,
            finished: Mutex::new(None),
            readable: Mutex::new(None),
            available: AtomicBool::new(true),
            locked: AtomicBool::new(false),
        })
    };

    let queued_unlock = make_op("unlock", VaultEvent::Accepted { action: "unlock".into() });
    let done_unlock = make_op("unlock", VaultEvent::Completed {
        changed: VaultChanged {
            vault: api::calcifer::project::VaultStatus {
                encrypted: true, state: "unlocked".into(), path: root.clone(),
                view: Some("/readable".into()), expires_at_ms: None, idle_timeout_s: 900,
                next: vec![], holding: String::new(), held_by: String::new(), kept: vec![], joined: vec![],
            },
            recovery_secret: None, ended: vec![], skipped_files: vec![], unsaved: vec![],
            deferred: vec![], owed: None, unfinished: None, stale_copies: vec![],
        },
    });
    let queued_decrypt = make_op("decrypt", VaultEvent::Accepted { action: "decrypt".into() });

    {
        let mut ops = OPERATIONS.lock().unwrap();
        ops.insert(queued_unlock_id.clone(), queued_unlock.clone());
        ops.insert(done_unlock_id.clone(), done_unlock.clone());
        ops.insert(queued_decrypt_id.clone(), queued_decrypt.clone());
    }

    revoke(&root);

    // Cleanup global registry before asserting so panics don't leak entries.
    {
        let mut ops = OPERATIONS.lock().unwrap();
        ops.remove(&queued_unlock_id);
        ops.remove(&done_unlock_id);
        ops.remove(&queued_decrypt_id);
    }

    // Queued non-terminal unlock must NOT be marked locked or retired, so its real credential error survives sanitize().
    assert!(!queued_unlock.locked.load(Ordering::Acquire), "queued unlock must not have locked=true after revoke");
    assert!(queued_unlock.available.load(Ordering::Acquire), "queued unlock must stay available after revoke");
    let mut unlock_err = VaultEvent::Failed {
        error: Error::new(Kind::Credential, "vault_unlock_failed", "wrong passphrase").next("try again"),
    };
    sanitize(&mut unlock_err, &queued_unlock);
    match unlock_err {
        VaultEvent::Failed { error } => {
            assert_eq!(error.kind, Kind::Credential);
            assert_eq!(error.code, "vault_unlock_failed");
            assert_eq!(error.message, "wrong passphrase");
            assert_eq!(error.next, vec!["try again".to_owned()]);
        }
        _ => panic!("expected Failed event after sanitize"),
    }

    // Completed unlock result must still be retired when the vault locks.
    assert!(!done_unlock.available.load(Ordering::Acquire), "completed unlock must be retired on revoke");
    assert!(matches!(
        &*done_unlock.events.borrow(),
        VaultEvent::Failed { error } if error.code == "vault_operation_result_expired"
    ));

    // Queued non-terminal non-unlock operations (e.g. decrypt) still get locked=true for error redaction.
    assert!(queued_decrypt.locked.load(Ordering::Acquire), "queued decrypt must still be marked locked on revoke");
}

/// A new recovery secret is answered, though what comes after it can't be saved.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_recovery_secret_is_answered_whatever_fails_after_it() {
    use crate::project::vault::{locking_tests, operate, view};
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let home = tempfile::tempdir().unwrap();
    let api = locking_tests::make_api(home.path());
    let vault = locking_tests::open_test_vault(&api, home.path(), "film", "one");
    rusqlite::Connection::open(view(&vault.root).unwrap().join(crate::project::db::DB)).unwrap()
        .execute_batch("CREATE TRIGGER full BEFORE UPDATE ON project_vault_operations BEGIN SELECT RAISE(ABORT, 'no room'); END").unwrap();
    let (events, _) = watch::channel(VaultEvent::Accepted { action: "recovery".into() });
    let mut progress = Progress::with_operation(events, "p3_a_new_recovery_secret".into(), "binding".into());
    let mut ask = VaultAsk { action: "recovery".into(), passphrase: None, ..ask("") };
    let changed = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut ask, &mut progress)).unwrap();
    assert!(changed.unfinished.is_some());
    let keybag = project_vault::Keybag::load(&vault.root.join(project_vault::KEYBAG_FILE)).unwrap();
    assert!(keybag.unlock(project_vault::Credential::Recovery(changed.recovery_secret.unwrap().into())).is_ok());
}

/// A lock of the project in `vault` that waits: a reader keeps the project open once the run the lock ended has settled. `free` lets the
/// reader go.
struct WaitingLock { answer: tokio::task::JoinHandle<VaultEvent>, number: u64, free: tokio::sync::oneshot::Sender<()>, reader: tokio::task::JoinHandle<()> }

async fn waiting_lock(api: &Arc<Api>, vault: &crate::project::vault::locking_tests::TestVault) -> WaitingLock {
    use crate::{project::vault::{ScrubAsk, locking_tests, read_gate, status_of}, store::RunJournal as _};
    locking_tests::clocks_off(&vault.root);
    let (run, number, driving) = locking_tests::insert_active_here_run(api, vault);
    let (root, (reads, reading), (free, over)) = (vault.root.clone(), tokio::sync::oneshot::channel(), tokio::sync::oneshot::channel::<()>());
    let reader = tokio::spawn(async move {
        let _read = read_gate(&root).await.unwrap();
        reads.send(()).unwrap();
        over.await.unwrap();
    });
    reading.await.unwrap();
    let owner = crate::project::RunOwner::of(&api.projects.open(api, &vault.root).unwrap(), &api.calcifer);
    let driver = tokio::spawn(async move {
        let _driving = driving;
        while !owner.store().unwrap().run(run.as_str()).unwrap().unwrap().cancel_requested { tokio::time::sleep(Duration::from_millis(15)).await; }
        owner.store().unwrap().settle(run.as_str(), &api::machine::Outcome { status: "canceled".into(), ..Default::default() }, 1).unwrap();
    });
    let (events, _) = watch::channel(VaultEvent::Accepted { action: "lock".into() });
    let operation = Operation { named: vault.root.to_string_lossy().into_owned(), action: "lock".into(), root: Mutex::new(None), binding: String::new(), events,
        finished: Mutex::new(None), readable: Mutex::new(None), available: AtomicBool::new(true), locked: AtomicBool::new(false) };
    let answer = { let api = api.clone(); tokio::task::spawn_blocking(move || {
        let mut event = match perform(&api, "p3_a_lock_answered_when_locked", &operation, ScrubAsk(VaultAsk { action: "lock".into(), passphrase: None, ..ask("") })) {
            Ok(changed) => VaultEvent::Completed { changed },
            Err(error) => VaultEvent::Failed { error },
        };
        // As a project's lock tells the operations on it.
        operation.locked.store(true, Ordering::Release);
        sanitize(&mut event, &operation);
        event
    }) };
    driver.await.unwrap();
    while !answer.is_finished() && status_of(&vault.root).holding != "runs" { tokio::time::sleep(Duration::from_millis(20)).await; }
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!answer.is_finished());
    WaitingLock { answer, number, free, reader }
}

/// A lock whose runs take longer to settle than it waits for them is answered all the same only once the project is locked.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lock_is_answered_once_the_project_is_locked() {
    use crate::project::vault::locking_tests;
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let home = tempfile::tempdir().unwrap();
    let api = locking_tests::make_api(home.path());
    let vault = locking_tests::open_test_vault(&api, home.path(), "film", "one");
    let lock = waiting_lock(&api, &vault).await;
    lock.free.send(()).unwrap();
    lock.reader.await.unwrap();
    { let (api, root) = (api.clone(), vault.root.clone()); tokio::task::spawn_blocking(move || locking_tests::lapse(&api, &root)).await.unwrap(); }
    let VaultEvent::Completed { changed } = lock.answer.await.unwrap() else { panic!("the lock failed") };
    assert_eq!((changed.vault.state.as_str(), changed.ended), ("locked", vec![lock.number]));
}

/// One whose last storage change left an unencrypted copy in its folder waits all the same, and then says what's left.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lock_with_a_storage_change_unfinished_waits_and_says_what_is_left() {
    use crate::project::vault::{locking_tests, status_of};
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let home = tempfile::tempdir().unwrap();
    let api = locking_tests::make_api(home.path());
    let vault = locking_tests::open_test_vault(&api, home.path(), "film", "one");
    let left = locking_tests::change_left(&vault.root, None);
    let lock = waiting_lock(&api, &vault).await;
    assert_eq!(status_of(&vault.root).state, "locking");
    lock.free.send(()).unwrap();
    lock.reader.await.unwrap();
    { let (api, root) = (api.clone(), vault.root.clone()); tokio::task::spawn_blocking(move || locking_tests::lapse(&api, &root)).await.unwrap(); }
    let VaultEvent::Failed { error } = lock.answer.await.unwrap() else { panic!("the lock says it's locked") };
    assert!(error.code == "project_storage_pending" && error.message.contains(left.to_str().unwrap()), "{error:?}");
}

/// A lock that waits as the project is unlocked again doesn't answer that it's locked.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lock_undone_as_it_waits_says_the_project_is_not_locked() {
    use crate::project::vault::{locking_tests, operate, status_of};
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let home = tempfile::tempdir().unwrap();
    let api = locking_tests::make_api(home.path());
    let vault = locking_tests::open_test_vault(&api, home.path(), "film", "one");
    let lock = waiting_lock(&api, &vault).await;
    lock.free.send(()).unwrap();
    lock.reader.await.unwrap();
    let mut again = VaultAsk { action: "unlock".into(), passphrase: Some("one".into()), ..ask("") };
    let unlocked = tokio::task::block_in_place(|| operate(&api, &vault.root, &mut again, &mut Progress::quiet())).unwrap();
    assert_eq!(unlocked.vault.state, "unlocked");
    let VaultEvent::Failed { error } = lock.answer.await.unwrap() else { panic!("the lock says it's locked") };
    assert_eq!((error.code.as_str(), status_of(&vault.root).state.as_str()), ("project_unlocked", "unlocked"));
    assert!(error.message.contains("unlocked again"), "{}", error.message);
}

/// A reply goes once it was kept as long as it may be by either clock: one that stops while the computer sleeps, or one set back,
/// keeps it no longer. The vault clock lets go of it, though no one asks for one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reply_goes_in_time_though_a_clock_stopped_or_was_set_back() {
    let home = tempfile::tempdir().unwrap();
    let _api = crate::project::vault::locking_tests::make_api(home.path());
    let kept = Duration::from_secs(RESULT_LIFETIME_SECONDS.load(Ordering::Relaxed) + 1);
    for (case, ready) in [("asleep", (Instant::now(), SystemTime::now() - kept)), ("set back", (Instant::now() - kept, SystemTime::now() + kept))] {
        let id = format!("p3_ready_{case}_{}", std::process::id());
        let (events, mut said) = watch::channel(VaultEvent::Failed { error: Error::new(Kind::Conflict, "project_busy", "a request is still running") });
        let operation = Arc::new(Operation { named: "/project".into(), action: "encrypt".into(), root: Mutex::new(None), binding: String::new(), events,
            finished: Mutex::new(Some((Instant::now(), SystemTime::now()))), readable: Mutex::new(None), available: AtomicBool::new(true), locked: AtomicBool::new(false) });
        OPERATIONS.lock().unwrap().insert(id.clone(), operation.clone());
        assert!(expire().is_some_and(|next| next <= SystemTime::now() + kept), "{case}");
        assert!(OPERATIONS.lock().unwrap().contains_key(&id), "{case}");

        *operation.finished.lock().unwrap() = Some(ready);
        crate::project::vault::wake_clock();
        tokio::time::timeout(Duration::from_secs(10), said.changed()).await.expect(case).unwrap();
        assert!(matches!(&*said.borrow(), VaultEvent::Failed { error } if error.code == "vault_operation_result_expired"), "{case}");
        assert!(!OPERATIONS.lock().unwrap().contains_key(&id), "{case}");
    }
}

/// An answer no one acknowledges goes when its time is up, though nothing else happens in Cozy until then. In a process of its own, as
/// answers are kept for a second there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_answer_goes_in_time_though_nothing_else_happens() {
    if std::env::var_os("COZY_QUIET_FIXTURE").is_none() {
        let name = "project::vault_operation::tests::an_answer_goes_in_time_though_nothing_else_happens";
        let ran = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"])
            .env("COZY_QUIET_FIXTURE", "1").output().unwrap();
        return assert!(ran.status.success(), "{}{}", String::from_utf8_lossy(&ran.stdout), String::from_utf8_lossy(&ran.stderr));
    }
    RESULT_LIFETIME_SECONDS.store(1, Ordering::Relaxed);
    let home = tempfile::tempdir().unwrap();
    let api = crate::project::vault::locking_tests::make_api(home.path());
    let folder = home.path().join("nothing").to_str().unwrap().to_owned();
    let id = "p3_an_answer_no_one_reads".to_owned();
    let lease: crate::api::MutationLease = Arc::new((Arc::new(tokio::sync::RwLock::new(false)).read_owned().await, None));
    let body = Bytes::from(serde_json::to_vec(&VaultAsk { action: "lock".into(), passphrase: None, ..ask("") }).unwrap());
    write(State(api.clone()), Path((folder, id.clone())), Extension(lease), Ok(body)).await.map_err(|why| why.0).unwrap();
    let kept = || OPERATIONS.lock().unwrap().get(&id).cloned();
    let operation = kept().unwrap();
    let mut said = operation.events.subscribe();
    let ends = async {
        said.wait_for(terminal).await.unwrap();
        while kept().is_some() { tokio::time::sleep(Duration::from_millis(20)).await; }
    };
    tokio::time::timeout(Duration::from_secs(20), ends).await.expect("it's kept");
    assert!(!operation.available.load(Ordering::Acquire));
}

/// cl-1755: a run waits in a project that was locked as Calcifer started. The unlock takes it up, though nobody asks for the project.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unlock_takes_up_the_projects_runs() {
    use crate::{project::vault::locking_tests, store::RunJournal as _};
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let home = tempfile::tempdir().unwrap();
    let api = locking_tests::make_api(home.path());
    let vault = locking_tests::open_test_vault(&api, home.path(), "film", "one");
    locking_tests::clocks_off(&vault.root);
    let run = crate::store::NewRun {
        project: Some(vault.id.clone()), id: crate::RunId::mint([7; 12]), kind: ::api::calcifer::Kind::Call, target: "qwen4/ask".into(), hub: None,
        machine: None, pinned: false, spec: Default::default(), out_dir: crate::project::landing(&vault.root), warnings: vec![], inputs: vec![],
        wants: Some("new:rtx-4090".into()), agreed: None, stays: vec![], batch: String::new(), job: None, task: crate::store::Task::None,
    };
    crate::store::RunStore::Project(api.projects.store(&api, &vault.id).await.unwrap()).submit("run", "d", run).unwrap();
    api.calcifer.retire_project(&vault.id);
    let project = crate::project::vault::view(&vault.root).unwrap().join(crate::project::db::DB);
    let state = || rusqlite::Connection::open(&project).unwrap().query_row("SELECT state FROM runs", [], |row| row.get::<_, String>(0)).unwrap();
    assert_eq!(state(), "queued");

    let lease: crate::api::MutationLease = Arc::new((Arc::new(tokio::sync::RwLock::new(false)).read_owned().await, None));
    let (named, operation) = (vault.root.to_str().unwrap().to_owned(), "p3_an_unlock_takes_up".to_owned());
    let body = Bytes::from(serde_json::to_vec(&VaultAsk { action: "unlock".into(), ..ask("one") }).unwrap());
    write(State(api.clone()), Path((named, operation.clone())), Extension(lease), Ok(body)).await.map_err(|why| why.0).unwrap();
    let mut said = OPERATIONS.lock().unwrap()[&operation].events.subscribe();
    let ended = said.wait_for(terminal).await.unwrap().clone();
    assert!(matches!(ended, VaultEvent::Completed { .. }), "{}", serde_json::to_string(&ended).unwrap());
    // Taken up, it ends: there's no rental to be had here.
    crate::project::vault::start_tests::until("taken up", || state() == "settled").await;
}
