use super::*;
use std::{sync::{Arc, mpsc}, time::Duration};

fn store() -> Arc<Store> {
    Arc::new(Store {
        writer: Mutex::new(Connection::open_in_memory().unwrap()),
        readers: Readers {
            idle: Mutex::new((0..READERS).map(|_| Connection::open_in_memory().unwrap()).collect()),
            returned: std::sync::Condvar::new(),
        },
        durable: Durable::for_path(std::path::PathBuf::new(), false),
        unlocked: Mutex::default(),
        wal: platform::durable::wal::Wal::new("state.db"),
        rewrote: Default::default(),
        checkpoint: Default::default(),
        trial: Default::default(),
    })
}

/// Both async workers contend for the same store lock while an unrelated task must run.
/// The lock is released externally, so even a failing implementation shuts down cleanly.
fn assert_lock_wait_yields(writer: bool) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let store = store();
    let (locked, lock_taken) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let locked_store = store.clone();
    let holder = std::thread::spawn(move || {
        let _writer = writer.then(|| locked_store.writer.lock().unwrap());
        let _readers = (!writer).then(|| (0..READERS).map(|_| locked_store.readers.take()).collect::<Vec<_>>());
        locked.send(()).unwrap();
        let _ = released.recv();
    });
    lock_taken.recv().unwrap();
    let (entering, entered) = mpsc::channel();
    let mut waiting = Vec::new();
    for _ in 0..2 {
        let store = store.clone();
        let entering = entering.clone();
        waiting.push(runtime.spawn(async move {
            entering.send(()).unwrap();
            if writer {
                store.write(|_| Ok(())).unwrap();
            } else {
                let value = store.read(|connection| {
                    Ok(connection.query_row("SELECT 1", [], |row| row.get::<_, i64>(0))?)
                }).unwrap();
                assert_eq!(value, 1);
            }
        }));
    }
    drop(entering);
    let both_entered = (0..2).all(|_| entered.recv_timeout(Duration::from_secs(3)).is_ok());
    let (heartbeat, heard) = mpsc::channel();
    let unrelated = runtime.spawn(async move { heartbeat.send(()).unwrap(); });
    let responsive = heard.recv_timeout(Duration::from_secs(1)).is_ok();
    release.send(()).unwrap();
    holder.join().unwrap();
    runtime.block_on(async {
        for wait in waiting { wait.await.unwrap(); }
        unrelated.await.unwrap();
    });
    assert!(both_entered, "both store operations must reach the held lock");
    assert!(responsive, "store lock waits blocked both async workers; an unrelated request could not run");
}

#[test]
fn reader_lock_wait_keeps_async_tasks_runnable() {
    assert_lock_wait_yields(false);
}

#[test]
fn writer_lock_wait_keeps_async_tasks_runnable() {
    assert_lock_wait_yields(true);
}

#[test]
fn reads_work_on_current_thread_runtime_and_without_runtime() {
    let store = store();
    assert_eq!(store.read(|_| Ok(7)).unwrap(), 7);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    assert_eq!(runtime.block_on(async { store.read(|_| Ok(9)) }).unwrap(), 9);
}

#[test]
fn cancel_unsent_settles_canceled_sent_run_and_ignores_uncanceled() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("state.db")).unwrap();
    let id = RunId::mint([7u8; 12]);
    let new = NewRun {
        project: None,
        id: id.clone(),
        kind: Kind::Call,
        target: "test/fn".into(),
        hub: None,
        machine: None,
        pinned: false,
        spec: v1::RunSpec::default(),
        out_dir: dir.path().join("out"),
        warnings: vec![],
        inputs: vec![],
        wants: None,
        agreed: None,
        stays: vec![],
        batch: String::new(),
        job: None,
        task: Task::None,
    };
    store
        .put_machine(&MachineRow {
            name: "pod-1".into(),
            kind: MachineKind::Rental,
            trust: Trust::Own,
            hub: String::new(),
            rental_id: None,
            endpoint: None,
            key: dir.path().join("pod-1.key"),
            state: MachineState::Ready,
            served: true,
            reason: None,
            tier: None,
        })
        .unwrap();
    store.submit("key-sent-cancel", "digest-1", new).unwrap();
    assert!(store.place(id.as_str(), "pod-1").unwrap());
    assert!(store.mark_sent(id.as_str(), "pod-1").unwrap());

    // Uncanceled Sent run must NOT be settled by `cancel_unsent`.
    assert!(store.cancel_unsent(id.as_str()).unwrap().is_empty());
    let row = store.run(id.as_str()).unwrap().unwrap();
    assert_eq!(row.state, State::Sent);
    assert!(!row.cancel_requested);

    // Requesting cancel on a Sent run leaves `state == Sent` with `cancel_requested == true`.
    store.request_cancel(id.as_str()).unwrap();
    let row = store.run(id.as_str()).unwrap().unwrap();
    assert_eq!(row.state, State::Sent);
    assert!(row.cancel_requested);

    // Once the machine confirms `NoRun | NotFound`, `cancel_unsent` settles it cleanly as `Canceled`.
    let events = store.cancel_unsent(id.as_str()).unwrap();
    assert!(!events.is_empty());
    let row = store.run(id.as_str()).unwrap().unwrap();
    assert_eq!(row.state, State::Settled);
    let record = store.record(&row).unwrap();
    assert_eq!(record.status, Status::Canceled);
}

#[test]
fn request_cancel_emits_lifecycle_events_and_machine_stop_eligibility() {
    assert!(!crate::should_stop_at_machine(State::Queued));
    assert!(crate::should_stop_at_machine(State::Sent));
    assert!(crate::should_stop_at_machine(State::Accepted));
    assert!(!crate::should_stop_at_machine(State::Settled));

    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("state.db")).unwrap();

    // Queued run settles immediately on cancel with a Canceled lifecycle event.
    let queued_id = RunId::mint([8u8; 12]);
    store
        .submit(
            "key-queued-cancel",
            "digest-queued",
            NewRun {
                project: None,
                id: queued_id.clone(),
                kind: Kind::Call,
                target: "test/fn".into(),
                hub: None,
                machine: None,
                pinned: false,
                spec: v1::RunSpec::default(),
                out_dir: dir.path().join("out-queued"),
                warnings: vec![],
                inputs: vec![],
                wants: None,
                agreed: None,
                stays: vec![],
                batch: String::new(),
                job: None,
                task: Task::None,
            },
        )
        .unwrap();
    let queued_events = store.request_cancel(queued_id.as_str()).unwrap();
    assert!(queued_events.iter().any(|event| matches!(event, Event::Canceled { run, .. } if run.status == Status::Canceled && run.cancel_requested)));
    let queued_row = store.run(queued_id.as_str()).unwrap().unwrap();
    assert_eq!(queued_row.state, State::Settled);
    assert!(queued_row.cancel_requested);

    // Sent run marks cancel_requested and emits a lifecycle event carrying cancel_requested == true.
    let sent_id = RunId::mint([9u8; 12]);
    store
        .put_machine(&MachineRow {
            name: "pod-2".into(),
            kind: MachineKind::Rental,
            trust: Trust::Own,
            hub: String::new(),
            rental_id: None,
            endpoint: None,
            key: dir.path().join("pod-2.key"),
            state: MachineState::Ready,
            served: true,
            reason: None,
            tier: None,
        })
        .unwrap();
    store
        .submit(
            "key-sent-lifecycle",
            "digest-sent",
            NewRun {
                project: None,
                id: sent_id.clone(),
                kind: Kind::Call,
                target: "test/fn".into(),
                hub: None,
                machine: None,
                pinned: false,
                spec: v1::RunSpec::default(),
                out_dir: dir.path().join("out-sent"),
                warnings: vec![],
                inputs: vec![],
                wants: None,
                agreed: None,
                stays: vec![],
                batch: String::new(),
                job: None,
                task: Task::None,
            },
        )
        .unwrap();
    assert!(store.place(sent_id.as_str(), "pod-2").unwrap());
    assert!(store.mark_sent(sent_id.as_str(), "pod-2").unwrap());
    let sent_events = store.request_cancel(sent_id.as_str()).unwrap();
    assert!(sent_events.iter().any(|event| matches!(
        event,
        Event::Queued { run, .. } | Event::InProgress { run, .. } if run.cancel_requested
    )));
}

/// A run that a lock canceled says so, whatever its machine says of it. One that was canceled before says what its machine does.
#[test]
fn a_run_that_a_lock_canceled_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("state.db")).unwrap();
    store.put_machine(&MachineRow {
        name: "pod".into(), kind: MachineKind::Rental, trust: Trust::Own, hub: String::new(), rental_id: None, endpoint: None,
        key: dir.path().join("pod.key"), state: MachineState::Ready, served: true, reason: None, tier: None,
    }).unwrap();
    for (n, before, says) in [(1, false, "canceled: the project was locked"), (2, true, "explicitly canceled")] {
        let id = RunId::mint([n; 12]);
        store.submit(&format!("key-{n}"), &format!("digest-{n}"), NewRun {
            project: None, id: id.clone(), kind: Kind::Call, target: "test/fn".into(), hub: None, machine: Some("pod".into()), pinned: true,
            spec: v1::RunSpec::default(), out_dir: dir.path().join("out"), warnings: vec![], inputs: vec![], wants: None, agreed: None,
            stays: vec![], batch: String::new(), job: None, task: Task::None,
        }).unwrap();
        assert!(store.mark_sent(id.as_str(), "pod").unwrap());
        store.accept(id.as_str(), "pod", &v1::RunState { id: id.to_string(), state: "running".into(), ..Default::default() }).unwrap();
        if before { store.request_cancel(id.as_str()).unwrap(); }
        store.cancel_for_lock(id.as_str()).unwrap();
        let reason = Reason { code: "canceled".into(), message: "explicitly canceled".into(), ..Default::default() };
        store.settle(id.as_str(), &v1::Outcome { status: "canceled".into(), reason: Some(reason), ..Default::default() }, 1).unwrap();
        let run = store.record(&store.run(id.as_str()).unwrap().unwrap()).unwrap();
        assert_eq!((run.status, run.reason.unwrap().message.as_str()), (Status::Canceled, says));
    }
}

#[test]
fn peer_addresses_and_tier_persist_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("state.db");
    let store = Store::open(&db_path).unwrap();

    // Inserting a Peer row persists `kind = 'peer'`, `addresses`, and `tier` faithfully.
    let peer = MachineRow {
        name: "desktop-5090".into(),
        kind: MachineKind::Peer,
        trust: Trust::Peer,
        hub: String::new(),
        rental_id: None,
        endpoint: Some(Endpoint {
            worker_id: "w-5090".into(),
            address: "192.168.1.50:8443".into(),
            addresses: vec!["192.168.1.50:8443".into(), "100.88.12.34:8443".into()],
            pin: [0x11u8; 32],
        }),
        key: dir.path().join("owner.pem"),
        state: MachineState::Ready,
        served: true,
        reason: None,
        tier: Some(PeerTier::VaultPeer),
    };
    store.put_machine(&peer).unwrap();

    let loaded = store.machine("desktop-5090").unwrap().expect("peer row stored");
    assert_eq!(loaded.kind, MachineKind::Peer);
    assert_eq!(loaded.tier, Some(PeerTier::VaultPeer));
    let ep = loaded.endpoint.expect("peer endpoint stored");
    assert_eq!(ep.address, "192.168.1.50:8443");
    assert_eq!(
        ep.addresses,
        vec!["192.168.1.50:8443".to_owned(), "100.88.12.34:8443".to_owned()]
    );

    // `update_machine_addresses` updates candidate addresses cleanly.
    store
        .update_machine_addresses(
            "desktop-5090",
            &[
                "192.168.1.50:8443".into(),
                "100.88.12.34:8443".into(),
                "203.0.113.5:8443".into(),
            ],
        )
        .unwrap();
    let updated = store.machine("desktop-5090").unwrap().unwrap();
    assert_eq!(
        updated.endpoint.as_ref().unwrap().addresses,
        vec![
            "192.168.1.50:8443".to_owned(),
            "100.88.12.34:8443".to_owned(),
            "203.0.113.5:8443".to_owned(),
        ]
    );
    assert_eq!(updated.tier, Some(PeerTier::VaultPeer));

    // Wire projection (`From<&MachineRow> for Machine`) carries `kind`, `addresses`, and `tier`.
    let wire = Machine::from(&updated);
    assert_eq!(wire.kind, MachineKind::Peer);
    assert_eq!(wire.tier, Some(PeerTier::VaultPeer));
    assert_eq!(wire.addresses.len(), 3);
}

#[test]
fn write_ephemeral_commits_visibly_without_fsync_or_blocking_on_flush_cl1437() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("state.db")).unwrap();
    let syncs_before = store.durable.sync_count();

    // Hold `durable.flushed` to simulate a stalled disk `fdatasync`.
    let flush_held = store.durable.lock_flushed();

    store
        .write_ephemeral(|tx| {
            tx.execute(
                "INSERT INTO projects (id, path, code, used_at_ms) VALUES (?1, ?2, ?3, ?4)",
                params!["proj-ephemeral", "/tmp/proj-ephemeral", "PEPH", 1234i64],
            )?;
            Ok(())
        })
        .unwrap();
    assert_eq!(
        store.durable.sync_count(),
        syncs_before,
        "write_ephemeral must not trigger fdatasync"
    );
    let seen: i64 = store
        .read(|conn| {
            Ok(conn.query_row(
                "SELECT used_at_ms FROM projects WHERE id = ?1",
                ["proj-ephemeral"],
                |row| row.get(0),
            )?)
        })
        .unwrap();
    assert_eq!(seen, 1234, "ephemeral WAL commit must be immediately visible to readers");

    // `project_used` uses `write_ephemeral` and must also return without blocking on flush.
    store.project_used("proj-ephemeral", 5678).unwrap();
    assert_eq!(store.durable.sync_count(), syncs_before);
    let updated: i64 = store
        .read(|conn| {
            Ok(conn.query_row(
                "SELECT used_at_ms FROM projects WHERE id = ?1",
                ["proj-ephemeral"],
                |row| row.get(0),
            )?)
        })
        .unwrap();
    assert_eq!(updated, 5678);

    drop(flush_held);

    // Durable `Store::write` must still flush via `Durable::wait`.
    store
        .write(|tx| {
            tx.execute(
                "UPDATE projects SET code = ?2 WHERE id = ?1",
                params!["proj-ephemeral", "PDUR"],
            )?;
            Ok(())
        })
        .unwrap();
    assert!(
        store.durable.sync_count() > syncs_before,
        "Store::write must preserve full fdatasync durability"
    );
    let code: String = store
        .read(|conn| {
            Ok(conn.query_row(
                "SELECT code FROM projects WHERE id = ?1",
                ["proj-ephemeral"],
                |row| row.get(0),
            )?)
        })
        .unwrap();
    assert_eq!(code, "PDUR");
}

#[test]
fn receipt_started_at_is_monotonic_with_accepted_at() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("state.db")).unwrap();
    store.put_machine(&MachineRow {
        name: "pod-skew".into(), kind: MachineKind::Rental, trust: Trust::Own, hub: String::new(),
        rental_id: None, endpoint: None, key: dir.path().join("pod-skew.key"),
        state: MachineState::Ready, served: true, reason: None, tier: None,
    }).unwrap();
    let submit_sent = |seed: u8, key: &str| {
        let id = RunId::mint([seed; 12]);
        store.submit(key, key, NewRun {
            project: None, id: id.clone(), kind: Kind::Call, target: "test/fn".into(), hub: None,
            machine: None, pinned: false, spec: v1::RunSpec::default(), out_dir: dir.path().join(format!("o{seed}")),
            warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![],
            batch: String::new(), job: None, task: Task::None,
        }).unwrap();
        assert!(store.place(id.as_str(), "pod-skew").unwrap() && store.mark_sent(id.as_str(), "pod-skew").unwrap());
        id
    };
    // 1. Accept with remote worker `started_at_ms` skewed earlier than Calcifer's clock.
    let id1 = submit_sent(31, "key-skew-accept");
    let st1 = v1::RunState { number: 1, state: "running".into(), started_at_ms: now_ms().saturating_sub(250).max(1) as u64, ..Default::default() };
    assert!(matches!(store.accept(id1.as_str(), "pod-skew", &st1).unwrap(), Acceptance::Fresh(_)));
    let r1 = store.run(id1.as_str()).unwrap().unwrap();
    assert!(r1.accepted_at_ms.unwrap() >= r1.created_at_ms && r1.started_at_ms.unwrap() >= r1.accepted_at_ms.unwrap());
    // 2. Observe skewed-early vs normal monotonic `started_at_ms` relative to `accepted_at_ms`.
    for (seed, key, num, delta, clamped) in [(32, "key-skew-obs", 2, -23i64, true), (33, "key-mono-obs", 3, 120i64, false)] {
        let id = submit_sent(seed, key);
        let st = v1::RunState { number: num, state: "queued".into(), started_at_ms: 0, ..Default::default() };
        assert!(matches!(store.accept(id.as_str(), "pod-skew", &st).unwrap(), Acceptance::Fresh(_)));
        let acc = store.run(id.as_str()).unwrap().unwrap().accepted_at_ms.unwrap();
        store.observe(id.as_str(), Batch { cursor: 1, machine_state: Some("running".into()), started_at_ms: Some(acc + delta), ..Default::default() }).unwrap();
        assert_eq!(store.run(id.as_str()).unwrap().unwrap().started_at_ms, Some(if clamped { acc } else { acc + delta }));
    }
    // 3. Back in its machine's line, it hasn't begun, and its next start counts (cl-1576): heard as it happens, or as Calcifer attaches again.
    let id = id1.as_str();
    let started = || store.run(id).unwrap().unwrap().started_at_ms;
    let first = started().unwrap();
    let state = |state: &str, started: i64| v1::RunState { number: 1, state: state.into(), started_at_ms: started as u64, ..Default::default() };
    let says = |state: &str, started: Option<i64>| store.observe(id, Batch { machine_state: Some(state.into()), started_at_ms: started, ..Default::default() }).unwrap();
    assert_eq!(store.accept(id, "pod-skew", &state("running", first)).unwrap(), Acceptance::Again);
    for (line, next) in [("queued", first + 1_000), ("preparing", first + 2_000)] {
        assert_eq!((says(line, None).len(), started()), (1, None), "{line}");
        says("running", Some(next));
        says("running", Some(next + 7));
        assert_eq!(started(), Some(next), "after {line}");
    }
    assert!(matches!(store.accept(id, "pod-skew", &state("running", first + 3_000)).unwrap(), Acceptance::Fresh(_)));
    assert_eq!(started(), Some(first + 3_000), "it went back and began again while nobody here heard");
    assert!(matches!(store.accept(id, "pod-skew", &state("needs_access", 0)).unwrap(), Acceptance::Fresh(_)));
    assert_eq!(started(), None);
}

#[test]
fn a_run_says_its_number_on_the_machine_that_has_it() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("state.db")).unwrap();
    for name in ["pod-one", "pod-two"] {
        store.put_machine(&MachineRow {
            name: name.into(), kind: MachineKind::Rental, trust: Trust::Own, hub: String::new(),
            rental_id: None, endpoint: None, key: dir.path().join(name),
            state: MachineState::Ready, served: true, reason: None, tier: None,
        }).unwrap();
    }
    let id = RunId::mint([41; 12]);
    let id = id.as_str();
    store.submit("key", "key", NewRun {
        project: None, id: RunId::mint([41; 12]), kind: Kind::Call, target: "test/fn".into(), hub: None,
        machine: None, pinned: false, spec: v1::RunSpec::default(), out_dir: dir.path().join("out"),
        warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![],
        batch: String::new(), job: None, task: Task::None,
    }).unwrap();
    let number = || store.run(id).unwrap().unwrap().machine_number;
    assert!(store.place(id, "pod-one").unwrap() && store.mark_sent(id, "pod-one").unwrap());
    assert_eq!(number(), None);
    let running = |number| v1::RunState { number, state: "running".into(), ..Default::default() };
    store.accept(id, "pod-one", &running(17)).unwrap();
    assert_eq!(number(), Some(17));
    store.moved(id, "pod-two").unwrap().unwrap();
    assert_eq!(number(), None);
    assert!(store.mark_sent(id, "pod-two").unwrap());
    store.accept(id, "pod-two", &running(3)).unwrap();
    assert_eq!(number(), Some(3));
    store.moved(id, "pod-one").unwrap().unwrap();
    assert!(store.mark_sent(id, "pod-one").unwrap());
    store.accept(id, "pod-one", &running(0)).unwrap();
    assert_eq!(number(), None, "a machine's update has no number there");
}

/// Deleted projects' ids, codes and keys leave the index's files (cl-1031), also when that's cut short: it's owed until it's finished, and
/// a start finishes only what's owed.
#[test]
fn a_deletion_cut_short_is_finished_at_the_next_start() {
    use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name).join("state.db");
    let log = |name: &str| dir.path().join(name).join("state.db-wal");
    // What a kill now leaves of the index in `from`.
    let killed = |from: &str, to: &str| {
        std::fs::create_dir(dir.path().join(to)).unwrap();
        std::fs::copy(at(from), at(to)).unwrap();
        std::fs::copy(log(from), log(to)).unwrap();
    };
    let owed = |store: &Store| store.read(|conn| Ok(conn.query_row("SELECT done < made FROM erasures", [], |row| row.get::<_, bool>(0))?)).unwrap();

    let store = Store::open(&at("live")).unwrap();
    let film = Path::new("/projects/film");
    let code = store.project_opened("the-projects-id", "", film, None, None).unwrap();
    store.project_keyed("the-projects-id", film, &["LIGHTHOUSE".into()], &[], false, std::iter::empty()).unwrap();
    // A deleted row's text can stay in its page until the database is written anew: here it does.
    Connection::open(at("live")).unwrap().execute_batch("PRAGMA secure_delete = OFF;
        INSERT INTO projects (id, path) VALUES ('an-older-projects-id', '/older'); DELETE FROM projects WHERE path = '/older'").unwrap();
    let left = |name: &str| {
        let files = [at(name), log(name)].map(|file| std::fs::read(file).unwrap_or_default());
        ["the-projects-id", &code, "LIGHTHOUSE", "an-older-projects-id"].iter().filter(|text| files.iter().any(|file| file.windows(text.len()).any(|part| part == text.as_bytes()))).count()
    };
    assert_eq!((owed(&store), left("live")), (false, 4));

    // Killed with nothing owed: its WAL stays, flushed.
    killed("live", "whole");
    let before = std::fs::metadata(log("whole")).unwrap().len();
    let next = Store::open(&at("whole")).unwrap();
    assert_eq!((std::fs::metadata(log("whole")).unwrap().len(), next.durable.sync_count()), (before, 1));
    assert_eq!(next.known_projects().unwrap()[0].id, "the-projects-id");

    // Killed with the rows gone and nothing after that done: the database isn't written anew, and another program reads what was there.
    let reader = Connection::open(at("live")).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    reader.query_row("SELECT count(*) FROM projects", [], |row| row.get::<_, i64>(0)).unwrap();
    let no_vacuum = |auth: AuthContext<'_>| if matches!(auth.action, AuthAction::Attach { .. }) { Authorization::Deny } else { Authorization::Allow };
    store.writer.lock().unwrap().authorizer(Some(no_vacuum)).unwrap();
    store.projects_gone(&[("the-projects-id".into(), film.into())]).unwrap();
    assert_eq!((owed(&store), left("live")), (true, 4));
    killed("live", "deleted");
    // As one from before this was noted.
    killed("live", "edited");
    Connection::open(at("edited")).unwrap().execute_batch("DROP TABLE erasures").unwrap();
    std::fs::write(log("edited"), b"").unwrap();
    killed("edited", "older");
    // Killed with only the WAL left.
    store.writer.lock().unwrap().authorizer(None::<fn(AuthContext<'_>) -> Authorization>).unwrap();
    store.projects_gone(&[]).unwrap();
    assert_eq!((owed(&store), left("live")), (true, 4));
    killed("live", "rewritten");
    drop(reader);
    store.projects_gone(&[]).unwrap();
    assert_eq!((owed(&store), left("live")), (false, 0));

    for name in ["deleted", "older", "rewritten"] {
        let next = Store::open(&at(name)).unwrap();
        assert_eq!((owed(&next), left(name), next.known_projects().unwrap().len()), (false, 0, 0), "{name}");
    }
}

/// A picture was deleted for good. What runs had staged goes with it if only runs read it that made nothing else, such as a crop for it, and none of them is going.
#[test]
fn what_was_staged_for_a_deleted_picture_goes_with_it() {
    let digest = |of: &str| Digest::of(of.as_bytes());
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch("CREATE TABLE runs (id, inputs, state); CREATE TABLE outputs (run, digest, done)").unwrap();
    for (run, inputs, state, made) in [
        ("made it", vec!["its crop", "a face"], "settled", vec!["picture"]),
        ("read it", vec!["picture"], "settled", vec!["another"]),
        ("made two", vec!["their crop"], "settled", vec!["picture", "another"]),
        ("made nothing", vec!["a film"], "settled", vec![]),
        ("made one that's still used", vec!["a face"], "settled", vec!["another"]),
        ("is going", vec!["used"], "accepted", vec![]),
        ("made it too", vec!["used"], "settled", vec!["picture"]),
    ] {
        let inputs: Vec<(Digest, u64)> = inputs.into_iter().map(|input| (digest(input), 1)).collect();
        conn.execute("INSERT INTO runs VALUES (?1, ?2, ?3)", params![run, serde_json::to_string(&inputs).unwrap(), state]).unwrap();
        for output in made { conn.execute("INSERT INTO outputs VALUES (?1, ?2, 1)", params![run, digest(output).to_string()]).unwrap(); }
    }
    let goes = |gone: &str| super::staged_for_gone(&conn, &[digest(gone)].into()).unwrap();
    assert_eq!(goes("picture"), ([digest("picture"), digest("its crop")].into(), true), "a run that's going reads what it was made from too");
    assert_eq!(goes("used"), (Default::default(), true), "a run that's going reads it");
    assert_eq!(goes("another").1, false);
}

/// An earlier Cozy kept where each deleted project had been. None of it is left once this one has opened the store.
#[test]
fn where_deleted_projects_were_goes() {
    let dir = tempfile::tempdir().unwrap();
    let at = dir.path().join("state.db");
    drop(Store::open(&at).unwrap());
    let named = || std::fs::read_dir(dir.path()).unwrap().flatten().any(|file| std::fs::read(file.path()).unwrap().windows(10).any(|part| part == b"quiet-film"));
    let earlier = Connection::open(&at).unwrap();
    earlier.execute_batch("CREATE TABLE projects_gone (id TEXT PRIMARY KEY, code TEXT NOT NULL, path TEXT NOT NULL) STRICT;
        INSERT INTO projects_gone (id, code, path) VALUES ('gone-1', '', '/projects/quiet-film')").unwrap();
    drop(earlier);
    assert!(named());
    let store = Store::open(&at).unwrap();
    assert!(!named());
    store.project_opened("its-id", "", std::path::Path::new("/projects/quiet-film"), None, None).unwrap();
    store.projects_gone(&[("its-id".into(), "/projects/quiet-film".into())]).unwrap();
    assert!(!named(), "nor is it kept of one deleted now");
}

/// A store made before a clean-up named its project still has what's owed, and takes more.
#[test]
fn a_clean_up_noted_without_its_project_is_still_owed() {
    let dir = tempfile::tempdir().unwrap();
    let at = dir.path().join("state.db");
    drop(Store::open(&at).unwrap());
    Connection::open(&at).unwrap().execute_batch("ALTER TABLE machine_owed DROP COLUMN project;
        INSERT INTO machine_owed (machine, view, folder) VALUES ('local', '/views/old', '/film')").unwrap();
    let store = Store::open(&at).unwrap();
    let gone = |project: &str, view: &str| api::machine::ViewGone { project: project.into(), view: view.into() };
    store.owe("local", &gone("its-id", "/views/new"), Path::new("/film"), 0).unwrap();
    let film = std::path::PathBuf::from("/film");
    assert_eq!(store.owed_to("local").unwrap(), [(gone("its-id", "/views/new"), film.clone()), (gone("", "/views/old"), film)]);
}

/// A deletion is finished as it returns, whatever else Calcifer writes: neither its writes nor its checkpoints are in the way.
#[test]
fn a_deletion_is_finished_beside_other_writes() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("state.db")).unwrap();
    // One going on is waited for.
    std::thread::scope(|scope| {
        let checkpoint = store.checkpoint.lock().unwrap();
        let deletion = scope.spawn(|| store.projects_gone(&[]).unwrap());
        std::thread::sleep(Duration::from_millis(300));
        assert!(!deletion.is_finished());
        drop(checkpoint);
    });
    let owed: Vec<bool> = std::thread::scope(|scope| {
        let deletions = scope.spawn(|| (0..30).map(|_| {
            store.projects_gone(&[]).unwrap();
            store.read(|conn| Ok(conn.query_row("SELECT done < made FROM erasures", [], |row| row.get(0))?)).unwrap()
        }).collect());
        while !deletions.is_finished() {
            // Four of these fill the WAL to a checkpoint.
            store.write_ephemeral(|tx| Ok(tx.execute("INSERT OR REPLACE INTO answers (key, digest, status, content_type, body, at_ms) VALUES ('', '', 200, '', randomblob(1000000), 1)", [])?)).unwrap();
            // A writer that never lets go for a moment would keep the other out.
            std::thread::sleep(Duration::from_millis(1));
        }
        deletions.join().unwrap()
    });
    assert_eq!(owed, [false; 30]);
}

/// A deletion writes the index anew in no file but the index's own.
#[cfg(target_os = "linux")]
#[test]
fn a_deletion_makes_no_other_file() {
    use rustix::fs::inotify::{CreateFlags, Reader, WatchFlags, add_watch, init};
    const FIXTURE: &str = "COZY_INDEX_FIXTURE";
    // Where SQLite puts its temporary files is one process's: of its own here.
    let Some(dir) = std::env::var_os(FIXTURE).map(std::path::PathBuf::from) else {
        let dir = tempfile::tempdir().unwrap();
        for name in ["temporary", "index"] { std::fs::create_dir(dir.path().join(name)).unwrap(); }
        let ran = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", "store::tests::a_deletion_makes_no_other_file", "--nocapture"])
            .env(FIXTURE, dir.path()).env("SQLITE_TMPDIR", dir.path().join("temporary")).output().unwrap();
        assert!(ran.status.success(), "{}", String::from_utf8_lossy(&ran.stderr));
        return;
    };
    let at = dir.join("index").join("state.db");
    let store = Store::open(&at).unwrap();
    store.write(|tx| Ok(tx.execute_batch("WITH RECURSIVE n (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM n WHERE n < 40)
        INSERT INTO answers (key, digest, status, content_type, body, at_ms) SELECT n, '', 200, '', randomblob(200000), 1 FROM n")?)).unwrap();
    store.project_opened("the-projects-id", "", Path::new("/projects/film"), None, None).unwrap();
    let seen = init(CreateFlags::NONBLOCK | CreateFlags::CLOEXEC).unwrap();
    for name in ["temporary", "index"] { add_watch(&seen, dir.join(name), WatchFlags::CREATE | WatchFlags::MODIFY).unwrap(); }
    // What was made or written there but the index. SQLite's temporary file has no name, and is said by its inode's number.
    let others = || {
        let mut buffer = [std::mem::MaybeUninit::uninit(); 4096];
        let mut events = Reader::new(&seen, &mut buffer);
        std::iter::from_fn(|| events.next().ok().map(|event| event.file_name().unwrap().to_string_lossy().into_owned()))
            .filter(|name| !["state.db", "state.db-wal", "state.db-shm"].contains(&name.as_str())).collect::<std::collections::BTreeSet<_>>()
    };
    store.projects_gone(&[("the-projects-id".into(), "/projects/film".into())]).unwrap();
    assert_eq!(others(), Default::default());
    // Nor does one that asks for files get any.
    Connection::open(&at).unwrap().execute_batch("PRAGMA temp_store = FILE; VACUUM").unwrap();
    assert_eq!(others(), Default::default());
    std::fs::write(dir.join("temporary").join("seen"), "").unwrap();
    assert!(!others().is_empty());
}

/// var-028: a run stopped because other programs needed the RAM goes back in line there, and says why once it was its last attempt.
#[test]
fn a_run_stopped_for_the_computers_ram_goes_back_in_line() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("state.db")).unwrap();
    store.put_machine(&MachineRow {
        name: "pod".into(), kind: MachineKind::Rental, trust: Trust::Own, hub: String::new(),
        rental_id: None, endpoint: None, key: dir.path().join("pod.key"),
        state: MachineState::Ready, served: true, reason: None, tier: None,
    }).unwrap();
    let id = RunId::mint([43; 12]);
    store.submit(id.as_str(), id.as_str(), NewRun {
        project: None, id: id.clone(), kind: Kind::Call, target: "test/chat".into(), hub: None,
        machine: Some("pod".into()), pinned: false, spec: v1::RunSpec::default(), out_dir: dir.path().join("out"),
        warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![],
        batch: String::new(), job: None, task: Task::None,
    }).unwrap();
    let said = "Other programs needed this computer's RAM, so this was stopped.";
    let outcome = v1::Outcome { status: "failed".into(), reason: Some(Reason { code: RAM_TAKEN.into(), message: said.into(), ..Default::default() }), ..Default::default() };
    for attempt in 1..=ATTEMPTS {
        assert!(store.mark_sent(id.as_str(), "pod").unwrap());
        store.accept(id.as_str(), "pod", &v1::RunState { number: attempt.into(), state: "running".into(), started_at_ms: now_ms() as u64, ..Default::default() }).unwrap();
        store.settle(id.as_str(), &outcome, 1).unwrap();
        let row = store.run(id.as_str()).unwrap().unwrap();
        let again = attempt < ATTEMPTS;
        assert_eq!((row.state == State::Queued, row.attempt, row.machine.as_deref()), (again, attempt + u32::from(again), Some("pod")));
    }
    let end = store.record(&store.run(id.as_str()).unwrap().unwrap()).unwrap().reason.expect("why it ended");
    assert_eq!((end.code.as_str(), end.message.as_str()), (RAM_TAKEN, said));
}

/// cl-1529: a machine that lost its journal has no record of a run. One that hadn't ended is sent again; one whose end is on record here isn't.
#[test]
fn a_run_whose_end_is_known_is_not_sent_again_to_a_machine_without_a_record_of_it() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("state.db")).unwrap();
    store.put_machine(&MachineRow {
        name: "pod".into(), kind: MachineKind::Rental, trust: Trust::Own, hub: String::new(),
        rental_id: None, endpoint: None, key: dir.path().join("pod.key"),
        state: MachineState::Ready, served: true, reason: None, tier: None,
    }).unwrap();
    for (seed, ended) in [(41u8, true), (42, false)] {
        let id = RunId::mint([seed; 12]);
        store.submit(id.as_str(), id.as_str(), NewRun {
            project: None, id: id.clone(), kind: Kind::Call, target: "test/fn".into(), hub: None,
            machine: None, pinned: false, spec: v1::RunSpec::default(), out_dir: dir.path().join(format!("o{seed}")),
            warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![],
            batch: String::new(), job: None, task: Task::None,
        }).unwrap();
        assert!(store.place(id.as_str(), "pod").unwrap() && store.mark_sent(id.as_str(), "pod").unwrap());
        let state = v1::RunState { number: seed.into(), state: "running".into(), started_at_ms: now_ms() as u64, ..Default::default() };
        store.accept(id.as_str(), "pod", &state).unwrap();
        if ended {
            store.settle(id.as_str(), &v1::Outcome { status: "succeeded".into(), ..Default::default() }, 1).unwrap();
        }
        let before = store.run(id.as_str()).unwrap().unwrap().attempt;
        let events = store.requeue(id.as_str(), "pod has no record of it", false, &|_| None).unwrap();
        let after = store.run(id.as_str()).unwrap().unwrap();
        assert_eq!((events.is_empty(), after.attempt == before, after.state == State::Settled), (ended, ended, ended));
        assert_eq!(store.unsettled().unwrap().contains(&id), !ended);
    }
}
