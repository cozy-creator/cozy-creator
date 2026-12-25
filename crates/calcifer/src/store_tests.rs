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
        path: std::path::PathBuf::from(":memory:"),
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
