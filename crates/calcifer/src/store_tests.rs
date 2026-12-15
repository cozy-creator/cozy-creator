use super::*;
use std::{sync::{Arc, mpsc}, time::Duration};

fn store() -> Arc<Store> {
    Arc::new(Store {
        writer: Mutex::new(Connection::open_in_memory().unwrap()),
        readers: Readers {
            idle: Mutex::new((0..READERS).map(|_| Connection::open_in_memory().unwrap()).collect()),
            returned: std::sync::Condvar::new(),
        },
        durable: Durable::sqlite(),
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
fn peer_addresses_and_tier_persist_and_upgrade_cleanly_from_legacy_v9_schema() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("legacy-state.db");

    // Simulate a pre-#4559 v9 store whose `machines` table lacks `addresses` and `tier`
    // and enforces the legacy `CHECK (kind IN ('local', 'rental', 'added'))` constraint.
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE machines (
                name TEXT PRIMARY KEY,
                kind TEXT NOT NULL CHECK (kind IN ('local', 'rental', 'added')),
                hub TEXT NOT NULL DEFAULT '',
                rental_id TEXT,
                worker_id TEXT,
                address TEXT,
                pin BLOB,
                key TEXT NOT NULL,
                state TEXT NOT NULL CHECK (state IN ('booting', 'ready', 'ended')),
                served INTEGER NOT NULL DEFAULT 0,
                reason TEXT,
                created_at INTEGER NOT NULL,
                alias TEXT,
                held TEXT,
                ended_at INTEGER
            ) STRICT;
            CREATE UNIQUE INDEX machines_rental ON machines (rental_id) WHERE rental_id IS NOT NULL;
            CREATE UNIQUE INDEX machines_alias ON machines (alias) WHERE alias IS NOT NULL;
            CREATE TABLE runs (
                id TEXT PRIMARY KEY,
                number INTEGER NOT NULL UNIQUE,
                idempotency_key TEXT NOT NULL UNIQUE,
                digest TEXT NOT NULL,
                hub TEXT NOT NULL,
                kind TEXT NOT NULL,
                target TEXT NOT NULL,
                machine TEXT REFERENCES machines (name),
                pinned INTEGER NOT NULL,
                spec BLOB NOT NULL,
                out_dir TEXT NOT NULL,
                state TEXT NOT NULL CHECK (state IN ('queued', 'sent', 'accepted', 'settled')),
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                cursor INTEGER NOT NULL DEFAULT 0,
                machine_number INTEGER,
                machine_state TEXT,
                status TEXT CHECK (status IN ('completed', 'failed', 'canceled')),
                reason_code TEXT,
                reason TEXT,
                outcome BLOB,
                seq INTEGER NOT NULL DEFAULT 1,
                state_seq INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL,
                accepted_at INTEGER,
                settled_at INTEGER,
                warnings TEXT NOT NULL DEFAULT '[]',
                inputs TEXT NOT NULL DEFAULT '[]',
                wants TEXT,
                agreed TEXT,
                started_at INTEGER,
                stays TEXT NOT NULL DEFAULT '[]',
                batch TEXT NOT NULL DEFAULT '',
                job BLOB,
                owner TEXT NOT NULL DEFAULT '',
                attempt INTEGER NOT NULL DEFAULT 1,
                task TEXT NOT NULL DEFAULT ''
            ) STRICT;
            CREATE TABLE outputs (
                run TEXT NOT NULL REFERENCES runs (id),
                name TEXT NOT NULL,
                idx INTEGER NOT NULL,
                rev INTEGER NOT NULL,
                length INTEGER NOT NULL,
                digest TEXT NOT NULL,
                media_type TEXT NOT NULL,
                label TEXT NOT NULL DEFAULT '',
                duration_us INTEGER NOT NULL DEFAULT 0,
                width INTEGER NOT NULL DEFAULT 0,
                height INTEGER NOT NULL DEFAULT 0,
                measured_ms INTEGER NOT NULL DEFAULT 0,
                done INTEGER NOT NULL DEFAULT 0,
                path TEXT,
                exported_rev INTEGER,
                created_seq INTEGER NOT NULL,
                seq INTEGER NOT NULL,
                failed_rev INTEGER,
                export_error TEXT,
                checkpoint TEXT,
                PRIMARY KEY (run, name, idx)
            ) STRICT, WITHOUT ROWID;
            CREATE TABLE run_logs (
                run TEXT NOT NULL REFERENCES runs (id),
                seq INTEGER NOT NULL,
                at_ms INTEGER NOT NULL,
                level TEXT NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (run, seq)
            ) STRICT, WITHOUT ROWID;
            CREATE TABLE asks (
                key TEXT PRIMARY KEY,
                hub TEXT NOT NULL,
                digest TEXT NOT NULL,
                body BLOB NOT NULL,
                machine TEXT,
                state TEXT NOT NULL CHECK (state IN ('pending', 'done', 'failed')),
                reason TEXT,
                created_at INTEGER NOT NULL,
                kind TEXT NOT NULL DEFAULT 'rent' CHECK (kind IN ('rent', 'end')),
                run TEXT REFERENCES runs (id)
            ) STRICT;
            PRAGMA user_version = 9;",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO machines (name, kind, hub, worker_id, address, pin, key, state, served, created_at)
             VALUES (?1, 'added', '', 'w-old', '192.168.1.20:8443', ?2, '/tmp/owner.pem', 'ready', 1, 1000)",
            params!["legacy-box", vec![0xABu8; 32]],
        )
        .unwrap();
    }

    // Opening with the upgraded `Store` adds `addresses` and `tier` cleanly with zero data loss.
    let store = Store::open(&db_path).unwrap();
    let legacy = store.machine("legacy-box").unwrap().expect("legacy row preserved");
    assert_eq!(legacy.kind, MachineKind::Peer);
    assert_eq!(legacy.tier, None);
    let legacy_ep = legacy.endpoint.expect("legacy endpoint preserved");
    assert_eq!(legacy_ep.address, "192.168.1.20:8443");
    assert!(legacy_ep.addresses.is_empty());

    // Inserting a new Peer row into the upgraded legacy table satisfies the existing CHECK constraint
    // and persists `addresses` and `tier` faithfully.
    let peer = MachineRow {
        name: "desktop-5090".into(),
        kind: MachineKind::Peer,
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
