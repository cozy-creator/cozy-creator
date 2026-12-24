use super::*;
use std::{collections::BTreeMap, io::Read as _, net::TcpListener};

struct Captured {
    request: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn put(body: &[u8], start: u64, total: u64, complete: bool) -> Captured {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let want = body.len();
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut raw = Vec::new();
        let mut buf = [0; 1024];
        let end = loop {
            let n = socket.read(&mut buf).unwrap();
            assert_ne!(n, 0);
            raw.extend_from_slice(&buf[..n]);
            if let Some(end) = raw.windows(4).position(|part| part == b"\r\n\r\n") {
                break end + 4;
            }
            assert!(raw.len() < 64 << 10);
        };
        let head = String::from_utf8(raw[..end].to_vec()).unwrap();
        let mut lines = head.lines();
        let request = lines.next().unwrap().to_owned();
        let headers = lines.filter_map(|line| line.split_once(':'))
            .map(|(key, value)| (key.to_ascii_lowercase(), value.trim().to_owned())).collect();
        while raw.len() - end < want {
            let n = socket.read(&mut buf).unwrap();
            assert_ne!(n, 0);
            raw.extend_from_slice(&buf[..n]);
        }
        let status = if complete { "201 Created" } else { "204 No Content" };
        write!(socket, "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
        Captured { request, headers, body: raw[end..].to_vec() }
    });
    let dir = tempfile::tempdir().unwrap();
    let client = Client(Arc::new(Inner {
        http: tensorfs::fetch::http(&[]).unwrap().no_proxy().build().unwrap(),
        home: Home::under(dir.path()),
        user_home: dir.path().to_owned(),
        json: true,
        holder: Mutex::new(Some(Holder {
            address, token: "fixture-token".into(), pid: std::process::id(),
            version: ::api::VERSION.into(), started_at_ms: 0,
        })),
    }));
    let digest = Digest::of(if total == 0 { b"" } else { b"hello" });
    assert_eq!(client.put_part(&digest, bytes::Bytes::copy_from_slice(body), start, total).await.unwrap(), complete);
    let captured = server.join().unwrap();
    assert_eq!(captured.request, format!("PUT /v1/files/{digest} HTTP/1.1"));
    assert_eq!(captured.body, body);
    assert_eq!(captured.headers.get("content-type").map(String::as_str), Some("application/octet-stream"));
    assert!(!captured.headers.contains_key("transfer-encoding"));
    captured
}

#[tokio::test]
async fn xs159_empty_file_put_names_its_zero_length() {
    let sent = put(b"", 0, 0, true).await;
    assert_eq!(sent.headers.get("content-length").map(String::as_str), Some("0"));
    assert!(!sent.headers.contains_key("content-range"));
}

#[tokio::test]
async fn xs159_nonempty_file_put_keeps_its_whole_length() {
    let sent = put(b"hello", 0, 5, true).await;
    assert_eq!(sent.headers.get("content-length").map(String::as_str), Some("5"));
    assert!(!sent.headers.contains_key("content-range"));
}

#[tokio::test]
async fn xs159_resumed_file_put_keeps_its_range_and_part_length() {
    let sent = put(b"lo", 3, 5, false).await;
    assert_eq!(sent.headers.get("content-length").map(String::as_str), Some("2"));
    assert_eq!(sent.headers.get("content-range").map(String::as_str), Some("bytes 3-4/5"));
}

#[tokio::test]
async fn download_verified_preserves_existing_file_on_hash_mismatch_and_replaces_on_match() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut socket, _) = listener.accept().unwrap();
            let mut buf = [0; 1024];
            let _ = socket.read(&mut buf).unwrap();
            let body = b"fresh-payload";
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            socket.write_all(body).unwrap();
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let client = Client(Arc::new(Inner {
        http: tensorfs::fetch::http(&[]).unwrap().no_proxy().build().unwrap(),
        home: Home::under(dir.path()),
        user_home: dir.path().to_owned(),
        json: true,
        holder: Mutex::new(Some(Holder {
            address,
            token: "fixture-token".into(),
            pid: std::process::id(),
            version: ::api::VERSION.into(),
            started_at_ms: 0,
        })),
    }));
    let dest = dir.path().join("output.bin");
    std::fs::write(&dest, b"existing-good-output").unwrap();

    // Wrong digest must fail BEFORE persisting, leaving existing file untouched.
    let wrong = Digest::of(b"different-content");
    let err = client
        .download_verified("/v1/files/out", &dest, &wrong, &|_, _| {})
        .await
        .unwrap_err();
    assert_eq!(err.code, "download_mismatch");
    assert_eq!(std::fs::read(&dest).unwrap(), b"existing-good-output");

    // Matching digest replaces destination cleanly.
    let right = Digest::of(b"fresh-payload");
    let written = client
        .download_verified("/v1/files/out", &dest, &right, &|_, _| {})
        .await
        .unwrap();
    assert_eq!(written, b"fresh-payload".len() as u64);
    assert_eq!(std::fs::read(&dest).unwrap(), b"fresh-payload");
    server.join().unwrap();
}

#[test]
fn lock_free_probe_uses_shared_lock_without_deleting_holder_record() {
    let dir = tempfile::tempdir().unwrap();
    let home = Home::under(dir.path());
    home.open().unwrap();
    std::fs::create_dir_all(home.runtime_dir()).unwrap();
    let lock = LockFile::new(home.calcifer_lock());
    let held = lock.lock(LockKind::Exclusive).unwrap();
    held.publish(b"{\"pid\":1}").unwrap();
    // Simulate a holder record remaining on disk when checking lock_free.
    let holder_path = home.calcifer_lock().with_extension("lock.holder");
    let client = Client(Arc::new(Inner {
        http: tensorfs::fetch::http(&[]).unwrap().no_proxy().build().unwrap(),
        home,
        user_home: dir.path().to_owned(),
        json: true,
        holder: Mutex::new(None),
    }));
    assert!(!client.lock_free(), "lock held exclusively must report not free");
    assert!(holder_path.exists());
    // Keep the file open without deleting holder (simulates holder still publishing).
    let file = held.keep();
    drop(file);
    assert!(client.lock_free(), "unlocked file must report free");
    assert!(holder_path.exists(), "shared lock_free probe must not unlink holder record");
}

#[tokio::test]
async fn workflow_events_reconnects_after_premature_close_and_dedups_by_seq() {
    use api::calcifer::WorkflowStatus;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();

    let running_state = WorkflowState {
        id: "wf-resumable".into(),
        name: "guest.wasm".into(),
        status: WorkflowStatus::Running,
        wasm_sha256: "a".repeat(64),
        started_at_ms: 1000,
        machine: Some("leviathan".into()),
        ..Default::default()
    };
    let done_state = WorkflowState {
        status: WorkflowStatus::Succeeded,
        finished_at_ms: Some(2000),
        result: Some("{\"children\":2}".into()),
        ..running_state.clone()
    };
    let ev1 = WorkflowEvent {
        seq: 1,
        at_ms: 1000,
        kind: WorkflowEventKind::Status {
            state: running_state,
        },
    };
    let ev2 = WorkflowEvent {
        seq: 2,
        at_ms: 1001,
        kind: WorkflowEventKind::Step {
            target: "flux.3-klein/generate_turbo".into(),
            run_id: "wf-resumable-step-1".into(),
            status: "running".into(),
        },
    };
    let ev3 = WorkflowEvent {
        seq: 3,
        at_ms: 1002,
        kind: WorkflowEventKind::Step {
            target: "flux.3-klein/generate_turbo".into(),
            run_id: "wf-resumable-step-2".into(),
            status: "running".into(),
        },
    };
    let ev4 = WorkflowEvent {
        seq: 4,
        at_ms: 2000,
        kind: WorkflowEventKind::Done { state: done_state },
    };
    let first_body = format!(
        "id: 1\ndata: {}\n\nid: 2\ndata: {}\n\nid: 3\ndata: {}\n\n",
        serde_json::to_string(&ev1).unwrap(),
        serde_json::to_string(&ev2).unwrap(),
        serde_json::to_string(&ev3).unwrap(),
    );
    // Second response intentionally replays seq 3 before seq 4 (`Done`) to test dedup.
    let second_body = format!(
        "id: 3\ndata: {}\n\nid: 4\ndata: {}\n\n",
        serde_json::to_string(&ev3).unwrap(),
        serde_json::to_string(&ev4).unwrap(),
    );

    let server = std::thread::spawn(move || {
        let mut seen_requests = Vec::new();
        for body in [first_body, second_body] {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 1024];
            let end = loop {
                let n = socket.read(&mut buf).unwrap();
                assert_ne!(n, 0);
                raw.extend_from_slice(&buf[..n]);
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            seen_requests.push(String::from_utf8(raw[..end].to_vec()).unwrap());
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .unwrap();
        }
        seen_requests
    });

    let dir = tempfile::tempdir().unwrap();
    let client = Client::for_test(dir.path(), address);
    let mut events = client.workflow_events("wf-resumable", Some("leviathan"));
    let mut seqs = Vec::new();
    let mut final_status = None;
    while let Some(ev) = events.next().await {
        let ev = ev.expect("workflow reconnect should succeed");
        seqs.push(ev.seq);
        if let WorkflowEventKind::Done { state } = ev.kind {
            final_status = Some(state.status);
        }
    }

    let requests = server.join().unwrap();
    assert_eq!(seqs, vec![1, 2, 3, 4]);
    assert_eq!(final_status, Some(WorkflowStatus::Succeeded));
    assert!(
        requests[0].starts_with("GET /v1/workflows/wf-resumable?machine=leviathan "),
        "first request unexpected: {}",
        requests[0]
    );
    assert!(
        requests[1].contains("after=3")
            && requests[1].to_ascii_lowercase().contains("last-event-id: 3"),
        "reconnect must carry cursor after=3 and Last-Event-ID: 3, got:\n{}",
        requests[1]
    );
}

#[tokio::test]
async fn workflow_events_falls_back_to_terminal_snapshot_on_empty_eof() {
    use api::calcifer::WorkflowStatus;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();

    let done_state = WorkflowState {
        id: "wf-already-done".into(),
        name: "guest.wasm".into(),
        status: WorkflowStatus::Succeeded,
        wasm_sha256: "b".repeat(64),
        started_at_ms: 1000,
        finished_at_ms: Some(1500),
        machine: Some("leviathan".into()),
        ..Default::default()
    };
    let snap_json = serde_json::to_string(&done_state).unwrap();

    let server = std::thread::spawn(move || {
        // 1st request: SSE stream closes immediately with 0 events.
        let (mut socket, _) = listener.accept().unwrap();
        let mut buf = [0u8; 1024];
        let _ = socket.read(&mut buf).unwrap();
        write!(
            socket,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        .unwrap();

        // 2nd request: JSON snapshot returns terminal `Succeeded` state.
        let (mut socket, _) = listener.accept().unwrap();
        let _ = socket.read(&mut buf).unwrap();
        write!(
            socket,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            snap_json.len(),
            snap_json
        )
        .unwrap();
    });

    let dir = tempfile::tempdir().unwrap();
    let client = Client::for_test(dir.path(), address);
    let mut events = client.workflow_events("wf-already-done", Some("leviathan"));
    let ev = events
        .next()
        .await
        .expect("expected synthesized Done event")
        .expect("snapshot fallback should succeed");
    assert!(matches!(
        ev.kind,
        WorkflowEventKind::Done { ref state } if state.status == WorkflowStatus::Succeeded
    ));
    assert!(events.next().await.is_none());
    server.join().unwrap();
}
