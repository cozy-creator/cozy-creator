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

#[test]
fn legacy_calcifer_lock_holder_is_discovered_during_upgrade() {
    let dir = tempfile::tempdir().unwrap();
    let home = Home::under(dir.path());
    home.open().unwrap();
    std::fs::create_dir_all(home.calcifer()).unwrap();
    let legacy_lock = LockFile::new(home.legacy_calcifer_lock());
    let held = legacy_lock.lock(LockKind::Exclusive).unwrap();
    let holder = Holder {
        address: "127.0.0.1:8818".parse().unwrap(),
        token: "legacy-token".into(),
        pid: std::process::id(),
        version: "0.28.0".into(),
        started_at_ms: 42,
    };
    held.publish(&serde_json::to_vec(&holder).unwrap()).unwrap();

    let client = Client(Arc::new(Inner {
        http: tensorfs::fetch::http(&[]).unwrap().no_proxy().build().unwrap(),
        home: home.clone(),
        user_home: dir.path().to_owned(),
        json: true,
        holder: Mutex::new(None),
    }));
    assert!(client.record() == Some(holder.clone()));
    assert!(!client.lock_free());
    assert_eq!(client.active_lock_path(), home.legacy_calcifer_lock());
    assert!(matches!(client.lock_state(), Lock::Held(found) if found == holder));

    // Once primary runtime_dir/calcifer.lock.holder exists, primary takes precedence.
    std::fs::create_dir_all(home.runtime_dir()).unwrap();
    let primary_lock = LockFile::new(home.calcifer_lock());
    let primary_held = primary_lock.lock(LockKind::Exclusive).unwrap();
    let newer = Holder {
        token: "primary-token".into(),
        version: ::api::VERSION.into(),
        ..holder
    };
    primary_held
        .publish(&serde_json::to_vec(&newer).unwrap())
        .unwrap();
    assert!(client.record() == Some(newer));
    assert_eq!(client.active_lock_path(), home.calcifer_lock());
    drop(primary_held);
    drop(held);
}

#[test]
fn installed_migrates_legacy_cozy_bin_recording_to_canonical_local_bin() {
    let dir = tempfile::tempdir().unwrap();
    let home = Home::under(dir.path());
    home.open().unwrap();
    let legacy = home.legacy_binary();
    let canonical = home.binary();
    std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
    std::fs::write(&legacy, b"old-binary").unwrap();
    std::fs::write(home.installed(), legacy.to_string_lossy().as_bytes()).unwrap();
    assert_eq!(installed(&home).unwrap(), legacy);

    std::fs::create_dir_all(canonical.parent().unwrap()).unwrap();
    std::fs::write(&canonical, b"canonical-binary").unwrap();
    assert_eq!(installed(&home).unwrap(), canonical);
    assert_eq!(
        std::fs::read_to_string(home.installed()).unwrap().trim(),
        canonical.to_string_lossy().as_ref()
    );
}
