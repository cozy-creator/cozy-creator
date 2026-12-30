use super::*;
use std::{collections::BTreeMap, io::Read as _, net::{TcpListener, TcpStream}, sync::atomic::{AtomicBool, AtomicUsize, Ordering}};

#[derive(Clone)]
struct Request {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

fn read(socket: &mut TcpStream) -> Request {
    socket.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut bytes = Vec::new();
    let mut buffer = [0; 4096];
    let end = loop {
        let n = socket.read(&mut buffer).unwrap();
        assert!(n > 0);
        bytes.extend_from_slice(&buffer[..n]);
        if let Some(at) = bytes.windows(4).position(|part| part == b"\r\n\r\n") { break at + 4; }
    };
    let head = String::from_utf8(bytes[..end].to_vec()).unwrap();
    let mut lines = head.lines();
    let mut target = lines.next().unwrap().split_whitespace();
    let method = target.next().unwrap().to_owned();
    let path = target.next().unwrap().to_owned();
    let headers: BTreeMap<String, String> = lines.filter_map(|line| line.split_once(':'))
        .map(|(key, value)| (key.to_ascii_lowercase(), value.trim().to_owned())).collect();
    let length = headers.get("content-length").and_then(|value| value.parse().ok()).unwrap_or(0);
    while bytes.len() - end < length {
        let n = socket.read(&mut buffer).unwrap();
        assert!(n > 0);
        bytes.extend_from_slice(&buffer[..n]);
    }
    Request { method, path, headers, body: bytes[end..end + length].to_vec() }
}

struct Reply {
    status: &'static str,
    body: String,
    content_type: &'static str,
    headers: Vec<(&'static str, &'static str)>,
}

impl Reply {
    fn json(body: serde_json::Value) -> Self {
        Self { status: "200 OK", body: body.to_string(), content_type: "application/json", headers: vec![] }
    }

    fn restarting() -> Self {
        Self { status: "503 Service Unavailable", body: "restarting".into(), content_type: "text/plain", headers: vec![("Retry-After", "0")] }
    }

    fn event(body: serde_json::Value) -> Self {
        Self { status: "200 OK", body: format!("data: {body}\n\n"), content_type: "text/event-stream", headers: vec![] }
    }
}

struct Fixture {
    client: Client,
    seen: Arc<Mutex<Vec<Request>>>,
    stop: Arc<AtomicBool>,
    server: Option<std::thread::JoinHandle<()>>,
    _claim: Arc<platform::lock::Held>,
    _home: tempfile::TempDir,
}

fn fixture_status(os_user: String) -> serde_json::Value {
    serde_json::to_value(api::calcifer::CalciferStatus {
        version: ::api::version().into(),
        os: std::env::consts::OS.into(),
        local_usable: false,
        signed_in: false,
        heap_bytes: 0,
        home: PathBuf::new(),
        os_user,
    })
    .unwrap()
}

impl Fixture {
    fn new(answer: impl FnMut(&Request, &platform::lock::Held, &Holder) -> Option<Reply> + Send + 'static) -> Self {
        let os_user = platform::net::User::current().map(|user| user.to_string()).unwrap_or_default();
        Self::with_status(fixture_status(os_user), answer)
    }

    fn with_status(
        status: serde_json::Value,
        mut answer: impl FnMut(&Request, &platform::lock::Held, &Holder) -> Option<Reply> + Send + 'static,
    ) -> Self {
        let home = tempfile::tempdir().unwrap();
        let paths = Home::under(home.path());
        paths.open().unwrap();
        std::fs::create_dir_all(paths.calcifer()).unwrap();
        std::fs::create_dir_all(paths.runtime_dir()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let holder = Holder { address: listener.local_addr().unwrap(), token: "first-token".into(), pid: std::process::id(), version: ::api::version().into(), started_at_ms: 1 };
        let claim = Arc::new(LockFile::new(paths.calcifer_lock()).lock(LockKind::Exclusive).unwrap());
        claim.publish(&serde_json::to_vec(&holder).unwrap()).unwrap();
        let client = Client(Arc::new(Inner {
            http: tensorfs::fetch::http(&[]).unwrap().no_proxy().build().unwrap(),
            home: paths, user_home: home.path().into(), json: true, holder: Mutex::new(Some(holder.clone())),
        }));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (recorded, stopping, claimed) = (seen.clone(), stop.clone(), claim.clone());
        let server = std::thread::spawn(move || {
            while !stopping.load(Ordering::Acquire) {
                let (mut socket, _) = match listener.accept() {
                    Ok(socket) => socket,
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                    Err(error) => panic!("fixture accept: {error}"),
                };
                socket.set_nonblocking(false).unwrap();
                let request = read(&mut socket);
                let reply = if request.path == "/v1/status" {
                    Some(Reply::json(status.clone()))
                } else { answer(&request, &claimed, &holder) };
                recorded.lock().unwrap().push(request);
                if let Some(reply) = reply {
                    let headers: String = reply.headers.iter().map(|(key, value)| format!("{key}: {value}\r\n")).collect();
                    let _ = write!(socket, "HTTP/1.1 {}\r\nContent-Length: {}\r\nContent-Type: {}\r\n{headers}Connection: close\r\n\r\n{}", reply.status, reply.body.len(), reply.content_type, reply.body);
                }
            }
        });
        Self { client, seen, stop, server: Some(server), _claim: claim, _home: home }
    }

    fn requests(&self) -> Vec<Request> {
        self.seen.lock().unwrap().iter().filter(|request| request.path != "/v1/status").cloned().collect()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(server) = self.server.take() { let _ = server.join(); }
    }
}

#[tokio::test]
async fn download_progress_reports_written_bytes_and_total_including_empty_files() {
    let fixture = Fixture::new(|request, _, _| Some(Reply {
        status: "200 OK",
        body: if request.path == "/v1/empty" { String::new() } else { "abcdé".into() },
        content_type: "application/octet-stream",
        headers: vec![],
    }));
    for (path, expected) in [("/v1/file", "abcdé".as_bytes()), ("/v1/empty", b"".as_slice())] {
        let destination = fixture._home.path().join("download");
        let observed = Mutex::new(Vec::new());
        let written = fixture.client.download_progress(path, &destination, &|done, total| {
            observed.lock().unwrap().push((done, total));
        }).await.unwrap();
        let count = expected.len() as u64;
        assert_eq!(written, count);
        assert_eq!(std::fs::read(destination).unwrap(), expected);
        let observed = observed.into_inner().unwrap();
        assert_eq!(observed.first(), Some(&(0, Some(count))));
        assert_eq!(observed.last(), Some(&(count, Some(count))));
        assert!(observed.iter().all(|(_, total)| *total == Some(count)));
        assert!(observed.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    }
}

#[tokio::test]
async fn raw_503_retries_and_reads_the_rotated_holder_token() {
    let mut attempt = 0;
    let fixture = Fixture::new(move |_, claim, original| {
        attempt += 1;
        if attempt == 1 {
            claim.publish(&serde_json::to_vec(&Holder { token: "new-token".into(), started_at_ms: 2, ..original.clone() }).unwrap()).unwrap();
            Some(Reply::restarting())
        } else { Some(Reply::json(serde_json::json!({"ok": true}))) }
    });
    let result: serde_json::Value = fixture.client.get("/v1/test").await.unwrap();
    assert_eq!(result["ok"], true);
    let sent = fixture.requests();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0].headers["authorization"], "Bearer first-token");
    assert_eq!(sent[1].headers["authorization"], "Bearer new-token");
}

struct CountedBody(Arc<AtomicUsize>);
impl Serialize for CountedBody {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let value = self.0.fetch_add(1, Ordering::Relaxed);
        serde_json::json!({"value": value}).serialize(serializer)
    }
}

#[tokio::test]
async fn accepted_lost_reply_replays_the_same_key_and_body() {
    let mut attempt = 0;
    let fixture = Fixture::new(move |_, _, _| {
        attempt += 1;
        (attempt > 1).then(|| Reply::json(serde_json::json!({"run": "same-run"})))
    });
    let encoded = Arc::new(AtomicUsize::new(0));
    let result: serde_json::Value = fixture.client.post("/v1/runs", &CountedBody(encoded.clone()), Some("same-key")).await.unwrap();
    assert_eq!(result["run"], "same-run");
    let sent = fixture.requests();
    assert_eq!(sent.len(), 2);
    assert_eq!(encoded.load(Ordering::Relaxed), 1);
    assert_eq!(sent[0].body, sent[1].body);
    assert_eq!(sent[0].headers["idempotency-key"], "same-key");
    assert_eq!(sent[1].headers["idempotency-key"], "same-key");
}

#[tokio::test]
async fn permanent_refusals_and_unsafe_posts_are_not_retried() {
    for (status, kind, code) in [("403 Forbidden", Kind::Forbidden, "denied"), ("503 Service Unavailable", Kind::Capacity, "no_capacity")] {
        let fixture = Fixture::new(move |_, _, _| Some(Reply {
            status, body: serde_json::to_string(&Envelope { error: Error::new(kind, code, "permanent refusal") }).unwrap(),
            content_type: "application/json", headers: vec![],
        }));
        let error = fixture.client.get::<serde_json::Value>("/v1/test").await.unwrap_err();
        assert_eq!(error.code, code);
        assert_eq!(fixture.requests().len(), 1);
    }
    let fixture = Fixture::new(|_, _, _| Some(Reply::restarting()));
    let error = fixture.client.post::<_, serde_json::Value>("/v1/unsafe", &serde_json::json!({}), None).await.unwrap_err();
    assert!(error.remedy.as_deref().unwrap().contains("check whether the operation completed"));
    assert_eq!(fixture.requests().len(), 1);
    let fixture = Fixture::new(|_, _, _| None);
    assert!(fixture.client.post::<_, serde_json::Value>("/v1/unsafe", &serde_json::json!({}), None).await.is_err());
    assert_eq!(fixture.requests().len(), 1);
}

#[tokio::test]
async fn persistent_503_stops_after_five_attempts() {
    let fixture = Fixture::new(|_, _, _| Some(Reply::restarting()));
    let error = fixture.client.get::<serde_json::Value>("/v1/test").await.unwrap_err();
    assert_eq!(error.code, "calcifer_unavailable");
    assert!(error.message.contains("after 5 attempts"));
    assert_eq!(fixture.requests().len(), 5);
}

#[tokio::test]
async fn vault_private_creation_omits_the_response_cache_key() {
    let fixture = Fixture::new(|_, _, _| Some(Reply::json(serde_json::json!({"created":true}))));
    let result: serde_json::Value = fixture.client.private_post("/v1/projects", &serde_json::json!({"passphrase":"synthetic"})).await.unwrap();
    assert_eq!(result["created"], true);
    let requests = fixture.requests();
    assert_eq!(requests.len(), 1);
    assert!(!requests[0].headers.contains_key("idempotency-key"));
}

#[tokio::test]
async fn vault_private_creation_does_not_replay_a_lost_reply() {
    let fixture = Fixture::new(|_, _, _| None);
    assert!(fixture.client.private_post::<_, serde_json::Value>("/v1/projects", &serde_json::json!({"passphrase":"synthetic"})).await.is_err());
    let requests = fixture.requests();
    assert_eq!(requests.len(), 1);
    assert!(!requests[0].headers.contains_key("idempotency-key"));
}

#[tokio::test]
async fn credentials_are_refreshed_only_when_the_holder_changed() {
    for rotate in [false, true] {
        let mut attempt = 0;
        let fixture = Fixture::new(move |_, claim, original| {
            attempt += 1;
            if rotate && attempt > 1 { return Some(Reply::json(serde_json::json!({"ok":true}))); }
            if rotate {
                claim.publish(&serde_json::to_vec(&Holder { token: "new-token".into(), started_at_ms: 2, ..original.clone() }).unwrap()).unwrap();
            }
            Some(Reply { status: "401 Unauthorized", body: serde_json::to_string(&Envelope {
                error: Error::new(Kind::Credential, "unauthenticated", "sign-in required"),
            }).unwrap(), content_type: "application/json", headers: vec![] })
        });
        let result = fixture.client.get::<serde_json::Value>("/v1/test").await;
        assert_eq!(result.is_ok(), rotate);
        let sent = fixture.requests();
        assert_eq!(sent.len(), if rotate { 2 } else { 1 });
        if rotate { assert_eq!(sent[1].headers["authorization"], "Bearer new-token"); }
    }
}

#[tokio::test]
async fn follower_reconnects_with_the_same_run_and_durable_cursor() {
    let mut attempt = 0;
    let fixture = Fixture::new(move |_, _, _| {
        attempt += 1;
        Some(match attempt {
            1 => Reply::event(serde_json::json!({"type":"run.log", "sequence_number":7, "at_ms":0, "level":"info", "text":"before restart"})),
            2 => Reply::restarting(),
            _ => Reply::event(serde_json::json!({"type":"run.completed", "sequence_number":8, "run":{
                "id":"same-run", "number":1, "kind":"call", "target":"test/echo", "hub":"https://example.test", "machine":null, "status":"completed", "created_at_ms":0
            }})),
        })
    });
    let mut events = fixture.client.events(&crate::calcifer_client::RunAddress { project: None, run: "same-run".into() }, 0);
    assert_eq!(events.next().await.unwrap().unwrap().sequence_number(), Some(7));
    assert!(matches!(events.next().await.unwrap().unwrap(), Event::Completed { sequence_number: 8, .. }));
    assert!(events.next().await.is_none());
    let paths: Vec<_> = fixture.requests().into_iter().map(|request| request.path).collect();
    assert_eq!(paths, ["/v1/runs/same-run/events?starting_after=0", "/v1/runs/same-run/events?starting_after=7", "/v1/runs/same-run/events?starting_after=7"]);
}

fn vault_ask() -> VaultAsk {
    VaultAsk {
        action: "encrypt".into(), passphrase: Some("request-secret".into()), recovery_secret: None,
        idle_timeout_s: None, max_duration_s: None,
    }
}

fn vault_changed() -> serde_json::Value {
    serde_json::json!({
        "vault": {"encrypted": true, "state": "unlocked", "path": "/project"},
        "recovery_secret": "terminal-secret"
    })
}

#[tokio::test]
async fn vault_stream_keeps_progress_separate_from_the_final_secret() {
    let fixture = Fixture::new(|_, _, _| Some(Reply {
        status: "200 OK", content_type: "text/event-stream; charset=utf-8", headers: vec![],
        body: format!("data: {{\"type\":\"accepted\",\"action\":\"encrypt\"}}\n\n: keepalive\n\ndata: {{\"type\":\"progress\",\"phase\":\"copying\",\"files_done\":2,\"bytes_done\":128}}\n\ndata: {{\"type\":\"progress\",\"phase\":\"copying\",\"files_done\":2,\"bytes_done\":128,\"files_total\":4,\"bytes_total\":1000000}}\n\ndata: {}\n\n",
            serde_json::json!({"type":"completed", "changed":vault_changed()})),
    }));
    let mut progress = Vec::new();
    let answer = fixture.client.vault("/v1/projects/project/vault", &vault_ask(), |event| {
        progress.push(match event {
            VaultProgress::Accepted { action } => format!("accepted {action}"),
            VaultProgress::Notice { message } => format!("notice {message}"),
            VaultProgress::Progress { phase, files_done, bytes_done, files_total, bytes_total } => format!("{phase} {files_done}/{files_total} {bytes_done}/{bytes_total}"),
        });
    }).await.unwrap();
    assert_eq!(progress, ["accepted encrypt", "copying 2/0 128/0", "copying 2/4 128/1000000"]);
    assert_eq!(answer.changed.recovery_secret.as_deref(), Some("terminal-secret"));
    let requests = fixture.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "PUT");
    assert!(requests[0].path.starts_with("/v1/projects/project/vault/operations/p3_cli-"));
    assert_eq!(requests[0].headers["authorization"], "Bearer first-token");
    assert_eq!(requests[0].headers["accept"], "text/event-stream");
    assert!(!requests[0].headers.contains_key("idempotency-key"));
}

#[tokio::test]
async fn vault_unreadable_event_never_discloses_partial_data() {
    let fixture = Fixture::new(|_, _, _| Some(Reply {
        status: "200 OK", content_type: "text/event-stream", headers: vec![],
        body: "data: {\"type\":\"completed\",\"changed\":\"terminal-secret\"}\n\n".into(),
    }));
    let error = fixture.client.vault("/v1/projects/project/vault", &vault_ask(), |_| {}).await.err().unwrap();
    assert_eq!(error.code, "vault_stream_interrupted");
    assert!(error.remedy.as_deref().unwrap().contains("status"));
    assert!(!serde_json::to_string(&error).unwrap().contains("terminal-secret"));
    assert_eq!(fixture.requests().len(), 1);
}

#[tokio::test]
async fn vault_disconnect_reattaches_to_the_same_operation_and_admits_once() {
    let admitted = Arc::new(AtomicUsize::new(0));
    let count = admitted.clone();
    let mut operation = None;
    let fixture = Fixture::new(move |request, _, _| {
        if let Some(path) = &operation {
            assert_eq!(&request.path, path);
            return Some(Reply::event(serde_json::json!({"type":"completed", "changed":vault_changed()})));
        }
        count.fetch_add(1, Ordering::Relaxed);
        operation = Some(request.path.clone());
        Some(Reply::event(serde_json::json!({"type":"accepted", "action":"encrypt"})))
    });
    let answer = fixture.client.vault("/v1/projects/project/vault", &vault_ask(), |_| {}).await.unwrap();
    assert_eq!(answer.changed.recovery_secret.as_deref(), Some("terminal-secret"));
    assert_eq!(admitted.load(Ordering::Relaxed), 1);
    let requests = fixture.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].method, "PUT");
    assert_eq!(requests[0].path, requests[1].path);
    assert_eq!(requests[0].body, requests[1].body);
}

#[tokio::test]
async fn vault_expired_operation_never_falls_back_to_a_new_mutation() {
    let mut attempts = 0;
    let fixture = Fixture::new(move |_, _, _| {
        attempts += 1;
        Some(if attempts == 1 {
            Reply::event(serde_json::json!({"type":"accepted", "action":"encrypt"}))
        } else {
            Reply {
                status: "404 Not Found", content_type: "application/json", headers: vec![],
                body: serde_json::json!({"error":Error::not_found("vault_operation_expired", "result no longer available")}).to_string(),
            }
        })
    });
    let error = fixture.client.vault("/v1/projects/project/vault", &vault_ask(), |_| {}).await.err().unwrap();
    assert_eq!(error.code, "vault_operation_expired");
    let requests = fixture.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests.iter().all(|request| request.method == "PUT"));
    assert_eq!(requests[0].path, requests[1].path);
}

#[tokio::test]
async fn vault_failed_event_preserves_the_typed_refusal_without_retry() {
    let refusal = Error::conflict("project_busy", "a project request is still running");
    let sent = refusal.clone();
    let fixture = Fixture::new(move |_, _, _| Some(Reply::event(serde_json::json!({
        "type":"failed", "error":sent
    }))));
    let error = fixture.client.vault("/v1/projects/project/vault", &vault_ask(), |_| {}).await.err().unwrap();
    assert_eq!(error, refusal);
    let methods: Vec<_> = fixture.requests().into_iter().map(|request| request.method).collect();
    assert_eq!(methods, ["PUT", "DELETE"]);
}

fn context(fixture: &Fixture, home: &std::path::Path, json: bool) -> Context {
    let loaded = api::config::Loaded { config: Default::default(), home: Home::under(home), user_home: home.into(), warnings: vec![] };
    Context::new(json, false, false, loaded, output::Term::detect()).with_calcifer(fixture.client.clone())
}

/// `cozy vault recovery`, with `more` on its line, against `fixture`'s Calcifer: what it comes to, and what it asked for but to read.
async fn recovery(fixture: &Fixture, json: bool, more: &[&str]) -> (Result<std::process::ExitCode, Error>, Vec<String>) {
    #[derive(clap::Parser)]
    struct Vault { #[command(flatten)] args: crate::project::vault::Args }
    let home = tempfile::tempdir().unwrap();
    let line = ["vault", "--directory", "/project", "recovery"].iter().chain(more);
    let answer = crate::project::vault::exec(&context(fixture, home.path(), json), <Vault as clap::Parser>::parse_from(line).args).await;
    let asked: Vec<_> = fixture.requests().into_iter().filter(|request| request.method != "GET").collect();
    assert!(asked.iter().all(|request| request.path == asked[0].path));
    (answer, asked.into_iter().map(|request| request.method).collect())
}

/// Calcifer is told a new recovery secret was read once it's shown here, or saved where it was asked for, and not before. It's told once,
/// whether it hears it or not.
#[tokio::test]
async fn a_new_recovery_secret_is_kept_until_it_was_shown_or_saved() {
    let out = tempfile::tempdir().unwrap();
    for case in ["shown", "json", "unheard", "saved", "not saved"] {
        let (file, saves, kept) = (out.path().join(case), case.contains("saved"), case == "not saved");
        let saved = Arc::new(Mutex::new(None));
        let (at, seen) = (file.clone(), saved.clone());
        let fixture = Fixture::new(move |request, _, _| match request.method.as_str() {
            "GET" => Some(Reply::json(vault_changed()["vault"].clone())),
            "PUT" => {
                // Another file takes its name meanwhile.
                if kept { std::fs::write(&at, "other").unwrap(); }
                Some(Reply::event(serde_json::json!({"type":"completed", "changed":vault_changed()})))
            }
            _ => {
                *seen.lock().unwrap() = std::fs::read_to_string(&at).ok();
                (case != "unheard").then(|| Reply { status: "204 No Content", body: String::new(), content_type: "text/plain", headers: vec![] })
            }
        });
        let more = if saves { vec!["--recovery-out", file.to_str().unwrap()] } else { vec![] };
        let (answer, asked) = recovery(&fixture, case == "json", &more).await;
        assert_eq!(answer.is_err(), kept, "{case}");
        assert_eq!(asked, if kept { vec!["PUT"] } else { vec!["PUT", "DELETE"] }, "{case}");
        assert_eq!(saved.lock().unwrap().as_deref(), (saves && !kept).then_some("terminal-secret\n"), "{case}");
    }
}

/// Nor is it told once the command's output is closed, which is said, also for a new project's. In a process of its own, whose output closes
/// as it runs.
#[tokio::test]
async fn a_new_recovery_secret_is_kept_when_the_output_closed() {
    use std::io::{BufRead as _, Write as _};
    let Some(said) = std::env::var_os("COZY_CLOSED_OUTPUT_FIXTURE") else {
        let dir = tempfile::tempdir().unwrap();
        let mut ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "calcifer_client::restart_tests::a_new_recovery_secret_is_kept_when_the_output_closed", "--nocapture"])
            .env("COZY_CLOSED_OUTPUT_FIXTURE", dir.path().join("said")).stdout(std::process::Stdio::piped()).spawn().unwrap();
        let mut lines = io::BufReader::new(ran.stdout.take().unwrap()).lines();
        assert!(lines.any(|line| line.unwrap() == "closes"));
        drop(lines);
        ran.wait().unwrap();
        return assert_eq!(std::fs::read_to_string(dir.path().join("said")).unwrap(), "vault_recovery_unshown PUT, vault_recovery_unshown");
    };
    while writeln!(io::stdout(), "closes").is_ok() {}
    let fixture = Fixture::new(|_, _, _| Some(Reply::event(serde_json::json!({"type":"completed", "changed":vault_changed()}))));
    let (answer, asked) = recovery(&fixture, true, &[]).await;
    let home = tempfile::tempdir().unwrap();
    let (project, passphrase) = (home.path().join("film"), home.path().join("passphrase"));
    std::fs::write(&passphrase, "a new project's passphrase").unwrap();
    let opened = serde_json::json!({"id":"one", "code":"Proof1234", "key":"FI", "path":project, "name":"film", "recovery_secret":"terminal-secret"});
    let fixture = Fixture::new(move |request, _, _| Some(Reply::json(if request.method == "POST" { opened.clone() } else { vault_changed()["vault"].clone() })));
    #[derive(clap::Parser)]
    struct Line { #[command(flatten)] args: crate::project::New }
    let line = ["new", project.to_str().unwrap(), "--passphrase-file", passphrase.to_str().unwrap()];
    let made = crate::project::create(&context(&fixture, home.path(), true), <Line as clap::Parser>::parse_from(line).args).await;
    assert!(fixture.requests().iter().any(|request| request.method == "POST"));
    let [answer, made] = [answer, made].map(|ended| ended.map_or_else(|error| error.code.clone(), |_| "done".into()));
    std::fs::write(said, format!("{answer} {}, {made}", asked.join(" "))).unwrap();
}

// Legacy `POST /v1/projects/{id}/vault` fallback (`legacy_vault`) was removed in commit
// `bcd620f773`; `Client::vault` now refuses `unknown_route` directly instead of falling back.
#[tokio::test]
async fn vault_unknown_route_refuses_without_legacy_post_fallback() {
    let fixture = Fixture::new(|request, _, _| Some(if request.path.contains("/operations/") {
        Reply {
            status: "404 Not Found", content_type: "application/json", headers: vec![],
            body: serde_json::json!({"error":Error::not_found("unknown_route", "Calcifer does not serve this route")}).to_string(),
        }
    } else { Reply::json(vault_changed()) }));
    let mut progress = 0;
    let error = fixture.client.vault("/v1/projects/project/vault", &vault_ask(), |_| progress += 1).await.err().unwrap();
    assert_eq!(error.code, "unknown_route");
    assert_eq!(progress, 0);
    let requests = fixture.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "PUT");
    assert!(requests[0].path.starts_with("/v1/projects/project/vault/operations/p3_cli-"));
}

// cl-1066 (commit `6587f51158`): passphrases and recovery secrets never leave for another OS
// account's Calcifer; `own_account()` refuses before the vault PUT is sent.
#[tokio::test]
async fn vault_refuses_secret_to_other_account_without_sending_put() {
    let other_user = format!(
        "other-{}",
        platform::net::User::current().map(|user| user.to_string()).unwrap_or_default()
    );
    let fixture = Fixture::with_status(fixture_status(other_user), |_, _, _| {
        panic!("vault PUT must not be sent when /v1/status reports another OS account")
    });
    let error = fixture.client.vault("/v1/projects/project/vault", &vault_ask(), |_| {}).await.err().unwrap();
    assert_eq!(error.code, "secret_other_account");
    assert!(fixture.requests().is_empty());
}

#[tokio::test]
async fn vault_lost_put_headers_never_turn_a_retry_into_a_legacy_mutation() {
    let mut attempts = 0;
    let fixture = Fixture::new(move |request, _, _| {
        attempts += 1;
        if attempts == 1 { return None; } // Admitted, but no response headers reached the client.
        Some(if request.path.contains("/operations/") {
            Reply {
                status: "404 Not Found", content_type: "application/json", headers: vec![],
                body: serde_json::json!({"error":Error::not_found("unknown_route", "old controller after restart")}).to_string(),
            }
        } else { Reply::json(vault_changed()) })
    });
    let error = fixture.client.vault("/v1/projects/project/vault", &vault_ask(), |_| {}).await.err().unwrap();
    assert_eq!(error.code, "unknown_route");
    let requests = fixture.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests.iter().all(|request| request.method == "PUT"));
    assert_eq!(requests[0].path, requests[1].path);
}

#[test]
fn vault_sse_decoder_retains_fragmented_lines_and_ignores_keepalives() {
    let raw = b": alive\r\n\r\ndata: {\"type\":\"progress\",\r\ndata: \"phase\":\"copying\",\"files_done\":1,\"bytes_done\":9}\r\n\r\n";
    let mut sse = Sse::default();
    let mut decoded = Vec::new();
    for byte in raw {
        sse.push(&[*byte]);
        if let Some(data) = sse.next() { decoded.push(data); }
    }
    assert_eq!(decoded.len(), 1);
    assert!(matches!(serde_json::from_str::<VaultEvent>(&decoded[0]).unwrap(),
        VaultEvent::Progress { files_done: 1, bytes_done: 9, .. }));
}

#[tokio::test]
async fn wait_while_live_completes_cleanly_without_magic_deadline() {
    let fixture = Fixture::new(|_, _, _| Some(Reply::json(serde_json::json!({}))));
    let checks = Arc::new(AtomicUsize::new(0));
    let checks_c = checks.clone();
    fixture
        .client
        .wait_while_live(
            "Calcifer to stop",
            Some(std::process::id()),
            Duration::from_secs(60),
            || {
                let checks_c = checks_c.clone();
                async move { checks_c.fetch_add(1, Ordering::Relaxed) >= 2 }
            },
        )
        .await
        .expect("live process stopping must complete cleanly without a 30 s timeout");
    assert!(checks.load(Ordering::Relaxed) >= 3);
}

#[tokio::test]
async fn download_progress_writes_atomically_and_cleans_up_on_truncated_body() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let done_server = done.clone();
    listener.set_nonblocking(true).unwrap();
    let server = std::thread::spawn(move || {
        let mut blob_attempt = 0;
        while !done_server.load(Ordering::Acquire) {
            let (mut socket, _) = match listener.accept() {
                Ok(pair) => pair,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                Err(e) => panic!("accept: {e}"),
            };
            socket.set_nonblocking(false).unwrap();
            let req = read(&mut socket);
            if req.path == "/v1/status" {
                let _ = write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{{}}"
                );
                let _ = socket.flush();
                continue;
            }
            blob_attempt += 1;
            if blob_attempt == 1 {
                // Advertise 100 bytes, send 5 bytes, then close — forces chunk error on client.
                let _ = write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\nhello"
                );
                let _ = socket.flush();
            } else {
                let _ = write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Length: 9\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\nfinaldata"
                );
                let _ = socket.flush();
            }
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let paths = Home::under(dir.path());
    paths.open().unwrap();
    std::fs::create_dir_all(paths.calcifer()).unwrap();
    std::fs::create_dir_all(paths.runtime_dir()).unwrap();
    let holder = Holder {
        address,
        token: "tok".into(),
        pid: std::process::id(),
        version: ::api::version().into(),
        started_at_ms: 1,
    };
    let claim = LockFile::new(paths.calcifer_lock()).lock(LockKind::Exclusive).unwrap();
    claim.publish(&serde_json::to_vec(&holder).unwrap()).unwrap();
    let client = Client(Arc::new(Inner {
        http: tensorfs::fetch::http(&[]).unwrap().no_proxy().build().unwrap(),
        home: paths,
        user_home: dir.path().into(),
        json: true,
        holder: Mutex::new(Some(holder)),
    }));

    let dest_dir = tempfile::tempdir().unwrap();
    let dest = dest_dir.path().join("output.bin");
    std::fs::write(&dest, b"original").unwrap();
    let written = client.download_progress("/v1/blob", &dest, &|_, _| {}).await.unwrap();
    assert_eq!(written, 9);
    assert_eq!(std::fs::read(&dest).unwrap(), b"finaldata");
    // No leftover temp files in dest_dir.
    let entries: Vec<_> = std::fs::read_dir(dest_dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(entries, vec![std::ffi::OsString::from("output.bin")]);
    done.store(true, Ordering::Release);
    server.join().unwrap();
}

#[tokio::test]
async fn events_times_out_and_reconnects_when_stream_wedges() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let release = Arc::new(AtomicBool::new(false));
    let release_server = release.clone();
    let server = std::thread::spawn(move || {
        // First connection sends headers then stalls (never sends body bytes or closes).
        let (mut first, _) = listener.accept().unwrap();
        let req1 = read(&mut first);
        assert_eq!(req1.path, "/v1/runs/wedged/events?starting_after=0");
        write!(
            first,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
        )
        .unwrap();
        first.flush().unwrap();

        // Second connection (after client timeout + reconnect) delivers the terminal event.
        let (mut second, _) = listener.accept().unwrap();
        let req2 = read(&mut second);
        assert_eq!(req2.path, "/v1/runs/wedged/events?starting_after=0");
        let body = format!(
            "data: {}\n\n",
            serde_json::json!({
                "type": "run.completed",
                "sequence_number": 1,
                "run": {
                    "id": "wedged", "number": 1, "kind": "call", "target": "test/echo",
                    "hub": "https://example.test", "machine": null, "status": "completed", "created_at_ms": 0
                }
            })
        );
        write!(
            second,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        second.flush().unwrap();

        while !release_server.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(first);
    });
    let dir = tempfile::tempdir().unwrap();
    let client = Client(Arc::new(Inner {
        http: tensorfs::fetch::http(&[]).unwrap().no_proxy().build().unwrap(),
        home: Home::under(dir.path()),
        user_home: dir.path().into(),
        json: true,
        holder: Mutex::new(Some(Holder {
            address,
            token: "tok".into(),
            pid: std::process::id(),
            version: ::api::version().into(),
            started_at_ms: 1,
        })),
    }));
    let mut events = client.events(
        &RunAddress { project: None, run: "wedged".into() },
        0,
    );
    events.stream_timeout = Duration::from_millis(80);
    let event = events.next().await.unwrap().unwrap();
    assert!(matches!(event, Event::Completed { sequence_number: 1, .. }));
    assert!(events.next().await.is_none());
    release.store(true, Ordering::Release);
    server.join().unwrap();
}

#[tokio::test]
async fn global_run_list_skips_unreadable_and_old_schema_projects() {
    let fixture = Fixture::new(|request, _, _| {
        let path = request.path.split('?').next().unwrap_or(&request.path);
        match path {
            "/v1/projects" => Some(Reply::json(serde_json::json!({
                "projects": [
                    { "id": "old-schema", "name": "OldSchema", "path": "/tmp/old-schema", "used_at_ms": 100 },
                    { "id": "healthy", "name": "Healthy", "path": "/tmp/healthy", "used_at_ms": 99 },
                    { "id": "corrupt-db", "name": "CorruptDb", "path": "/tmp/corrupt-db", "used_at_ms": 98 },
                    { "id": "locked", "name": "Locked", "path": "/tmp/locked", "used_at_ms": 97 },
                ],
                "older": 0
            }))),
            "/v1/projects/old-schema/runs" => Some(Reply {
                status: "400 Bad Request",
                body: serde_json::json!({
                    "error": {
                        "kind": "validation",
                        "code": "project_db_version",
                        "message": "/tmp/old-schema/project.db uses schema 1, which this Cozy can't open (it opens up to schema 7)."
                    }
                })
                .to_string(),
                content_type: "application/json",
                headers: vec![],
            }),
            "/v1/projects/healthy/runs" => {
                if request.path.contains("machine=bogus") {
                    return Some(Reply {
                        status: "404 Not Found",
                        body: serde_json::json!({
                            "error": {
                                "kind": "not_found",
                                "code": "machine_not_found",
                                "message": "There's no machine named \"bogus\"."
                            }
                        })
                        .to_string(),
                        content_type: "application/json",
                        headers: vec![],
                    });
                }
                Some(Reply::json(serde_json::json!({
                    "runs": [{
                        "id": "run-healthy-1",
                        "number": 1,
                        "kind": "call",
                        "target": "test/echo",
                        "hub": "https://example.test",
                        "project": "Healthy",
                        "project_id": "healthy",
                        "machine": "ryuk",
                        "status": "completed",
                        "created_at_ms": 1_700_000_000_000_i64
                    }],
                    "older": 0,
                    "machine": "ryuk",
                    "unreadable": [],
                    "others": []
                })))
            }
            "/v1/projects/corrupt-db/runs" => Some(Reply {
                status: "503 Service Unavailable",
                body: serde_json::json!({
                    "error": {
                        "kind": "unavailable",
                        "code": "project_db",
                        "message": "Cozy couldn't use /tmp/corrupt-db/project.db: file is not a database."
                    }
                })
                .to_string(),
                content_type: "application/json",
                headers: vec![],
            }),
            "/v1/projects/locked/runs" => Some(Reply {
                status: "409 Conflict",
                body: serde_json::json!({
                    "error": {
                        "kind": "conflict",
                        "code": "project_locked",
                        "message": "The project is locked. Unlock it to see its run history."
                    }
                })
                .to_string(),
                content_type: "application/json",
                headers: vec![],
            }),
            _ => None,
        }
    });

    // Global cross-project listing (cozy run ls --all / global cozy top) skips unreadable & old-schema projects.
    let listed = crate::run::list::runs_with(&fixture.client, &crate::run::list::Query::default())
        .await
        .expect("global listing must succeed when healthy projects exist alongside old-schema/corrupt/locked ones");
    assert_eq!(listed.runs.len(), 1);
    assert_eq!(listed.runs[0].id.as_str(), "run-healthy-1");
    assert_eq!(listed.machine.as_deref(), Some("ryuk"), "later skipped projects must not clear resolved machine");
    assert_eq!(listed.unreadable.len(), 3);
    assert!(listed.unreadable.iter().any(|msg| msg.contains("uses schema 1")));
    assert!(listed.unreadable.iter().any(|msg| msg.contains("file is not a database")));
    assert!(listed.unreadable.iter().any(|msg| msg.contains("locked")));

    // Direct single-project access to the old-schema project still fails loudly with project_db_version.
    let direct = crate::run::list::runs_with(
        &fixture.client,
        &crate::run::list::Query { project: Some("old-schema".into()), ..Default::default() },
    )
    .await
    .expect_err("direct single-project query must still fail loudly");
    assert_eq!(direct.code, "project_db_version");

    // Non-project errors (like an unknown --machine filter) still fail loudly on global listing.
    let bad_machine = crate::run::list::runs_with(
        &fixture.client,
        &crate::run::list::Query { machine: Some("bogus".into()), ..Default::default() },
    )
    .await
    .expect_err("unknown --machine filter must still propagate loudly");
    assert_eq!(bad_machine.code, "machine_not_found");
}
