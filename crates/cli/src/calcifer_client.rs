//! The CLI's client of Calcifer: loopback HTTP/1.1 with the bearer from Calcifer's lock record,
//! typed refusals from its envelope, and a run's event stream. Any call starts Calcifer when none
//! runs, from the home's installed `cozy` only: as this user's service where a service manager
//! answers, else as a detached `cozy calcifer`. A start is waited on until Calcifer publishes its
//! record or its refusal, and a long wait is reported. Every request goes by the one retry rule
//! (`Client::send`): a restart is waited out, what may answer next time is asked again within a
//! minute, each attempt said. A request or stream Calcifer leaves unanswered says so, naming its
//! process and what it is doing.
use std::{
    io::{self, Write as _},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use platform::{
    lock::{Kind as LockKind, LockFile},
    paths::Home,
    process::{self, Detached},
    service::{ServiceSpec, Services},
};
use api::{
    calcifer::{
        CalciferActivity, Down, Event, Heard, Holder, LogEvent, MachineList, News, PROCESS_HEADER,
        Run, RunList, StreamEvent, WorkflowEvent, WorkflowEventKind, WorkflowState,
        output_extension,
        project::{VaultAsk, VaultChanged, VaultEvent},
    },
    error::{Envelope, Error, Kind, STOPPING},
    ids::Digest,
    machine::{HELD, LogLines, Ranges, parse_held},
};
use reqwest::{RequestBuilder, Response, StatusCode, header};
use serde::{Serialize, de::DeserializeOwned};
use tensorfs::fetch::Backoff;

/// `calcifer::api::IGNORED_FIELDS`: the request fields Calcifer did not read.
const IGNORED_FIELDS: &str = "cozy-ignored-fields";
/// What a write is asked under: every send of one call is the same ask, done once (cl-812).
const KEY: &str = "Idempotency-Key";
/// An answer that is not a typed refusal.
const UNTYPED: &str = "untyped_answer";
/// Said of each attempt while Calcifer restarts.
const RESTARTING: &str = "Calcifer restarting";

use crate::{Context, output};

/// How often a wait looks again: a sampling period, never a deadline.
const SAMPLE: Duration = Duration::from_millis(50);
/// How often a wait that goes on says so.
const REPORT: Duration = Duration::from_secs(5);
/// A request this recent by anyone else means someone uses Calcifer: a `cozy` of another version leaves it running (cl-962).
const IN_USE: Duration = Duration::from_secs(600);
/// Calcifer's streams carry a keepalive this often (axum's default): one silent for two is a Calcifer
/// that does not answer.
const KEEPALIVE: Duration = Duration::from_secs(15);
/// Idle timeout for pooled loopback HTTP/1.1 connections to minimize stale-socket writes.
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(5);

/// What a request is to the retry rule.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ask {
    /// Changes nothing.
    Read,
    /// Done once however often it is sent: idempotent by its method, or under a key its route keeps.
    Write,
    /// Done again if sent again: sent again only when Calcifer certainly did not carry it out.
    Unkeyed,
}

/// This home's Calcifer lock as `cozy doctor` reads it.
pub(crate) enum Lock {
    /// Nobody holds the home.
    Free,
    /// A Calcifer holds the home and its record names it, alive.
    Held(Holder),
    /// The home's lock is held, but by no live Calcifer its record names: a process another one
    /// started keeps it open (a machine a previous Calcifer started, before cl-646's fix).
    Captive,
}

/// One command's connection to Calcifer. Cheap to clone; clones share the connection.
#[derive(Clone)]
pub(crate) struct Client(Arc<Inner>);

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client").field("holder", &self.holder().map(|holder| holder.pid)).finish()
    }
}

/// Where a downloaded workflow output should be written.
#[derive(Clone, Copy)]
pub(crate) enum WorkflowOutputTarget<'a> {
    /// Save directly to this exact file path.
    File(&'a Path),
    /// Save inside `dir` as `<stem>[.<ext>]`, inferring `<ext>` from response `Content-Type` and
    /// disambiguating any filename in `avoid` with `-2`, `-3`, etc.
    Dir {
        dir: &'a Path,
        stem: &'a str,
        avoid: &'a std::collections::BTreeSet<String>,
    },
}

pub(crate) fn resolve_workflow_output_file_name(
    stem: &str,
    media_type: &str,
    avoid: &std::collections::BTreeSet<String>,
) -> String {
    let ext = output_extension(media_type);
    let suffix = ext.trim_start_matches('.');
    let already_has_ext = !ext.is_empty()
        && stem
            .rsplit_once('.')
            .is_some_and(|(base, existing)| {
                !base.is_empty() && existing.eq_ignore_ascii_case(suffix)
            });
    let (base, ext_part) = if ext.is_empty() || already_has_ext {
        if let Some((b, existing)) = stem.rsplit_once('.').filter(|(b, _)| !b.is_empty()) {
            (b, format!(".{existing}"))
        } else {
            (stem, String::new())
        }
    } else {
        (stem, ext.to_owned())
    };
    let candidate = format!("{base}{ext_part}");
    if !avoid.contains(&candidate.to_ascii_lowercase()) {
        return candidate;
    }
    let mut n = 2u32;
    loop {
        let next = format!("{base}-{n}{ext_part}");
        if !avoid.contains(&next.to_ascii_lowercase()) {
            return next;
        }
        n = n.saturating_add(1);
    }
}

/// A vault operation's public progress. Its terminal response, which may carry a recovery secret,
/// is returned separately and never sent to the progress renderer.
pub(crate) enum VaultProgress<'a> {
    Accepted { action: &'a str },
    Progress { phase: &'a str, files_done: u64, bytes_done: u64, files_total: u64, bytes_total: u64 },
    Notice { message: &'a str },
}

/// What a vault operation did. Calcifer keeps it until it's told it was read ([`Client::vault_read`]).
pub(crate) struct VaultAnswer { pub changed: VaultChanged, pub operation: String }

/// A run number is meaningful only inside the explicit project that owns it. `None` is
/// independent maintenance, never a fallback after a project lookup failed. A run id is unique:
/// inside a project, one the project doesn't know is one of Calcifer's jobs (a download, an update: cl-1028), named by its id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RunAddress { pub project: Option<String>, pub run: String }
impl RunAddress {
    pub(crate) fn of(run: &Run) -> Self {
        match &run.project_id {
            Some(project) => Self { project: Some(project.clone()), run: run.id.to_string() },
            // A record a run's stream sent names no project: its `KEY-N` finds it from any scope (cl-987).
            None if api::calcifer::project::run_name(&run.name).is_some() => Self { project: None, run: run.name.clone() },
            None => Self { project: None, run: run.id.to_string() },
        }
    }
    pub(crate) async fn current(ctx: &Context, run: &str) -> Result<Self, Error> {
        // `KEY-N` names one run from any folder (cl-987): Calcifer finds its project.
        if api::calcifer::project::run_name(run).is_some() {
            return Ok(Self { project: None, run: run.trim().to_ascii_uppercase() });
        }
        let project = match crate::project::identity(ctx).await {
            Ok(project) => Some(project.id),
            Err(error) if error.code == "not_in_a_project" => None,
            Err(error) => return Err(error),
        };
        let address = Self { project, run: run.into() };
        if address.project.is_none() || !run.starts_with("run-") {
            return Ok(address);
        }
        match ctx.calcifer().await?.run(&address).await {
            Err(error) if error.code == "run_not_found" => Ok(Self { project: None, ..address }),
            _ => Ok(address),
        }
    }
    pub(crate) fn path(&self) -> String {
        match &self.project {
            Some(project) => path(&["v1", "projects", project, "runs", &self.run]),
            None => path(&["v1", "runs", &self.run]),
        }
    }
}

struct Inner {
    http: reqwest::Client,
    home: Home,
    user_home: PathBuf,
    json: bool,
    holder: Mutex<Option<Holder>>,
}

impl Client {
    /// Calcifer, started if none runs.
    pub(crate) async fn connect(ctx: &Context) -> Result<Self, Error> {
        let client = Self::new(ctx)?;
        client.ready().await?;
        Ok(client)
    }

    /// The running Calcifer, or `None`: never starts one.
    pub(crate) async fn running(ctx: &Context) -> Result<Option<Self>, Error> {
        let client = Self::new(ctx)?;
        Ok(client.live().await.map(|holder| {
            client.remember(Some(holder));
            client
        }))
    }

    fn new(ctx: &Context) -> Result<Self, Error> {
        // Who a project's history says made an edit, and which process asks (cl-962: Calcifer tells its requests from others').
        let said = header::HeaderMap::from_iter([
            (header::HeaderName::from_static("cozy-client"), header::HeaderValue::from_static("cli")),
            (header::HeaderName::from_static(PROCESS_HEADER), header::HeaderValue::from(std::process::id())),
        ]);
        let http = tensorfs::fetch::http(&[]).expect("the webpki roots alone")
            .no_proxy()
            .pool_idle_timeout(Some(POOL_IDLE_TIMEOUT))
            .default_headers(said)
            .build()
            .map_err(|e| Error::new(Kind::Internal, "http_client", e.to_string()))?;
        Ok(Self(Arc::new(Inner {
            http,
            home: ctx.home.clone(),
            user_home: ctx.user_home.clone(),
            json: ctx.json,
            holder: Mutex::new(None),
        })))
    }

    /// A client that reaches nothing yet (`cozy doctor`, which looks before it starts anything).
    pub(crate) fn unconnected(ctx: &Context) -> Result<Self, Error> {
        Self::new(ctx)
    }

    #[cfg(test)]
    pub(crate) fn for_test(dir: &Path, address: std::net::SocketAddr) -> Self {
        Self(Arc::new(Inner {
            http: tensorfs::fetch::http(&[]).unwrap().no_proxy().build().unwrap(),
            home: Home::under(dir),
            user_home: dir.to_owned(),
            json: true,
            holder: Mutex::new(Some(Holder {
                address,
                token: "fixture-token".into(),
                pid: std::process::id(),
                version: ::api::VERSION.into(),
                started_at_ms: 0,
            })),
        }))
    }

    /// What this home's lock says of its Calcifer, starting nothing.
    pub(crate) fn lock_state(&self) -> Lock {
        let path = self.0.home.calcifer_lock();
        if !path.exists() {
            return Lock::Free;
        }
        let alive = |pid: u32| {
            process::Birth::of(pid).and_then(|birth| birth.state()).is_ok_and(|s| s != process::State::Gone)
        };
        let lock = LockFile::new(&path);
        let free = matches!(lock.try_lock(LockKind::Shared), Ok(Some(_)));
        if free {
            return Lock::Free;
        }
        match lock.holder().ok().flatten().map(|raw| serde_json::from_slice::<Holder>(&raw)) {
            Some(Ok(holder)) if alive(holder.pid) => Lock::Held(holder),
            _ => Lock::Captive,
        }
    }

    /// The lock file for this home (`<runtime_dir>/calcifer.lock`).
    pub(crate) fn active_lock_path(&self) -> PathBuf {
        self.0.home.calcifer_lock()
    }

    /// Whether the Calcifer `holder` names answers one request: any reply is an answer. Waits as
    /// long as the request does; the caller judges a silence by the process's progress.
    pub(crate) async fn answers(&self, holder: &Holder) -> bool {
        let probe = format!("http://{}/v1/status", holder.address);
        let request = self.0.http.get(probe);
        request.bearer_auth(&holder.token).send().await.is_ok()
    }

    /// Calcifer's service manager for this home, its definition for the installed cozy, and
    /// whether this process is that cozy (only it writes the definition).
    pub(crate) fn service(&self) -> Result<(Services, ServiceSpec, bool), Error> {
        let installed = installed(&self.0.home)?;
        let exe = std::env::current_exe().and_then(|exe| exe.canonicalize());
        let ours = matches!((exe, installed.canonicalize()), (Ok(exe), Ok(it)) if exe == it);
        let services = Services::new(&self.0.home, &self.0.user_home);
        Ok((services, self.spec(installed), ours))
    }

    /// The record of the Calcifer this client last reached.
    pub(crate) fn holder(&self) -> Option<Holder> {
        self.0.holder.lock().expect("holder").clone()
    }

    /// A single observation of the running controller. Never start, replace or restart it on a missing route.
    pub(crate) async fn observe<Q: Serialize + ?Sized, T: DeserializeOwned>(ctx: &Context, path: &str, query: &Q) -> Result<T, Error> {
        let client = Self::new(ctx)?;
        let holder = client.live().await.ok_or_else(|| {
            Error::new(Kind::Unavailable, "calcifer_not_running", "Start Calcifer before inspecting a project.").next("cozy get")
        })?;
        let request = client.0.http.get(format!("http://{}{path}", holder.address)).query(query).bearer_auth(&holder.token);
        let answer = request.send().await.map_err(unreachable)?;
        decode(answer).await
    }

    pub(crate) async fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T, Error> {
        self.exchange(Ask::Read, |c, base| c.get(format!("{base}{path}"))).await
    }

    pub(crate) async fn get_query<Q, T>(&self, path: &str, query: &Q) -> Result<T, Error>
    where
        Q: Serialize + ?Sized,
        T: DeserializeOwned,
    {
        self.exchange(Ask::Read, |c, base| c.get(format!("{base}{path}")).query(query)).await
    }

    /// A POST under `key`, its `Idempotency-Key`: a route that keeps keys does it once however often it
    /// is sent, and a quote buys nothing, so either is asked again by the retry rule. Without one it goes
    /// under the call's own key, and is sent again only when Calcifer certainly did not carry it out.
    pub(crate) async fn post<B, T>(&self, path: &str, body: &B, key: Option<&str>) -> Result<T, Error>
    where
        B: Serialize + ?Sized,
        T: DeserializeOwned,
    {
        let ask = match key.is_some() || path.ends_with("-quotes") {
            true => Ask::Write,
            false => Ask::Unkeyed,
        };
        let minted = write_key();
        let key = key.unwrap_or(&minted);
        let body = json_body(body)?;
        self.exchange(ask, |c, base| json(c.post(format!("{base}{path}")), &body).header(KEY, key)).await
    }

    /// A secret-bearing reply must not enter the ordinary idempotency cache.
    /// Retry only when the server certainly did not carry out this unkeyed request.
    pub(crate) async fn private_post<B: Serialize + ?Sized, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<T, Error> {
        let body = json_body(body)?;
        self.exchange(Ask::Unkeyed, |c, base| json(c.post(format!("{base}{path}")), &body)).await
    }

    /// Before a passphrase or recovery secret leaves (cl-1066): the Calcifer answering is this OS account's. That secret reaching another
    /// account's process is the harm; this account's Calcifer, restarted, is still its own.
    pub(crate) async fn own_account(&self) -> Result<(), Error> {
        let status: api::calcifer::CalciferStatus = self.get("/v1/status").await?;
        match platform::net::User::current() {
            Some(own) if own.to_string() == status.os_user => Ok(()),
            _ => Err(Error::new(Kind::Forbidden, "secret_other_account",
                "The Cozy answering here runs as another account on this computer, so nothing secret was sent to it.")),
        }
    }

    /// One vault operation ID for the command's lifetime. Reconnecting the same PUT attaches to
    /// that operation; the server acknowledges receipt immediately and records admission before
    /// changing storage, so an accepted operation is never run twice.
    pub(crate) async fn vault(
        &self,
        path: &str,
        request: &VaultAsk,
        mut progress: impl FnMut(VaultProgress<'_>),
    ) -> Result<VaultAnswer, Error> {
        let body = json_body(request)?;
        let operation = format!("{path}/operations/p3_{}", write_key());
        let mut reconnects = Backoff::transfer();
        let mut accepted = false;
        let mut last_progress = None;
        let secret = request.passphrase.is_some() || request.recovery_secret.is_some();
        loop {
            if secret { self.own_account().await?; }
            let mut answer = self.send(Ask::Write, |c, base| {
                json(c.put(format!("{base}{operation}")), &body).header(header::ACCEPT, "text/event-stream")
            }).await.map_err(vault_uncertain)?;
            if !answer.status().is_success() {
                let status = answer.status();
                let bytes = match answer.bytes().await {
                    Ok(bytes) => bytes,
                    Err(_) => {
                        self.vault_reconnect(&mut reconnects, false, "the refusal was interrupted", &mut progress).await?;
                        continue;
                    }
                };
                let error = vault_refusal(status, &bytes);
                return Err(error);
            }
            let content_type = answer.headers().get(header::CONTENT_TYPE).and_then(|value| value.to_str().ok())
                .and_then(|value| value.split(';').next()).map(str::trim).unwrap_or("");
            if content_type != "text/event-stream" {
                return Err(vault_interrupted("Calcifer returned an unsupported response type"));
            }
            let mut sse = Sse::default();
            let mut moved = false;
            let reason = loop {
                while let Some(data) = sse.next() {
                    // Parse errors can quote values from the response. Keep credential-bearing
                    // event data out of both diagnostics and the progress callback.
                    let event: VaultEvent = serde_json::from_str(&data)
                        .map_err(|_| vault_interrupted("an event could not be read"))?;
                    match event {
                        VaultEvent::Accepted { action } => {
                            if !accepted { progress(VaultProgress::Accepted { action: &action }); }
                            accepted = true;
                        }
                        VaultEvent::Progress { phase, files_done, bytes_done, files_total, bytes_total } => {
                            let point = (phase, files_done, bytes_done, files_total, bytes_total);
                            if last_progress.as_ref() != Some(&point) {
                                moved = true;
                                progress(VaultProgress::Progress { phase: &point.0, files_done, bytes_done, files_total, bytes_total });
                                last_progress = Some(point);
                            }
                        }
                        VaultEvent::Completed { changed } => return Ok(VaultAnswer { changed, operation }),
                        VaultEvent::Failed { error } => {
                            self.vault_read(&operation).await;
                            return Err(error);
                        }
                    }
                }
                // A healthy stream sends keepalives. Silence reattaches to the same recorded
                // operation, without a generic watchdog asking the user to restart Calcifer.
                match tokio::time::timeout(2 * KEEPALIVE, answer.chunk()).await {
                    Ok(Ok(Some(bytes))) => sse.push(&bytes),
                    Ok(Ok(None)) => break "the stream closed before its final result",
                    Ok(Err(_)) => break "the stream was interrupted before its final result",
                    Err(_) => break "the stream missed two keepalives",
                }
            };
            self.vault_reconnect(&mut reconnects, moved, reason, &mut progress).await?;
        }
    }

    /// The answer of `operation` was read, so Calcifer keeps it no longer. Not told, it lets go of it in time.
    pub(crate) async fn vault_read(&self, operation: &str) {
        let _ = self.send(Ask::Write, |c, base| c.delete(format!("{base}{operation}"))).await;
    }

    async fn vault_reconnect(&self, reconnects: &mut Backoff, moved: bool, reason: &str, progress: &mut impl FnMut(VaultProgress<'_>)) -> Result<(), Error> {
        let why = format!("Vault operation: {reason}; reconnecting to the same operation");
        let Some((pause, said)) = reconnects.again(&why, moved, None) else {
            return Err(vault_interrupted(&reconnects.spent(reason)));
        };
        self.remember(None);
        progress(VaultProgress::Notice { message: &said });
        tokio::time::sleep(pause).await;
        Ok(())
    }

    /// A PUT: idempotent by its path, and under its call's key too.
    pub(crate) async fn put<B, T>(&self, path: &str, body: &B) -> Result<T, Error>
    where
        B: Serialize + ?Sized,
        T: DeserializeOwned,
    {
        let (key, body) = (write_key(), json_body(body)?);
        self.exchange(Ask::Write, |c, base| json(c.put(format!("{base}{path}")), &body).header(KEY, &key)).await
    }

    pub(crate) async fn delete<T: DeserializeOwned>(&self, path: &str) -> Result<T, Error> {
        let key = write_key();
        self.exchange(Ask::Write, |c, base| c.delete(format!("{base}{path}")).header(KEY, &key)).await
    }

    /// A DELETE that is part of `edit`, as a project's history names it (`Cozy-Edit`): deletes sharing one are one entry, one Undo.
    pub(crate) async fn delete_edit<T: DeserializeOwned>(&self, path: &str, edit: &str) -> Result<T, Error> {
        let key = write_key();
        self.exchange(Ask::Write, |c, base| c.delete(format!("{base}{path}")).header(KEY, &key).header("cozy-edit", edit)).await
    }

    pub(crate) async fn delete_query<Q, T>(&self, path: &str, query: &Q) -> Result<T, Error>
    where
        Q: Serialize + ?Sized,
        T: DeserializeOwned,
    {
        let key = write_key();
        self.exchange(Ask::Write, |c, base| c.delete(format!("{base}{path}")).query(query).header(KEY, &key)).await
    }

    /// A PATCH: sets the fields `body` names, under its call's key.
    pub(crate) async fn patch<B, T>(&self, path: &str, body: &B) -> Result<T, Error>
    where
        B: Serialize + ?Sized,
        T: DeserializeOwned,
    {
        let (key, body) = (write_key(), json_body(body)?);
        self.exchange(Ask::Write, |c, base| json(c.patch(format!("{base}{path}")), &body).header(KEY, &key)).await
    }

    /// What Calcifer holds of the file `digest` names: all of it (`None`), else the ranges held.
    pub(crate) async fn held_for(&self, digest: &Digest, project: Option<&str>) -> Result<Option<Ranges>, Error> {
        let path = match project { Some(_) => format!("/v1/project-files/{digest}"), None => format!("/v1/files/{digest}") };
        let answer = self.send(Ask::Read, &|c: &reqwest::Client, base: &str| {
            let request = c.head(format!("{base}{path}"));
            match project { Some(project) => request.query(&[("project", project)]), None => request }
        }).await?;
        let ranges = || answer.headers().get(HELD).and_then(|v| v.to_str().ok()).and_then(parse_held).unwrap_or_default();
        // 200: held whole; 404: none of it, or the ranges `Cozy-Held` says.
        match answer.status() {
            StatusCode::OK => Ok(None),
            StatusCode::NOT_FOUND => Ok(Some(ranges())),
            _ => Err(envelope(answer).await),
        }
    }

    /// `part`, the bytes of `digest` from `start`, of a file of `length` bytes. Whether the file is now whole.
    pub(crate) async fn put_part(&self, digest: &Digest, part: bytes::Bytes, start: u64, length: u64) -> Result<bool, Error> {
        self.put_part_for(digest, part, start, length, None).await
    }

    pub(crate) async fn put_part_for(&self, digest: &Digest, part: bytes::Bytes, start: u64, length: u64, project: Option<&str>) -> Result<bool, Error> {
        let path = match project { Some(_) => format!("/v1/project-files/{digest}"), None => format!("/v1/files/{digest}") };
        let range = match part.is_empty() {
            true => None,
            false => Some(format!("bytes {start}-{}/{length}", start + part.len() as u64 - 1)),
        };
        let answer = self
            .send(Ask::Write, &|c: &reqwest::Client, base: &str| {
                let put = c.put(format!("{base}{path}")).header(header::CONTENT_TYPE, "application/octet-stream");
                let put = match project { Some(project) => put.query(&[("project", project)]), None => put };
                // A whole file goes by its Content-Length, stated: an empty body carries none of its own.
                match &range {
                    Some(range) if part.len() as u64 != length => put.header(header::CONTENT_RANGE, range),
                    _ => put.header(header::CONTENT_LENGTH, part.len() as u64),
                }
                .body(part.clone())
            })
            .await?;
        Ok(ok(answer).await?.status() != StatusCode::NO_CONTENT)
    }

    /// A plain-text answer, such as a log, asked for as gzip: a Calcifer that knows none answers it plain.
    pub(crate) async fn text(&self, path: &str) -> Result<String, Error> {
        self.read_whole(|| async {
            let answer = self.opened(|c, base| c.get(format!("{base}{path}")).header(header::ACCEPT_ENCODING, "gzip")).await?;
            let gzip = answer.headers().get(header::CONTENT_ENCODING).is_some_and(|coding| coding.as_bytes().eq_ignore_ascii_case(b"gzip"));
            let body = match answer.bytes().await {
                Ok(body) if gzip => platform::gzip::unpack(&body)
                    .map_err(|e| Error::new(Kind::Unavailable, "calcifer_answer_unreadable", format!("Calcifer's answer doesn't unpack: {e}")))?,
                Ok(body) => body.to_vec(),
                Err(cut) => return Ok(Err(unreachable(cut))),
            };
            Ok(Ok(String::from_utf8_lossy(&body).into_owned()))
        })
        .await
    }

    /// A file Calcifer serves (an output, one file of a folder output), reporting this attempt's
    /// written bytes and Content-Length. A restarted body reports zero again; callers keep logical
    /// completion separate from wire bytes.
    pub(crate) async fn download_progress(
        &self,
        path: &str,
        to: &std::path::Path,
        moved: &(dyn Fn(u64, Option<u64>) + Send + Sync),
    ) -> Result<u64, Error> {
        self.download_checked(path, to, None, moved).await
    }

    /// Streams `path` into a sibling temp file (respecting umask), verifies SHA-256 against
    /// `expected` *before* persisting onto `to` via `platform::durable::rename_over`, so a hash
    /// mismatch never corrupts or overwrites an existing file at `to`.
    pub(crate) async fn download_verified(
        &self,
        path: &str,
        to: &std::path::Path,
        expected: &Digest,
        moved: &(dyn Fn(u64, Option<u64>) + Send + Sync),
    ) -> Result<u64, Error> {
        self.download_checked(path, to, Some(expected), moved).await
    }

    /// Downloads an emitted output of a `.wasm` workflow, choosing `<stem>.<ext>` when writing to a
    /// directory based on the response `Content-Type`.
    pub(crate) async fn download_workflow_output(
        &self,
        path: &str,
        target: WorkflowOutputTarget<'_>,
    ) -> Result<(PathBuf, u64, String), Error> {
        self.read_whole(|| async {
            let answer = self
                .opened(|c, base| c.get(format!("{base}{path}")))
                .await?;
            let media_type = answer
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.split(';').next())
                .map(str::trim)
                .unwrap_or("")
                .to_owned();
            let dest = match target {
                WorkflowOutputTarget::File(to) => {
                    if let Some(parent) = to.parent().filter(|p| !p.as_os_str().is_empty()) {
                        std::fs::create_dir_all(parent).map_err(|e| {
                            Error::new(
                                Kind::Unavailable,
                                "download_unwritable",
                                format!("{}: {e}", to.display()),
                            )
                        })?;
                    }
                    to.to_path_buf()
                }
                WorkflowOutputTarget::Dir { dir, stem, avoid } => {
                    std::fs::create_dir_all(dir).map_err(|e| {
                        Error::new(
                            Kind::Unavailable,
                            "download_unwritable",
                            format!("{}: {e}", dir.display()),
                        )
                    })?;
                    let file_name = resolve_workflow_output_file_name(stem, &media_type, avoid);
                    dir.join(file_name)
                }
            };
            Ok(
                stream_body_to_file(answer, &dest, None, &|_, _| {})
                    .await?
                    .map(|written| (dest, written, media_type)),
            )
        })
        .await
    }

    async fn download_checked(
        &self,
        path: &str,
        to: &std::path::Path,
        expected: Option<&Digest>,
        moved: &(dyn Fn(u64, Option<u64>) + Send + Sync),
    ) -> Result<u64, Error> {
        self.read_whole(|| async {
            let answer = self
                .opened(|c, base| c.get(format!("{base}{path}")))
                .await?;
            stream_body_to_file(answer, to, expected, moved).await
        })
        .await
    }

    /// A read whose body was cut off (`Ok(Err)`: Calcifer stopped under it), read again from the start by
    /// the retry rule; what came before its answer `send` already waited out.
    async fn read_whole<T, F>(&self, read: impl Fn() -> F) -> Result<T, Error>
    where
        F: Future<Output = Result<Result<T, Error>, Error>>,
    {
        let mut backoff = Backoff::call();
        loop {
            let cut = match read().await? {
                Ok(read) => return Ok(read),
                Err(cut) => cut,
            };
            self.remember(None);
            match backoff.again(&cut.message, false, None) {
                Some((wait, said)) => {
                    if !self.0.json {
                        output::warn(&said);
                    }
                    tokio::time::sleep(wait).await;
                }
                None => {
                    let message = backoff.spent(&cut.message);
                    return Err(cut.with_message(message));
                }
            }
        }
    }

    /// One request whose answer is read as `T`. An answer showing this Calcifer is older than this
    /// cozy (a route it does not serve, a body it can't read, or a read's answer without fields this
    /// cozy reads) restarts it once, the normal way, and asks again: none of those carried anything
    /// out. A `write` that succeeded is never sent again: an answer it can't read, or request fields
    /// it did not read (`Cozy-Ignored-Fields`), is said, and Calcifer restarted for the next command.
    /// One that still lacks it is refused as outdated, never as a bare 404.
    async fn exchange<T: DeserializeOwned>(
        &self,
        ask: Ask,
        build: impl Fn(&reqwest::Client, &str) -> RequestBuilder,
    ) -> Result<T, Error> {
        let write = ask != Ask::Read;
        let mut restarted = false;
        loop {
            let answer = self.send(ask, &build).await?;
            let ignored = answer.headers().get(IGNORED_FIELDS).and_then(|v| v.to_str().ok()).map(str::to_owned);
            let lacks = match self.lacks(answer).await? {
                Ok(body) => match serde_json::from_slice::<T>(&body) {
                    Ok(value) => {
                        if let Some(fields) = ignored {
                            let lacks = format!("does not read {fields}");
                            self.say(&format!("{}; it carried out the ask without them", self.lacking(&lacks)));
                            self.restart_after(&lacks).await;
                        }
                        return Ok(value);
                    }
                    Err(e) if self.other_version() && write => {
                        let lacks = format!("answers without what this cozy reads ({e})");
                        self.say(&format!("{}; it carried out the ask, which isn't sent again", self.lacking(&lacks)));
                        self.restart_after(&lacks).await;
                        let said = format!("The operation completed, but its response could not be read: {e}");
                        return Err(Error::new(Kind::Internal, "answer_unreadable", said));
                    }
                    Err(e) if self.other_version() => format!("answers without what this cozy reads ({e})"),
                    Err(e) => {
                        let said = format!("Cannot read Calcifer's response: {e}");
                        return Err(Error::new(Kind::Internal, "answer_unreadable", said));
                    }
                },
                Err(lacks) => lacks,
            };
            if restarted || !self.restart(&lacks).await? {
                return Err(self.outdated(&lacks));
            }
            restarted = true;
        }
    }

    /// One request whose answer is read as it comes (a stream, text): a route this Calcifer does
    /// not serve restarts it once and asks again, as `exchange` does.
    async fn opened(&self, build: impl Fn(&reqwest::Client, &str) -> RequestBuilder) -> Result<Response, Error> {
        let mut restarted = false;
        loop {
            let answer = self.send(Ask::Read, &build).await?;
            if answer.status() != StatusCode::NOT_FOUND {
                return ok(answer).await;
            }
            let lacks = match self.lacks(answer).await? {
                Ok(_) => unreachable!("a 404 is never an answer"),
                Err(lacks) => lacks,
            };
            if restarted || !self.restart(&lacks).await? {
                return Err(self.outdated(&lacks));
            }
            restarted = true;
        }
    }

    /// An answer's body when it succeeded; `Err(lacks)` when it shows Calcifer is older than this
    /// cozy: a route it does not serve, or (from a Calcifer of another version) a request body it
    /// cannot read, which is this cozy's newer shape. Any other refusal is the outer error.
    async fn lacks(&self, answer: Response) -> Result<Result<Vec<u8>, String>, Error> {
        if answer.status().is_success() {
            return Ok(Ok(answer.bytes().await.map_err(unreachable)?.to_vec()));
        }
        let refusal = envelope(answer).await;
        // A Calcifer of this very version lacks nothing this cozy has: restarting it cannot help.
        match (refusal.code.as_str(), self.other_version()) {
            ("unknown_route", true) => Ok(Err(refusal.message.replacen("Calcifer serves", "serves", 1))),
            ("body_invalid", true) => Ok(Err(format!("cannot read this request ({})", refusal.message))),
            _ => Err(refusal),
        }
    }

    /// Whether the Calcifer this talks to runs another cozy version than this one.
    fn other_version(&self) -> bool {
        self.holder().is_some_and(|h| h.version != ::api::VERSION)
    }

    /// "Calcifer runs cozy X, which <lacks>".
    fn lacking(&self, lacks: &str) -> String {
        let version = self.holder().map_or_else(|| "?".into(), |h| h.version);
        format!("Calcifer runs cozy {version}, which {lacks}")
    }

    /// Restarts Calcifer on the installed cozy because it `lacks` something this cozy asks for;
    /// false when the restart brought back the same version, which would lack it still. A Calcifer
    /// that is kept (`kept`: someone uses it, or this is not the installed cozy) is left running, and
    /// the ask refused (cl-962).
    async fn restart(&self, lacks: &str) -> Result<bool, Error> {
        let Some(holder) = self.holder() else { return Ok(false) };
        if let Some(why) = self.kept(&holder).await {
            return Err(other_version(&holder, lacks, &why));
        }
        self.say(&format!("{}; restarting it on the installed cozy", self.lacking(lacks)));
        if let Err(e) = self.down(&holder).await {
            self.say(&format!("Calcifer did not stop cleanly ({}); starting the installed one", e.message));
        }
        self.remember(None);
        let started = self.endpoint().await?;
        Ok(started.version != holder.version)
    }

    /// After an ask Calcifer carried out: restarted for the next command, or said why it is kept.
    async fn restart_after(&self, lacks: &str) {
        if let Err(e) = self.restart(lacks).await {
            self.say(&e.message);
        }
    }

    /// Why the Calcifer `holder` names must keep running, which none of another version is restarted
    /// past (cl-962): only the installed cozy's own path replaces it, and only while nobody uses it:
    /// no page has a stream open, no run is unsettled, no request is being served, and nobody else asked anything for `IN_USE`.
    /// One too old to say who uses it is kept.
    async fn kept(&self, holder: &Holder) -> Option<String> {
        if !self.is_installed() {
            return Some("this cozy is not the installed one, which a restart would start".into());
        }
        let request = self.0.http.get(format!("http://{}/v1/activity", holder.address)).bearer_auth(&holder.token);
        let answer = match tokio::time::timeout(REPORT, request.send()).await {
            Ok(Ok(answer)) if answer.status().is_success() => answer,
            Ok(Ok(_)) => return Some(format!("cozy {} can't say who uses it", holder.version)),
            _ => return Some("it did not say who uses it".into()),
        };
        let Ok(activity) = answer.json::<CalciferActivity>().await else {
            return Some(format!("cozy {} can't say who uses it", holder.version));
        };
        let recent = activity.others_request_ms.map(|at| Duration::from_millis(u64::try_from(activity.now_ms - at).unwrap_or(0)));
        let mut uses = Vec::new();
        match activity.pages {
            0 => {}
            1 => uses.push("a page is open".to_owned()),
            n => uses.push(format!("{n} pages are open")),
        }
        match activity.runs {
            0 => {}
            1 => uses.push("a run is going".to_owned()),
            n => uses.push(format!("{n} runs are going")),
        }
        match activity.requests {
            0 => {}
            1 => uses.push("it is serving a request".to_owned()),
            n => uses.push(format!("it is serving {n} requests")),
        }
        if let Some(ago) = recent.filter(|ago| *ago < IN_USE) {
            uses.push(format!("someone asked it something {}s ago", ago.as_secs()));
        }
        (!uses.is_empty()).then(|| uses.join(", "))
    }

    /// Whether this process is the installed cozy, which Calcifer is started from.
    fn is_installed(&self) -> bool {
        let me = std::env::current_exe().and_then(|exe| exe.canonicalize());
        let installed = installed(&self.0.home).ok().and_then(|it| it.canonicalize().ok());
        matches!((me, installed), (Ok(me), Some(it)) if me == it)
    }

    /// Calcifer is older than this cozy and the installed cozy is too.
    fn outdated(&self, lacks: &str) -> Error {
        Error::new(
            Kind::Unavailable,
            "calcifer_outdated",
            format!("{}; this is cozy {}", self.lacking(lacks), ::api::VERSION),
        )
        .next("cozy update")
    }

    /// A run by its id or number.
    pub(crate) async fn run(&self, address: &RunAddress) -> Result<Run, Error> {
        self.get(&address.path()).await
    }

    /// Runs, newest first; `query` is the route's filters.
    pub(crate) async fn runs<Q: Serialize + ?Sized>(&self, project: &str, query: &Q) -> Result<RunList, Error> {
        self.get_query(&path(&["v1", "projects", project, "runs"]), query).await
    }

    /// A running run's newest preview when it isn't `held` (its `ETag`): its tag, its step and its
    /// picture (cr-282); none while there is no newer one. Asking keeps its machine making them.
    pub(crate) async fn preview(&self, run: &RunAddress, held: &str) -> Result<Option<(String, String, bytes::Bytes)>, Error> {
        let path = format!("{}/preview", run.path());
        let answer = self
            .send(Ask::Read, |c, base| match held {
                "" => c.get(format!("{base}{path}")),
                held => c.get(format!("{base}{path}")).header(header::IF_NONE_MATCH, held),
            })
            .await?;
        if answer.status() != StatusCode::OK {
            return Ok(None);
        }
        let text = |name: &str| answer.headers().get(name).and_then(|v| v.to_str().ok()).unwrap_or_default().to_owned();
        let (tag, step) = (text("etag"), text(api::machine::PREVIEW_STEP));
        let picture = answer.bytes().await.map_err(unreachable)?;
        Ok(Some((tag, step, picture)))
    }

    /// Asks for a run's cancel; its machine's own outcome ends it.
    pub(crate) async fn cancel(&self, address: &RunAddress) -> Result<Run, Error> {
        let path = format!("{}/cancel", address.path());
        self.post(&path, &serde_json::json!({}), None).await
    }

    pub(crate) async fn machines(&self) -> Result<MachineList, Error> {
        self.get("/v1/machines").await
    }

    /// A machine log's newest `lines` whole lines (0: all) at `path`, then each batch as the
    /// machine appends it.
    pub(crate) fn follow_log(&self, path: &str, lines: u64) -> LogFollow {
        LogFollow {
            client: self.clone(),
            path: path.to_owned(),
            lines,
            after: None,
            stream: None,
            sse: Sse::default(),
            received: false,
            reconnects: Backoff::transfer(),
            stream_timeout: 2 * KEEPALIVE,
        }
    }

    /// A run's events after `starting_after`, to its terminal one.
    pub(crate) fn events(&self, address: &RunAddress, starting_after: u64) -> Events {
        Events {
            client: self.clone(),
            path: format!("{}/events", address.path()),
            cursor: starting_after,
            stream: None,
            sse: Sse::default(),
            received: false,
            reconnects: Backoff::transfer(),
            opened_on: None,
            restarted: false,
            heard: Heard::default(),
            over: false,
            landing: false,
            ended: false,
            done: false,
            stream_timeout: 2 * KEEPALIVE,
        }
    }

    /// A run's events after `starting_after` past its terminal one, until Calcifer ends the
    /// stream: once each output's last revision landed or failed (or Calcifer stopped).
    pub(crate) fn events_until_landed(&self, address: &RunAddress, starting_after: u64) -> Events {
        Events {
            landing: true,
            ..self.events(address, starting_after)
        }
    }

    /// A detached `.wasm` workflow's events, automatically reconnecting with `Last-Event-ID` /
    /// `after` whenever the SSE stream closes prematurely (for example during a Calcifer restart
    /// or transient remote-machine link drop) until `WorkflowEventKind::Done`.
    pub(crate) fn workflow_events(&self, id: &str, machine: Option<&str>) -> WorkflowEvents {
        WorkflowEvents {
            client: self.clone(),
            id: id.to_owned(),
            path: path(&["v1", "workflows", id]),
            machine: machine
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            cursor: 0,
            stream: None,
            sse: Sse::default(),
            received: false,
            reconnects: Backoff::transfer(),
            opened_on: None,
            done: false,
            stream_timeout: 2 * KEEPALIVE,
        }
    }

    /// `GET /v1/events`, subscribed once this answers: it carries no backlog, so a caller reads what
    /// it holds after it, and reads it with [`Watch::change`].
    pub(crate) async fn changes(&self) -> Result<Watch<StreamEvent>, Error> {
        self.watch("/v1/events").await
    }

    /// Run changes only, without machine snapshots or project subscriptions.
    pub(crate) async fn run_changes(&self) -> Result<Watch<StreamEvent>, Error> {
        self.watch("/v1/events?scope=runs").await
    }

    /// A stream with no place to resume from, subscribed once this answers.
    pub(crate) async fn watch<T: DeserializeOwned>(&self, path: &str) -> Result<Watch<T>, Error> {
        let answer = self.opened(|c, base| {
            c.get(format!("{base}{path}"))
                .header(header::ACCEPT, "text/event-stream")
        });
        Ok(Watch {
            client: self.clone(),
            stream: answer.await?,
            sse: Sse::default(),
            heard: Instant::now(),
            quiet: false,
            behind: false,
            of: std::marker::PhantomData,
        })
    }

    /// Asks Calcifer to stop and waits until that process has let go of the home. Runs on
    /// machines continue; the next Calcifer resumes what it owed.
    pub(crate) async fn stop(&self) -> Result<Down, Error> {
        let holder = self.endpoint().await?;
        let down = self.down(&holder).await?;
        self.remember(None);
        Ok(down)
    }

    async fn down(&self, holder: &Holder) -> Result<Down, Error> {
        let base = format!("http://{}", holder.address);
        let request = self.0.http.post(format!("{base}/v1/down")).bearer_auth(&holder.token);
        let answer = self
            .heard(holder.pid, Instant::now(), REPORT, request.json(&serde_json::json!({})).send())
            .await
            .map_err(unreachable)?;
        let down: Down = decode(answer).await?;
        self.wait_while_live(
            "Calcifer to stop",
            Some(holder.pid),
            platform::liveness::DEFAULT_FLOOR,
            || async { !self.holds(holder) },
        )
        .await?;
        Ok(down)
    }

    /// Whether the Calcifer `holder` names runs another cozy than this one, which is the installed
    /// one: something replaced the binary under it (`cozy machine update` on a pod, an installer).
    fn replaced(&self, holder: &Holder) -> bool {
        holder.version != ::api::VERSION && self.is_installed()
    }

    /// Reaches Calcifer, starting it if none runs.
    pub(crate) async fn ready(&self) -> Result<Holder, Error> {
        self.endpoint().await
    }

    async fn endpoint(&self) -> Result<Holder, Error> {
        if let Some(holder) = self.holder() {
            return Ok(holder);
        }
        let holder = match self.live().await {
            // It restarts on this binary: runs on machines go on, and it resumes what it owed. One someone uses keeps
            // running (cl-962), asked as it is without a word (cl-1002): only what it lacks is refused.
            Some(holder) if self.replaced(&holder) && self.kept(&holder).await.is_none() => self.replace(holder).await?,
            Some(holder) => holder,
            None => self.start().await?,
        };
        self.remember(Some(holder.clone()));
        Ok(holder)
    }

    /// Stops `holder`'s Calcifer and starts the installed cozy's in its place.
    async fn replace(&self, holder: Holder) -> Result<Holder, Error> {
        // One that didn't stop cleanly is replaced all the same.
        let _ = self.down(&holder).await;
        self.start().await
    }

    fn remember(&self, holder: Option<Holder>) {
        *self.0.holder.lock().expect("holder") = holder;
    }

    /// The published record, when its Calcifer answers. Asked over the pooled connection, which
    /// stays open for the command: Calcifer stays up while a client is connected.
    async fn live(&self) -> Option<Holder> {
        let holder = self.record()?;
        let probe = format!("http://{}/v1/status", holder.address);
        let request = self.0.http.get(probe);
        let answer = request.bearer_auth(&holder.token).send();
        self.heard(holder.pid, Instant::now(), REPORT, answer).await.ok()?;
        Some(holder)
    }

    fn record(&self) -> Option<Holder> {
        let raw = LockFile::new(self.0.home.calcifer_lock()).holder().ok()??;
        serde_json::from_slice(&raw).ok()
    }

    /// Whether the Calcifer that published `holder` still holds the home. A record its holder
    /// was killed before erasing names nobody once the lock is free.
    fn holds(&self, holder: &Holder) -> bool {
        self.record().as_ref() == Some(holder) && !self.lock_free()
    }

    /// Checks whether `calcifer.lock` is free using a shared lock probe so this never unlinks
    /// `calcifer.lock.holder` or conflicts with other readers.
    fn lock_free(&self) -> bool {
        let path = self.0.home.calcifer_lock();
        !path.exists() || matches!(LockFile::new(path).try_lock(LockKind::Shared), Ok(Some(_)))
    }

    /// Starts Calcifer and waits for its record or its refusal. Concurrent CLI startups serialize
    /// on `calcifer-start.lock` so one CLI never deletes another's `refused` file or races with
    /// Calcifer on `calcifer.lock`, and `services.start` is called at most once per start cycle.
    async fn start(&self) -> Result<Holder, Error> {
        let home = &self.0.home;
        let installed = installed(home)?;
        let spec = self.spec(installed.clone());
        let failed = |e: platform::Error| {
            Error::new(Kind::Unavailable, "calcifer_start_failed", e.to_string()).next("cozy doctor")
        };
        home.open().map_err(failed)?;
        platform::durable::private_dir(&home.calcifer()).map_err(failed)?;
        platform::durable::private_dir(&home.runtime_dir()).map_err(failed)?;
        let start_lock = LockFile::new(home.calcifer_start_lock());
        let began = Instant::now();
        let mut reported = began;
        let _start_guard = loop {
            if let Some(holder) = self.live().await {
                return Ok(holder);
            }
            if let Some(guard) = start_lock.try_lock(LockKind::Exclusive).map_err(failed)? {
                break guard;
            }
            // Cl-1375: wait on the start lock holder (released by kernel if it dies) rather than
            // failing at a magic 60 s `START_DEADLINE` while Calcifer opens projects / migrates.
            if reported.elapsed() >= REPORT {
                reported = Instant::now();
                self.say(&format!(
                    "waiting for Calcifer to start ({}s so far); `cozy machine logs local calcifer` shows what it is doing",
                    began.elapsed().as_secs()
                ));
            }
            tokio::time::sleep(SAMPLE).await;
        };
        // Re-check once we hold the startup lock: another CLI may have brought Calcifer up.
        if let Some(holder) = self.live().await {
            return Ok(holder);
        }
        let refused = home.calcifer_refused();
        if let Err(e) = std::fs::remove_file(&refused)
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(failed(platform::Error::Io {
                op: "remove",
                path: refused,
                source: e,
            }));
        }
        let services = Services::new(home, &self.0.user_home);
        // Another cozy (a build, a copy) never writes the service: it starts it only as already
        // defined for the installed cozy, else runs the installed one detached.
        let exe = std::env::current_exe().and_then(|exe| exe.canonicalize());
        let ours = matches!((exe, installed.canonicalize()), (Ok(exe), Ok(it)) if exe == it);
        let managed = services.available() && (ours || services.current(&spec));
        if managed && ours {
            services.ensure(&spec).map_err(failed)?;
        }
        let (mut child, mut started_service, mut cleared) = (None, false, false);
        loop {
            // Nobody holds the home: start one. Once `services.start` has been invoked on a
            // managed service (systemd/launchd returns `Ok(None)`), do not spam `services.start`
            // or touch `calcifer.lock` again while Calcifer boots.
            if !started_service && child.is_none() && self.lock_free() {
                child = match managed {
                    // The manager stops starting a service killed or failed too often lately
                    // (`Services::clear`): its refusal is cleared once a start, so a Calcifer that
                    // keeps failing by itself is still said. With no manager (Windows), the process
                    // started is watched as a detached one is (cl-989).
                    true => {
                        let started = services
                            .start(&spec)
                            .or_else(|refused| match std::mem::replace(&mut cleared, true) {
                                true => Err(refused),
                                false => services.clear(&spec).and_then(|()| services.start(&spec)),
                            })
                            .map_err(failed)?;
                        started_service = true;
                        started
                    }
                    false => Some(spawn(&spec).map_err(failed)?),
                };
            }
            tokio::time::sleep(SAMPLE).await;
            if let Some(error) = refusal(&refused) {
                return Err(error);
            }
            if let Some(holder) = self.live().await {
                return Ok(holder);
            }
            if let Some(tree) = child.as_mut()
                && let Some(status) = tree.try_wait().map_err(failed)?
            {
                if !status.success() {
                    return Err(refusal(&refused).unwrap_or_else(|| {
                        Error::new(
                            Kind::Unavailable,
                            "calcifer_start_failed",
                            format!("Calcifer exited before startup completed: {status}"),
                        )
                        .next("cozy machine logs local calcifer")
                    }));
                }
                // Another Calcifer held the lock: wait for its record, or for it to let go.
                child = None;
                started_service = false;
            }
            // Cl-1375: rely on refusal file, child exit, and Calcifer liveness — never fail a slow
            // startup opening many projects or migrating DB at 60 s (`START_DEADLINE` deleted).
            if reported.elapsed() >= REPORT {
                reported = Instant::now();
                self.say(&format!(
                    "waiting for Calcifer to start ({}s so far); `cozy machine logs local calcifer` shows what it is doing",
                    began.elapsed().as_secs()
                ));
            }
        }
    }

    /// Calcifer's service: the installed cozy's `cozy calcifer`, started in a constructed daemon
    /// environment (never inheriting the CLI's shell) with explicit `--home` when non-default (`cl-1379`).
    fn spec(&self, installed: PathBuf) -> ServiceSpec {
        let mut args: Vec<std::ffi::OsString> = vec!["calcifer".into()];
        if self.0.home.is_explicit() {
            args.push("--home".into());
            args.push(self.0.home.root().as_os_str().to_owned());
        }
        ServiceSpec {
            name: "calcifer".into(),
            program: installed,
            args,
            log: None,
            environment: Some(::api::env::daemon_launch_environment(false)),
        }
    }

    /// Sends one request by the one retry rule (Paul, 11-09), starting Calcifer when it is gone. A
    /// restart (a refused connection, or Calcifer refusing while it stops) is waited out for any ask:
    /// nothing was carried out. A dropped exchange, 408, 429, 502, 503 or 504 that is not a typed
    /// refusal, or one saying a machine or the Hub did not answer, is asked again only when `ask` is
    /// safe to repeat; an unsafe one says it was not. Each attempt reads Calcifer's record again and is
    /// said, after an exponential backoff with jitter or the wait the answer states, within one deadline
    /// ([`Backoff::call`]); then it fails with its last reason. Any other refusal among those statuses
    /// is the error at once; every other answer is returned.
    async fn send(
        &self,
        ask: Ask,
        build: impl Fn(&reqwest::Client, &str) -> RequestBuilder,
    ) -> Result<Response, Error> {
        let (mut backoff, mut refreshed, mut stale_retried) = (Backoff::call(), false, false);
        let repeats = ask != Ask::Unkeyed;
        let unsent = |error: Error| match repeats {
            true => error,
            false => error.remedy("Not retried; check whether the operation completed before repeating it"),
        };
        loop {
            let holder = self.endpoint().await?;
            let base = format!("http://{}", holder.address);
            let request = build(&self.0.http, &base).bearer_auth(&holder.token);
            let sent = self.heard(holder.pid, Instant::now(), REPORT, request.send()).await;
            let (error, stated, restarting) = match sent {
                // A restart minted a new token: asked again once under the record it published. The same
                // record refused is a refusal.
                Ok(answer) if answer.status() == StatusCode::UNAUTHORIZED && !refreshed => match self.record().filter(|now| now != &holder) {
                    Some(now) => {
                        refreshed = true;
                        self.remember(Some(now));
                        continue;
                    }
                    None => return Ok(answer),
                },
                Ok(answer) if !weather(answer.status()) => return Ok(answer),
                Ok(answer) => {
                    let stated = answer.headers().get(header::RETRY_AFTER).and_then(|v| v.to_str().ok()?.parse().ok());
                    // Not a typed refusal (a HEAD's carries no body): not now.
                    let refusal = match envelope(answer).await {
                        untyped if untyped.code == UNTYPED => Error::new(Kind::Unavailable, "calcifer_unavailable", untyped.into_message()),
                        refusal => refusal,
                    };
                    let restarting = refusal.code == STOPPING;
                    let transient = refusal.code == "calcifer_unavailable" || refusal.transient();
                    if !(restarting || repeats && transient) {
                        return Err(if transient { unsent(refusal) } else { refusal });
                    }
                    let stated = stated.or(refusal.retry_after_s).map(Duration::from_secs);
                    (refusal, stated, restarting)
                }
                // Nobody took the connection: Calcifer is gone or restarting.
                Err(e) if e.is_builder() => return Err(unreachable(e)),
                Err(e) if e.is_connect() => (unreachable(e), None, true),
                // A pooled HTTP/1.1 keep-alive connection closed by the peer surfaces as BrokenPipe /
                // ConnectionReset / UnexpectedEof: silently reconnect once on safe repeatable asks
                // without emitting a noisy warning.
                Err(e) if repeats && !stale_retried && is_stale_pool_error(&e) => {
                    stale_retried = true;
                    continue;
                }
                Err(e) if repeats => (unreachable(e), None, false),
                Err(e) => return Err(unsent(unreachable(e))),
            };
            // The next attempt reads Calcifer's record again: a restart publishes a new one.
            self.remember(None);
            let why = if restarting { RESTARTING } else { error.message.as_str() };
            match backoff.again(why, false, stated) {
                Some((wait, said)) => {
                    if !self.0.json {
                        output::warn(&said);
                    }
                    tokio::time::sleep(wait).await;
                }
                None => {
                    let message = backoff.spent(why);
                    return Err(error.with_message(message));
                }
            }
        }
    }

    /// Samples `done` until it holds or the watched process stalls on liveness evidence
    /// (cl-1375: replaces magic 30 s `STOP_DEADLINE` so vault close / page save on a slow disk
    /// never fails while Calcifer is actively shutting down).
    async fn wait_while_live<F, Fut>(
        &self,
        what: &str,
        pid: Option<u32>,
        floor: Duration,
        done: F,
    ) -> Result<(), Error>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = bool>,
    {
        let began = Instant::now();
        let mut reported = began;
        let mut watcher = pid
            .filter(|&p| p > 0)
            .map(|p| platform::liveness::PidWatcher::with_floor(p, began, floor));
        let mut last_sample = began;
        while !done().await {
            if let Some(w) = watcher.as_mut()
                && last_sample.elapsed() >= platform::liveness::SAMPLE_INTERVAL.min(floor)
            {
                last_sample = Instant::now();
                let report = w.check(last_sample, 0);
                if report.is_stalled() {
                    if report.evidence == Some(platform::liveness::Evidence::Exited) {
                        if done().await {
                            return Ok(());
                        }
                    } else {
                        return Err(Error::new(
                            Kind::Unavailable,
                            "calcifer_stop_stalled",
                            format!("stalled waiting for {what}: {}", report.summary()),
                        )
                        .next("cozy doctor"));
                    }
                }
            }
            if reported.elapsed() >= REPORT {
                reported = Instant::now();
                let waited = began.elapsed().as_secs();
                self.say(&format!("waiting for {what} ({waited}s so far)"));
            }
            tokio::time::sleep(SAMPLE).await;
        }
        Ok(())
    }

    /// The pid of the Calcifer this client last reached.
    fn pid(&self) -> u32 {
        self.holder().map_or(0, |h| h.pid)
    }

    fn say(&self, message: &str) {
        if !self.0.json {
            anstream::eprintln!("{message}");
        }
    }

    /// `answer`, awaited as long as it takes; once Calcifer `pid` has said nothing for `quiet` since
    /// `since`, every few seconds it says so (`unanswered`). A Calcifer that exits closes its
    /// connections, which ends the wait at once; a live one is its user's to judge.
    async fn heard<T>(&self, pid: u32, since: Instant, quiet: Duration, answer: impl Future<Output = T>) -> T {
        tokio::pin!(answer);
        let first = (since + quiet).max(Instant::now());
        let mut report = tokio::time::interval_at(first.into(), REPORT);
        loop {
            tokio::select! {
                out = &mut answer => return out,
                _ = report.tick() => self.say(&unanswered(pid, since.elapsed())),
            }
        }
    }
}

/// Calcifer process `pid` has not answered for `waited`: what that process is doing, as its OS says.
pub(crate) fn unanswered(pid: u32, waited: Duration) -> String {
    let doing = match process::in_kernel(pid) {
        Some(wchan) if wchan.is_empty() => ", in the kernel (D state)".to_owned(),
        Some(wchan) => format!(", in the kernel (D state, {wchan})"),
        None => match process::Birth::of(pid).and_then(|birth| birth.state()) {
            Ok(process::State::Stopped) => ", stopped".to_owned(),
            Ok(process::State::Gone) => ", gone".to_owned(),
            _ => String::new(),
        },
    };
    format!(
        "waiting on Calcifer (pid {pid}{doing}): no response yet after {}s",
        waited.as_secs()
    )
}

/// A run's events, resumed from the last durable one whenever the connection closes before the
/// terminal event, across a Calcifer restart too. Dropping it cancels nothing.
pub(crate) struct Events {
    client: Client,
    path: String,
    cursor: u64,
    stream: Option<Response>,
    sse: Sse,
    /// Whether this connection has carried an event.
    received: bool,
    /// The pauses before reconnecting: connections in a row to one Calcifer that closed carrying no
    /// event end it.
    reconnects: Backoff,
    /// The Calcifer (its pid) the last connection was opened on.
    opened_on: Option<u32>,
    /// A reconnect found another Calcifer: the one followed restarted.
    restarted: bool,
    /// The words it carried so far: a new connection says them again, and none is read twice.
    heard: Heard,
    /// The last event began the answer over.
    over: bool,
    /// Reads past the terminal event until Calcifer ends the stream.
    landing: bool,
    /// The terminal event was read.
    ended: bool,
    done: bool,
    stream_timeout: Duration,
}

impl Events {
    /// Reads on after `None` from where it stopped: a landing follower whose run still owes an
    /// output (its Calcifer stopped) waits again.
    pub(crate) fn again(&mut self) {
        self.done = false;
    }

    /// Whether the stream was resumed on a Calcifer that restarted since it was last read; asked
    /// once.
    pub(crate) fn restarted(&mut self) -> bool {
        std::mem::take(&mut self.restarted)
    }

    /// Whether the last event read is of another attempt at the run that answers otherwise: the words read before it are no part of
    /// the answer.
    pub(crate) fn over(&self) -> bool {
        self.over
    }

    /// The words read so far.
    pub(crate) fn heard(&self) -> &Heard {
        &self.heard
    }

    /// The next event; `None` after the terminal one, or for a landing stream once Calcifer ends
    /// it after that. A dropped call loses no event, but a reconnect's pause and retries start
    /// over: a caller keeps one call going.
    pub(crate) async fn next(&mut self) -> Option<Result<Event, Error>> {
        while !self.done {
            if let Some(mut event) = self.parsed() {
                let news = self.heard.hear(&mut event);
                match news {
                    News::On | News::Over => {}
                    News::Known => continue,
                    News::Missed => {
                        (self.stream, self.sse) = (None, Sse::default());
                        continue;
                    }
                }
                self.over = news == News::Over;
                if let Some(n) = event.sequence_number() {
                    self.cursor = self.cursor.max(n);
                }
                self.received = true;
                self.ended |= event.is_terminal();
                self.done = self.ended && !self.landing;
                return Some(Ok(event));
            }
            let Some(stream) = self.stream.as_mut() else {
                match self.open().await {
                    Ok(stream) => {
                        // A restart closed the last connection, not a stream with nothing to say.
                        let on = self.client.pid();
                        if self.opened_on.is_some_and(|before| before != on) {
                            (self.restarted, self.reconnects) = (true, Backoff::transfer());
                        }
                        self.opened_on = Some(on);
                        self.stream = Some(stream);
                    }
                    Err(error) => {
                        self.done = true;
                        return Some(Err(error));
                    }
                }
                continue;
            };
            match tokio::time::timeout(self.stream_timeout, stream.chunk()).await {
                Ok(Ok(Some(bytes))) => self.sse.push(&bytes),
                // An ended run's stream ends once its outputs settled; its follower checks them.
                Ok(Ok(None)) if self.ended => {
                    self.stream = None;
                    self.done = true;
                }
                // A close, transport error, or missed keepalives is not a verdict: reconnect from the cursor.
                Ok(Ok(None)) | Ok(Err(_)) | Err(_) => {
                    (self.stream, self.sse) = (None, Sse::default());
                    let moved = std::mem::take(&mut self.received);
                    match self.reconnects.after(moved, None) {
                        Some(pause) => tokio::time::sleep(pause).await,
                        None => {
                            self.done = true;
                            let n = self.reconnects.attempts();
                            let said = format!("The run's event stream closed {n} times in a row without an event; the run goes on");
                            return Some(Err(Error::new(Kind::Unavailable, "events_closed", said).next("cozy run ls")));
                        }
                    }
                }
            }
        }
        None
    }

    async fn open(&self) -> Result<Response, Error> {
        let cursor = self.cursor;
        let answer = self.client.send(Ask::Read, |c, base| {
            c.get(format!("{base}{}", self.path))
                .query(&[("starting_after", cursor)])
                .header(header::ACCEPT, "text/event-stream")
        });
        ok(answer.await?).await
    }

    /// The next event this build reads; event types it does not know are skipped.
    fn parsed(&mut self) -> Option<Event> {
        while let Some(data) = self.sse.next() {
            if let Ok(event) = serde_json::from_str(&data) {
                return Some(event);
            }
        }
        None
    }
}

/// A workflow's events, resumed from the last seen sequence (`Last-Event-ID` / `after`) whenever
/// the connection closes before `WorkflowEventKind::Done`, including across Calcifer restarts or
/// transient remote-machine SSE drops.
pub(crate) struct WorkflowEvents {
    client: Client,
    id: String,
    path: String,
    machine: Option<String>,
    cursor: u64,
    stream: Option<Response>,
    sse: Sse,
    /// Whether this connection has carried a new event.
    received: bool,
    reconnects: Backoff,
    opened_on: Option<u32>,
    done: bool,
    stream_timeout: Duration,
}

impl WorkflowEvents {
    pub(crate) async fn next(&mut self) -> Option<Result<WorkflowEvent, Error>> {
        while !self.done {
            if let Some(ev) = self.parsed() {
                if ev.seq > 0 && ev.seq <= self.cursor {
                    continue;
                }
                self.cursor = self.cursor.max(ev.seq);
                self.received = true;
                if matches!(ev.kind, WorkflowEventKind::Done { .. }) {
                    self.done = true;
                }
                return Some(Ok(ev));
            }
            let Some(stream) = self.stream.as_mut() else {
                match self.open().await {
                    Ok(stream) => {
                        // A Calcifer restart closed the previous connection, not an empty stream.
                        let on = self.client.pid();
                        if self.opened_on.is_some_and(|before| before != on) {
                            self.reconnects = Backoff::transfer();
                        }
                        self.opened_on = Some(on);
                        self.stream = Some(stream);
                    }
                    Err(error)
                        if matches!(
                            error.code.as_str(),
                            "machine_booting" | "machine_unanswered" | "machine_unreachable"
                        ) =>
                    {
                        match self.reconnects.after(false, None) {
                            Some(pause) => tokio::time::sleep(pause).await,
                            None => {
                                self.done = true;
                                return Some(Err(error));
                            }
                        }
                    }
                    Err(error) => {
                        self.done = true;
                        return Some(Err(error));
                    }
                }
                continue;
            };
            match tokio::time::timeout(self.stream_timeout, stream.chunk()).await {
                Ok(Ok(Some(bytes))) => self.sse.push(&bytes),
                // Clean EOF before `Done`: check whether the workflow already finished (for
                // example if `Done` was evicted or our cursor was already at the terminal seq).
                Ok(Ok(None)) => {
                    (self.stream, self.sse) = (None, Sse::default());
                    let moved = std::mem::take(&mut self.received);
                    if !moved
                        && let Ok(state) = self.snapshot().await
                        && state.status.is_terminal()
                    {
                        self.done = true;
                        let at_ms = state.finished_at_ms.unwrap_or(state.started_at_ms);
                        return Some(Ok(WorkflowEvent {
                            seq: self.cursor.saturating_add(1),
                            at_ms,
                            kind: WorkflowEventKind::Done { state },
                        }));
                    }
                    match self.reconnects.after(moved, None) {
                        Some(pause) => tokio::time::sleep(pause).await,
                        None => {
                            self.done = true;
                            return Some(Err(Error::new(
                                Kind::Unavailable,
                                "workflow_stream_closed",
                                format!(
                                    "workflow {} stream closed before reporting a final status",
                                    self.id
                                ),
                            )
                            .next(format!("cozy workflow watch {}", self.id))));
                        }
                    }
                }
                // Transport error or missed keepalives: reconnect from `cursor`.
                Ok(Err(_)) | Err(_) => {
                    (self.stream, self.sse) = (None, Sse::default());
                    let moved = std::mem::take(&mut self.received);
                    match self.reconnects.after(moved, None) {
                        Some(pause) => tokio::time::sleep(pause).await,
                        None => {
                            self.done = true;
                            return Some(Err(Error::new(
                                Kind::Unavailable,
                                "workflow_stream_closed",
                                format!(
                                    "workflow {} stream closed before reporting a final status",
                                    self.id
                                ),
                            )
                            .next(format!("cozy workflow watch {}", self.id))));
                        }
                    }
                }
            }
        }
        None
    }

    async fn open(&self) -> Result<Response, Error> {
        let cursor = self.cursor;
        let machine = self.machine.as_deref();
        self.client
            .opened(|c, base| {
                let mut req = c
                    .get(format!("{base}{}", self.path))
                    .header(header::ACCEPT, "text/event-stream");
                if let Some(m) = machine {
                    req = req.query(&[("machine", m)]);
                }
                if cursor > 0 {
                    req = req
                        .query(&[("after", cursor)])
                        .header("last-event-id", cursor.to_string());
                }
                req
            })
            .await
    }

    async fn snapshot(&self) -> Result<WorkflowState, Error> {
        match self.machine.as_deref() {
            Some(m) => self.client.get_query(&self.path, &[("machine", m)]).await,
            None => self.client.get(&self.path).await,
        }
    }

    fn parsed(&mut self) -> Option<WorkflowEvent> {
        while let Some(data) = self.sse.next() {
            if let Ok(event) = serde_json::from_str(&data) {
                return Some(event);
            }
        }
        None
    }
}

/// One list-level stream (`Client::watch`).
pub(crate) struct Watch<T> {
    client: Client,
    stream: Response,
    sse: Sse,
    /// When it last carried anything, a keepalive included.
    heard: Instant,
    /// A live view's: it shows `silence` in its title instead of saying it.
    pub(crate) quiet: bool,
    /// It said `resync`.
    behind: bool,
    of: std::marker::PhantomData<T>,
}

impl<T: DeserializeOwned> Watch<T> {
    /// The next item, skipping types this build does not read; `None` once the stream closed.
    /// Cancel-safe.
    pub(crate) async fn next(&mut self) -> Option<T> {
        loop {
            while let Some(data) = self.sse.next() {
                if let Ok(item) = serde_json::from_str(&data) {
                    return Some(item);
                }
            }
            let chunk = match self.quiet {
                true => self.stream.chunk().await,
                false => {
                    let pid = self.client.pid();
                    self.client.heard(pid, self.heard, 2 * KEEPALIVE, self.stream.chunk()).await
                }
            };
            match chunk {
                Ok(Some(bytes)) => {
                    self.heard = Instant::now();
                    self.sse.push(&bytes);
                }
                Ok(None) | Err(_) => return None,
            }
        }
    }

    pub(crate) fn quiet(self) -> Self {
        Self { quiet: true, ..self }
    }

    /// Calcifer not answering on this stream past two keepalives, said for a view's title.
    pub(crate) fn silence(&self) -> Option<String> {
        let waited = self.heard.elapsed();
        (waited >= 2 * KEEPALIVE).then(|| unanswered(self.client.pid(), waited))
    }
}

impl Watch<StreamEvent> {
    /// The next change; `None` once the stream closed or fell behind, and from then on: either way
    /// something may have been missed, so the caller subscribes and reads again. Cancel-safe: a
    /// `resync` read just before a call was dropped still counts.
    pub(crate) async fn change(&mut self) -> Option<StreamEvent> {
        if self.behind {
            return None;
        }
        let event = self.next().await;
        self.behind = matches!(event, Some(StreamEvent::Resync));
        event.filter(|_| !self.behind)
    }
}

/// A followed machine log. A closed stream is opened again after the last batch's place, across
/// a Calcifer restart too, so no line arrives twice.
pub(crate) struct LogFollow {
    client: Client,
    path: String,
    lines: u64,
    after: Option<String>,
    stream: Option<Response>,
    sse: Sse,
    /// Whether this connection has carried lines.
    received: bool,
    /// The pauses before reconnecting: connections in a row that closed carrying no line end it.
    reconnects: Backoff,
    stream_timeout: Duration,
}

impl LogFollow {
    pub(crate) async fn next(&mut self) -> Result<LogLines, Error> {
        loop {
            if let Some(data) = self.sse.next() {
                if let Ok(LogEvent::Lines { after, text }) = serde_json::from_str(&data) {
                    self.after = Some(after.clone());
                    self.received = true;
                    return Ok(LogLines { after, text });
                }
                continue;
            }
            let Some(stream) = self.stream.as_mut() else {
                self.stream = Some(self.open().await?);
                continue;
            };
            match tokio::time::timeout(self.stream_timeout, stream.chunk()).await {
                Ok(Ok(Some(bytes))) => self.sse.push(&bytes),
                Ok(Ok(None)) | Ok(Err(_)) | Err(_) => {
                    (self.stream, self.sse) = (None, Sse::default());
                    let moved = std::mem::take(&mut self.received);
                    match self.reconnects.after(moved, None) {
                        Some(pause) => tokio::time::sleep(pause).await,
                        None => {
                            let n = self.reconnects.attempts();
                            return Err(Error::new(Kind::Unavailable, "log_closed", format!("the log stream closed {n} times in a row without a line")));
                        }
                    }
                }
            }
        }
    }

    async fn open(&self) -> Result<Response, Error> {
        let answer = self.client.send(Ask::Read, |c, base| {
            let request = c
                .get(format!("{base}{}", self.path))
                .header(header::ACCEPT, "text/event-stream");
            match &self.after {
                Some(after) => request.query(&[("after", after)]),
                None => request.query(&[("lines", self.lines)]),
            }
        });
        ok(answer.await?).await
    }
}

/// Server-sent events: the `data:` lines of each event, up to its blank line.
#[derive(Default)]
struct Sse {
    buffer: Vec<u8>,
    data: String,
}

impl Sse {
    fn push(&mut self, bytes: &[u8]) {
        self.buffer.extend_from_slice(bytes);
    }

    fn next(&mut self) -> Option<String> {
        while let Some(end) = self.buffer.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.buffer.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line);
            let line = line.trim_end_matches(['\n', '\r']);
            if line.is_empty() {
                if !self.data.is_empty() {
                    return Some(std::mem::take(&mut self.data));
                }
            } else if let Some(value) = line.strip_prefix("data:") {
                if !self.data.is_empty() {
                    self.data.push('\n');
                }
                self.data.push_str(value.strip_prefix(' ').unwrap_or(value));
            }
        }
        None
    }
}

/// A path from segments, each percent-encoded.
/// `cozy calcifer`, detached, saying anything before its own log opens into that log.
fn spawn(spec: &ServiceSpec) -> platform::Result<Detached> {
    process::detach_with_env(
        &spec.program,
        &spec.args,
        spec.log.as_deref(),
        spec.environment.as_ref(),
    )
}

async fn stream_body_to_file(
    mut answer: Response,
    to: &Path,
    expected: Option<&Digest>,
    moved: &(dyn Fn(u64, Option<u64>) + Send + Sync),
) -> Result<Result<u64, Error>, Error> {
    use sha2::Digest as _;
    let total = answer.content_length();
    moved(0, total);
    let unwritable = |e: std::io::Error| {
        Error::new(
            Kind::Unavailable,
            "download_unwritable",
            format!("{}: {e}", to.display()),
        )
    };
    let parent = to
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::Builder::new()
        .prefix(".cozy-dl-")
        .make_in(parent, |p| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(p)
        })
        .map_err(unwritable)?;
    let mut hasher = expected.map(|_| sha2::Sha256::new());
    let mut written = 0;
    loop {
        match answer.chunk().await {
            Ok(Some(chunk)) => {
                temp.as_file_mut().write_all(&chunk).map_err(unwritable)?;
                if let Some(hasher) = &mut hasher {
                    hasher.update(&chunk);
                }
                written += chunk.len() as u64;
                moved(written, total);
            }
            Ok(None) => break,
            Err(e) => return Ok(Err(unreachable(e))),
        }
    }
    if let (Some(want), Some(hasher)) = (expected, hasher) {
        let got = Digest::from_bytes(hasher.finalize().into());
        if got != *want {
            return Err(Error::new(
                Kind::Unavailable,
                "download_mismatch",
                format!("{} came as {got}, not {want}", to.display()),
            ));
        }
    }
    temp.as_file().sync_all().map_err(unwritable)?;
    let temp_path = temp.into_temp_path();
    platform::durable::rename_over(&temp_path, to).map_err(unwritable)?;
    let _ = temp_path.keep();
    Ok(Ok(written))
}

pub(crate) fn path(segments: &[&str]) -> String {
    let mut url = url::Url::parse("http://calcifer/").expect("a base URL");
    url.path_segments_mut()
        .expect("a base URL")
        .extend(segments);
    url.path().to_owned()
}

/// A Calcifer of another version that is kept running (cl-962): what this cozy asked for that it lacks, and why it keeps running.
fn other_version(holder: &Holder, lacks: &str, why: &str) -> Error {
    Error::new(
        Kind::Unavailable,
        "calcifer_other_version",
        format!(
            "Calcifer here is {}, this cozy is {}; run the matching cozy, or `cozy restart` to switch",
            holder.version,
            ::api::VERSION
        ),
    )
    .remedy(format!("It {lacks}; it keeps running: {why}"))
    .next("cozy restart")
}

/// The home's installed `cozy`, the only one Calcifer and the machine run: the path the home
/// records. With none recorded, or a recorded file gone (a package manager moved it), it prefers
/// the canonical installer path (`~/.local/bin/cozy`), else this cozy (Homebrew's stable path,
/// winget, a distro package), and records it.
pub(crate) fn installed(home: &Home) -> Result<PathBuf, Error> {
    let record = home.installed();
    let failed = |e: String| Error::new(Kind::Internal, "installed_unrecorded", e);
    let canonical_bin = home.binary();
    let recorded = std::fs::read_to_string(&record)
        .ok()
        .map(|text| PathBuf::from(text.trim_end()));
    if let Some(recorded) = recorded.filter(|path| path.is_file()) {
        return Ok(recorded);
    }
    let chosen = if canonical_bin.is_file() {
        canonical_bin
    } else {
        let exe = std::env::current_exe().map_err(|e| failed(e.to_string()))?;
        exe.canonicalize().ok().and_then(|exe| homebrew(&exe)).unwrap_or(exe)
    };
    home.open().map_err(|e| failed(e.to_string()))?;
    platform::durable::replace(&record, chosen.to_string_lossy().as_bytes(), 0o600)
        .map_err(|e| failed(e.to_string()))?;
    Ok(chosen)
}

/// Homebrew's `<prefix>/bin/cozy` for a cozy it installed (`api::update::homebrew`).
pub(crate) fn homebrew(exe: &Path) -> Option<PathBuf> {
    api::update::homebrew(exe)
}

/// The refusal a Calcifer that could not start left.
fn refusal(path: &Path) -> Option<Error> {
    let raw = std::fs::read(path).ok()?;
    serde_json::from_slice::<Envelope>(&raw)
        .ok()
        .map(|e| e.error)
}

/// An answer that means "not now": a timeout, a rate limit, or a gateway or server that isn't serving.
fn weather(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 502 | 503 | 504)
}

/// `body` as JSON, encoded once: every send of a call is the same bytes under its key.
fn json_body(body: &(impl Serialize + ?Sized)) -> Result<bytes::Bytes, Error> {
    let encoded = serde_json::to_vec(body).map_err(|e| Error::new(Kind::Validation, "body_invalid", format!("Cannot encode the request: {e}")))?;
    Ok(encoded.into())
}

fn json(request: RequestBuilder, body: &bytes::Bytes) -> RequestBuilder {
    request.header(header::CONTENT_TYPE, "application/json").body(body.clone())
}

fn is_stale_pool_error(error: &reqwest::Error) -> bool {
    let mut source = std::error::Error::source(error);
    while let Some(current) = source {
        if let Some(io_err) = current.downcast_ref::<io::Error>()
            && matches!(
                io_err.kind(),
                io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::UnexpectedEof
            )
        {
            return true;
        }
        source = current.source();
    }
    let text = error.to_string().to_ascii_lowercase();
    text.contains("connection closed before message completed")
        || text.contains("broken pipe")
        || text.contains("connection reset")
}

fn unreachable(error: reqwest::Error) -> Error {
    if error.is_builder() {
        return Error::new(Kind::Validation, "request_invalid", format!("Cannot build the request: {error}"));
    }
    Error::new(
        Kind::Unavailable,
        "calcifer_unreachable",
        format!("Calcifer stopped answering: {error}"),
    )
}

fn vault_uncertain(error: Error) -> Error {
    error.remedy("Check the project's vault status before starting another operation")
}

fn vault_interrupted(reason: &str) -> Error {
    vault_uncertain(Error::new(Kind::Unavailable, "vault_stream_interrupted", format!("Vault operation: {reason}")))
}

fn vault_refusal(status: StatusCode, body: &[u8]) -> Error {
    match serde_json::from_slice::<Envelope>(body) {
        Ok(envelope) => envelope.error,
        // An untyped body may contain a recovery secret; never include it in diagnostics.
        Err(_) => Error::new(Kind::Internal, UNTYPED, format!("Calcifer returned {status} for the vault operation")),
    }
}

async fn ok(answer: Response) -> Result<Response, Error> {
    if answer.status().is_success() {
        Ok(answer)
    } else {
        Err(envelope(answer).await)
    }
}


async fn decode<T: DeserializeOwned>(answer: Response) -> Result<T, Error> {
    let answer = ok(answer).await?;
    let body = answer.bytes().await.map_err(unreachable)?;
    serde_json::from_slice(&body).map_err(|e| {
        Error::new(Kind::Internal, UNTYPED, format!("Cannot read Calcifer's response: {e}"))
    })
}

/// A refusal's typed envelope; a body that is not one is reported as what it was.
async fn envelope(answer: Response) -> Error {
    let status = answer.status();
    let body = answer.bytes().await.unwrap_or_default();
    match serde_json::from_slice::<Envelope>(&body) {
        Ok(envelope) => envelope.error,
        Err(_) => {
            let text = String::from_utf8_lossy(&body);
            let message = match text.trim() {
                "" => format!("Calcifer returned {status}"),
                text => format!("Calcifer returned {status}: {text}"),
            };
            Error::new(Kind::Internal, UNTYPED, message)
        }
    }
}

/// A write's own `Idempotency-Key`, made once per call.
fn write_key() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the OS has randomness");
    format!("cli-{}", hex::encode(bytes))
}

#[cfg(test)]
#[path = "calcifer_client_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "calcifer_restart_tests.rs"]
mod restart_tests;

