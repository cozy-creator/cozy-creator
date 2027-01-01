//! The machine API over HTTP (G/API.md, design/machine-http-api.md): one axum Router behind the
//! pinned-TLS listener, every call authorized by one `Cozy-Cap`, every refusal an
//! `error::Envelope`.
use super::{
    auth::{StreamAuthority, VerifiedActor},
    capability::{self, Grant},
    v1, MachineIdentity,
};
use crate::runs::{actor_id, OutputSnapshot, Runs};
use platform::tail as logs;
use axum::{
    body::{Body, Bytes},
    extract::{rejection::QueryRejection, DefaultBodyLimit, Path, Query, RawQuery, State},
    http::{header, HeaderMap, HeaderValue, StatusCode, Request},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post, put},
    Extension, Json, Router,
};
use api::error::{Envelope, Error};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    io::{Read, Seek, SeekFrom},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use futures_util::{Stream, StreamExt};
use http_body_util::BodyExt as _;
use v1::path;
use tower_service::Service as _;
use base64::{Engine as _, engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD}};

/// A refusal as its envelope, at the status its kind names unless the protocol names another.
#[derive(Debug)]
pub(crate) struct Refusal(pub Error, Option<StatusCode>);
impl From<Error> for Refusal {
    fn from(error: Error) -> Self {
        Self(error, None)
    }
}
impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        let status = self.1.unwrap_or_else(|| {
            StatusCode::from_u16(self.0.http_status()).unwrap_or(StatusCode::BAD_REQUEST)
        });
        (status, Json(Envelope { error: self.0 })).into_response()
    }
}

type Answer = Result<Response, Refusal>;

#[derive(Clone)]
pub(super) struct Machine {
    identity: Arc<MachineIdentity>,
    runs: Arc<Runs>,
}

pub(crate) async fn date_header_middleware(
    request: Request<Body>,
    next: axum::middleware::Next,
) -> Response {
    let mut response = next.run(request).await;
    let formatted = capability::format_http_date(unix_now());
    if let Ok(value) = HeaderValue::from_str(&formatted) {
        response.headers_mut().insert(header::DATE, value);
    }
    response
}

pub(crate) async fn vault_scope_middleware(
    request: Request<Body>,
    next: axum::middleware::Next,
) -> Response {
    let scope = match request
        .headers()
        .get(v1::PROJECT_SCOPE)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(scope) => {
            if let Err(msg) = crate::sealed_vault::validate_scope_id(scope) {
                return Refusal::from(Error::validation("invalid_project_scope", msg))
                    .into_response();
            }
            Some(scope.to_owned())
        }
        None => None,
    };
    let (response, used) = crate::sealed_vault::using(crate::sealed_vault::in_optional_scope(scope, next.run(request))).await;
    match used {
        // Its project stays open to the last byte of the answer.
        Some(used) => response.map(|body| {
            Body::new(body.map_frame(move |frame| {
                let _used = &used;
                frame
            }))
        }),
        None => response,
    }
}

/// Locks each project here that nobody uses any more, as long as `runs` lives.
async fn lock_unused_projects(runs: std::sync::Weak<Runs>, lifecycle: Arc<crate::machine::lifecycle::Lifecycle>) {
    let mut changes = crate::activity::status_changes();
    while let Some(held) = runs.upgrade() {
        let Some(unused) = held.service.engine.sealed_vault().map(|vault| vault.unused.clone()) else { return };
        changes.borrow_and_update();
        let lifecycle = lifecycle.clone();
        let waits = tokio::task::spawn_blocking(move || held.lock_unused(&lifecycle)).await.unwrap_or(true);
        tokio::select! {
            () = unused.notified() => {}
            _ = changes.changed(), if waits => {}
        }
    }
}

pub(crate) fn router(identity: Arc<MachineIdentity>, runs: Arc<Runs>) -> Router {
    let vaults = super::vault::router(identity.clone());
    if runs.service.engine.sealed_vault().is_some() {
        tokio::spawn(lock_unused_projects(Arc::downgrade(&runs), identity.lifecycle.clone()));
    }
    routes()
        .route(path::PRIVATE_CLOSE, post(private_close_request))
        .route(path::PROJECT_EXECUTION, get(private_request).head(private_request).post(private_request).put(private_request).delete(private_request))
        .route(path::LOCAL_PRIVATE, get(private_request).head(private_request).post(private_request).put(private_request).delete(private_request))
        .with_state(Machine { identity, runs })
        .merge(vaults)
        .layer(axum::middleware::from_fn(vault_scope_middleware))
        .layer(axum::middleware::from_fn(date_header_middleware))
}

fn routes() -> Router<Machine> {
    Router::new()
        .route(path::PROJECT_GONE, post(project_gone))
        .route(path::PROJECT_GONE_AT, post(project_gone_at))
        .route(path::STATUS, get(status))
        .route(path::PACKAGES, get(packages))
        .route(path::KEEPALIVE, post(keepalive))
        .route(path::EVICT, post(evict))
        .route(path::SCHEDULER_REPLAY, get(scheduler_replay))
        .route(path::RUNS, post(update).layer(DefaultBodyLimit::max(16 << 20)).get(list))
        .route(path::RUNS_BATCH, post(submit).layer(DefaultBodyLimit::max(64 << 20)))
        .route(path::EVENTS, get(events))
        .route(path::HOLD, get(hold))
        .route(path::CANCEL, post(cancel))
        .route(path::RUN_ARTIFACTS, delete(delete_run_artifacts))
        .route(path::ARTIFACTS_LEASE, post(lease_artifact))
        .route(path::ARTIFACT_LEASE, delete(release_artifact_lease))
        .route(path::OUTPUTS_SAVED, post(mark_outputs_saved).layer(DefaultBodyLimit::max(4 << 20)))
        .route(path::VAULT_SCOPE_UNLOCK, post(unlock_vault_scope).layer(DefaultBodyLimit::max(64 << 10)))
        .route(path::VAULT_SCOPE_LOCK, post(lock_vault_scope))
        .route(path::OUTPUT, get(output))
        .route(path::PREVIEW, get(preview))
        .route(path::LOG, get(log))
        .route(path::OBJECT, put(put_object).get(get_object).head(head_object).delete(delete_object))
        .route(path::OBJECTS_HELD, post(held_objects).layer(DefaultBodyLimit::max(16 << 20)))
        .route(path::OBJECTS, put(put_objects))
        .route(path::UPCOMING, put(upcoming))
        .route(path::PREPARE, put(prepare))
        .route(path::MODELS_REMOVE, post(remove_model))
        .route(path::GPUS, get(gpus))
        .route(path::PAIR_OFFER, post(pair_offer).layer(DefaultBodyLimit::max(64 << 10)))
        .route(path::PAIR_CLAIM, post(pair_claim).layer(DefaultBodyLimit::max(64 << 10)))
        .route(path::PAIR_LEAVE, post(pair_leave))
        .route(path::HEALTH, get(health))
        .fallback(|| async { Refusal::from(Error::not_found("route_not_found", "this machine serves no such path")) })
        .method_not_allowed_fallback(|| async {
            Refusal(Error::validation("method_not_allowed", "this path takes another method"), Some(StatusCode::METHOD_NOT_ALLOWED))
        })

}

async fn private_close_request(State(m): State<Machine>, Path(project): Path<String>, request: Request<Body>) -> Response {
    private_request(State(m), Path((project, "close".into())), request).await
}

/// New privacy namespace: authenticate and verify a live protected-view proof BEFORE
/// reading any object body. Unsupported/old peers answer404 before receiving privatebytes.
async fn private_request(State(m): State<Machine>, Path((project, rest)): Path<(String, String)>, request: Request<Body>) -> Response {
    let proof = (|| {
        if !m.identity.lifecycle.is_local() {
            return Err(Error::forbidden("local_private_only", "private filesystem execution is supported only by this computer's local machine"));
        }
        let caller = m.caller(request.headers())?;
        caller.machine()?;
        m.require_owner(&caller, "project_owner_only", "only this machine's owner may use its private project storage")?;
        let encoded = request.headers().get(v1::LOCAL_PRIVATE_DESCRIPTOR).and_then(|value| value.to_str().ok())
            .filter(|value| value.len() <= 12000).ok_or_else(|| Error::forbidden("private_storage_proof", "the private workspace proof is absent"))?;
        let decoded = URL_SAFE_NO_PAD.decode(encoded).map_err(|_| Error::forbidden("private_storage_proof", "the private workspace descriptor is invalid"))?;
        let descriptor: v1::LocalPrivateStorage = serde_json::from_slice(&decoded).map_err(|_| Error::forbidden("private_storage_proof", "the private workspace descriptor is invalid"))?;
        if descriptor.project_id != project { return Err(Error::forbidden("private_storage_scope", "the private workspace names another project")); }
        let token = request.headers().get(v1::LOCAL_PRIVATE_TOKEN).and_then(|value| value.to_str().ok())
            .ok_or_else(|| Error::forbidden("private_storage_proof", "the private workspace proof is absent"))?.to_owned();
        Ok::<_, Error>((descriptor, token, actor_id(caller.actor)))
    })();
    let (descriptor, token, actor) = match proof { Ok(value) => value, Err(error) => return Refusal::from(error).into_response() };
    let (runs, project, vault_scope) = (m.runs.clone(), descriptor.clone(), crate::sealed_vault::current_scope());
    let opened = tokio::task::spawn_blocking(move || crate::sealed_vault::within_optional_scope(vault_scope, || crate::runs::open_private(&runs, &project, &token, &actor))).await
        .unwrap_or_else(|_| Err(Error::internal("private_storage_stopped", "opening the private workspace stopped")));
    if let Err(error) = opened { return Refusal::from(error).into_response(); }
    if rest == "health" && request.method() == axum::http::Method::GET {
        return Json(v1::ProjectExecutionCapabilities { protected_journal: true, protected_objects_and_scratch: true,
            filesystem_write_confinement: false, quiescent_seal: true }).into_response();
    }
    if rest == "close" && request.method() == axum::http::Method::POST {
        let headers = request.headers().clone();
        return crate::private_io::request(descriptor, close_private(State(m), headers)).await.into_response();
    }
    // A private scope is data execution, never software updates, pairing, or global machine log access.
    if rest.starts_with("logs/")
        || rest.starts_with("pair/")
        || rest == "keepalive"
        || rest == "evict"
        || rest == "scheduler/replay"
        || rest.starts_with("scheduler/")
        || (rest == "runs" && request.method() != axum::http::Method::GET)
    {
        return Refusal::from(Error::forbidden("private_storage_operation", "this operation is not part of private project execution")).into_response();
    }
    let uri = format!("/v1/{rest}{}", request.uri().query().map(|query| format!("?{query}")).unwrap_or_default());
    let uri = match uri.parse() { Ok(uri) => uri, Err(_) => return Refusal::from(Error::validation("invalid_request", "invalid private request path")).into_response() };
    // Do not carry the outer wildcard's captured URL parameters into the inner router.
    // Every inner Path extractor must see only its own run/digest parameters.
    let (parts, body) = request.into_parts();
    let mut request = Request::new(body);
    *request.method_mut() = parts.method;
    *request.version_mut() = parts.version;
    *request.headers_mut() = parts.headers;
    *request.uri_mut() = uri;
    let mut routing = routes().with_state(m);
    crate::private_io::request(descriptor, async move {
        let ready = std::future::poll_fn(|context| <Router as tower_service::Service<Request<Body>>>::poll_ready(&mut routing, context)).await;
        match ready { Ok(()) => {}, Err(never) => match never {} }
        match routing.call(request).await { Ok(response) => response, Err(never) => match never {} }
    }).await
}

/// Calcifer found project `project`'s folder gone (cl-1031): its journal rows, scope, executors and memo tier go, now or as the last of
/// its runs here ends.
async fn project_gone(State(m): State<Machine>, Path(project): Path<String>, headers: HeaderMap) -> Answer {
    if !m.identity.lifecycle.is_local() {
        return Err(Error::forbidden("local_private_only", "only this computer's local machine runs its projects").into());
    }
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "project_owner_only", "only this machine's owner may manage its project storage")?;
    m.call(move |runs| {
        runs.service.engine.forget_project(&project).map(drop).map_err(|error| match error.kind() {
            std::io::ErrorKind::AlreadyExists => Error::conflict("project_present", error.to_string()),
            _ => Error::conflict("private_storage_busy", error.to_string()),
        })
    }).await?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

/// See `Runs::view_gone`.
async fn project_gone_at(State(m): State<Machine>, headers: HeaderMap, body: Bytes) -> Answer {
    if !m.identity.lifecycle.is_local() {
        return Err(Error::forbidden("local_private_only", "only this computer's local machine runs its projects").into());
    }
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "project_owner_only", "only this machine's owner may manage its project storage")?;
    let gone: v1::ViewGone = serde_json::from_slice(&body).map_err(|_| Error::validation("view_gone_invalid", "a view gone names its project and its path"))?;
    m.call(move |runs| runs.view_gone(&gone)).await?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn close_private(State(m): State<Machine>, headers: HeaderMap) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "project_owner_only", "only this machine's owner may manage its project storage")?;
    let descriptor = crate::private_io::current().ok_or_else(|| Error::forbidden("private_storage_scope", "no private workspace was selected"))?;
    let actor = actor_id(caller.actor);
    m.call(move |runs| {
        runs.service.engine.assert_private_idle(&descriptor.project_id).map_err(|_| Error::conflict("private_storage_busy", "private execution or output finalization is still active"))?;
        if let Some(pool) = runs.service.pool() { pool.close_private_namespace(&descriptor).map_err(|_| Error::conflict("private_storage_busy", "a private executor is still exiting"))?; }
        runs.purge_private_wasm_memo(&descriptor.project_id);
        runs.service.let_go_in(&descriptor.project_id);
        runs.service.engine.close_private_storage(&descriptor.project_id).map_err(|_| Error::conflict("private_storage_busy", "private output custody is still active"))?;
        crate::private_io::close(&descriptor, &actor).map_err(|_| Error::conflict("private_storage_busy", "private input/output handles are still in use"))
    }).await?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

/// Who may do what: a machine-scope cap does everything as its signer; a run-scope cap (a play
/// link) may only read its run's events and its granted outputs, until its expiry.
pub(super) struct Caller {
    pub actor: VerifiedActor,
    grant: Grant,
}
impl Caller {
    fn machine(&self) -> Result<(), Error> {
        match self.grant.action == capability::MACHINE {
            true => Ok(()),
            false => Err(Error::forbidden("capability_scope", "this call needs a machine-scope Cozy-Cap")),
        }
    }
    /// An output-limited run grant (a browser playback link), which sees only those outputs.
    pub(super) fn limit(&self) -> Option<Grant> {
        let limited = self.grant.action != capability::MACHINE && !self.grant.outputs.is_empty();
        limited.then(|| self.grant.clone())
    }
    fn run(&self, id: &str, output: Option<(&str, Option<u32>)>) -> Result<(), Error> {
        let allowed = self.grant.action == capability::MACHINE
            || match output {
                Some((name, index)) => self.grant.allows(id, name, index),
                None => self.grant.run == id,
            };
        match allowed {
            true => Ok(()),
            false => Err(Error::forbidden("capability_scope", "the capability does not grant this")),
        }
    }
    /// Authorizes reading `digest` (`sha256:<hex>`): either a machine-scope cap (reading the
    /// signer's own objects) or an object-scoped selective read grant covering `digest` (reading
    /// the grantor's objects). Returns the object owner's actor id.
    fn object_read(&self, digest: &str) -> Result<String, Error> {
        if self.grant.action == capability::MACHINE {
            return Ok(actor_id(self.actor));
        }
        if self.grant.allows_object(digest) {
            let grantor = if self.grant.grantor.is_empty() {
                actor_id(self.actor)
            } else {
                self.grant.grantor.clone()
            };
            return Ok(grantor);
        }
        Err(Error::forbidden(
            "capability_scope",
            "the capability does not grant access to this object",
        ))
    }
}

impl Machine {
    fn caller(&self, headers: &HeaderMap) -> Result<Caller, Error> {
        let token = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix(capability::SCHEME))
            .ok_or_else(|| Error::credential("capability_absent", "the call carries no Cozy-Cap"))?;
        let authority = &self.identity.authority;
        let (grant, actor) = authority
            .verify(token, unix_now(), "")
            .map_err(|refusal| match refusal {
                capability::Refusal::Expired => {
                    Error::credential("capability_expired", refusal.to_string())
                }
                refusal => Error::credential("capability_invalid", refusal.to_string()),
            })?;
        if let Some(said) = headers.get(v1::CLIENT).and_then(|value| value.to_str().ok()) {
            crate::clients::heard(&crate::runs::actor_id(actor), said);
        }
        Ok(Caller { actor, grant })
    }

    /// Checks whether the active vault scope is present, unlocked, and authorized for `caller`
    /// before entering a data handler:
    /// - Missing `Cozy-Project-Scope` header when sealed vault is active -> `400 missing_vault_scope`.
    /// - Scope locked or caller's actor has not proven `K_scope` -> `423 vault_locked` with
    ///   `metadata: { "scope": scope_id }`.
    fn require_scope_unlocked(&self, _headers: &HeaderMap, caller: &Caller) -> Result<(), Refusal> {
        let Some(vault) = self.runs.service.engine.sealed_vault() else {
            return Ok(());
        };
        let Some(scope) = crate::sealed_vault::current_scope() else {
            return Err(Error::validation(
                "missing_vault_scope",
                "this worker has an encrypted vault enabled; supply Cozy-Project-Scope",
            )
            .into());
        };
        let actor = actor_id(caller.actor);
        if let Some(used) = vault.enter(&scope, &actor) {
            crate::sealed_vault::hold(used);
            return Ok(());
        }
        let mut err = Error::conflict(
            "vault_locked",
            format!("encrypted worker vault scope {scope} is locked; unlock with its scope vault key"),
        )
        .with_status(Some(423));
        err.metadata = Some(serde_json::json!({
            "scope": scope,
        }));
        Err(Refusal(err, Some(StatusCode::LOCKED)))
    }

    /// Resolves and authorizes the vault scope for a run-scoped read (`events`, `output`,
    /// `preview`): honors an explicit `Cozy-Project-Scope` header strictly, or resolves the run's
    /// unlocked scope from `SealedVaultManager` when no scope header was supplied (e.g. HTTP play
    /// links in a browser).
    fn require_run_scope_unlocked(&self, caller: &Caller, id: &str) -> Result<Option<String>, Refusal> {
        self.runs
            .resolve_vault_scope(caller.actor, id)
            .map_err(Refusal::from)
    }

    fn require_owner(&self, caller: &Caller, code: &'static str, message: &'static str) -> Result<(), Error> {
        if !caller.actor.owns_machine {
            return Err(Error::forbidden(code, message));
        }
        Ok(())
    }

    /// A response stream lives until its key stops authorizing; a play link's also until its
    /// expiry. A machine cap's expiry held at open: a long run, upload or read outlives it.
    pub(super) fn authority(&self, caller: &Caller) -> StreamAuthority {
        let expires = (caller.grant.action != capability::MACHINE).then_some(caller.grant.expires);
        StreamAuthority::new(self.identity.authority.keys.clone(), caller.actor, expires)
    }

    /// Holds idle release, and an update's activation, while a call that may start work runs.
    fn admit(&self) -> Result<crate::machine::lifecycle::Admission, Error> {
        self.identity.lifecycle.admit()
    }

    pub(super) async fn call<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Arc<Runs>) -> Result<T, Error> + Send + 'static,
    ) -> Result<T, Error> {
        blocking(&self.runs, f).await
    }
}

/// `f` on the blocking pool: the journal and files are synchronous.
pub(crate) async fn blocking<T: Send + 'static>(
    runs: &Arc<Runs>,
    f: impl FnOnce(&Arc<Runs>) -> Result<T, Error> + Send + 'static,
) -> Result<T, Error> {
    let runs = runs.clone();
    let scope = crate::private_io::current();
    let (vault_scope, used) = (crate::sealed_vault::current_scope(), crate::sealed_vault::used());
    tokio::task::spawn_blocking(move || {
        let _used = used;
        crate::sealed_vault::within_optional_scope(vault_scope, || {
            crate::private_io::within_http(scope, || f(&runs))
        })
    })
    .await
    .map_err(|_| Error::internal("machine_operation_stopped", "machine operation stopped"))?
}

/// A thread that takes a request's body and stores it. It ends what it began when the connection breaks, and its project stays open
/// until then.
fn storing<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> tokio::task::JoinHandle<T> {
    let (private, vault_scope, used) = (crate::private_io::current(), crate::sealed_vault::current_scope(), crate::sealed_vault::used());
    tokio::task::spawn_blocking(move || {
        let _used = used;
        crate::private_io::within(private, || crate::sealed_vault::within_optional_scope(vault_scope, f))
    })
}

fn unix_now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_secs() as i64)
}

fn query<T: DeserializeOwned>(query: Result<Query<T>, QueryRejection>) -> Result<T, Error> {
    query.map(|Query(query)| query).map_err(|e| Error::validation("invalid_request", e.body_text()))
}

fn json<T: Serialize>(status: StatusCode, value: &T) -> Response {
    (status, Json(value)).into_response()
}

/// An SSE response of `events`, a comment every 15 s so idle NAT mappings stay open, ended (not
/// closed cleanly) once the caller's authority lapses.
pub(super) fn sse<S>(authority: StreamAuthority, events: S) -> Response
where
    S: Stream<Item = Result<Event, Error>> + Send + 'static,
{
    Sse::new(authority.wrap(Box::pin(events)))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

fn wants_events(headers: &HeaderMap) -> bool {
    headers
        .get(header::ACCEPT)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|accept| accept.contains("text/event-stream"))
}

/// `GET /v1/status`: on a rental, anyone gets the identity frame with the readiness receipt;
/// on a home machine, every call requires a valid machine-scope cap (only `POST /v1/pair/claim`
/// answers without a cap while an offer is open).
async fn status(State(m): State<Machine>, headers: HeaderMap) -> Answer {
    let caller = match headers.contains_key(header::AUTHORIZATION) {
        false if m.identity.lifecycle.is_local() => {
            return Err(Error::credential("capability_absent", "the call carries no Cozy-Cap").into());
        }
        false => None,
        true => Some(m.caller(&headers)?).filter(|c| c.machine().is_ok()),
    };
    let Some(caller) = caller else {
        return Ok(json(StatusCode::OK, &super::machine_status::identity_frame(&m.identity)));
    };
    if !wants_events(&headers) {
        let frame = super::machine_status::frame(&m.identity, &m.runs, caller.actor).await?;
        return Ok(json(StatusCode::OK, &frame));
    }
    // What this key opens here stays open while it follows the machine.
    let connected = m.runs.service.engine.sealed_vault().map(|vault| vault.connect(&actor_id(caller.actor)));
    let frames = super::machine_status::watch(m.identity.clone(), m.runs.clone(), caller.actor).map(move |frame| {
        let _connected = &connected;
        frame.and_then(|frame| event("status", &frame))
    });
    Ok(sse(m.authority(&caller), frames))
}

/// `GET /v1/packages`: every package served by this machine's runtime registry (`cr-426`).
async fn packages(State(m): State<Machine>, headers: HeaderMap) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    let service = m.runs.service.clone();
    let registry = tokio::task::spawn_blocking(move || service.packages())
        .await
        .map_err(|_| Error::internal("packages_stopped", "package registry query stopped"))?
        .map_err(|detail| Error::unavailable("packages_unavailable", detail))?;
    Ok(json(StatusCode::OK, registry.as_ref()))
}

/// `GET /v1/gpus` as SSE (cl-1100, cl-1191): each NVIDIA GPU's gauges (busy share, memory, power against its limit, temperature,
/// clock and the limits on it), read once a second while the caller watches and never otherwise. One with none to read sends one
/// empty reading. Watching is no activity: it holds no idle clock. Under `machine.gpu_samples` (tests) its recorded readings stand
/// in for its GPUs', one a second by the clock, so every reader sees the same one at once.
async fn gpus(State(m): State<Machine>, headers: HeaderMap) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    let gauges = open_gauges(&m.identity, &m.runs).await?;
    let readings = futures_util::stream::unfold((gauges, true), |(gauges, first)| async move {
        if !first {
            if gauges.is_empty() {
                return std::future::pending().await;
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        let at_unix_ms = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |at| at.as_millis() as i64);
        let gpus = gauges.read(at_unix_ms as usize / 1000).await;
        Some((event("gpus", &v1::GpuUse { at_unix_ms, gpus }), (gauges, false)))
    });
    Ok(sse(m.authority(&caller), readings))
}

/// Opens the GPU gauges for `identity`: recorded test samples when configured, else non-blocking
/// cached NVML snapshots (`cl-1435`) so `/v1/gpus` never blocks on a wedged driver.
pub(crate) async fn open_gauges(identity: &Arc<MachineIdentity>, runs: &Arc<Runs>) -> Result<Gauges, Error> {
    match identity.gpu_samples.as_deref().and_then(crate::slowed::samples) {
        Some(samples) => {
            let mut by: std::collections::BTreeMap<u32, Vec<platform::gpu::Sample>> = Default::default();
            for sample in samples {
                by.entry(sample.gpu).or_default().push(sample);
            }
            Ok(Gauges::Recorded(Arc::new(by.into_iter().collect())))
        }
        None => {
            if runs.service.pool().is_some_and(|p| p.has_arbiter()) {
                return Ok(Gauges::Cached(Arc::new(Vec::new())));
            }
            let gpus: Vec<(u32, String)> = identity.gpus.iter().map(|gpu| (gpu.device_index, gpu.device_uuid.clone())).collect();
            if !gpus.is_empty() && gpus.iter().all(|(_, uuid)| platform::gpu::is_monitored(uuid)) {
                if platform::gpu::monitor_has_nvml() {
                    return Ok(Gauges::Cached(Arc::new(gpus)));
                }
                return Ok(Gauges::Cached(Arc::new(Vec::new())));
            }
            let opened = blocking(runs, move |_| {
                Ok(gpus.into_iter().filter_map(|(index, uuid)| Some((index, platform::gpu::Device::open(&uuid).ok()?))).collect::<Vec<_>>())
            })
            .await?;
            Ok(Gauges::Live(Arc::new(opened)))
        }
    }
}

/// Where `GET /v1/gpus` reads: cached background NVML snapshots, direct NVML fallback, or recorded readings.
pub(crate) enum Gauges {
    Cached(Arc<Vec<(u32, String)>>),
    Live(Arc<Vec<(u32, platform::gpu::Device)>>),
    Recorded(Arc<Vec<(u32, Vec<platform::gpu::Sample>)>>),
}

impl Gauges {
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Gauges::Cached(gpus) => gpus.is_empty(),
            Gauges::Live(devices) => devices.is_empty(),
            Gauges::Recorded(gpus) => gpus.is_empty(),
        }
    }

    /// Each GPU's reading now (recorded: its `second`th, round and round); one NVML can't read is left out.
    pub(crate) async fn read(&self, second: usize) -> Vec<v1::GpuReading> {
        let reading = |index: u32, gauge: platform::gpu::Gauge| v1::GpuReading {
            index,
            busy_percent: gauge.busy_percent,
            memory_used_bytes: gauge.memory_used_bytes,
            memory_total_bytes: gauge.memory_total_bytes,
            power_w: gauge.power_w,
            power_limit_w: gauge.power_limit_w,
            temperature_c: gauge.temperature_c,
            sm_mhz: gauge.sm_mhz,
            sm_mhz_max: gauge.sm_mhz_max,
            throttles: gauge.throttles.into_iter().map(str::to_owned).collect(),
        };
        match self {
            Gauges::Cached(gpus) => gpus
                .iter()
                .filter_map(|(index, uuid)| Some(reading(*index, platform::gpu::cached_gauge(uuid)?)))
                .collect(),
            Gauges::Live(devices) => {
                let devices = devices.clone();
                tokio::task::spawn_blocking(move || devices.iter().filter_map(|(index, device)| Some(reading(*index, device.gauge().ok()?))).collect())
                    .await
                    .unwrap_or_default()
            }
            Gauges::Recorded(gpus) => gpus.iter().map(|(index, samples)| reading(*index, samples[second % samples.len()].gauge())).collect(),
        }
    }
}

/// One SSE event named `name` whose data is `value`.
pub(super) fn event<T: Serialize>(name: &str, value: &T) -> Result<Event, Error> {
    Event::default()
        .event(name)
        .json_data(value)
        .map_err(|e| Error::internal("event_unencodable", e.to_string()))
}

/// `POST /v1/keepalive`: owner-only; restarts the idle clock once and answers the frame with the new deadline.
async fn keepalive(State(m): State<Machine>, headers: HeaderMap) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "keepalive_owner_only", "only this machine's owner may renew its idle clock")?;
    let lifecycle = m.identity.lifecycle.clone();
    // The idle ledger is written durably, so on the blocking pool.
    m.call(move |_| lifecycle.renew()).await?;
    let frame = super::machine_status::frame(&m.identity, &m.runs, caller.actor).await?;
    Ok(json(StatusCode::OK, &frame))
}

/// `POST /v1/evict`: owner-only; cancels speculative ahead lists, halts in-flight load-ahead,
/// and terminates idle GPU executors/daemons without restarting the machine (`ev-025`).
async fn evict(State(m): State<Machine>, headers: HeaderMap) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "evict_owner_only", "only this machine's owner may evict its idle GPU executors")?;
    let admitted_upcoming = m.admit()?;
    let admitted_prepare = m.admit()?;
    let actor = caller.actor;
    let evicted = m
        .call(move |runs| {
            let _ = crate::ahead::put(runs, actor, crate::ahead::UPCOMING, vec![], admitted_upcoming);
            let _ = crate::ahead::put(runs, actor, crate::ahead::PREPARE, vec![], admitted_prepare);
            match runs.service.pool() {
                Some(pool) => pool
                    .evict_idle()
                    .map_err(|e| Error::internal("evict_failed", e.to_string())),
                None => Ok(v1::Evicted::default()),
            }
        })
        .await?;
    Ok(json(StatusCode::OK, &evicted))
}

#[derive(Deserialize)]
struct SchedulerReplayQuery { from_seq: Option<u64> }

/// `GET /v1/scheduler/replay`: owner-only deterministic replay of `Engine::NodeScheduler`'s WAL (`cl-1443`).
async fn scheduler_replay(State(m): State<Machine>, headers: HeaderMap, query: Result<Query<SchedulerReplayQuery>, QueryRejection>) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "scheduler_replay_owner_only", "only this machine's owner may replay its scheduler WAL")?;
    let Query(query) = query.map_err(|e| Error::validation("invalid_query", format!("invalid scheduler replay query: {e}")))?;
    let report = m.call(move |runs| match runs.service.pool() {
        Some(pool) => pool.scheduler_replay(query.from_seq).map_err(|e| Error::internal("scheduler_replay_failed", e.to_string())),
        None => Err(Error::unavailable("scheduler_unavailable", "this machine has no active GPU node scheduler")),
    }).await?;
    Ok(json(StatusCode::OK, &report))
}

/// `POST /v1/pair/offer`: owner-only endpoint that mints a short-lived single-use pairing token.
async fn pair_offer(State(m): State<Machine>, headers: HeaderMap, body: Bytes) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "pair_owner_only", "only this machine's owner may create pairing offers")?;
    let req: v1::PairOfferRequest = if body.is_empty() {
        v1::PairOfferRequest::default()
    } else {
        read(&body, "the pairing offer")?
    };
    let ttl_secs = crate::machine::pair::validate_offer_request(&req)?;
    let mut opened_remote = false;
    if let Some(ctrl) = m.identity.remote_pair_listener.as_ref() {
        let mut handle = ctrl.handle.lock().unwrap_or_else(|e| e.into_inner());
        let needs_bind = m.identity.reach_addresses.read().unwrap().is_empty()
            && handle.as_ref().is_none_or(|h| h.is_finished());
        if needs_bind
            && crate::machine::grant::should_bind_remote(
                m.identity.authority.rental,
                &m.identity.home,
                true,
            )
        {
            let host = crate::machine::grant::remote_listen_host(ctrl.configured_listen_host);
            let std_listener = ctrl
                .worker_port
                .and_then(|port| std::net::TcpListener::bind((host, port)).ok())
                .or_else(|| std::net::TcpListener::bind((host, 0)).ok())
                .ok_or_else(|| {
                    Error::unavailable(
                        "remote_listener_failed",
                        "could not bind remote listener for pairing",
                    )
                })?;
            let bound_port = std_listener.local_addr().ok().map(|a| a.port());
            let reach_addrs = crate::serve::reach_addresses(&std_listener, bound_port, None);
            std_listener.set_nonblocking(true).map_err(|e| {
                Error::unavailable(
                    "remote_listener_failed",
                    format!("could not configure remote pairing listener: {e}"),
                )
            })?;
            let listener = tokio::net::TcpListener::from_std(std_listener).map_err(|e| {
                Error::unavailable(
                    "remote_listener_failed",
                    format!("could not register remote pairing listener: {e}"),
                )
            })?;
            let identity = m.identity.clone();
            let runs = m.runs.clone();
            let abort = tokio::spawn(async move {
                if let Err(error) = super::serve_http(listener, identity, runs).await {
                    tracing::error!("pairing remote listener stopped: {error}");
                }
            })
            .abort_handle();
            *handle = Some(abort);
            *m.identity.reach_addresses.write().unwrap() = reach_addrs;
            opened_remote = true;
        }
    }
    let addresses = m.identity.reach_addresses.read().unwrap().clone();
    let fingerprint = api::ids::Digest::of(&m.identity.cert_der);
    let offer = match m.identity.pairing.create_offer(
        &req,
        &m.identity.authority.worker_id,
        &fingerprint,
        addresses,
    ) {
        Ok(offer) => offer,
        Err(err) => {
            if opened_remote {
                if let Some(ctrl) = m.identity.remote_pair_listener.as_ref() {
                    let mut handle = ctrl.handle.lock().unwrap_or_else(|e| e.into_inner());
                    if !m.identity.pairing.has_active()
                        && crate::machine::grant::unshared(&m.identity.home)
                    {
                        if let Some(h) = handle.take() {
                            h.abort();
                        }
                        m.identity.reach_addresses.write().unwrap().clear();
                    }
                }
            }
            return Err(err.into());
        }
    };
    if let Some(ctrl) = m.identity.remote_pair_listener.clone() {
        let home = m.identity.home.clone();
        let pairing = m.identity.pairing.clone();
        let reach_addresses = m.identity.reach_addresses.clone();
        let engine = m.runs.service.engine.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(ttl_secs) + Duration::from_millis(250)).await;
            let mut handle = ctrl.handle.lock().unwrap_or_else(|e| e.into_inner());
            if !pairing.has_active() && crate::machine::grant::unshared(&home) {
                if let Some(h) = handle.take() {
                    h.abort();
                }
                reach_addresses.write().unwrap().clear();
                engine.notify_activity();
            }
        });
    }
    m.runs.service.engine.notify_activity();
    Ok(json(StatusCode::OK, &offer))
}

/// `POST /v1/pair/claim`: unauthenticated over pinned TLS; redeems a single-use pairing secret
/// with ML-DSA-65 proof of possession, persists the peer to `peers.json`, and reloads `Keys`.
async fn pair_claim(State(m): State<Machine>, body: Bytes) -> Answer {
    let req: v1::PairClaimRequest = serde_json::from_slice(&body).map_err(|_| {
        Refusal(
            Error::forbidden("pair_invalid", "invalid pairing claim"),
            Some(StatusCode::FORBIDDEN),
        )
    })?;
    let pairing = m.identity.pairing.clone();
    let worker_id = m.identity.authority.worker_id.clone();
    let worker_for_claim = worker_id.clone();
    let fingerprint = api::ids::Digest::of(&m.identity.cert_der);
    let home = m.identity.home.clone();
    let keys = m.identity.authority.keys.clone();
    let claimed = tokio::task::spawn_blocking(move || {
        pairing.claim(&req, &worker_for_claim, &fingerprint, &home, &keys)
    })
    .await
    .map_err(|_| Error::internal("pair_claim_stopped", "pairing claim operation stopped"))?;
    let tier = match claimed {
        Ok(tier) => tier,
        Err(crate::machine::pair::ClaimError::Invalid) => {
            return Err(Refusal(
                Error::forbidden("pair_invalid", "the pairing token or signature is invalid"),
                Some(StatusCode::FORBIDDEN),
            ));
        }
        Err(crate::machine::pair::ClaimError::Expired) => {
            return Err(Refusal(
                Error::new(
                    api::error::Kind::Conflict,
                    "pair_expired",
                    "the pairing token has expired",
                )
                .with_status(Some(410)),
                Some(StatusCode::GONE),
            ));
        }
        Err(crate::machine::pair::ClaimError::Io(e)) => {
            return Err(Error::internal(
                "pair_persist_failed",
                format!("could not persist paired peer: {e}"),
            )
            .into());
        }
    };
    m.runs.service.engine.notify_activity();
    let addresses = m.identity.reach_addresses.read().unwrap().clone();
    Ok(json(
        StatusCode::OK,
        &v1::PairClaimResponse {
            worker_id,
            tier,
            addresses,
        },
    ))
}

/// `POST /v1/pair/leave`: authenticated peer drops its own entry from this machine's allowlist
/// (`keys/peers.json`) and reloads `Keys`, terminating its own open streams.
async fn pair_leave(State(m): State<Machine>, headers: HeaderMap) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    let pairing = m.identity.pairing.clone();
    let home = m.identity.home.clone();
    let keys = m.identity.authority.keys.clone();
    let pub_key = caller.actor.public_key;
    tokio::task::spawn_blocking(move || pairing.remove_peer_by_key(&pub_key, &home, &keys))
        .await
        .map_err(|_| Error::internal("pair_leave_stopped", "pair leave operation stopped"))?
        .map_err(|e| Error::internal("pair_leave_failed", format!("could not update peer allowlist: {e}")))?;
    m.runs.service.engine.notify_activity();
    Ok(StatusCode::NO_CONTENT.into_response())
}

/// Removes a model's downloaded copies from this machine's store, never its origin. Owner-only.
async fn remove_model(State(m): State<Machine>, headers: HeaderMap, body: Bytes) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "model_remove_owner_only", "only this machine's owner may remove models from its store")?;
    if crate::private_io::current().is_some() {
        return Err(Error::forbidden("model_remove_scoped", "a model leaves the machine's store, never a project's").into());
    }
    let asked: v1::RemoveModel = read(&body, "the model removal")?;
    let model = asked.model.trim().to_owned();
    if !tensorfs::format::model_name(&model) || model.contains('@') {
        return Err(Error::validation("model_ref_invalid", "Specify a model repository as org/name, without a release or lane").into());
    }
    let admitted = m.admit()?;
    let asker = actor_id(caller.actor);
    let removed = m.call(move |runs| {
        // Its asker's own runs by their ids, which its client names as people know them; any other's counted (cl-1223).
        let reading = runs.reading(&model, &asker)?;
        if !reading.none() {
            let who = reading.said("and").unwrap_or_else(|| "another render".to_owned());
            let refused = Error::conflict("model_in_use", format!("{model} is being used by {who}. Remove it once that finishes."));
            return Err(match reading.first() {
                Some(first) => refused.next(format!("cozy run watch {first}")),
                None => refused,
            });
        }
        runs.service.let_go_of(&model);
        let result = runs.service.engine.store.remove_cached_model(&model)
            .map_err(|e| Error::internal("model_remove_failed", e.to_string()))?;
        if result.removed {
            if let Some(vault) = runs.service.engine.sealed_vault() {
                for scope_id in vault.unlocked_scopes() {
                    crate::sealed_vault::within_scope(scope_id, || {
                        let _ = runs.service.engine.with_journal(|journal| journal.move_catalog());
                    });
                }
            } else {
                runs.service.engine.with_journal(|journal| journal.move_catalog())
                    .map_err(|e| Error::internal("model_remove_failed", e.to_string()))?;
            }
            runs.service.engine.notify_activity();
        }
        Ok(v1::RemovedModel { model, removed: result.removed, cache_bytes_removed: result.cache_bytes_removed, retained_bytes: result.retained_bytes })
    }).await?;
    drop(admitted);
    Ok(json(StatusCode::OK, &removed))
}

pub(crate) fn run_id(id: &str) -> Result<(), Error> {
    match id.is_empty() || id.len() > 256 {
        true => Err(Error::validation("invalid_run_id", "a run id is 1-256 bytes")),
        false => Ok(()),
    }
}

/// A request's body. One that can't be read is refused with the field that doesn't fit, never with what's in it.
pub(super) fn read<T: serde::de::DeserializeOwned>(body: &[u8], what: &str) -> Result<T, Error> {
    executor_api::read_json(body).map_err(|why| Error::validation("invalid_request", format!("{what} can't be read: {why}")))
}

/// `POST /v1/runs`: a machine update (owner-only), the one request a controller of another release sends:
/// accepted (201), or answered as the one its id names (200).
async fn update(State(m): State<Machine>, headers: HeaderMap, body: Bytes) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "update_owner_only", "only this machine's owner may update it")?;
    let request: v1::RunRequest = read(&body, "the run request")?;
    run_id(&request.id)?;
    if request.spec.kind != v1::RunKind::Update {
        return Err(Error::validation("invalid_kind", format!("work is sent to POST {}", path::RUNS_BATCH)).into());
    }
    let (created, state) = super::machine_update::submit(m.identity.clone(), m.runs.clone(), caller.actor, request).await?;
    let status = if created { StatusCode::CREATED } else { StatusCode::OK };
    Ok(json(status, &state))
}

/// `POST /v1/runs/batch`: the one admission of work (cl-816). The runs are accepted together
/// before any prepares, so the scheduler packs them as the machine's quote did; each is new or
/// answered as the one its id and spec name, or refused alone. They are admitted before they are
/// accepted: an update's activation and a rental's idle release wait for them.
async fn submit(State(m): State<Machine>, headers: HeaderMap, body: Bytes) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    let mut batch: v1::RunBatch = read(&body, "the run batch")?;
    for request in &batch.runs {
        run_id(&request.id)?;
    }
    // Someone else's computer never pauses this machine's owner's work (cl-1607).
    if !m.identity.authority.keys.trusts(&caller.actor.public_key) {
        for run in &mut batch.runs {
            run.spec.priority = run.spec.priority.min(v1::Priority::Normal);
        }
    }
    // The run the answer goes on following (cl-1172): its events need no second round trip.
    let follow = batch.runs.iter().position(|run| run.id == batch.follow).filter(|_| wants_events(&headers));
    let followed_id = std::mem::take(&mut batch.follow);
    let admitted = m.admit()?;
    let actor = caller.actor;
    let carried = std::mem::take(&mut batch.objects);
    let accepted = m.call(move |runs| {
        runs.accept_carrying(actor, carried, batch.runs)
    }).await?;
    drop(admitted);
    let runs: Vec<v1::Admitted> = (accepted.into_iter())
        .map(|admitted| match admitted {
            Ok((created, state)) => v1::Admitted { created, state: Some(state), refusal: None },
            Err(error) => v1::Admitted { refusal: Some(error), ..Default::default() },
        })
        .collect();
    let answer = v1::RunBatchAnswer { runs };
    if !follow.is_some_and(|at| answer.runs[at].state.is_some()) {
        return Ok(json(StatusCode::OK, &answer));
    }
    let events = match super::machine_runs::follow(m.runs.clone(), caller.actor, followed_id, 0, caller.limit()).await {
        Ok(events) => events,
        Err(_) => return Ok(json(StatusCode::OK, &answer)),
    };
    let first = futures_util::stream::once(std::future::ready(event(v1::ADMITTED, &answer)));
    let events = first.chain(received(events).map(|e| e.and_then(|e| run_event(&e))));
    Ok(sse(m.authority(&caller), followed(&m.identity, events)))
}

/// `PUT /v1/upcoming` (cl-967): the caller's upcoming jobs here, nearest first, each prepared behind every run (`ahead`).
async fn upcoming(State(m): State<Machine>, headers: HeaderMap, body: Bytes) -> Answer {
    let list: v1::Upcoming = read(&body, "the upcoming list")?;
    listed(m, headers, crate::ahead::UPCOMING, list.jobs).await
}

/// `PUT /v1/prepare` (cl-967): what the caller expects demand for here, with no job yet, behind every upcoming job (`ahead`).
async fn prepare(State(m): State<Machine>, headers: HeaderMap, body: Bytes) -> Answer {
    let list: v1::Prepare = read(&body, "the prepare list")?;
    listed(m, headers, crate::ahead::PREPARE, list.items).await
}

async fn listed(m: Machine, headers: HeaderMap, prefix: &'static str, items: Vec<v1::Predicted>) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    for item in &items {
        run_id(&format!("{prefix}{}", item.key))?;
    }
    let admitted = m.admit()?;
    let actor = caller.actor;
    m.call(move |runs| crate::ahead::put(runs, actor, prefix, items, admitted)).await?;
    Ok(StatusCode::ACCEPTED.into_response())
}


#[derive(Deserialize)]
struct Page {
    #[serde(default)]
    before: u64,
    #[serde(default)]
    limit: u32,
}

/// `GET /v1/runs`: the runs the caller reads, newest first, before the run numbered `?before=`.
async fn list(State(m): State<Machine>, headers: HeaderMap, page: Result<Query<Page>, QueryRejection>) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    let (Page { before, limit }, actor) = (query(page)?, caller.actor);
    let list = m.call(move |runs| runs.list(actor, before, limit)).await?;
    Ok(json(StatusCode::OK, &list))
}

#[derive(Deserialize)]
struct After {
    #[serde(default)]
    after: u64,
}

/// `GET /v1/runs/{id}/events`: the run's log as SSE after `Last-Event-ID` (or `?after=`), its
/// snapshot first. Closing it never cancels; it holds no admission, only the idle clock.
async fn events(
    State(m): State<Machine>,
    Path(id): Path<String>,
    headers: HeaderMap,
    after: Result<Query<After>, QueryRejection>,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.run(&id, None)?;
    let last = headers.get("last-event-id").and_then(|v| v.to_str().ok()?.trim().parse().ok());
    let after = last.unwrap_or(query(after)?.after);
    let (identity, actor, owned) = (m.identity.clone(), caller.actor, id.clone());
    if m.call(move |runs| super::machine_update::owns(&identity, runs, actor, &owned))
        .await?
    {
        caller.machine()?;
        let events = super::machine_update::events(m.identity.clone(), id, after).await?;
        let events = followed(&m.identity, events.map(|e| e.and_then(|e| run_event(&e))));
        return Ok(sse(m.authority(&caller), events));
    }
    let vault_scope = m.require_run_scope_unlocked(&caller, &id)?;
    let events = crate::sealed_vault::in_optional_scope(
        vault_scope,
        super::machine_runs::follow(m.runs.clone(), caller.actor, id, after, caller.limit()),
    )
    .await?;
    let events = received(events);
    Ok(sse(m.authority(&caller), followed(&m.identity, events.map(|e| e.and_then(|e| run_event(&e))))))
}

/// `GET /v1/runs/{id}/hold`: a stream without events that keeps the GPU of the run's project free for its next ask, until it's closed.
async fn hold(State(m): State<Machine>, Path(id): Path<String>, headers: HeaderMap) -> Answer {
    let caller = m.caller(&headers)?;
    caller.run(&id, None)?;
    let vault_scope = m.require_run_scope_unlocked(&caller, &id)?;
    let held = crate::sealed_vault::in_optional_scope(vault_scope, super::machine_runs::hold(m.runs.clone(), caller.actor, id)).await?;
    Ok(sse(m.authority(&caller), held))
}

/// What `receiver` receives, as a stream.
pub(crate) fn received<T>(mut receiver: tokio::sync::mpsc::Receiver<T>) -> impl Stream<Item = T> {
    futures_util::stream::poll_fn(move |cx| receiver.poll_recv(cx))
}

/// `events` holding the machine's idle clock while a client follows them.
pub(crate) fn followed<S: Stream + Send + 'static>(identity: &MachineIdentity, events: S) -> impl Stream<Item = S::Item> + Send + 'static {
    let held = identity.lifecycle.follow();
    events.map(move |event| {
        let _held = &held;
        event
    })
}

/// A run event as SSE: named by its variant, its sequence as the id when it is durable.
pub(super) fn run_event(event: &v1::RunEvent) -> Result<Event, Error> {
    let name = event.event.name();
    // The Responses API's event object alone, as any client of it reads one (xs-209).
    if let v1::Event::OutputTextDelta(delta) | v1::Event::ReasoningTextDelta(delta) | v1::Event::CallingDelta(delta) = &event.event {
        return self::event(name, delta);
    }
    let durable = !matches!(name, "state" | "progress" | "gpu") && event.sequence > 0;
    let sse = self::event(name, event)?;
    Ok(if durable { sse.id(event.sequence.to_string()) } else { sse })
}

/// `POST /v1/runs/{id}/cancel`. An unknown id is tombstoned as canceled.
async fn cancel(State(m): State<Machine>, Path(id): Path<String>, headers: HeaderMap) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    run_id(&id)?;
    let (identity, actor, owned) = (m.identity.clone(), caller.actor, id.clone());
    if m.call(move |runs| super::machine_update::owns(&identity, runs, actor, &owned)).await? {
        return Ok(json(StatusCode::OK, &super::machine_update::cancel(&m.identity, &id).await?));
    }
    m.require_scope_unlocked(&headers, &caller)?;
    Ok(json(StatusCode::OK, &m.call(move |runs| runs.cancel(actor, &id)).await?))
}

/// `DELETE /v1/runs/{id}/artifacts`: immediately unlinks all output/input blobs, results, staging,
/// scratch, in-memory triage, and journal rows for terminal run `id` owned by the caller, and what's held of it for reuse.
async fn delete_run_artifacts(
    State(m): State<Machine>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    run_id(&id)?;
    let actor = caller.actor;
    m.call(move |runs| runs.purge_artifacts(actor, &id, true)).await?;
    crate::activity::status_changed();
    Ok(StatusCode::NO_CONTENT.into_response())
}

/// `POST /v1/outputs/saved`: marks outputs as durably saved on the client (SHA-256 verified) so
/// disk-pressure reclaim may evict saved outputs while NEVER evicting unsaved outputs.
async fn mark_outputs_saved(
    State(m): State<Machine>,
    headers: HeaderMap,
    body: Bytes,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    let req: v1::SavedOutputsRequest = read(&body, "the saved outputs request")?;
    let actor = actor_id(caller.actor);
    let is_owner = caller.actor.owner;
    let marked = m
        .call(move |runs| {
            runs.objects
                .mark_outputs_saved(&actor, is_owner, &req.outputs)
                .map_err(Error::from)
        })
        .await?;
    Ok(json(StatusCode::OK, &v1::SavedOutputsResponse { marked }))
}

/// `POST /v1/vault-scopes/{scope}/unlock`: unlocks or initializes an encrypted worker vault scope.
async fn unlock_vault_scope(
    State(m): State<Machine>,
    Path(scope): Path<String>,
    openers: Option<Extension<Arc<crate::sealed_vault::Openers>>>,
    headers: HeaderMap,
    body: Bytes,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    if let Err(msg) = crate::sealed_vault::validate_scope_id(&scope) {
        return Err(Error::validation("invalid_project_scope", msg).into());
    }
    let req: v1::VaultUnlockRequest = read(&body, "the vault unlock request")?;
    let key_vec = zeroize::Zeroizing::new(
        STANDARD
            .decode(req.key_b64.trim())
            .map_err(|_| Error::validation("invalid_request", "key_b64 must be standard base64"))?,
    );
    let key_bytes: [u8; 32] = key_vec
        .as_slice()
        .try_into()
        .map_err(|_| Error::validation("invalid_request", "key_b64 must decode to 32 bytes"))?;
    let actor = actor_id(caller.actor);
    let resp = m
        .call(move |runs| {
            let Some(vault) = runs.service.engine.sealed_vault() else {
                return Ok(v1::VaultScopeResponse {
                    scope,
                    locked: false,
                });
            };
            // Held here too: the connection can end before this does.
            if let Some(Extension(openers)) = &openers {
                openers.add(vault, &actor);
            }
            let resp = runs.open_scope(vault, &scope, key_bytes, &actor).map_err(|err| match err {
                crate::sealed_vault::UnlockError::InvalidScope(msg) => Error::validation("invalid_project_scope", msg),
                crate::sealed_vault::UnlockError::InvalidKey => Error::forbidden("vault_key_invalid", "the supplied key does not match this vault scope's keybag"),
                crate::sealed_vault::UnlockError::Io(e) => Error::internal("vault_unlock_failed", e.to_string()),
            })?;
            runs.service.engine.notify_activity();
            crate::activity::status_changed();
            Ok(resp)
        })
        .await?;
    Ok(json(StatusCode::OK, &resp))
}

/// `POST /v1/vault-scopes/{scope}/lock`: the caller has it open no more, and those of its runs it names are canceled. With nobody else
/// who uses it, flushes `journal.sealed`, drops SQLite, and zeroizes `K_scope`, now or when what goes on in it is over; answers whether
/// it's locked.
async fn lock_vault_scope(
    State(m): State<Machine>,
    Path(scope): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    if let Err(msg) = crate::sealed_vault::validate_scope_id(&scope) {
        return Err(Error::validation("invalid_project_scope", msg).into());
    }
    let asked: v1::VaultLockRequest = if body.is_empty() { Default::default() } else { read(&body, "the vault lock request")? };
    asked.cancel.iter().try_for_each(|id| run_id(id))?;
    let (signer, actor) = (caller.actor, actor_id(caller.actor));
    let lifecycle = m.identity.lifecycle.clone();
    let resp = m
        .call(move |runs| {
            let Some(vault) = runs.service.engine.sealed_vault() else {
                return Err(Error::conflict(
                    "vault_not_sealed",
                    "this machine does not have an encrypted worker vault enabled",
                ));
            };
            // By their names alone, without its key: a machine that lost its caller for a moment has forgotten who had the project open.
            if vault.unlocked_scopes().contains(&scope) {
                crate::sealed_vault::within_scope(scope.clone(), || asked.cancel.iter().try_for_each(|id| runs.cancel(signer, id).map(drop)))?;
            }
            let locked = vault
                .leave(&scope, &actor)
                .and_then(|()| runs.lock_if_unused(&scope, &lifecycle))
                .map_err(|err| match err {
                    crate::sealed_vault::LockError::InvalidScope(msg) => {
                        Error::validation("invalid_project_scope", msg)
                    }
                    crate::sealed_vault::LockError::NotFound => {
                        Error::not_found("vault_scope_not_found", "no such vault scope exists")
                    }
                    crate::sealed_vault::LockError::Io(e) => {
                        Error::internal("vault_lock_failed", e.to_string())
                    }
                })?;
            Ok(v1::VaultScopeResponse { scope, locked })
        })
        .await?;
    Ok(json(StatusCode::OK, &resp))
}

/// `POST /v1/artifacts/lease`: create or extend a TTL-capped lease on a retained artifact (`REMOTE_ARTIFACTS_V1`).
async fn lease_artifact(State(m): State<Machine>, headers: HeaderMap, body: Bytes) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    let req: v1::ArtifactLeaseRequest = read(&body, "the artifact lease request")?;
    let actor = caller.actor;
    let (created, lease) = m.call(move |runs| runs.lease_artifact(actor, &req)).await?;
    let status = if created {
        StatusCode::CREATED
    } else {
        StatusCode::OK
    };
    Ok(json(status, &lease))
}

/// `DELETE /v1/artifacts/lease/{id}`: explicitly releases an artifact lease early, unlinking its
/// bytes immediately when zero active leases remain.
async fn release_artifact_lease(
    State(m): State<Machine>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    let actor = caller.actor;
    m.call(move |runs| runs.release_artifact_lease(actor, &id)).await?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

/// `GET /v1/runs/{id}/preview`: the run's newest preview, `ETag: "p<n>"`; 204 while it has none.
/// Each ask keeps its executor making them for a while (cr-282).
async fn preview(State(m): State<Machine>, Path(id): Path<String>, headers: HeaderMap) -> Answer {
    let caller = m.caller(&headers)?;
    caller.run(&id, None)?;
    run_id(&id)?;
    let vault_scope = m.require_run_scope_unlocked(&caller, &id)?;
    let actor = caller.actor;
    let Some(preview) = crate::sealed_vault::in_optional_scope(
        vault_scope,
        m.call(move |runs| runs.preview(actor, &id)),
    )
    .await? else {
        return Ok(StatusCode::NO_CONTENT.into_response());
    };
    let tag = format!("\"p{}\"", preview.n);
    let held = headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok());
    if held.is_some_and(|held| held.split(',').any(|t| t.trim() == tag)) {
        return Ok((StatusCode::NOT_MODIFIED, [(header::ETAG, tag)]).into_response());
    }
    let step = format!("{}/{}", preview.position, preview.total);
    let headers = [
        (header::CONTENT_TYPE, preview.media_type.clone()),
        (header::ETAG, tag),
        (header::CACHE_CONTROL, "no-store".to_owned()),
        (header::HeaderName::from_static(v1::PREVIEW_STEP), step),
    ];
    Ok((StatusCode::OK, headers, preview.bytes.clone()).into_response())
}

#[derive(Deserialize)]
struct Item {
    #[serde(default)]
    index: u32,
    #[serde(default)]
    member: String,
}

/// `GET /v1/runs/{id}/outputs/{output}`: an output's current bytes, ranged, readable while it
/// grows. `ETag` is its revision; `If-Match` refuses once the output moved past it.
async fn output(
    State(m): State<Machine>,
    Path((id, output)): Path<(String, String)>,
    item: Result<Query<Item>, QueryRejection>,
    headers: HeaderMap,
) -> Answer {
    let caller = m.caller(&headers)?;
    let Item { index, member } = query(item)?;
    let index = (index > 0).then_some(index);
    caller.run(&id, Some((&output, index)))?;
    let vault_scope = m.require_run_scope_unlocked(&caller, &id)?;
    let actor = caller.actor;
    let snapshot = crate::sealed_vault::in_optional_scope(
        vault_scope,
        m.call(move |runs| match member.as_str() {
            "" => runs.open_output(actor, &id, &output, index),
            member => runs.open_member(actor, &id, &output, index, member),
        }),
    )
    .await?;
    let tag = format!("\"{}\"", snapshot.rev);
    snapshot_response(&headers, snapshot, &tag, m.authority(&caller), m.identity.lifecycle.clone())
}

fn snapshot_response(
    headers: &HeaderMap,
    snapshot: OutputSnapshot,
    tag: &str,
    authority: StreamAuthority,
    lifecycle: Arc<crate::machine::lifecycle::Lifecycle>,
) -> Answer {
    let wanted = headers.get(header::IF_MATCH).and_then(|v| v.to_str().ok());
    if wanted.is_some_and(|wanted| wanted.trim() != "*" && !wanted.split(',').any(|t| t.trim() == tag)) {
        let moved = Error::conflict("output_revision_moved", format!("the output is at revision {}", snapshot.rev));
        return Err(Refusal(moved, Some(StatusCode::PRECONDITION_FAILED)));
    }
    let OutputSnapshot {
        parts,
        length,
        media_type,
        ..
    } = snapshot;
    let mut response = ranged(headers, parts, length, authority, lifecycle)?;
    let out_headers = response.headers_mut();
    out_headers.insert(
        header::ETAG,
        HeaderValue::from_str(tag).expect("a revision is ASCII"),
    );
    if let Ok(media_type) = HeaderValue::from_str(&media_type) {
        out_headers.insert(header::CONTENT_TYPE, media_type);
    }
    Ok(response)
}

/// An output's bytes: its parts in order, each with its length.
pub(crate) type Parts = Vec<(crate::ephemeral::Part, u64)>;

/// `Range: bytes=a-b` (or `a-`, `-n`) of `length` bytes as `[start, end)`; None for the whole.
fn range(headers: &HeaderMap, length: u64) -> Result<Option<(u64, u64)>, Refusal> {
    let Some(spec) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) else {
        return Ok(None);
    };
    let unsatisfiable = || {
        let error = Error::validation("range_unsatisfiable", format!("the output is {length} bytes"));
        Refusal(error, Some(StatusCode::RANGE_NOT_SATISFIABLE))
    };
    let Some((first, last)) = spec.trim().strip_prefix("bytes=").and_then(|r| r.split_once('-')) else {
        return Err(unsatisfiable());
    };
    let number = |n: &str| n.trim().parse::<u64>().map_err(|_| unsatisfiable());
    let (start, end) = match (first.trim(), last.trim()) {
        ("", suffix) => (length.saturating_sub(number(suffix)?), length),
        (start, "") => (number(start)?, length),
        (start, last) => (number(start)?, number(last)?.saturating_add(1).min(length)),
    };
    match start < end {
        true => Ok(Some((start, end))),
        false => Err(unsatisfiable()),
    }
}

/// `parts` as 200, or the range the request names as 206, streamed from the blocking pool.
/// Each chunk the reader takes counts as the rental's use (`Lifecycle::transferred`).
fn ranged(
    headers: &HeaderMap,
    parts: Parts,
    length: u64,
    authority: StreamAuthority,
    lifecycle: Arc<crate::machine::lifecycle::Lifecycle>,
) -> Answer {
    let range = range(headers, length)?;
    let (start, end) = range.unwrap_or((0, length));
    let reader = from_offset(parts, start)
        .map_err(|e| Error::internal("output_unreadable", e.to_string()))?
        .take(end - start);
    let (sender, receiver) = tokio::sync::mpsc::channel(4);
    tokio::task::spawn_blocking(move || {
        let (mut reader, mut buffer, mut left) = (reader, vec![0; 1 << 20], end - start);
        while left > 0 {
            // Bytes that end before the revision's length fail the body, never a short success.
            let read = match reader.read(&mut buffer) {
                Ok(0) => Err(Error::internal("output_short", "the output's bytes ended before its length")),
                Ok(n) => Ok(Bytes::copy_from_slice(&buffer[..n])),
                Err(error) => Err(Error::internal("output_unreadable", error.to_string())),
            };
            left = match &read {
                Ok(bytes) => left - bytes.len() as u64,
                Err(_) => 0,
            };
            if sender.blocking_send(read).is_err() {
                return;
            }
        }
    });
    let chunks = received(receiver).map(move |chunk| {
        if chunk.is_ok() {
            lifecycle.transferred();
        }
        chunk
    });
    let body = authority.wrap(Box::pin(chunks));
    let mut response = Response::new(Body::from_stream(body));
    let headers = response.headers_mut();
    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(end - start));
    if range.is_some() {
        *response.status_mut() = StatusCode::PARTIAL_CONTENT;
        let span = format!("bytes {start}-{}/{length}", end - 1);
        response.headers_mut().insert(header::CONTENT_RANGE, HeaderValue::from_str(&span).expect("ASCII"));
    }
    Ok(response)
}

/// The bytes from `offset`. Parts before it are skipped and the part it falls in is seeked
/// into, so a resumed download costs the machine only its tail.
pub(crate) fn from_offset(parts: Parts, mut offset: u64) -> std::io::Result<Box<dyn Read + Send>> {
    let mut reader: Box<dyn Read + Send> = Box::new(std::io::empty());
    for (mut file, length) in parts {
        if offset >= length {
            offset -= length;
            continue;
        }
        file.seek(SeekFrom::Current(offset as i64))?;
        reader = Box::new(reader.chain(file.take(length - offset)));
        offset = 0;
    }
    Ok(reader)
}

#[derive(Deserialize)]
struct Last {
    #[serde(default)]
    lines: u64,
    /// Only lines from this instant on (unix ms).
    since_ms: Option<i64>,
}

/// `GET /v1/logs/{name}?lines=N&since_ms=T`: a machine log's newest N whole lines (0: all it keeps), of those the ones
/// from T on, gzip to a caller whose `Accept-Encoding` takes it. As SSE, its newest N and then each batch as it is
/// appended, each event's id the place after it: a `Last-Event-ID` resumes there.
async fn log(
    State(m): State<Machine>,
    Path(name): Path<String>,
    last: Result<Query<Last>, QueryRejection>,
    headers: HeaderMap,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_owner(&caller, "log_owner_only", "only this machine's owner may read its logs")?;
    // TensorFS and Engine's memory notes append to the store's logs, each rotating to one older
    // file; Engine's own log rolls daily.
    let log = match name.as_str() {
        "tensorfs-transport" => logs::Log::rotated(m.identity.store_logs.clone(), "transport.log"),
        "memory" => logs::Log::rotated(m.identity.store_logs.clone(), "memory.log"),
        "engine" => logs::Log::daily(m.identity.logs.clone(), "engine"),
        _ => return Err(Error::not_found("log_not_found", format!("this machine keeps no log {name}")).into()),
    };
    let (start, since) = match headers.get("last-event-id") {
        None => {
            let last = query(last)?;
            (logs::Start::Last(last.lines), last.since_ms)
        }
        Some(id) => (
            logs::Start::After(
                id.to_str()
                    .ok()
                    .and_then(|id| id.trim().parse().ok())
                    .ok_or_else(|| Error::validation("invalid_request", "Last-Event-ID is not a log cursor"))?,
            ),
            None,
        ),
    };
    let unreadable = |e: std::io::Error| Error::internal("log_unreadable", e.to_string());
    if !wants_events(&headers) {
        let gzip = headers.get(header::ACCEPT_ENCODING).and_then(|v| v.to_str().ok()).is_some_and(platform::gzip::accepted);
        let body = m
            .call(move |_| {
                let text = log.read(start).map_err(unreadable)?;
                let text = since.map_or(text.as_str(), |since| v1::log_since(&text, since));
                Ok(if gzip { platform::gzip::pack(text.as_bytes()) } else { text.as_bytes().to_vec() })
            })
            .await?;
        let mut answer = ([(header::CONTENT_TYPE, "text/plain; charset=utf-8"), (header::VARY, "accept-encoding")], body).into_response();
        if gzip {
            answer.headers_mut().insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
        }
        return Ok(answer);
    }
    let follow = m
        .call(move |_| match log.follow(start) {
            Ok(follow) => Ok(follow),
            Err(e) if e.is_unsupported() => Err(Error::unavailable("log_follow_unsupported", e.to_string())),
            Err(e) => Err(Error::internal("log_unreadable", e.to_string())),
        })
        .await?;
    let (sender, lines) = tokio::sync::mpsc::channel(16);
    let leave = follow.on_leave();
    tokio::task::spawn_blocking(move || {
        let read = follow.run(|lines| sender.blocking_send(Ok(lines)).is_ok(), || !sender.is_closed());
        if let Err(e) = read {
            let _ = sender.blocking_send(Err(e));
        }
    });
    // Held by the stream, after its receiver: dropped as its reader leaves, it wakes a caught-up follower.
    let lines = received(lines).map(move |lines| {
        let _reading = &leave;
        match lines {
            Ok(lines) => {
                let after = lines.after.to_string();
                Ok(event("lines", &v1::LogLines { after: after.clone(), text: lines.text })?.id(after))
            }
            Err(e) => Err(unreadable(e)),
        }
    });
    Ok(sse(m.authority(&caller), followed(&m.identity, lines)))
}

fn held(ranges: &[(u64, u64)]) -> HeaderValue {
    HeaderValue::from_str(&v1::spell_held(ranges)).expect("ranges are ASCII")
}

#[derive(Deserialize)]
struct Length {
    length: u64,
}

fn has_length_query(raw: Option<&str>) -> bool {
    raw.is_some_and(|q| {
        q.split('&')
            .any(|pair| pair.split_once('=').map_or(pair, |(k, _)| k) == "length")
    })
}

fn parse_client_sealed(headers: &HeaderMap) -> Result<bool, Error> {
    let Some(raw) = headers.get(v1::SEALED) else {
        return Ok(false);
    };
    let value = raw
        .to_str()
        .map_err(|_| Error::validation("invalid_sealed_format", "Cozy-Sealed header must be ASCII"))?
        .trim();
    if value.eq_ignore_ascii_case(v1::SEALED_CZVB1) {
        Ok(true)
    } else {
        Err(Error::validation(
            "invalid_sealed_format",
            format!(
                "unsupported Cozy-Sealed format {value:?}; expected {:?}",
                v1::SEALED_CZVB1
            ),
        ))
    }
}

/// Content-negotiated `GET /v1/objects/sha256:<hex>`:
/// - When `Accept: text/event-stream` OR `?length=` is present: SSE upload progress (`follow_object`).
/// - Otherwise: direct byte download with `Accept-Ranges: bytes`, `Range` / `206 Partial Content`,
///   `ETag`, `Content-Length`, and `StreamAuthority` (supports both machine-scope and selective
///   object-scoped `Cozy-Cap` grants).
async fn get_object(
    State(m): State<Machine>,
    Path(digest): Path<String>,
    RawQuery(raw_query): RawQuery,
    length: Result<Query<Length>, QueryRejection>,
    headers: HeaderMap,
) -> Answer {
    if wants_events(&headers) || has_length_query(raw_query.as_deref()) {
        return follow_object(m, digest, length, headers).await;
    }
    let caller = m.caller(&headers)?;
    crate::objects::valid(&digest).map_err(Error::from)?;
    let owner = caller.object_read(&digest)?;
    m.require_scope_unlocked(&headers, &caller)?;
    let digest_for_open = digest.clone();
    let Some((part, stat)) = m
        .call(move |runs| {
            runs.objects
                .open(&owner, &digest_for_open)
                .map_err(|e| Error::internal("object_unreadable", e.to_string()))
        })
        .await?
    else {
        return Err(Error::not_found(
            "object_not_found",
            format!("this machine holds no object {digest} for this caller"),
        )
        .into());
    };
    let tag = format!("\"sha256:{}\"", stat.sha256);
    let held_etag = headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok());
    if held_etag.is_some_and(|held| held.trim() == "*" || held.split(',').any(|t| t.trim() == tag)) {
        let mut resp = (StatusCode::NOT_MODIFIED, [(header::ETAG, tag)]).into_response();
        resp.headers_mut()
            .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        if stat.client_sealed {
            resp.headers_mut().insert(
                header::HeaderName::from_static(v1::SEALED),
                HeaderValue::from_static(v1::SEALED_CZVB1),
            );
        }
        return Ok(resp);
    }
    let mut response = ranged(
        &headers,
        vec![(part, stat.length)],
        stat.length,
        m.authority(&caller),
        m.identity.lifecycle.clone(),
    )?;
    let out_headers = response.headers_mut();
    out_headers.insert(
        header::ETAG,
        HeaderValue::from_str(&tag).expect("a digest ETag is ASCII"),
    );
    out_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    if stat.client_sealed {
        out_headers.insert(
            header::HeaderName::from_static(v1::SEALED),
            HeaderValue::from_static(v1::SEALED_CZVB1),
        );
    }
    Ok(response)
}

/// `HEAD /v1/objects/sha256:<hex>`: checks existence and returns `Content-Length`, `ETag`,
/// `Accept-Ranges: bytes` (and `Cozy-Sealed: czvb1` when client-sealed) or `404`.
async fn head_object(
    State(m): State<Machine>,
    Path(digest): Path<String>,
    headers: HeaderMap,
) -> Answer {
    let caller = m.caller(&headers)?;
    crate::objects::valid(&digest).map_err(Error::from)?;
    let owner = caller.object_read(&digest)?;
    m.require_scope_unlocked(&headers, &caller)?;
    let digest_for_stat = digest.clone();
    let Some(stat) = m
        .call(move |runs| {
            runs.objects
                .stat(&owner, &digest_for_stat)
                .map_err(|e| Error::internal("object_unreadable", e.to_string()))
        })
        .await?
    else {
        return Err(Error::not_found(
            "object_not_found",
            format!("this machine holds no object {digest} for this caller"),
        )
        .into());
    };
    let tag = format!("\"sha256:{}\"", stat.sha256);
    let mut response = Response::new(Body::empty());
    let out_headers = response.headers_mut();
    out_headers.insert(header::CONTENT_LENGTH, HeaderValue::from(stat.length));
    out_headers.insert(
        header::ETAG,
        HeaderValue::from_str(&tag).expect("a digest ETag is ASCII"),
    );
    out_headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    out_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    if stat.client_sealed {
        out_headers.insert(
            header::HeaderName::from_static(v1::SEALED),
            HeaderValue::from_static(v1::SEALED_CZVB1),
        );
    }
    Ok(response)
}

/// `DELETE /v1/objects/sha256:<hex>`: actor-scoped object deletion; refuses `409 Conflict` when
/// pinned by a live run and unlinks backing bytes immediately when unreferenced.
async fn delete_object(
    State(m): State<Machine>,
    Path(digest): Path<String>,
    headers: HeaderMap,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    crate::objects::valid(&digest).map_err(Error::from)?;
    let actor = actor_id(caller.actor);
    let digest_for_del = digest.clone();
    let outcome = m
        .call(move |runs| {
            runs.objects
                .delete(&actor, &digest_for_del)
                .map_err(Error::from)
        })
        .await?;
    match outcome {
        crate::project_objects::DeleteObjectOutcome::NotFound => Err(Error::not_found(
            "object_not_found",
            format!("this machine holds no object {digest} for this caller"),
        )
        .into()),
        crate::project_objects::DeleteObjectOutcome::InUse => Err(Error::conflict(
            "object_in_use",
            format!("cannot delete {digest}: pinned by a live run"),
        )
        .into()),
        crate::project_objects::DeleteObjectOutcome::Deleted { .. } => {
            Ok(StatusCode::NO_CONTENT.into_response())
        }
    }
}

/// `GET /v1/objects/sha256:<hex>?length=N` as SSE: `held` events, the bytes this signer's upload of
/// the object holds as they land (after each MiB more), ending once it holds all N. A stored object
/// answers N at once.
async fn follow_object(
    m: Machine,
    digest: String,
    length: Result<Query<Length>, QueryRejection>,
    headers: HeaderMap,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    let length = query(length)?.length;
    let (runs, actor) = (m.runs.clone(), actor_id(caller.actor));
    let upload = blocking(&runs, move |runs| runs.objects.upload(&actor, &digest, length).map_err(Into::into)).await?;
    let mut landed = match &upload {
        Some(upload) => upload.follow(),
        None => tokio::sync::watch::channel(length).1,
    };
    let (sender, held) = tokio::sync::mpsc::channel(4);
    tokio::spawn(async move {
        // Joined while it is followed; let go once its follower is.
        let _upload = upload;
        let mut sent = None;
        loop {
            let now = *landed.borrow_and_update();
            if sent.is_none_or(|sent| now >= length || now >= sent + (1 << 20)) {
                if sender.send(event("held", &v1::HeldBytes { held: now })).await.is_err() || now >= length {
                    return;
                }
                sent = Some(now);
            }
            tokio::select! {
                changed = landed.changed() => if changed.is_err() { return },
                () = sender.closed() => return,
            }
        }
    });
    Ok(sse(m.authority(&caller), received(held)))
}

/// `POST /v1/objects/held`: the ranges this signer holds of each object (all of one once stored,
/// its roots renewed so a run sent next finds it), in the order asked.
async fn held_objects(State(m): State<Machine>, headers: HeaderMap, body: Bytes) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    let ask: v1::HeldRequest = read(&body, "the held request")?;
    let (runs, actor) = (m.runs.clone(), actor_id(caller.actor));
    let held = blocking(&runs, move |runs| {
        let held = ask.digests.into_iter().map(|digest| {
            let ranges = runs.objects.held(&actor, &digest)?;
            Ok(v1::HeldObject { digest, ranges })
        });
        held.collect::<Result<Vec<_>, crate::objects::Refused>>().map_err(Into::into)
    })
    .await?;
    Ok(json(StatusCode::OK, &v1::HeldAnswer { held }))
}

/// Whether an object upload request is marked as speculative background work (e.g. `carry_ahead`)
/// and must not reset the rental idle clock.
fn is_background_transfer(headers: &HeaderMap) -> bool {
    headers
        .get(v1::BACKGROUND)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            let trimmed = value.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
}

/// `PUT /v1/objects/sha256:<hex>`: lands the body at the offset its `Content-Range` names (the
/// whole object without one). What landed is synced and recorded when the body ends, however it
/// ends; the object is verified and stored once every byte is held. Uploads hold no admission.
async fn put_object(
    State(m): State<Machine>,
    Path(digest): Path<String>,
    headers: HeaderMap,
    body: Body,
) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    drop(m.admit()?);
    let background = is_background_transfer(&headers);
    let client_sealed = parse_client_sealed(&headers)?;
    let (start, end, length) = span(&headers)?;
    if client_sealed && (start != 0 || end != length) {
        return Err(Error::validation(
            "invalid_range",
            "Cozy-Sealed: czvb1 uploads must be sent as a whole object",
        )
        .into());
    }
    let (runs, actor) = (m.runs.clone(), actor_id(caller.actor));
    let objects = runs.clone();
    if start == 0 && end == length && runs.objects.should_stream_whole(client_sealed) {
        let stream_upload = blocking(&objects, move |runs| {
            runs.objects
                .begin_whole_stream(&actor, &digest, length, client_sealed)
                .map_err(Into::into)
        })
        .await?;
        let Some(mut stream_upload) = stream_upload else {
            return Ok((StatusCode::NO_CONTENT, [(v1::HELD, held(&[(0, length)]))]).into_response());
        };
        let (sender, mut receiver) = tokio::sync::mpsc::channel::<Bytes>(8);
        let writer = storing(move || -> Result<Vec<(u64, u64)>, crate::objects::Refused> {
            while let Some(data) = receiver.blocking_recv() {
                stream_upload.write(&data)?;
            }
            drop(receiver);
            stream_upload.finish(&runs.objects)
        });
        let mut frames = m.authority(&caller).wrap(Box::pin(body.into_data_stream().map(|frame| {
            frame.map_err(|e| Error::validation("request_body_failed", e.to_string()))
        })));
        let mut failed = None;
        while let Some(frame) = frames.next().await {
            match frame {
                Ok(data) => {
                    if !background {
                        m.identity.lifecycle.transferred();
                    }
                    if sender.send(data).await.is_err() {
                        break;
                    }
                }
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            }
        }
        drop(sender);
        let written = writer
            .await
            .map_err(|_| Error::internal("machine_operation_stopped", "machine operation stopped"))?;
        if let Some(error) = failed {
            return Err(error.into());
        }
        let held = written.map_err(Error::from)?;
        return Ok((StatusCode::NO_CONTENT, [(v1::HELD, self::held(&held))]).into_response());
    }
    let Some(upload) = blocking(&objects, move |runs| runs.objects.upload(&actor, &digest, length).map_err(Into::into)).await? else {
        return Ok((StatusCode::NO_CONTENT, [(v1::HELD, held(&[(0, length)]))]).into_response());
    };
    let (sender, mut receiver) = tokio::sync::mpsc::channel::<Bytes>(8);
    let landing = upload.clone();
    let said = crate::private_io::current().is_none() && !m.runs.service.engine.is_zero_trace();
    let writer = storing(move || -> Result<Vec<(u64, u64)>, crate::objects::Refused> {
        let mut at = start;
        let mut writer = landing.writer();
        let mut wrote = Ok(());
        while let Some(data) = receiver.blocking_recv() {
            if at + data.len() as u64 > end {
                wrote = Err(crate::objects::Refused {
                    code: "object_length_exceeded",
                    message: "the body is longer than its Content-Range".into(),
                    locked: None,
                });
                break;
            }
            if let Err(error) = landing.write_at(&mut writer, at, &data) {
                wrote = Err(error);
                break;
            }
            at += data.len() as u64;
        }
        drop(receiver);
        let (held, stored) = runs.objects.settled(&landing)?;
        // What a guess carries ahead lands as a run's inputs do (cl-1123): said where it lands whole. A project's own on this
        // computer (`private`) leaves nothing of itself in this log, its digest and length least of all.
        if stored && said {
            tracing::info!("objects: one landed whole in parts, {} MiB", length.div_ceil(1 << 20));
        }
        wrote.map(|()| held)
    });
    let mut frames = m.authority(&caller).wrap(Box::pin(body.into_data_stream().map(|frame| {
        frame.map_err(|e| Error::validation("request_body_failed", e.to_string()))
    })));
    let mut failed = None;
    while let Some(frame) = frames.next().await {
        match frame {
            // A refused writer drops its receiver; its refusal is the answer.
            Ok(data) => {
                // Real user uploads hold the idle clock; speculative background transfers do not.
                if !background {
                    m.identity.lifecycle.transferred();
                }
                if sender.send(data).await.is_err() {
                    break;
                }
            }
            Err(error) => {
                failed = Some(error);
                break;
            }
        }
    }
    drop(sender);
    let held = writer
        .await
        .map_err(|_| Error::internal("machine_operation_stopped", "machine operation stopped"))?
        .map_err(Error::from)?;
    if let Some(error) = failed {
        return Err(error.into());
    }
    Ok((StatusCode::NO_CONTENT, [(v1::HELD, self::held(&held))]).into_response())
}

/// The largest object `PUT /v1/objects` takes: one larger goes by `PUT /v1/objects/{digest}`, in parts.
const BATCHED_EACH: u64 = 64 << 20;
/// The longest header line of an object in `PUT /v1/objects`.
const HEADER_LINE: usize = 4096;

/// `PUT /v1/objects` (`v1::OBJECTS_TYPE`): many whole objects in one body, each written as `PUT /v1/objects/{digest}` writes a whole
/// one as it arrives, so a tree of small files (local code a guess carries, cl-1123) takes one round trip. Answers what is held of
/// each, in their order. Uploads hold no admission; the bytes moving hold the idle clock.
async fn put_objects(State(m): State<Machine>, headers: HeaderMap, body: Body) -> Answer {
    let caller = m.caller(&headers)?;
    caller.machine()?;
    m.require_scope_unlocked(&headers, &caller)?;
    drop(m.admit()?);
    let background = is_background_transfer(&headers);
    let (runs, actor) = (m.runs.clone(), actor_id(caller.actor));
    let mut frames = m.authority(&caller).wrap(Box::pin(body.into_data_stream().map(|frame| {
        frame.map_err(|e| Error::validation("request_body_failed", e.to_string()))
    })));
    let truncated = || Error::validation("objects_truncated", "the body ended inside an object");
    let (mut buffer, mut held, mut landed, began) = (Vec::<u8>::new(), vec![], 0_u64, std::time::Instant::now());
    loop {
        // Its header line, then its bytes.
        let line = loop {
            if let Some(at) = buffer.iter().position(|byte| *byte == b'\n') {
                break Some(at);
            }
            if buffer.len() > HEADER_LINE {
                return Err(Error::validation("invalid_request", "an object's header line is too long").into());
            }
            match frames.next().await {
                Some(data) => {
                    if !background {
                        m.identity.lifecycle.transferred();
                    }
                    buffer.extend_from_slice(&data?);
                }
                None => break None,
            }
        };
        let Some(at) = line else {
            match buffer.is_empty() {
                true => break,
                false => return Err(truncated().into()),
            }
        };
        let header: v1::ObjectHeader = read(&buffer[..at], "an object's header")?;
        buffer.drain(..=at);
        if header.length > BATCHED_EACH {
            return Err(Error::validation("object_too_large", format!("{} is {} bytes: one this large goes by PUT /v1/objects/{{digest}}", header.digest, header.length)).into());
        }
        while (buffer.len() as u64) < header.length {
            let data = frames.next().await.ok_or_else(truncated)??;
            if !background {
                m.identity.lifecycle.transferred();
            }
            buffer.extend_from_slice(&data);
        }
        let data: Vec<u8> = buffer.drain(..header.length as usize).collect();
        landed += header.length;
        let (actor, digest) = (actor.clone(), header.digest.clone());
        let ranges = blocking(&runs, move |runs| {
            runs.objects.carried(&actor, &digest, &data)?;
            runs.objects.held(&actor, &digest).map_err(Into::into)
        })
        .await?;
        held.push(v1::HeldObject { digest: header.digest, ranges });
    }
    if crate::private_io::current().is_none() && !m.runs.service.engine.is_zero_trace() {
        tracing::info!("objects: {} landed in one request, {} MiB in {} ms", held.len(), landed.div_ceil(1 << 20), began.elapsed().as_millis());
    }
    Ok(json(StatusCode::OK, &v1::HeldAnswer { held }))
}

/// A PUT's `[start, end)` of an object of `length` bytes: its `Content-Range`, else the whole
/// object its `Content-Length` measures.
fn span(headers: &HeaderMap) -> Result<(u64, u64, u64), Error> {
    let text = |name| headers.get(name).and_then(|v: &HeaderValue| v.to_str().ok());
    let invalid = || Error::validation("invalid_range", "a part is `Content-Range: bytes a-b/length`");
    match text(header::CONTENT_RANGE) {
        Some(range) => {
            let (span, length) = range.trim().strip_prefix("bytes ").and_then(|r| r.split_once('/')).ok_or_else(invalid)?;
            let (first, last) = span.split_once('-').ok_or_else(invalid)?;
            let number = |n: &str| n.trim().parse::<u64>().map_err(|_| invalid());
            let (start, end, length) = (number(first)?, number(last)? + 1, number(length)?);
            // An empty part writes nothing and answers what is held: a client before cl-1195 sent one, `bytes n-n/n`, as the rest of
            // a part whose every byte had gone before its answer was lost.
            if text(header::CONTENT_LENGTH).is_some_and(|l| l.trim() == "0") && start <= length {
                return Ok((start, start, length));
            }
            match start < end && end <= length {
                true => Ok((start, end, length)),
                false => Err(invalid()),
            }
        }
        None => {
            let length = text(header::CONTENT_LENGTH).and_then(|l| l.parse().ok()).ok_or_else(|| {
                Error::validation("invalid_range", "a whole object's PUT carries its Content-Length")
            })?;
            Ok((0, length, length))
        }
    }
}

/// `/v1/health`: on a rental, answers a bare probe and refuses one that carries a credential;
/// on a home machine, refuses unauthenticated callers (only `POST /v1/pair/claim` answers without a cap).
async fn health(State(m): State<Machine>, headers: HeaderMap) -> Result<StatusCode, Refusal> {
    if m.identity.lifecycle.is_local() {
        let caller = m.caller(&headers)?;
        caller.machine()?;
        return Ok(StatusCode::NO_CONTENT);
    }
    match headers.contains_key(header::AUTHORIZATION) {
        true => Err(Error::credential("health_takes_no_credential", "health answers a bare probe").into()),
        false => Ok(StatusCode::NO_CONTENT),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_transfer_header_parsing() {
        let mut headers = HeaderMap::new();
        assert!(!is_background_transfer(&headers));

        headers.insert(v1::BACKGROUND, HeaderValue::from_static("1"));
        assert!(is_background_transfer(&headers));

        headers.insert(v1::BACKGROUND, HeaderValue::from_static(" true "));
        assert!(is_background_transfer(&headers));

        headers.insert(v1::BACKGROUND, HeaderValue::from_static("TRUE"));
        assert!(is_background_transfer(&headers));

        headers.insert(v1::BACKGROUND, HeaderValue::from_static("0"));
        assert!(!is_background_transfer(&headers));

        headers.insert(v1::BACKGROUND, HeaderValue::from_static("false"));
        assert!(!is_background_transfer(&headers));
    }

    fn test_router(
        dir: &std::path::Path,
        worker_id: &str,
        keys: crate::api::auth::Keys,
        encrypt_objects: api::config::EncryptObjects,
    ) -> (Router, Arc<Runs>) {
        let (identity, runs) = test_machine(dir, worker_id, keys, encrypt_objects);
        (router(Arc::new(identity), Arc::clone(&runs)), runs)
    }

    fn test_machine(
        dir: &std::path::Path,
        worker_id: &str,
        keys: crate::api::auth::Keys,
        encrypt_objects: api::config::EncryptObjects,
    ) -> (MachineIdentity, Arc<Runs>) {
        let root = dir.join("root");
        let engine = root.join("var/lib/cozy/engine");
        let generations = engine.join("generations");
        let store_dir = dir.join("store");
        let logs = dir.join("logs");
        let store_logs = store_dir.join("logs");
        std::fs::create_dir_all(&engine).unwrap();
        std::fs::create_dir_all(&generations).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::create_dir_all(&store_logs).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let origin = crate::origin::Machine::new(store.clone(), None).unwrap();
        let service = crate::service::Service::open_with_options(
            &engine,
            &generations,
            1,
            store,
            false,
            encrypt_objects,
            false,
            crate::sealed_vault::no_swap,
            false,
        )
        .unwrap();
        let objects = Arc::new(crate::objects::Objects::new(service.engine.clone()));
        let paths = crate::machine::update::Paths::new(&engine, &root);
        let publisher = crate::published::Publisher::new(origin.clone());
        let lifecycle =
            crate::machine::lifecycle::Lifecycle::open(dir.join("idle.json"), false, true, 900_000, false)
                .unwrap();
        let updates = crate::machine::update::Updates::open(
            paths.clone(),
            service.engine.clone(),
            Some(lifecycle.clone()),
            Some(origin),
        )
        .unwrap();

        let authority = crate::api::auth::Authority {
            worker_id: worker_id.to_owned(),
            fingerprint: worker_id.to_owned(),
            rental: false,
            boot_id: "boot-http-test-1".into(),
            keys,
        };
        let identity = MachineIdentity {
            authority,
            cert_pem: String::new(),
            key_pem: String::new(),
            cert_der: Vec::new(),
            readiness: crate::machine::receipt::Readiness::open(None, false, false).unwrap(),
            started_at_ms: 1,
            lifecycle,
            hubs: Vec::new(),
            updates,
            webrtc: None,
            player: crate::machine::player::Reach::default(),
            webrtc_bound: None,
            webrtc_cert: std::sync::OnceLock::new(),
            store: store_dir,
            store_logs,
            logs,
            gpus: Vec::new(),
            gpu_problems: Vec::new(),
            gpu_memory_limit: None,
            gpu_samples: None,
            mode: "shared",
            stuck: crate::machine::stuck::Before::watch(Vec::new(), paths, false),
            broken: None,
            reach_addresses: Arc::default(),
            home: platform::paths::Home::under(dir),
            pairing: Arc::new(crate::machine::pair::PairingStore::new()),
            vault_store: None,
            remote_pair_listener: None,
        };
        let runs = Arc::new(Runs {
            service,
            objects,
            publisher,
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
            wasm_memo: Default::default(),
            need_fetches: Default::default(),
        });
        (identity, runs)
    }

    /// th-482: a rental that can't open its GPUs keeps its readiness facts to itself, so that no Hub calls it ready and charges for it.
    #[test]
    fn a_broken_rental_is_never_ready() {
        let dir = tempfile::tempdir().unwrap();
        let (mut machine, _runs) =
            test_machine(dir.path(), "worker", crate::api::auth::Keys::fixed(vec![]), api::config::EncryptObjects::Off);
        machine.readiness.seal(br#"{"pod_boot_id":"b"}"#.to_vec()).unwrap();
        let ready = |machine: &MachineIdentity| !crate::api::machine_status::identity_frame(machine).receipt.is_empty();
        machine.authority.rental = true;
        assert!(ready(&machine));
        machine.broken = Some(v1::Broken { code: "gpus_unusable".into(), message: "its GPUs can't be opened".into() });
        assert!(!ready(&machine));
        machine.authority.rental = false;
        assert!(ready(&machine), "this computer's machine has no Hub to accept it");
    }

    /// A machine started with `--fixed-build` runs as it was started: it runs no program its owner sends, which would be asked its version
    /// before it's installed, and follows nothing that its folders name from before.
    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_fixed_build_runs_no_other_program() {
        use crate::machine::{binary, update};
        let dir = tempfile::tempdir().unwrap();
        // It leaves a file when it's run.
        let (program, ran) = (dir.path().join("cozy"), dir.path().join("ran"));
        let code = format!("#include <stdio.h>\nint main(void) {{ fclose(fopen(\"{}\", \"w\")); puts(\"cozy 9.9.9-dev\"); }}\n", ran.display());
        std::fs::write(dir.path().join("cozy.c"), code).unwrap();
        let built = std::process::Command::new("cc").arg(dir.path().join("cozy.c")).arg("-o").arg(&program).status().unwrap();
        assert!(built.success());
        let _ = binary::check(&program);
        assert!(ran.is_file(), "it runs when it's asked its version");
        std::fs::remove_file(&ran).unwrap();

        let owner = api::machine::capability::MlDsa65Keypair::from_seed(&[0x57; 32]).unwrap();
        let keys = crate::api::auth::Keys::fixed(vec![owner.verifying_key()]);
        let worker = "worker-fixed";
        let (mut machine, runs) = test_machine(dir.path(), worker, keys, api::config::EncryptObjects::Off);
        let root = dir.path().join("root");
        let engine = root.join("var/lib/cozy/engine");
        let paths = update::Paths::new(&engine, &root).fixed(true);
        std::fs::write(engine.join("binary-dev"), "9.9.9-dev").unwrap();
        let status = serde_json::json!({"operation": "before", "state": "starting"});
        let pending = serde_json::json!({"status": status, "binary": program});
        std::fs::write(paths.update("pending.json"), pending.to_string()).unwrap();
        for mark in ["strassen-sha256", "manual-engine-override"] {
            std::fs::write(paths.update(mark), "a".repeat(64)).unwrap();
        }
        let queued = serde_json::json!([{
            "request": {"operation": "waiting", "binary": {"version": "9.9.9"}},
            "status": {"operation": "waiting", "state": "queued"},
        }]);
        std::fs::write(paths.update("queued.json"), queued.to_string()).unwrap();
        assert!(matches!(update::recover_activation(&paths).unwrap(), update::Recovered::Nothing));
        let updates = update::Updates::open(paths.clone(), runs.service.engine.clone(), Some(machine.lifecycle.clone()), None).unwrap();
        assert!(updates.update("waiting").is_none() && !updates.dev());
        assert!(!updates.has_manual_engine_override() && !updates.has_manual_strassen_override());
        updates.commit_and_ready(|| {}, |_| panic!("it restarts")).unwrap();
        machine.updates = updates;
        let node = crate::api::machine_status::identity_frame(&machine).node;
        assert!(node.has_capability(v1::node_cap::FIXED_BUILD) && !node.has_capability(v1::node_cap::RC_BUILDS_V1));

        let mut app = router(Arc::new(machine), runs);
        let auth = machine_cap(&owner, worker);
        let bytes = std::fs::read(&program).unwrap();
        let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&bytes));
        let put = Request::put(format!("/v1/objects/{digest}")).header(header::AUTHORIZATION, &auth).header(header::CONTENT_LENGTH, bytes.len());
        let length = bytes.len();
        assert!(send(&mut app, put.body(Body::from(bytes)).unwrap()).await.status().is_success());
        let mut ask = async |id: &str, payload: serde_json::Value, field: Option<&str>| {
            let inputs: Vec<_> = field.iter().map(|field| serde_json::json!({"field": field, "digest": digest, "length": length})).collect();
            let body = serde_json::json!({"id": id, "spec": {"kind": "update", "payload": payload, "inputs": inputs}});
            let request = Request::post(path::RUNS).header(header::AUTHORIZATION, &auth).header(header::CONTENT_TYPE, "application/json");
            let answer = send(&mut app, request.body(Body::from(body.to_string())).unwrap()).await;
            let status = answer.status();
            (status, String::from_utf8(axum::body::to_bytes(answer.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap())
        };
        for (id, payload, field) in [
            ("engine", serde_json::json!({"engine": "9.9.9-dev"}), Some("engine")),
            ("strassen", serde_json::json!({"strassen": "strassen-bundle.tar.gz"}), Some("strassen")),
            ("source", serde_json::json!({"source": "both"}), Some("source")),
            ("release", serde_json::json!({"engine": "9.9.9"}), None),
            ("installed", serde_json::json!({"cozy": "9.9.9"}), None),
            ("setting", serde_json::json!({"gpu_memory_limit": 0}), None),
            ("smuggled", serde_json::json!({"mode": "dedicated"}), Some("engine")),
        ] {
            let (status, body) = ask(id, payload, field).await;
            assert!(status == StatusCode::FORBIDDEN && body.contains("fixed_build"), "{id}: {status} {body}");
        }
        assert!(std::fs::read_dir(paths.update("staged")).unwrap().next().is_none(), "nothing is staged");
        assert!(!ran.exists());
    }

    fn machine_cap(key: &api::machine::capability::MlDsa65Keypair, worker_id: &str) -> String {
        let token = capability::mint(
            key,
            Grant {
                machine: worker_id.into(),
                action: capability::MACHINE.into(),
                expires: unix_now() + 300,
                ..Grant::default()
            },
        );
        format!("{}{token}", capability::SCHEME)
    }

    fn object_cap(
        key: &api::machine::capability::MlDsa65Keypair,
        worker_id: &str,
        digests: Vec<String>,
    ) -> String {
        let token = capability::mint(key, Grant::for_objects(worker_id, digests, unix_now() + 600));
        format!("{}{token}", capability::SCHEME)
    }

    fn scan_dir_contains(dir: &std::path::Path, needle: &[u8]) -> Vec<std::path::PathBuf> {
        let mut hits = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(cur) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&cur) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if let Ok(bytes) = std::fs::read(&path) {
                    if bytes.windows(needle.len()).any(|w| w == needle) {
                        hits.push(path);
                    }
                }
            }
        }
        hits
    }

    async fn send(router: &mut Router, request: Request<Body>) -> Response {
        let ready = std::future::poll_fn(|cx| {
            <Router as tower_service::Service<Request<Body>>>::poll_ready(router, cx)
        })
        .await;
        ready.unwrap();
        router.call(request).await.unwrap()
    }

    /// The Status stream of `auth`'s key, as Calcifer keeps one: it goes on while the answer is held.
    async fn follow(app: &mut Router, auth: &str) -> Response {
        let request = Request::get(path::STATUS).header(header::AUTHORIZATION, auth).header(header::ACCEPT, "text/event-stream");
        let answer = send(app, request.body(Body::empty()).unwrap()).await;
        assert_eq!(answer.status(), StatusCode::OK);
        answer
    }

    /// A machine locks a project once the last computer following it there has disconnected and none of its runs is going.
    #[tokio::test]
    async fn a_machine_locks_a_project_once_the_last_computer_has_disconnected() {
        const SCOPE: &str = "project:0123456789abcdef0123456789abcdef";
        const KEY: [u8; 32] = [0x42; 32];
        let dir = tempfile::tempdir().unwrap();
        let worker = "worker-locks-a-project";
        let [one, two] = [0x51u8, 0x52].map(|seed| api::machine::capability::MlDsa65Keypair::from_seed(&[seed; 32]).unwrap());
        let keys = crate::api::auth::Keys::fixed(vec![one.verifying_key(), two.verifying_key()]);
        let (mut app, runs) = test_router(dir.path(), worker, keys.clone(), api::config::EncryptObjects::Ephemeral);
        let (first, second) = (machine_cap(&one, worker), machine_cap(&two, worker));
        let engine = runs.service.engine.clone();
        let vault = engine.sealed_vault().unwrap().clone();

        async fn open(app: &mut Router, auth: &str) {
            let body = serde_json::to_vec(&v1::VaultUnlockRequest { key_b64: STANDARD.encode(KEY) }).unwrap();
            let request = Request::post(format!("/v1/vault-scopes/{SCOPE}/unlock")).header(header::AUTHORIZATION, auth);
            assert_eq!(send(app, request.body(Body::from(body)).unwrap()).await.status(), StatusCode::OK);
        }
        async fn close(app: &mut Router, auth: &str) -> bool {
            let request = Request::post(format!("/v1/vault-scopes/{SCOPE}/lock")).header(header::AUTHORIZATION, auth);
            let answer = send(app, request.body(Body::empty()).unwrap()).await;
            assert_eq!(answer.status(), StatusCode::OK);
            serde_json::from_slice::<v1::VaultScopeResponse>(&axum::body::to_bytes(answer.into_body(), 1 << 20).await.unwrap()).unwrap().locked
        }
        // One request in the project, answered to its last byte.
        async fn asked(app: &mut Router, auth: &str) -> StatusCode {
            let request = Request::get("/v1/runs").header(header::AUTHORIZATION, auth).header(v1::PROJECT_SCOPE, SCOPE);
            let answer = send(app, request.body(Body::empty()).unwrap()).await;
            let status = answer.status();
            axum::body::to_bytes(answer.into_body(), 1 << 20).await.unwrap();
            status
        }
        let locked = async || {
            for _ in 0..400 {
                if vault.is_scope_locked(SCOPE) { return true; }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            false
        };
        let stays_open = async || {
            tokio::time::sleep(Duration::from_millis(150)).await;
            !vault.is_scope_locked(SCOPE)
        };

        // Asking for the Status once is no stream, and ends none.
        let following = follow(&mut app, &first).await;
        open(&mut app, &first).await;
        assert_eq!(asked(&mut app, &first).await, StatusCode::OK);
        let once = Request::get(path::STATUS).header(header::AUTHORIZATION, &first).body(Body::empty()).unwrap();
        assert_eq!(send(&mut app, once).await.status(), StatusCode::OK);
        assert!(stays_open().await);
        drop(following);
        assert!(locked().await, "its computer is gone");

        // Two computers.
        let (following, _other) = (follow(&mut app, &first).await, follow(&mut app, &second).await);
        open(&mut app, &first).await;
        open(&mut app, &second).await;
        drop(following);
        assert!(stays_open().await && asked(&mut app, &second).await == StatusCode::OK);
        assert_eq!(asked(&mut app, &first).await, StatusCode::LOCKED, "a computer that left opens it again");
        let following = follow(&mut app, &first).await;
        open(&mut app, &first).await;
        assert!(!close(&mut app, &first).await && stays_open().await, "it's still open for the other one");
        assert!(close(&mut app, &second).await && vault.is_scope_locked(SCOPE));

        // A computer's next stream begins before its last one has ended.
        open(&mut app, &first).await;
        let again = follow(&mut app, &first).await;
        assert!(locked().await);
        assert_eq!(asked(&mut app, &first).await, StatusCode::LOCKED);
        open(&mut app, &first).await;
        drop(following);
        assert!(stays_open().await && asked(&mut app, &first).await == StatusCode::OK);

        // An upload and a download under way.
        let film = vec![7u8; 300_000];
        let digest = format!("sha256:{}", tensorfs::sha256::hex(&tensorfs::sha256::digest(&film)));
        let (feed, fed) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
        let request = Request::put(format!("/v1/objects/{digest}")).header(header::AUTHORIZATION, &first).header(v1::PROJECT_SCOPE, SCOPE)
            .header(header::CONTENT_LENGTH, film.len()).body(Body::from_stream(received(fed))).unwrap();
        let mut uploading = app.clone();
        let upload = tokio::spawn(async move { send(&mut uploading, request).await.status() });
        feed.send(Ok(Bytes::copy_from_slice(&film[..100_000]))).await.unwrap();
        feed.send(Ok(Bytes::copy_from_slice(&film[100_000..200_000]))).await.unwrap();
        let following = follow(&mut app, &first).await;
        drop(again);
        assert!(stays_open().await, "an upload is under way");
        feed.send(Ok(Bytes::copy_from_slice(&film[200_000..]))).await.unwrap();
        drop(feed);
        assert_eq!(upload.await.unwrap(), StatusCode::NO_CONTENT);
        assert!(locked().await, "the upload was the last that used it");

        open(&mut app, &first).await;
        let request = Request::get(format!("/v1/objects/{digest}")).header(header::AUTHORIZATION, &first).header(v1::PROJECT_SCOPE, SCOPE);
        let download = send(&mut app, request.body(Body::empty()).unwrap()).await;
        assert_eq!((download.status(), &download.headers()[header::CONTENT_LENGTH]), (StatusCode::OK, &HeaderValue::from(film.len())));
        assert!(!close(&mut app, &first).await && stays_open().await, "a download is under way");
        assert_eq!(axum::body::to_bytes(download.into_body(), 1 << 20).await.unwrap(), film);
        assert!(locked().await);

        // An upload in parts, between two of which it's locked: opened again, it takes the whole file anew.
        let (scene, half) = (&film[..200_000], 100_000);
        let digest = format!("sha256:{}", tensorfs::sha256::hex(&tensorfs::sha256::digest(scene)));
        let mut parts = app.clone();
        let mut part = async |from: usize, to: usize| {
            let request = Request::put(format!("/v1/objects/{digest}")).header(header::AUTHORIZATION, &first).header(v1::PROJECT_SCOPE, SCOPE)
                .header(header::CONTENT_LENGTH, to - from).header(header::CONTENT_RANGE, format!("bytes {from}-{}/{}", to - 1, scene.len()));
            let answer = send(&mut parts, request.body(Body::from(scene[from..to].to_vec())).unwrap()).await;
            (answer.status(), answer.headers().get(v1::HELD).cloned())
        };
        let holds = |from: usize, to: usize| (StatusCode::NO_CONTENT, Some(held(&[(from as u64, to as u64)])));
        open(&mut app, &first).await;
        let unfinished = vault.unlocked_scope(SCOPE).unwrap().partials_dir.clone();
        assert_eq!(part(0, half).await, holds(0, half));
        assert!(close(&mut app, &first).await);
        assert_eq!(std::fs::read_dir(unfinished).unwrap().count(), 0);
        open(&mut app, &first).await;
        assert_eq!(part(half, scene.len()).await, holds(half, scene.len()));
        assert_eq!(part(0, half).await, holds(0, scene.len()));

        // The connections end when every byte is there and the file isn't stored yet.
        let (scene, half) = (&film[..150_000], 100_000);
        let digest = format!("sha256:{}", tensorfs::sha256::hex(&tensorfs::sha256::digest(scene)));
        let actor = actor_id(VerifiedActor { public_key: one.verifying_key().actor_bytes(), owner: true, owns_machine: true });
        let upload = crate::sealed_vault::within_scope(SCOPE.into(), || runs.objects.upload(&actor, &digest, scene.len() as u64)).unwrap().unwrap();
        let (mut landed, opening) = (upload.follow(), Arc::downgrade(&vault.unlocked_scope(SCOPE).unwrap()));
        let (feed, fed) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
        let request = Request::put(format!("/v1/objects/{digest}")).header(header::AUTHORIZATION, &first).header(v1::PROJECT_SCOPE, SCOPE)
            .header(header::CONTENT_LENGTH, half).header(header::CONTENT_RANGE, format!("bytes 0-{}/{}", half - 1, scene.len()));
        assert_eq!(send(&mut app, request.body(Body::from(scene[..half].to_vec())).unwrap()).await.status(), StatusCode::NO_CONTENT);
        let request = Request::put(format!("/v1/objects/{digest}")).header(header::AUTHORIZATION, &first).header(v1::PROJECT_SCOPE, SCOPE)
            .header(header::CONTENT_LENGTH, scene.len() - half).header(header::CONTENT_RANGE, format!("bytes {half}-{}/{}", scene.len() - 1, scene.len()));
        let (mut uploading, request) = (app.clone(), request.body(Body::from_stream(received(fed))).unwrap());
        let last = tokio::spawn(async move { send(&mut uploading, request).await.status() });
        feed.send(Ok(Bytes::copy_from_slice(&scene[half..half + 1]))).await.unwrap();
        landed.wait_for(|bytes| *bytes > half as u64).await.unwrap();
        let guard = runs.objects.guard();
        feed.send(Ok(Bytes::copy_from_slice(&scene[half + 1..]))).await.unwrap();
        landed.wait_for(|bytes| *bytes == scene.len() as u64).await.unwrap();
        drop((upload, landed));
        last.abort();
        drop(following);
        assert!(last.await.unwrap_err().is_cancelled() && stays_open().await, "the file isn't stored yet");
        drop(guard);
        assert!(locked().await);
        for _ in 0..400 {
            if opening.strong_count() == 0 { break; }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(opening.strong_count(), 0);
        let following = follow(&mut app, &first).await;
        open(&mut app, &first).await;
        assert_eq!(crate::sealed_vault::within_scope(SCOPE.into(), || runs.objects.held(&actor, &digest)).unwrap(), [(0, scene.len() as u64)]);

        // A run that waits is going, and so is one whose thread still puts away what it used.
        let begun = |id: &str| crate::sealed_vault::within_scope(SCOPE.into(), || {
            let accepting = crate::journal::Accepting { id, digest: id, invocation: Default::default(), objects: &[], spec: b"{}" };
            engine.accept_runs("actor", vec![accepting], false).unwrap().remove(0).unwrap().0.id
        });
        let canceled = |id: &str| crate::sealed_vault::within_scope(SCOPE.into(), || engine.cancel(id, "actor").map(drop)).unwrap();
        let done = |id: &str| {
            crate::sealed_vault::within_scope(SCOPE.into(), || engine.mark_owned_for_test(id, false));
            engine.notify_activity();
        };
        let id = begun("run-1");
        drop(following);
        assert!(stays_open().await, "a run waits");
        canceled(&id);
        assert!(stays_open().await, "its thread isn't done");
        done(&id);
        assert!(locked().await);

        // Its computer closes it and stays connected.
        let following = follow(&mut app, &first).await;
        open(&mut app, &first).await;
        let id = begun("run-2");
        canceled(&id);
        assert!(!close(&mut app, &first).await && stays_open().await, "the run's thread isn't done");
        done(&id);
        assert!(locked().await);
        drop(following);

        // One request, with no stream.
        open(&mut app, &first).await;
        assert_eq!(asked(&mut app, &first).await, StatusCode::OK);
        assert!(locked().await);

        // Opened over a connection with no stream: it's open as long as that lasts.
        let opens = |over: &Arc<crate::sealed_vault::Openers>| {
            let body = serde_json::to_vec(&v1::VaultUnlockRequest { key_b64: STANDARD.encode(KEY) }).unwrap();
            let request = Request::post(format!("/v1/vault-scopes/{SCOPE}/unlock")).header(header::AUTHORIZATION, &first).extension(over.clone());
            request.body(Body::from(body)).unwrap()
        };
        let connection = Arc::default();
        assert_eq!(send(&mut app, opens(&connection)).await.status(), StatusCode::OK);
        assert!(stays_open().await && asked(&mut app, &first).await == StatusCode::OK && stays_open().await);
        drop(connection);
        assert!(locked().await);
        // The next one ends while it still opens the project.
        let (mut opening, request) = (app.clone(), opens(&Arc::default()));
        let opening = tokio::spawn(async move { send(&mut opening, request).await.status() });
        tokio::task::yield_now().await;
        opening.abort();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(locked().await);

        // A key the Hub no longer names, even if only for a moment.
        tokio::spawn(crate::sealed_vault::let_go_with_keys(vault.clone(), keys.clone()));
        let _following = follow(&mut app, &first).await;
        open(&mut app, &first).await;
        keys.renew(vec![one.verifying_key(), two.verifying_key()]);
        assert!(stays_open().await);
        keys.renew(vec![two.verifying_key()]);
        assert!(locked().await);
        keys.renew(vec![one.verifying_key(), two.verifying_key()]);
        open(&mut app, &first).await;
        assert!(stays_open().await && asked(&mut app, &first).await == StatusCode::OK);
    }

    /// A computer that connects again is told of its ordinary runs what it was told before.
    #[tokio::test]
    async fn each_status_stream_tells_of_the_same_runs_and_warm_set() {
        const SCOPE: &str = "scratch:44444444444444444444444444444444";
        let dir = tempfile::tempdir().unwrap();
        let worker = "worker-status-streams";
        let key = api::machine::capability::MlDsa65Keypair::from_seed(&[0x53; 32]).unwrap();
        let actor = actor_id(VerifiedActor { public_key: key.verifying_key().actor_bytes(), owner: true, owns_machine: true });
        let keys = crate::api::auth::Keys::fixed(vec![key.verifying_key()]);
        let (mut app, runs) = test_router(dir.path(), worker, keys, api::config::EncryptObjects::Ephemeral);
        let auth = machine_cap(&key, worker);
        let body = serde_json::to_vec(&v1::VaultUnlockRequest { key_b64: STANDARD.encode([0x43; 32]) }).unwrap();
        let request = Request::post(format!("/v1/vault-scopes/{SCOPE}/unlock")).header(header::AUTHORIZATION, &auth);
        assert_eq!(send(&mut app, request.body(Body::from(body)).unwrap()).await.status(), StatusCode::OK);

        let warm = v1::WarmItem { entrypoint: "draw".into(), level: v1::WarmLevel::Installed, ..Default::default() };
        crate::sealed_vault::within_scope(SCOPE.into(), || {
            crate::in_process::keep_warm(&runs, &actor, std::slice::from_ref(&warm)).unwrap();
            // A model's download, made ahead.
            let invocation = crate::journal::Invocation { prepares: true, background: true, ..Default::default() };
            let accepting = crate::journal::Accepting { id: "run-1", digest: "run-1", invocation, objects: &[], spec: b"{}" };
            runs.service.engine.accept_runs(&actor, vec![accepting], false).unwrap().remove(0).unwrap();
        });
        let mut followed = app.clone();
        // A stream and the first picture it sends.
        let mut follows = async || {
            let request = Request::get(path::STATUS).header(header::AUTHORIZATION, &auth).header(v1::PROJECT_SCOPE, SCOPE);
            let request = request.header(header::ACCEPT, "text/event-stream").body(Body::empty()).unwrap();
            let mut stream = send(&mut followed, request).await.into_body().into_data_stream();
            let mut said = String::new();
            while !said.contains("\n\n") {
                said.push_str(std::str::from_utf8(&stream.next().await.unwrap().unwrap()).unwrap());
            }
            let data = said.lines().find_map(|line| line.strip_prefix("data:")).unwrap();
            assert!(!data.contains(r#""batch""#), "a Calcifer from before cl-1607 can't read the word: {data}");
            let frame: v1::StatusFrame = serde_json::from_str(data).unwrap();
            let warm: Vec<_> = frame.warm.into_iter().map(|item| (item.entrypoint, item.level)).collect();
            (stream, frame.queue.unwrap().len(), warm)
        };
        let told = (1, vec![(warm.entrypoint.clone(), warm.level)]);
        let (first, queue, warm) = follows().await;
        assert_eq!((queue, warm), told);
        let (second, queue, warm) = follows().await;
        assert_eq!((queue, warm), told, "a stream that begins while the last one goes on");
        drop((first, second));
        let (_third, queue, warm) = follows().await;
        assert_eq!((queue, warm), told, "one that begins after the last one ended");
    }

    /// What a caller marks as kept while it's connected is dropped with its last Status stream, and with its list. The rest stays.
    #[tokio::test]
    #[allow(clippy::await_holding_lock)] // Only a list's own thread waits for it.
    async fn what_is_prepared_for_a_connected_computer_goes_with_it() {
        const SCOPE: &str = "scratch:55555555555555555555555555555555";
        let dir = tempfile::tempdir().unwrap();
        let worker = "worker-connected-items";
        let key = api::machine::capability::MlDsa65Keypair::from_seed(&[0x56; 32]).unwrap();
        let signer = VerifiedActor { public_key: key.verifying_key().actor_bytes(), owner: true, owns_machine: true };
        let actor = actor_id(signer);
        let keys = crate::api::auth::Keys::fixed(vec![key.verifying_key()]);
        let (mut app, runs) = test_router(dir.path(), worker, keys, api::config::EncryptObjects::Ephemeral);
        let auth = machine_cap(&key, worker);
        let body = serde_json::to_vec(&v1::VaultUnlockRequest { key_b64: STANDARD.encode([0x44; 32]) }).unwrap();
        let request = Request::post(format!("/v1/vault-scopes/{SCOPE}/unlock")).header(header::AUTHORIZATION, &auth);
        assert_eq!(send(&mut app, request.body(Body::from(body)).unwrap()).await.status(), StatusCode::OK);

        // Their Hub can't be reached, so both are being prepared until they're dropped.
        let spec = |prompt: &str| v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release { package: "author/package".into(), ..Default::default() })),
            entrypoint: "draw".into(),
            payload: Some(v1::Json::parse(serde_json::json!({ "prompt": prompt }).to_string()).unwrap()),
            hub: Some(v1::HubAccess { origin: "https://hub.invalid".into(), ..Default::default() }),
            ..Default::default()
        };
        let connected = v1::Predicted { key: "connected".into(), spec: spec("a field"), connected: true, ..Default::default() };
        let kept = v1::Predicted { key: "kept".into(), spec: spec("a forest"), ..Default::default() };
        let ids = [&connected, &kept].map(|item| format!("{}{}", crate::ahead::PREPARE, item.key));
        let mut listing = app.clone();
        let mut lists = async |items: &[&v1::Predicted]| {
            let body = serde_json::to_vec(&v1::Prepare { items: items.iter().map(|item| (*item).clone()).collect() }).unwrap();
            let request = Request::put(path::PREPARE).header(header::AUTHORIZATION, &auth).header(v1::PROJECT_SCOPE, SCOPE);
            assert_eq!(send(&mut listing, request.body(Body::from(body)).unwrap()).await.status(), StatusCode::ACCEPTED);
        };
        let mut following = app.clone();
        let mut follows = async || {
            let request = Request::get(path::STATUS).header(header::AUTHORIZATION, &auth).header(v1::PROJECT_SCOPE, SCOPE).header(header::ACCEPT, "text/event-stream");
            let answer = send(&mut following, request.body(Body::empty()).unwrap()).await;
            assert_eq!(answer.status(), StatusCode::OK);
            answer
        };
        let record = |id: &str| crate::sealed_vault::within_scope(SCOPE.into(), || runs.service.engine.get_public(Some(&actor), id)).ok();
        // Which of the two the machine has a run of that isn't over, and which it has nothing of.
        let states = async |expected: [&str; 2]| {
            let state = |id: &String| match record(id) {
                Some(run) if !run.state.terminal() => "going",
                Some(_) => "over",
                None if crate::ahead::remembers(id) => "remembered",
                None => "gone",
            };
            let mut found = [""; 2];
            for _ in 0..1000 {
                found = [state(&ids[0]), state(&ids[1])];
                if found == expected { break; }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(found, expected);
        };

        // With no stream, it goes once its list is taken.
        lists(&[&connected, &kept]).await;
        states(["gone", "going"]).await;
        assert_eq!(crate::ahead::listed(&actor), [ids[1].clone()]);
        // So it does where its computer goes before the machine has its run.
        let (only, held) = (follows().await, crate::ahead::admits_none());
        lists(&[&connected, &kept]).await;
        assert!(crate::ahead::remembers(&ids[0]));
        drop(only);
        states(["gone", "going"]).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        drop(held);
        tokio::time::sleep(Duration::from_millis(200)).await;
        states(["gone", "going"]).await;

        let (first, second) = (follows().await, follows().await);
        lists(&[&connected, &kept]).await;
        states(["going", "going"]).await;
        assert_eq!(runs.service.engine.jobs(0).unwrap(), (false, 0));

        drop(first);
        tokio::time::sleep(Duration::from_millis(200)).await;
        states(["going", "going"]).await;
        drop(second);
        states(["gone", "going"]).await;
        assert_eq!(crate::ahead::listed(&actor), [ids[1].clone()]);

        // Connected again, it's sent again.
        let _following = follows().await;
        lists(&[&connected, &kept]).await;
        states(["going", "going"]).await;
        lists(&[&kept]).await;
        assert!(!crate::ahead::remembers(&ids[0]), "its list dropped it");
        states(["gone", "going"]).await;
        // One that is over goes once its thread has ended.
        lists(&[&connected, &kept]).await;
        states(["going", "going"]).await;
        let engine = &runs.service.engine;
        let number = record(&ids[0]).unwrap().id;
        let preparing = || crate::sealed_vault::within_scope(SCOPE.into(), || engine.is_preparing(&number));
        // Its record comes before its thread, which would take the place of `ending` below.
        while !preparing() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        crate::sealed_vault::within_scope(SCOPE.into(), || runs.cancel(signer, &ids[0])).unwrap();
        while preparing() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let ending = crate::sealed_vault::within_scope(SCOPE.into(), || engine.stoppable(&number));
        lists(&[&kept]).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        states(["over", "going"]).await;
        drop(ending);
        crate::ahead::ended(&runs, &ids[0]);
        states(["gone", "going"]).await;
        // A call on its way may still be it.
        lists(&[]).await;
        states(["gone", "remembered"]).await;
    }

    #[tokio::test]
    async fn encrypted_streaming_upload_o1_range_read_shred_and_zero_plaintext_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[0x31u8; 32]).unwrap();
        let worker_id = "worker-enc-http-1";
        let keys = crate::api::auth::Keys::fixed(vec![key_a.verifying_key()]);
        let (mut app, runs) =
            test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Ephemeral);
        assert!(runs.service.engine.is_encrypted_fallback());
        let auth_a = machine_cap(&key_a, worker_id);
        let scope_id = "scratch:11111111111111111111111111111111";
        let scope_key = [0x42u8; 32];

        // 0. Missing Cozy-Project-Scope on a sealed worker returns 400 missing_vault_scope.
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/runs")
                .header(header::AUTHORIZATION, &auth_a)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // Unlock scope via POST /v1/vault-scopes/{scope}/unlock before uploading.
        let resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri(format!("/v1/vault-scopes/{scope_id}/unlock"))
                .header(header::AUTHORIZATION, &auth_a)
                .body(Body::from(
                    serde_json::to_vec(&v1::VaultUnlockRequest {
                        key_b64: STANDARD.encode(scope_key),
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        // 210 KiB payload (>3 64 KiB chunks) with a unique canary embedded across chunk boundaries.
        let canary = b"CANARY_STREAMING_ENCRYPTED_UPLOAD_ZERO_PLAINTEXT_9a8b7c6d";
        let mut payload: Vec<u8> = (0..215_000usize).map(|i| ((i * 37 + 5) % 251) as u8).collect();
        payload[100..100 + canary.len()].copy_from_slice(canary);
        payload[150_100..150_100 + canary.len()].copy_from_slice(canary);
        let hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(&payload));
        let digest = format!("sha256:{hex}");

        // 1. Streaming whole-object PUT -> 204 No Content.
        let req = Request::builder()
            .method("PUT")
            .uri(format!("/v1/objects/{digest}"))
            .header(header::AUTHORIZATION, &auth_a)
            .header(v1::PROJECT_SCOPE, scope_id)
            .header(header::CONTENT_LENGTH, payload.len().to_string())
            .body(Body::from(payload.clone()))
            .unwrap();
        let resp = send(&mut app, req).await;
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        // Canary plaintext MUST appear NOWHERE on disk under the entire temp dir!
        let hits = scan_dir_contains(dir.path(), canary);
        assert!(
            hits.is_empty(),
            "canary plaintext leaked to disk during encrypted upload: {hits:?}"
        );
        let sealed_path = runs
            .service
            .engine
            .sealed_vault()
            .unwrap()
            .unlocked_scope(scope_id)
            .unwrap()
            .object_path(&hex);
        assert!(
            !sealed_path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .contains(&hex),
            "on-disk sealed filename must be HMAC'd and never expose raw sha256 hex"
        );
        assert!(std::fs::read(&sealed_path).unwrap().starts_with(project_vault::blob::BLOB_MAGIC));

        // 2. Also test ranged encrypted PUT for a second payload -> zero plaintext on disk.
        let ranged_canary = b"CANARY_RANGED_ENCRYPTED_UPLOAD_ZERO_PLAINTEXT_1f2e3d4c";
        let mut ranged_payload = vec![0x5Au8; 140_000];
        ranged_payload[70_000..70_000 + ranged_canary.len()].copy_from_slice(ranged_canary);
        let ranged_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(&ranged_payload));
        let ranged_digest = format!("sha256:{ranged_hex}");
        for (start, end) in [(70_000usize, 140_000usize), (0usize, 70_000usize)] {
            let chunk = ranged_payload[start..end].to_vec();
            let req = Request::builder()
                .method("PUT")
                .uri(format!("/v1/objects/{ranged_digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .header(
                    header::CONTENT_RANGE,
                    format!("bytes {start}-{}/{}", end - 1, ranged_payload.len()),
                )
                .header(header::CONTENT_LENGTH, chunk.len().to_string())
                .body(Body::from(chunk))
                .unwrap();
            let resp = send(&mut app, req).await;
            assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        }
        assert!(scan_dir_contains(dir.path(), ranged_canary).is_empty());
        assert_eq!(
            crate::sealed_vault::within_scope(scope_id.to_owned(), || {
                runs.objects.read(&crate::runs::actor_id(VerifiedActor {
                    public_key: key_a.verifying_key().actor_bytes(),
                    owner: false, owns_machine: false,
                }), &ranged_digest).unwrap()
            })
            .as_deref(),
            Some(ranged_payload.as_slice())
        );

        // 3. HEAD /v1/objects/{digest} -> 200 OK with Content-Length, ETag, Accept-Ranges.
        let resp = send(
            &mut app,
            Request::builder()
                .method("HEAD")
                .uri(format!("/v1/objects/{digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get(header::CONTENT_LENGTH).unwrap(),
            &payload.len().to_string()
        );
        assert_eq!(
            resp.headers().get(header::ETAG).unwrap(),
            &format!("\"{digest}\"")
        );
        assert_eq!(resp.headers().get(header::ACCEPT_RANGES).unwrap(), "bytes");

        // 4. O(1) HTTP Range read -> 206 Partial Content matching exact plaintext slice.
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .header(header::RANGE, "bytes=150000-154095")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            resp.headers().get(header::CONTENT_RANGE).unwrap(),
            &format!("bytes 150000-154095/{}", payload.len())
        );
        assert_eq!(resp.headers().get(header::CONTENT_LENGTH).unwrap(), "4096");
        let range_bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(&range_bytes[..], &payload[150_000..154_096]);

        // 5. Existing SSE follow_object via `?length=` is preserved!
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{digest}?length={}", payload.len()))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream"));
        let sse_body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        let sse_text = String::from_utf8(sse_body.to_vec()).unwrap();
        assert!(sse_text.contains("event: held"));
        assert!(sse_text.contains(&payload.len().to_string()));

        // 6. Locking the scope zeroizes K_scope in RAM immediately BEFORE unlink, making reads return 423 Locked!
        runs.service
            .engine
            .sealed_vault()
            .unwrap()
            .lock_scope(scope_id)
            .unwrap();
        assert!(sealed_path.is_file());
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::LOCKED);
    }

    /// Work that can't be read is refused with where it is and what was expected; the words sent come back in no error.
    #[tokio::test]
    async fn a_refused_request_quotes_none_of_it() {
        let dir = tempfile::tempdir().unwrap();
        let owner = api::machine::capability::MlDsa65Keypair::from_seed(&[0x53u8; 32]).unwrap();
        let keys = crate::api::auth::Keys::read(vec![owner.verifying_key()], || Ok(crate::api::auth::HomeKeys { keys: vec![], tiers: Default::default() }), || [(0, None); 2]).unwrap();
        let worker_id = "worker-unread-1";
        let (mut app, _runs) = test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Off);
        for (body, field) in [(r#"{"runs":"a fox in fresh snow"}"#, "runs: "), (r#"{"runs":[{"id":"1","spec":{"kind":"a fox in fresh snow"}}]}"#, "runs[0].spec")] {
            let request = Request::builder()
                .method("POST")
                .uri("/v1/runs/batch")
                .header(header::AUTHORIZATION, machine_cap(&owner, worker_id))
                .body(Body::from(body))
                .unwrap();
            let answer = send(&mut app, request).await;
            assert_eq!(answer.status(), StatusCode::BAD_REQUEST);
            let answer = axum::body::to_bytes(answer.into_body(), 1 << 20).await.unwrap();
            let answer = String::from_utf8(answer.to_vec()).unwrap();
            assert!(answer.contains("expected") && answer.contains(field) && !answer.contains("fox"), "{answer}");
        }
    }

    /// The owner's question pauses a render, also from a computer they joined with `--tier vault`. Someone else's takes its turn. Each
    /// says which run it waits for, and whether that one pauses for it.
    #[tokio::test]
    async fn only_the_owner_asks_for_interactive() {
        use api::machine::{LocalPrivateStorage, PeerTier, Priority::{Batch, Interactive, Normal}, capability::MlDsa65Keypair, pair::encode_public_key};

        let dir = tempfile::tempdir().unwrap();
        let [owner, laptop, guest] = [0x61u8, 0x62, 0x63].map(|seed| MlDsa65Keypair::from_seed(&[seed; 32]).unwrap());
        let tiers = [(&laptop, PeerTier::VaultPeer), (&guest, PeerTier::Compute)];
        let home = crate::api::auth::HomeKeys {
            keys: tiers.iter().map(|(key, _)| key.verifying_key()).collect(),
            tiers: tiers.iter().map(|(key, tier)| (encode_public_key(&key.verifying_key()), *tier)).collect(),
        };
        let keys = crate::api::auth::Keys::read(vec![owner.verifying_key()], move || Ok(home.clone()), || [(0, None); 2]).unwrap();
        let worker_id = "worker-priority-1";
        let (mut app, runs) = test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Off);
        let asked = [Batch, Normal, Interactive];
        let kept = |key: &MlDsa65Keypair, id: &str| {
            let actor = crate::runs::actor_id(VerifiedActor { public_key: key.verifying_key().actor_bytes(), owner: false, owns_machine: false });
            runs.service.engine.get_public(Some(&actor), id).unwrap()
        };
        for (who, key, held) in [("owner", &owner, asked), ("laptop", &laptop, asked), ("guest", &guest, [Batch, Normal, Normal])] {
            let model = v1::ModelChoice { parameter: "model".into(), model: "author/model".into(), ..Default::default() };
            let request = |at: usize| v1::RunRequest {
                id: format!("{who}-{at}"),
                spec: v1::RunSpec { kind: v1::RunKind::Warm, models: vec![model.clone()], priority: asked[at], ..Default::default() },
            };
            let batch = v1::RunBatch { runs: (0..3).map(request).collect(), ..Default::default() };
            let request = Request::builder().method("POST").uri("/v1/runs/batch").header(header::AUTHORIZATION, machine_cap(key, worker_id));
            let answer = send(&mut app, request.body(Body::from(serde_json::to_vec(&batch).unwrap())).unwrap()).await;
            assert_eq!(answer.status(), StatusCode::OK, "{who}");
            assert_eq!([0, 1, 2].map(|at| kept(key, &format!("{who}-{at}")).invocation.priority), held, "{who}");
        }
        let waits = |asked: &str, on: (&MlDsa65Keypair, &str), pauses| runs.service.gpu_wait(&None, &kept(&owner, asked), &[(&None, &kept(on.0, on.1), pauses)]);
        let render = (&owner, "owner-1");
        assert_eq!(waits("owner-2", render, true), "waiting for owner-1 to pause");
        assert_eq!(waits("owner-2", render, false), "waiting for owner-1 to finish");
        // Nobody reads another's run's name, nor a project's outside it.
        assert_eq!(waits("owner-2", (&guest, "guest-1"), true), "waiting for another project's run to pause");
        let mut private = kept(&owner, "owner-1");
        private.invocation.local_private = Some(LocalPrivateStorage { project_id: "p".into(), generation: 1, view_root: "/p".into(), ordinary: false });
        for (asks, held) in [((&guest, "guest-2"), kept(&owner, "owner-1")), ((&owner, "owner-1"), private)] {
            assert_eq!(runs.service.gpu_wait(&None, &kept(asks.0, asks.1), &[(&None, &held, false)]), "waiting for another project's run to finish");
        }
        assert_eq!(runs.service.gpu_wait(&None, &kept(&owner, "owner-2"), &[]), "waiting for a free GPU");
    }

    /// A paired peer's run may upload what its own run made; `local/` stays its machine owner's to name and to copy.
    #[tokio::test]
    async fn a_peer_neither_overwrites_nor_uploads_the_owners_local_models() {
        use tensorfs::format::{Header, Metadata, Tree};

        let dir = tempfile::tempdir().unwrap();
        let owner = api::machine::capability::MlDsa65Keypair::from_seed(&[0x51u8; 32]).unwrap();
        let peer = api::machine::capability::MlDsa65Keypair::from_seed(&[0x52u8; 32]).unwrap();
        let home = crate::api::auth::HomeKeys {
            keys: vec![peer.verifying_key()],
            tiers: [(api::machine::pair::encode_public_key(&peer.verifying_key()), api::machine::PeerTier::Compute)].into(),
        };
        let keys = crate::api::auth::Keys::read(
            vec![owner.verifying_key()],
            move || Ok(home.clone()),
            || [(0, None); 2],
        )
        .unwrap();
        let worker_id = "worker-local-models-1";
        let (mut app, runs) = test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Off);
        let store = runs.publisher.store().clone();
        let put = |name: &str, weights: &[u8]| {
            let metadata = Metadata::from([("name".to_owned(), name.into())]);
            let weights = store.put_bytes(weights).unwrap();
            store.put_bytes(&Header::new(vec![weights], None, vec![], metadata).unwrap().to_cbor().unwrap()).unwrap()
        };
        let (held, output) = (put("the owner's", b"the owner's weights"), put("a run's output", b"its own weights"));
        let commit = crate::storage::set_local(&store, "mine", &held, &Default::default(), "").unwrap();

        let choice = |model: &str, manifest: String| v1::ModelChoice {
            parameter: "model".into(),
            model: model.into(),
            manifest,
            ..Default::default()
        };
        let by_adapter = |model: &str, manifest: String| v1::ModelChoice {
            adapters: vec![v1::Adapter { model: model.into(), manifest, ..Default::default() }],
            ..choice("author/base", String::new())
        };
        let hub = "someone/copy";
        // Each: what it is, its model, its destination, whether the peer is refused.
        let cases = [
            ("overwrites", choice("author/model", String::new()), "local/mine", true),
            ("overwrites-url", choice("author/model", String::new()), "model://local/mine", true),
            ("overwrites-case", choice("author/model", String::new()), "Local/mine", true),
            ("uploads-name", choice("local/mine", String::new()), hub, true),
            ("uploads-name-case", choice("LOCAL/mine", String::new()), hub, true),
            ("uploads-commit", choice("", commit.id()), hub, true),
            ("uploads-header", choice("local/other", held.id()), hub, true),
            ("uploads-upper", choice("", format!("sha256:{}", held.sha256.to_uppercase())), hub, true),
            ("uploads-lora", by_adapter("local/mine", String::new()), hub, true),
            ("uploads-lora-hash", by_adapter("", held.id()), hub, true),
            ("uploads-output", choice("local/out", output.id()), hub, false),
            ("uploads-hub", choice("author/model", String::new()), hub, false),
            ("reads", choice("local/mine", String::new()), "", false),
        ];
        for (key, by_peer) in [(&peer, true), (&owner, false)] {
            let who = if by_peer { "peer" } else { "owner" };
            let batch = v1::RunBatch {
                runs: (cases.iter())
                    .map(|(id, choice, destination, _)| v1::RunRequest {
                        id: format!("{who}-{id}"),
                        spec: v1::RunSpec {
                            kind: v1::RunKind::Warm,
                            models: vec![choice.clone()],
                            weights_destination: (*destination).to_owned(),
                            ..Default::default()
                        },
                    })
                    .collect(),
                ..Default::default()
            };
            let request = Request::builder()
                .method("POST")
                .uri("/v1/runs/batch")
                .header(header::AUTHORIZATION, machine_cap(key, worker_id))
                .body(Body::from(serde_json::to_vec(&batch).unwrap()))
                .unwrap();
            let answer = send(&mut app, request).await;
            assert_eq!(answer.status(), StatusCode::OK, "{who}");
            let answer = axum::body::to_bytes(answer.into_body(), 1 << 20).await.unwrap();
            let answer: v1::RunBatchAnswer = serde_json::from_slice(&answer).unwrap();
            for ((id, _, _, refused), run) in cases.iter().zip(answer.runs) {
                let code = run.refusal.map(|error| error.code.clone());
                let expected = (by_peer && *refused).then(|| "local_model_owner_only".to_owned());
                assert_eq!(code, expected, "{who}: {id}");
            }
        }

        // The owner's weights under another hash are known once the request resolves; any other upload goes on to its endpoint.
        let cut = put("cut to some of its components", b"the owner's weights");
        let crafted = store.put_tree(&Tree::of("crafted", held.clone(), &Default::default()).unwrap()).unwrap();
        let weights = store.put_bytes(b"the owner's weights").unwrap();
        let as_file = store.put_tree(&Tree::of("bf16", output.clone(), &[("notes.txt".to_owned(), weights)].into()).unwrap()).unwrap();
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listen.local_addr().unwrap());
        tensorfs::fetch::declare_local([&endpoint]).unwrap();
        // Beside it, a source that serves its models at first, then only the public one.
        let open = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let serves = {
            let open = open.clone();
            move |uri: axum::http::Uri, headers: axum::http::HeaderMap| async move {
                let served = uri.path() == "/public.safetensors" || uri.path() == "/private.safetensors" && open.load(std::sync::atomic::Ordering::SeqCst);
                if !served {
                    return (StatusCode::FORBIDDEN, axum::http::HeaderMap::new(), vec![]);
                }
                let head = serde_json::json!({"w": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}).to_string();
                let weight = if uri.path() == "/public.safetensors" { 1 } else { 2 };
                let file = [&(head.len() as u64).to_le_bytes()[..], head.as_bytes(), &[weight]].concat();
                let asked = headers.get(header::RANGE).and_then(|range| range.to_str().ok()?.strip_prefix("bytes=")?.split_once('-'));
                let Some((from, through)) = asked else { return (StatusCode::OK, axum::http::HeaderMap::new(), file) };
                let from: usize = from.parse().unwrap();
                let through = through.parse().unwrap_or(file.len() - 1).min(file.len() - 1);
                let range = format!("bytes {from}-{through}/{}", file.len()).parse().unwrap();
                (StatusCode::PARTIAL_CONTENT, [(header::CONTENT_RANGE, range)].into_iter().collect(), file[from..=through].to_vec())
            }
        };
        let server = tokio::spawn(async move { axum::serve(listen, Router::new().fallback(serves)).await.unwrap() });
        let sourced = |name: &str| v1::ModelChoice {
            source: format!("{endpoint}/{name}.safetensors"), profiles: vec!["as-is".into()], ..choice("", String::new())
        };
        let (private, public) = (sourced("private"), sourced("public"));
        let only_owners = Some("local_model_owner_only");
        // Each: what it is, its model, why the peer is refused. The owner's own go first, so what they import is held for the peer's.
        let cases = [
            ("cut", choice("", cut.id()), only_owners),
            ("crafted", choice("local/other", crafted.id()), only_owners),
            ("as-a-file", choice("local/other", as_file.id()), only_owners),
            ("own", choice("", output.id()), None),
            ("private-import", private, Some("model_source_failed")),
            ("public-import", public, None),
        ];
        for (key, by_peer) in [(&owner, false), (&peer, true)] {
            open.store(!by_peer, std::sync::atomic::Ordering::SeqCst);
            let actor = VerifiedActor { public_key: key.verifying_key().actor_bytes(), owner: !by_peer, owns_machine: !by_peer };
            for (what, choice, refused) in &cases {
                let id = format!("resolves-{by_peer}-{what}");
                let spec = v1::RunSpec {
                    kind: v1::RunKind::Warm,
                    models: vec![choice.clone()],
                    weights_destination: hub.to_owned(),
                    lane: "bf16".into(),
                    tensorfs: Some(v1::TensorFSOptions { endpoint: endpoint.clone(), ..Default::default() }),
                    ..Default::default()
                };
                runs.accept(actor, vec![v1::RunRequest { id: id.clone(), spec }]).unwrap().remove(0).unwrap();
                let ended = loop {
                    let run = runs.listed_state(actor, &id).unwrap();
                    if matches!(run.state.as_str(), "succeeded" | "failed" | "canceled") {
                        break run;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                };
                let expected = refused.filter(|_| by_peer).unwrap_or("upload_failed");
                assert_eq!(ended.reason.as_ref().map(|reason| reason.code.as_str()), Some(expected), "{id}: {:?}", ended.reason);
            }
        }
        assert_eq!(store.refs().unwrap().iter().filter(|model| model.name.starts_with("local/source-")).count(), 2, "one import each");
        server.abort();
    }

    #[tokio::test]
    async fn direct_object_delete_scoped_multi_client_download_and_client_sealed_relay() {
        let dir = tempfile::tempdir().unwrap();
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[0x41u8; 32]).unwrap();
        let key_b = api::machine::capability::MlDsa65Keypair::from_seed(&[0x42u8; 32]).unwrap();
        let worker_id = "worker-share-http-1";
        let keys = crate::api::auth::Keys::fixed(vec![key_a.verifying_key(), key_b.verifying_key()]);
        let (mut app, runs) =
            test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Ephemeral);
        let auth_a = machine_cap(&key_a, worker_id);
        let auth_b = machine_cap(&key_b, worker_id);
        let actor_a_id = crate::runs::actor_id(VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: false, owns_machine: false,
        });
        let scope_id = "scratch:22222222222222222222222222222222";
        let scope_key = [0x63u8; 32];
        for auth in [&auth_a, &auth_b] {
            let resp = send(
                &mut app,
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/vault-scopes/{scope_id}/unlock"))
                    .header(header::AUTHORIZATION, auth)
                    .body(Body::from(
                        serde_json::to_vec(&v1::VaultUnlockRequest {
                            key_b64: STANDARD.encode(scope_key),
                        })
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
        }

        let data_1 = b"client-a-shared-object-one";
        let hex_1 = tensorfs::sha256::hex(&tensorfs::sha256::digest(data_1));
        let digest_1 = format!("sha256:{hex_1}");

        let data_2 = b"client-a-private-object-two";
        let hex_2 = tensorfs::sha256::hex(&tensorfs::sha256::digest(data_2));
        let digest_2 = format!("sha256:{hex_2}");

        // Client A uploads both objects.
        for (digest, data) in [(&digest_1, data_1.as_slice()), (&digest_2, data_2.as_slice())] {
            let resp = send(
                &mut app,
                Request::builder()
                    .method("PUT")
                    .uri(format!("/v1/objects/{digest}"))
                    .header(header::AUTHORIZATION, &auth_a)
                    .header(v1::PROJECT_SCOPE, scope_id)
                    .header(header::CONTENT_LENGTH, data.len().to_string())
                    .body(Body::from(data.to_vec()))
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        }

        // Client B's own machine cap cannot see Client A's objects in a scratch scope (404).
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{digest_1}"))
                .header(header::AUTHORIZATION, &auth_b)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        // Client A mints a selective object-scoped Cozy-Cap granting ONLY digest_1.
        let scoped = object_cap(&key_a, worker_id, vec![digest_1.clone()]);

        // Authorized digest succeeds (HEAD + GET).
        let resp = send(
            &mut app,
            Request::builder()
                .method("HEAD")
                .uri(format!("/v1/objects/{digest_1}"))
                .header(header::AUTHORIZATION, &scoped)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get(header::CONTENT_LENGTH).unwrap(),
            &data_1.len().to_string()
        );

        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{digest_1}"))
                .header(header::AUTHORIZATION, &scoped)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let got = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(&got[..], data_1);

        // Unauthorized digest_2 is refused with 403 Forbidden.
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{digest_2}"))
                .header(header::AUTHORIZATION, &scoped)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Scoped object cap cannot delete objects or call machine-scope endpoints.
        let resp = send(
            &mut app,
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/objects/{digest_1}"))
                .header(header::AUTHORIZATION, &scoped)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/runs")
                .header(header::AUTHORIZATION, &scoped)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // DELETE /v1/objects/{digest_1}:
        // 1) Another actor gets 404 and cannot delete Client A's object.
        let resp = send(
            &mut app,
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/objects/{digest_1}"))
                .header(header::AUTHORIZATION, &auth_b)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        // 2) Pin digest_1 in a live run -> DELETE refuses 409 Conflict.
        let obj1_ref = tensorfs::format::ObjectRef {
            sha256: hex_1.clone(),
            length: data_1.len() as u64,
        };
        let (exec, _) = crate::sealed_vault::within_scope(scope_id.to_owned(), || {
            runs.service
                .engine
                .accept_runs(
                    &actor_a_id,
                    vec![crate::journal::Accepting {
                        id: "req-pin-del-1",
                        digest: "sha256:req-pin-del-1",
                        invocation: crate::journal::Invocation::default(),
                        objects: std::slice::from_ref(&obj1_ref),
                        spec: b"{}",
                    }],
                    false,
                )
                .unwrap()
                .into_iter()
                .next()
                .unwrap()
                .unwrap()
        });
        let resp = send(
            &mut app,
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/objects/{digest_1}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        // 3) Finish run -> DELETE succeeds (204) and unlinks sealed file from disk.
        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
            assert!(runs
                .service
                .engine
                .with_journal(|j| j.claim(&exec.id, 0))
                .unwrap());
            runs.service
                .engine
                .finish(
                    &exec.id,
                    crate::journal::Outcome::Completed(crate::journal::ResultRecord {
                        value: serde_json::Value::Null,
                        artifacts: vec![],
                        asset_bindings: vec![],
                        adjustments: vec![],
                    }),
                )
                .unwrap();
        });
        let resp = send(
            &mut app,
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/objects/{digest_1}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        assert!(
            !runs
                .service
                .engine
                .sealed_vault()
                .unwrap()
                .unlocked_scope(scope_id)
                .unwrap()
                .has_sealed(&hex_1)
        );

        let resp = send(
            &mut app,
            Request::builder()
                .method("HEAD")
                .uri(format!("/v1/objects/{digest_1}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        // Zero-knowledge Cozy-Sealed: czvb1 relay round-trip between Client A and Client B.
        let client_key = project_vault::blob::BlobKey::generate().unwrap();
        let client_aad = project_vault::blob::BlobAadContext {
            domain: b"cozy-client-relay/1\0",
            scope: "proj-zk",
            generation: 1,
            blob_id: "asset-42",
        };
        let secret_plaintext = b"ZERO_KNOWLEDGE_CLIENT_SEALED_CANARY_PAYLOAD";
        let sealed_wire =
            project_vault::blob::seal_bytes(&client_key, client_aad, secret_plaintext).unwrap();
        let sealed_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(&sealed_wire));
        let sealed_digest = format!("sha256:{sealed_hex}");

        // Reject bogus non-CZVB1 payload with Cozy-Sealed: czvb1.
        let bad_payload = b"not-a-czvb1-blob-at-all-012345678901234567890123456789";
        let bad_digest = format!(
            "sha256:{}",
            tensorfs::sha256::hex(&tensorfs::sha256::digest(bad_payload))
        );
        let resp = send(
            &mut app,
            Request::builder()
                .method("PUT")
                .uri(format!("/v1/objects/{bad_digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .header(v1::SEALED, v1::SEALED_CZVB1)
                .header(header::CONTENT_LENGTH, bad_payload.len().to_string())
                .body(Body::from(bad_payload.to_vec()))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // Valid Cozy-Sealed: czvb1 PUT succeeds and is relayed verbatim to Client B via scoped cap.
        let resp = send(
            &mut app,
            Request::builder()
                .method("PUT")
                .uri(format!("/v1/objects/{sealed_digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .header(v1::SEALED, v1::SEALED_CZVB1)
                .header(header::CONTENT_LENGTH, sealed_wire.len().to_string())
                .body(Body::from(sealed_wire.clone()))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        let relay_cap = object_cap(&key_a, worker_id, vec![sealed_digest.clone()]);
        let resp = send(
            &mut app,
            Request::builder()
                .method("HEAD")
                .uri(format!("/v1/objects/{sealed_digest}"))
                .header(header::AUTHORIZATION, &relay_cap)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(v1::SEALED).unwrap(), v1::SEALED_CZVB1);

        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{sealed_digest}"))
                .header(header::AUTHORIZATION, &relay_cap)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(v1::SEALED).unwrap(), v1::SEALED_CZVB1);
        let relayed_wire = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(&relayed_wire[..], sealed_wire.as_slice());

        // Client B decrypts using the shared client key -> exact original plaintext!
        let decrypted =
            project_vault::blob::open_bytes(&client_key, client_aad, &relayed_wire).unwrap();
        assert_eq!(decrypted, secret_plaintext);
        assert!(scan_dir_contains(dir.path(), secret_plaintext).is_empty());
    }

    fn scan_dir_names(dir: &std::path::Path, substr: &str) -> Vec<std::path::PathBuf> {
        let mut hits = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(cur) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&cur) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if entry.file_name().to_string_lossy().contains(substr) {
                    hits.push(path.clone());
                }
                if path.is_dir() {
                    stack.push(path);
                }
            }
        }
        hits
    }

    fn seed_completed_run_with_output(
        runs: &Arc<Runs>,
        actor_id: &str,
        req_id: &str,
        prompt_text: &str,
        input_obj: &tensorfs::format::ObjectRef,
        output_bytes: &[u8],
    ) -> String {
        let digest_raw = tensorfs::sha256::digest(output_bytes);
        let out_hex = tensorfs::sha256::hex(&digest_raw);
        let out_obj = tensorfs::format::ObjectRef {
            sha256: out_hex.clone(),
            length: output_bytes.len() as u64,
        };
        let spec_json = serde_json::json!({
            "kind": "generate",
            "prompt": prompt_text,
        })
        .to_string();
        let req_digest = format!(
            "sha256:{}",
            tensorfs::sha256::hex(&tensorfs::sha256::digest(req_id.as_bytes()))
        );
        let (exec, _) = runs
            .service
            .engine
            .accept_runs(
                actor_id,
                vec![crate::journal::Accepting {
                    id: req_id,
                    digest: &req_digest,
                    invocation: crate::journal::Invocation {
                        package: "test/pkg".into(),
                        entrypoint: "generate".into(),
                        ..Default::default()
                    },
                    objects: std::slice::from_ref(input_obj),
                    spec: spec_json.as_bytes(),
                }],
                false,
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
            .unwrap();
        let mut cursor = std::io::Cursor::new(output_bytes);
        let native = crate::products::retain(
            &runs.service.engine,
            actor_id,
            &exec.id,
            &format!("owner:{req_id}:image:0"),
            &mut cursor,
            &out_obj,
        )
        .unwrap();
        let product = crate::stored::RunProduct {
            output: "image".into(),
            checkpoint: None,
            op: crate::stored::RunProductOp::Set as i32,
            index: 0,
            content: Some(crate::stored::Ref {
                digest: digest_raw.to_vec(),
                length: output_bytes.len() as u64,
            }),
            media_type: "image/png".into(),
            label: String::new(),
            source: Some(native),
            parts: Vec::new(),
        };
        assert!(runs
            .service
            .engine
            .with_journal(|j| j.claim(&exec.id, 0))
            .unwrap());
        runs.service
            .engine
            .append_product(&exec.id, |_| Ok(Some(crate::products::encode(&product))))
            .unwrap();
        runs.service
            .engine
            .finish(
                &exec.id,
                crate::journal::Outcome::Completed(crate::journal::ResultRecord {
                    value: serde_json::json!({}),
                    artifacts: Vec::new(),
                    asset_bindings: Vec::new(),
                    adjustments: Vec::new(),
                }),
            )
            .unwrap();
        runs.service.engine.end_observation(&exec.id);
        format!("sha256:{out_hex}")
    }

    #[tokio::test]
    async fn sealed_scratch_scope_persists_across_restart_boots_locked_and_unlocks_with_client_key() {
        let dir = tempfile::tempdir().unwrap();
        let worker_id = "worker-sealed-restart-1";
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[0x31u8; 32]).unwrap();
        let key_b = api::machine::capability::MlDsa65Keypair::from_seed(&[0x32u8; 32]).unwrap();
        let auth_a = machine_cap(&key_a, worker_id);
        let auth_b = machine_cap(&key_b, worker_id);
        let actor_a_id = crate::runs::actor_id(VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: true, owns_machine: true,
        });

        let scratch_secret = [0x88u8; 32];
        let worker_spki = [0x21u8; 32];
        let scope_id =
            project_vault::wrap::scratch_scope_id(&scratch_secret, &worker_spki).unwrap();
        let scope_key =
            project_vault::wrap::scratch_vault_key(&scratch_secret, &scope_id, &worker_spki)
                .unwrap();

        let prompt_canary = "CANARY_RESTART_PROMPT_SECRET_ASTRO_774411";
        let input_canary = b"CANARY_RESTART_INPUT_BLOB_BYTES_885522";
        let output_canary = b"\x89PNG\r\n\x1a\nCANARY_RESTART_OUTPUT_PIXELS_996633";
        let input_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(input_canary));
        let input_digest = format!("sha256:{input_hex}");
        let out_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(output_canary));

        {
            let keys = crate::api::auth::Keys::fixed(vec![
                key_a.verifying_key(),
                key_b.verifying_key(),
            ]);
            let (mut app, runs) =
                test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Ephemeral);

            // Deleted endpoints (/v1/unlock, /v1/lock, /recipients) return 404.
            for uri in ["/v1/unlock", "/v1/lock", "/v1/vault-scopes/scratch:abc/recipients"] {
                let resp = send(
                    &mut app,
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header(header::AUTHORIZATION, &auth_a)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await;
                assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{uri} must be deleted");
            }

            // Client A unlocks its SPKI-bound scratch scope and uploads input.
            let resp = send(
                &mut app,
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/vault-scopes/{scope_id}/unlock"))
                    .header(header::AUTHORIZATION, &auth_a)
                    .body(Body::from(
                        serde_json::to_vec(&v1::VaultUnlockRequest {
                            key_b64: STANDARD.encode(scope_key.as_bytes()),
                        })
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);

            let resp = send(
                &mut app,
                Request::builder()
                    .method("PUT")
                    .uri(format!("/v1/objects/{input_digest}"))
                    .header(header::AUTHORIZATION, &auth_a)
                    .header(v1::PROJECT_SCOPE, scope_id.as_str())
                    .header(header::CONTENT_LENGTH, input_canary.len().to_string())
                    .body(Body::from(input_canary.to_vec()))
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::NO_CONTENT);

            // Seed a completed run with canary prompt & canary output artifact.
            let input_obj = tensorfs::format::ObjectRef {
                sha256: input_hex.clone(),
                length: input_canary.len() as u64,
            };
            crate::sealed_vault::within_scope(scope_id.clone(), || {
                seed_completed_run_with_output(
                    &runs,
                    &actor_a_id,
                    "run-restart-1",
                    prompt_canary,
                    &input_obj,
                    output_canary,
                );
            });

            // Flush & drop (simulate engine restart / `cozy machine update`).
            runs.service.engine.flush_and_lock_sealed();
        }

        // Full disk scan on worker root: zero plaintext prompt/input/output bytes, zero raw
        // sha256 hex filenames, zero key bytes, zero plaintext SQLite/WAL/SHM files!
        let engine_dir = dir.path().join("root/var/lib/cozy/engine");
        assert!(scan_dir_contains(&engine_dir, prompt_canary.as_bytes()).is_empty());
        assert!(scan_dir_contains(&engine_dir, input_canary).is_empty());
        assert!(scan_dir_contains(&engine_dir, output_canary).is_empty());
        assert!(scan_dir_contains(&engine_dir, scope_key.as_bytes()).is_empty());
        assert!(scan_dir_names(&engine_dir, &input_hex).is_empty());
        assert!(scan_dir_names(&engine_dir, &out_hex).is_empty());
        assert!(scan_dir_names(&engine_dir, ".sqlite3").is_empty());
        assert!(scan_dir_names(&engine_dir, "-wal").is_empty());
        assert!(scan_dir_names(&engine_dir, "-shm").is_empty());

        // Boot a fresh engine on the SAME directory -> starts LOCKED with zero RAM keys!
        let keys2 = crate::api::auth::Keys::fixed(vec![
            key_a.verifying_key(),
            key_b.verifying_key(),
        ]);
        let (mut app2, _runs2) =
            test_router(dir.path(), worker_id, keys2, api::config::EncryptObjects::Ephemeral);

        // Status returns 200 with vault_scopes listing `{ scope, locked: true }`!
        let resp = send(
            &mut app2,
            Request::builder()
                .method("GET")
                .uri("/v1/status")
                .header(header::AUTHORIZATION, &auth_a)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let status_frame: v1::StatusFrame =
            serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        let scratch_status = status_frame
            .vault_scopes
            .iter()
            .find(|s| s.scope == scope_id)
            .expect("scratch scope status");
        assert!(scratch_status.locked);

        // Data endpoints return 423 Locked (vault_locked) with metadata: { "scope": scope_id }!
        let resp = send(
            &mut app2,
            Request::builder()
                .method("GET")
                .uri("/v1/runs")
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::LOCKED);
        let env: api::error::Envelope =
            serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert_eq!(env.error.code, "vault_locked");
        assert_eq!(env.error.metadata.as_ref().unwrap()["scope"], scope_id);

        // Client A re-derives K_scratch_worker_W and unlocks via POST /v1/vault-scopes/{scope}/unlock!
        let recovered =
            project_vault::wrap::scratch_vault_key(&scratch_secret, &scope_id, &worker_spki)
                .unwrap();
        let resp = send(
            &mut app2,
            Request::builder()
                .method("POST")
                .uri(format!("/v1/vault-scopes/{scope_id}/unlock"))
                .header(header::AUTHORIZATION, &auth_a)
                .body(Body::from(
                    serde_json::to_vec(&v1::VaultUnlockRequest {
                        key_b64: STANDARD.encode(recovered.as_bytes()),
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Client B (different actor) still CANNOT piggyback on Client A's unlocked scope -> 423!
        let resp = send(
            &mut app2,
            Request::builder()
                .method("GET")
                .uri("/v1/runs")
                .header(header::AUTHORIZATION, &auth_b)
                .header(v1::PROJECT_SCOPE, scope_id.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::LOCKED);

        // After unlock, Client A's prior runs, prompts, inputs, and outputs are restored verbatim!
        let resp = send(
            &mut app2,
            Request::builder()
                .method("GET")
                .uri("/v1/runs")
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let list: v1::RunList =
            serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert!(list.runs.iter().any(|r| r.id == "run-restart-1"));

        let resp = send(
            &mut app2,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{input_digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap().as_ref(),
            input_canary
        );

        let resp = send(
            &mut app2,
            Request::builder()
                .method("GET")
                .uri("/v1/runs/run-restart-1/outputs/image")
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap().as_ref(),
            output_canary
        );
    }

    #[tokio::test]
    async fn per_project_vault_firewall_blocks_other_projects_and_allows_second_client_with_project_secret() {
        let dir = tempfile::tempdir().unwrap();
        let worker_id = "worker-project-firewall-1";
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[0x41u8; 32]).unwrap();
        let key_b = api::machine::capability::MlDsa65Keypair::from_seed(&[0x42u8; 32]).unwrap();
        let auth_a = machine_cap(&key_a, worker_id);
        let auth_b = machine_cap(&key_b, worker_id);
        let actor_a_id = crate::runs::actor_id(VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: true, owns_machine: true,
        });

        let worker_spki = [0x99u8; 32];
        let secret_p1 = [0xA1u8; 32];
        let secret_p2 = [0xB2u8; 32];
        let (scope_1, key_p1) = project_vault::wrap::worker_project_root_from_raw(
            &secret_p1,
            "project-one",
            1,
        )
        .unwrap()
        .derive_scope(&worker_spki)
        .unwrap();
        let (scope_2, key_p2) = project_vault::wrap::worker_project_root_from_raw(
            &secret_p2,
            "project-two",
            1,
        )
        .unwrap()
        .derive_scope(&worker_spki)
        .unwrap();

        let p1_prompt = "CANARY_PROJECT_1_PROMPT_ALPHA_1001";
        let p1_input = b"CANARY_PROJECT_1_INPUT_BYTES_1002";
        let p1_output = b"\x89PNG\r\n\x1a\nCANARY_PROJECT_1_OUTPUT_1003";
        let p1_in_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(p1_input));
        let p1_in_digest = format!("sha256:{p1_in_hex}");

        let p2_prompt = "CANARY_PROJECT_2_TOP_SECRET_PROMPT_2001";
        let p2_input = b"CANARY_PROJECT_2_TOP_SECRET_INPUT_2002";
        let p2_output = b"\x89PNG\r\n\x1a\nCANARY_PROJECT_2_TOP_SECRET_OUTPUT_2003";
        let p2_in_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(p2_input));
        let p2_in_digest = format!("sha256:{p2_in_hex}");
        let p2_out_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(p2_output));

        let keys = crate::api::auth::Keys::fixed(vec![
            key_a.verifying_key(),
            key_b.verifying_key(),
        ]);
        let (mut app, runs) =
            test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Ephemeral);
        let _connected = follow(&mut app, &auth_a).await;

        // Client A unlocks Project 1 and Project 2 on Machine B.
        for (scope, key) in [(&scope_1, &key_p1), (&scope_2, &key_p2)] {
            let resp = send(
                &mut app,
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/vault-scopes/{scope}/unlock"))
                    .header(header::AUTHORIZATION, &auth_a)
                    .body(Body::from(
                        serde_json::to_vec(&v1::VaultUnlockRequest {
                            key_b64: STANDARD.encode(key.as_bytes()),
                        })
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
        }

        // Upload inputs & seed completed runs inside Project 1 and Project 2.
        for (scope, digest, input_bytes, input_hex, run_id, prompt, output_bytes) in [
            (&scope_1, &p1_in_digest, p1_input.as_slice(), &p1_in_hex, "run-proj-1", p1_prompt, p1_output.as_slice()),
            (&scope_2, &p2_in_digest, p2_input.as_slice(), &p2_in_hex, "run-proj-2", p2_prompt, p2_output.as_slice()),
        ] {
            let resp = send(
                &mut app,
                Request::builder()
                    .method("PUT")
                    .uri(format!("/v1/objects/{digest}"))
                    .header(header::AUTHORIZATION, &auth_a)
                    .header(v1::PROJECT_SCOPE, scope.as_str())
                    .header(header::CONTENT_LENGTH, input_bytes.len().to_string())
                    .body(Body::from(input_bytes.to_vec()))
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::NO_CONTENT);

            let input_obj = tensorfs::format::ObjectRef {
                sha256: input_hex.clone(),
                length: input_bytes.len() as u64,
            };
            crate::sealed_vault::within_scope(scope.clone(), || {
                seed_completed_run_with_output(
                    &runs,
                    &actor_a_id,
                    run_id,
                    prompt,
                    &input_obj,
                    output_bytes,
                );
            });
        }

        // Cross-project isolation while BOTH are unlocked: Project 1 cannot see Project 2's object/run!
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{p2_in_digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_1.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        // Even while Client A has Project 2 unlocked, Client B (before proving ProjectSecret_2)
        // is BLOCKED with 423 vault_locked!
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/runs")
                .header(header::AUTHORIZATION, &auth_b)
                .header(v1::PROJECT_SCOPE, scope_2.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::LOCKED);

        // Nor does it get anything of it by any other route, each as it stands in `routes`, with the project named and without. These answer
        // it, as they say nothing of a project, and a rental has no `PROJECT_GONE`; one that isn't here has to refuse.
        use v1::path::*;
        let of_the_machine = [STATUS, PACKAGES, KEEPALIVE, EVICT, SCHEDULER_REPLAY, LOG, UPCOMING, PREPARE, GPUS, PAIR_OFFER, PAIR_LEAVE, HEALTH, VAULT_SCOPE_LOCK,
            PROJECT_GONE, PROJECT_GONE_AT];
        let mut got = vec![];
        let between = |text: &'static str, from: &str, to: &str| text.split_once(from).unwrap().1.split_once(to).unwrap().0;
        let (served, paths) = (between(include_str!("http.rs"), "fn routes() ->", "fallback("), include_str!("../../../api/src/machine.rs"));
        for route in served.split(concat!(".route", "(path::")).skip(1) {
            let path = between(paths, &format!("pub const {}: &str = \"", route.split(',').next().unwrap()), "\"");
            let uri = path.replace("{id}", "run-proj-2").replace("{output}", "image").replace("{digest}", &p2_in_digest)
                .replace("{scope}", &scope_2).replace("{name}", "engine").replace("{project_id}", "another-project");
            let methods: Vec<_> = ["get", "head", "post", "put", "delete"].into_iter().filter(|method| route.contains(&format!("{method}("))).collect();
            assert!(!methods.is_empty(), "{path}");
            for method in methods {
                for named in [true, false] {
                    let mut request = Request::builder().method(method.to_uppercase().as_str()).uri(&uri)
                        .header(header::AUTHORIZATION, &auth_b).header(header::ACCEPT, "application/json");
                    if named { request = request.header(v1::PROJECT_SCOPE, scope_2.as_str()); }
                    let resp = send(&mut app, request.body(Body::from("{}")).unwrap()).await;
                    if !of_the_machine.contains(&path) && resp.status().is_success() { got.push(format!("{method} {uri}, named: {named}: {}", resp.status())); }
                    // Some go on for as long as they're read.
                    let (mut said, mut body) = (vec![], resp.into_body().into_data_stream());
                    while said.len() < 16 << 20 {
                        let next = futures_util::StreamExt::next(&mut body);
                        let Ok(Some(Ok(part))) = tokio::time::timeout(std::time::Duration::from_millis(500), next).await else { break };
                        said.extend_from_slice(&part);
                    }
                    for secret in [p2_prompt.as_bytes(), p2_input, p2_output] {
                        if said.windows(secret.len()).any(|at| at == secret) { got.push(format!("{method} {uri}, named: {named}: what's in it")); }
                    }
                }
            }
        }

        assert!(got.is_empty(), "{got:#?}");

        // Lock Project 2 -> key zeroized from RAM!
        let resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri(format!("/v1/vault-scopes/{scope_2}/lock"))
                .header(header::AUTHORIZATION, &auth_a)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        // (a) Client A with Project 1 unlocked CANNOT read Project 2 -> 423 vault_locked!
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{p2_in_digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_2.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::LOCKED);
        let env: api::error::Envelope =
            serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert_eq!(env.error.code, "vault_locked");
        assert_eq!(env.error.metadata.as_ref().unwrap()["scope"], scope_2);

        // Status reports Project 2 as locked.
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/status")
                .header(header::AUTHORIZATION, &auth_a)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let frame: v1::StatusFrame =
            serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        let p2_status = frame
            .vault_scopes
            .iter()
            .find(|s| s.scope == scope_2)
            .expect("scope_2 status");
        assert!(p2_status.locked);

        // Trying Project 1's key on Project 2 -> 403 Forbidden (vault_key_invalid)!
        let resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri(format!("/v1/vault-scopes/{scope_2}/unlock"))
                .header(header::AUTHORIZATION, &auth_a)
                .body(Body::from(
                    serde_json::to_vec(&v1::VaultUnlockRequest {
                        key_b64: STANDARD.encode(key_p1.as_bytes()),
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // (b) Disk scan of Machine B finds ZERO plaintext prompt/input/output bytes or raw hashes for Project 2!
        let engine_dir = dir.path().join("root/var/lib/cozy/engine");
        assert!(scan_dir_contains(&engine_dir, p2_prompt.as_bytes()).is_empty());
        assert!(scan_dir_contains(&engine_dir, p2_input).is_empty());
        assert!(scan_dir_contains(&engine_dir, p2_output).is_empty());
        assert!(scan_dir_names(&engine_dir, &p2_in_hex).is_empty());
        assert!(scan_dir_names(&engine_dir, &p2_out_hex).is_empty());

        // (c) Project 1 continues working normally while Project 2 is locked!
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/runs/run-proj-1/outputs/image")
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_1.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap().as_ref(),
            p1_output
        );

        // (d) Client B (a completely different ML-DSA-65 device key!) holding Project 2's
        // ProjectSecret derives `(scope_2, key_p2)`, unlocks Project 2, and reads back Project 2's
        // exact runs, inputs, and outputs!
        let key_p2_from_client_b = project_vault::wrap::worker_project_root_from_raw(
            &secret_p2,
            "project-two",
            1,
        )
        .unwrap()
        .vault_key(&scope_2, &worker_spki)
        .unwrap();
        let _connected_too = follow(&mut app, &auth_b).await;
        let resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri(format!("/v1/vault-scopes/{scope_2}/unlock"))
                .header(header::AUTHORIZATION, &auth_b)
                .body(Body::from(
                    serde_json::to_vec(&v1::VaultUnlockRequest {
                        key_b64: STANDARD.encode(key_p2_from_client_b.as_bytes()),
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/runs")
                .header(header::AUTHORIZATION, &auth_b)
                .header(v1::PROJECT_SCOPE, scope_2.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let list: v1::RunList =
            serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert!(list.runs.iter().any(|r| r.id == "run-proj-2"));
        assert!(!list.runs.iter().any(|r| r.id == "run-proj-1"));

        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{p2_in_digest}"))
                .header(header::AUTHORIZATION, &auth_b)
                .header(v1::PROJECT_SCOPE, scope_2.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap().as_ref(),
            p2_input
        );

        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/runs/run-proj-2/outputs/image")
                .header(header::AUTHORIZATION, &auth_b)
                .header(v1::PROJECT_SCOPE, scope_2.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap().as_ref(),
            p2_output
        );
    }

    #[tokio::test]
    async fn saved_outputs_endpoint_protects_unsaved_outputs_under_disk_pressure_and_retains_without_ttl() {
        let dir = tempfile::tempdir().unwrap();
        let worker_id = "worker-saved-marks-1";
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[0x51u8; 32]).unwrap();
        let auth_a = machine_cap(&key_a, worker_id);
        let actor_a_id = crate::runs::actor_id(VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: true, owns_machine: true,
        });
        let keys = crate::api::auth::Keys::fixed(vec![key_a.verifying_key()]);
        let (mut app, runs) =
            test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Ephemeral);
        let scope_id = "scratch:33333333333333333333333333333333";
        let resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri(format!("/v1/vault-scopes/{scope_id}/unlock"))
                .header(header::AUTHORIZATION, &auth_a)
                .body(Body::from(
                    serde_json::to_vec(&v1::VaultUnlockRequest {
                        key_b64: STANDARD.encode([0x71u8; 32]),
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Upload an input object.
        let input_bytes = b"INPUT_OBJECT_KEPT_UNTIL_DISK_PRESSURE";
        let input_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(input_bytes));
        let input_digest = format!("sha256:{input_hex}");
        let resp = send(
            &mut app,
            Request::builder()
                .method("PUT")
                .uri(format!("/v1/objects/{input_digest}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .header(header::CONTENT_LENGTH, input_bytes.len().to_string())
                .body(Body::from(input_bytes.to_vec()))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        let input_obj = tensorfs::format::ObjectRef {
            sha256: input_hex.clone(),
            length: input_bytes.len() as u64,
        };
        let out_a = b"\x89PNG\r\n\x1a\nUNSAVED_OUTPUT_MUST_NEVER_BE_EVICTED";
        let out_b = b"\x89PNG\r\n\x1a\nSAVED_OUTPUT_MAY_BE_EVICTED_UNDER_PRESSURE";
        let (digest_a, digest_b) = crate::sealed_vault::within_scope(scope_id.to_owned(), || {
            let da = seed_completed_run_with_output(
                &runs,
                &actor_a_id,
                "run-unsaved-a",
                "prompt-a",
                &input_obj,
                out_a,
            );
            let db = seed_completed_run_with_output(
                &runs,
                &actor_a_id,
                "run-saved-b",
                "prompt-b",
                &input_obj,
                out_b,
            );
            (da, db)
        });

        // No ZERO_TRACE_TTL and no immediate input unlink: sweep leaves input + both outputs intact!
        let _ = runs.objects.sweep();
        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
            assert!(runs.objects.stat(&actor_a_id, &input_digest).unwrap().is_some());
            assert!(runs.objects.stat(&actor_a_id, &digest_a).unwrap().is_some());
            assert!(runs.objects.stat(&actor_a_id, &digest_b).unwrap().is_some());
        });

        // Mark ONLY output B as durably saved via POST /v1/outputs/saved.
        let resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri("/v1/outputs/saved")
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::from(
                    serde_json::to_vec(&v1::SavedOutputsRequest {
                        outputs: vec![v1::SavedOutputMark {
                            digest: digest_b.clone(),
                            run_id: "run-saved-b".into(),
                            output: "image".into(),
                        }],
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let saved_resp: v1::SavedOutputsResponse =
            serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert_eq!(saved_resp.marked, 1);

        // Simulate extreme disk pressure -> uploaded input and saved output B ARE evicted,
        // while UNSAVED output A is NEVER evicted and remains readable via HTTP!
        let (evicted, freed) = runs.objects.make_room_for(u64::MAX).unwrap();
        assert!(evicted > 0 && freed > 0);
        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
            assert!(
                runs.objects.stat(&actor_a_id, &input_digest).unwrap().is_none(),
                "uploaded input may be evicted under disk pressure"
            );
            assert!(
                runs.objects.stat(&actor_a_id, &digest_b).unwrap().is_none(),
                "saved output B may be evicted under disk pressure"
            );
            assert!(
                runs.objects.stat(&actor_a_id, &digest_a).unwrap().is_some(),
                "UNSAVED output A must NEVER be evicted under disk pressure"
            );
        });
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/runs/run-unsaved-a/outputs/image")
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, scope_id)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap().as_ref(),
            out_a
        );
    }

    #[tokio::test]
    async fn mldsa65_pair_claim_and_cozy_cap_authenticates_status_and_objects() {
        use api::machine::{
            capability::{mint, Grant, MlDsa65Keypair, MACHINE, ML_DSA_65_ALG, SCHEME},
            pair::{encode_public_key, sign_claim},
            PairClaimRequest, PairOfferRequest, PairOfferResponse, PairingToken, PeerTier,
        };
        use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};

        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        std::fs::create_dir_all(home.keys()).unwrap();

        // Owner holds a FIPS 204 ML-DSA-65 key in `keys/owner.pem`.
        let owner_key = MlDsa65Keypair::from_seed(&[0x71u8; 32]).unwrap();
        let owner_pem = owner_key.to_pkcs8_pem().unwrap();
        std::fs::write(home.keys().join("owner.pem"), owner_pem.as_bytes()).unwrap();

        let home_source = home.clone();
        let home_stamp = home.clone();
        let home_owner = home.clone();
        let keys = crate::api::auth::Keys::read(
            vec![],
            move || crate::machine::grant::home_keys_with_tiers(&home_source),
            move || {
                let at = |path: std::path::PathBuf| {
                    std::fs::metadata(path)
                        .map(|meta| (meta.len(), meta.modified().ok()))
                        .unwrap_or((0, None))
                };
                [
                    at(home_stamp.keys().join("owner.pem")),
                    at(crate::machine::grant::peers_file(&home_stamp)),
                ]
            },
        )
        .unwrap()
        .with_home_owner(move || {
            let pem = std::fs::read_to_string(home_owner.keys().join("owner.pem")).ok()?;
            Some(MlDsa65Keypair::from_pkcs8_pem(&pem).ok()?.verifying_key())
        });

        let cert_der = b"test-pq-http-leaf-cert".to_vec();
        let fp = api::ids::Digest::of(&cert_der);
        let fp_str = fp.to_string();
        let root = dir.path().join("root");
        let engine = root.join("var/lib/cozy/engine");
        let generations = engine.join("generations");
        let store_dir = dir.path().join("store");
        let logs = dir.path().join("logs");
        let store_logs = store_dir.join("logs");
        std::fs::create_dir_all(&engine).unwrap();
        std::fs::create_dir_all(&generations).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::create_dir_all(&store_logs).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let origin = crate::origin::Machine::new(store.clone(), None).unwrap();
        let service = crate::service::Service::open_with_options(
            &engine,
            &generations,
            1,
            store,
            false,
            api::config::EncryptObjects::Off,
            false,
            crate::sealed_vault::no_swap,
            false,
        )
        .unwrap();
        let objects = Arc::new(crate::objects::Objects::new(service.engine.clone()));
        let paths = crate::machine::update::Paths::new(&engine, &root);
        let publisher = crate::published::Publisher::new(origin.clone());
        let lifecycle =
            crate::machine::lifecycle::Lifecycle::open(dir.path().join("idle.json"), false, true, 900_000, false)
                .unwrap();
        let updates = crate::machine::update::Updates::open(
            paths.clone(),
            service.engine.clone(),
            Some(lifecycle.clone()),
            Some(origin),
        )
        .unwrap();

        let authority = crate::api::auth::Authority {
            worker_id: fp_str.clone(),
            fingerprint: fp_str.clone(),
            rental: false,
            boot_id: "boot-pq-http-1".into(),
            keys,
        };
        let identity = Arc::new(crate::api::MachineIdentity {
            authority,
            cert_pem: String::new(),
            key_pem: String::new(),
            cert_der,
            readiness: crate::machine::receipt::Readiness::open(None, false, false).unwrap(),
            started_at_ms: 1,
            lifecycle,
            hubs: Vec::new(),
            updates,
            webrtc: None,
            player: crate::machine::player::Reach::default(),
            webrtc_bound: None,
            webrtc_cert: std::sync::OnceLock::new(),
            store: store_dir,
            store_logs,
            logs,
            gpus: Vec::new(),
            gpu_problems: Vec::new(),
            gpu_memory_limit: None,
            gpu_samples: None,
            mode: "shared",
            stuck: crate::machine::stuck::Before::watch(Vec::new(), paths, false),
            broken: None,
            reach_addresses: Arc::new(std::sync::RwLock::new(vec!["192.168.1.99:8443".into()])),
            home: home.clone(),
            pairing: Arc::new(crate::machine::pair::PairingStore::new()),
            vault_store: None,
            remote_pair_listener: None,
        });
        let runs = Arc::new(Runs {
            service,
            objects,
            publisher,
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
            wasm_memo: Default::default(),
            need_fetches: Default::default(),
        });
        let mut app = router(identity, runs);

        let now = unix_now();
        let owner_auth = format!(
            "{SCHEME}{}",
            mint(
                &owner_key,
                Grant {
                    machine: fp_str.clone(),
                    action: MACHINE.into(),
                    expires: now + 300,
                    ..Default::default()
                },
            )
        );

        // 1) Owner creates a pairing offer via POST /v1/pair/offer (ML-DSA-65 owner cap).
        let offer_resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri("/v1/pair/offer")
                .header(header::AUTHORIZATION, &owner_auth)
                .body(Body::from(
                    serde_json::to_vec(&PairOfferRequest {
                        tier: PeerTier::Compute,
                        ttl_secs: Some(300),
                        machine_name: Some("pq-host".into()),
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(offer_resp.status(), StatusCode::OK);
        let offer: PairOfferResponse = serde_json::from_slice(
            &axum::body::to_bytes(offer_resp.into_body(), 1 << 20).await.unwrap(),
        )
        .unwrap();
        let parsed_token = PairingToken::decode(&offer.token).unwrap();
        let secret_bytes = parsed_token.secret_bytes().unwrap();

        // 2) Joining peer with FIPS 204 ML-DSA-65 keypair redeems POST /v1/pair/claim.
        let pq_kp = MlDsa65Keypair::from_seed(&[0x72u8; 32]).unwrap();
        let pq_pub = encode_public_key(&pq_kp.verifying_key());
        let claim_sig = sign_claim(&pq_kp, &fp_str, &fp, &secret_bytes);
        let claim_resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri("/v1/pair/claim")
                .body(Body::from(
                    serde_json::to_vec(&PairClaimRequest {
                        secret: parsed_token.secret,
                        public_key: pq_pub.clone(),
                        device_name: "pq-client".into(),
                        signature: claim_sig,
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(claim_resp.status(), StatusCode::OK);

        // Verify persisted `peers.json` carries `alg: "ml-dsa-65"`.
        let persisted = crate::machine::grant::peer_entries(&home).unwrap();
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].alg.as_deref(), Some(ML_DSA_65_ALG));
        assert_eq!(persisted[0].public_key, pq_pub);

        // 3) ML-DSA-65 Cozy-Cap authenticates GET /v1/status -> 200 OK.
        let pq_token = mint(
            &pq_kp,
            Grant {
                machine: fp_str.clone(),
                action: MACHINE.into(),
                expires: now + 300,
                ..Default::default()
            },
        );
        let pq_auth = format!("{SCHEME}{pq_token}");
        let status_resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/status")
                .header(header::AUTHORIZATION, &pq_auth)
                .header(header::ACCEPT, "application/json")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status_resp.status(), StatusCode::OK);

        // 4) ML-DSA-65 Cozy-Cap authenticates PUT & GET /v1/objects/{digest}.
        let payload = b"post-quantum-mldsa65-object-bytes";
        let digest = api::ids::Digest::of(payload).to_string();
        let put_resp = send(
            &mut app,
            Request::builder()
                .method("PUT")
                .uri(format!("/v1/objects/{digest}"))
                .header(header::AUTHORIZATION, &pq_auth)
                .header(
                    header::CONTENT_RANGE,
                    format!("bytes 0-{}/{}", payload.len() - 1, payload.len()),
                )
                .body(Body::from(payload.to_vec()))
                .unwrap(),
        )
        .await;
        assert_eq!(put_resp.status(), StatusCode::NO_CONTENT);

        let get_resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri(format!("/v1/objects/{digest}"))
                .header(header::AUTHORIZATION, &pq_auth)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(get_resp.status(), StatusCode::OK);
        assert_eq!(
            axum::body::to_bytes(get_resp.into_body(), 1 << 20).await.unwrap().as_ref(),
            payload
        );

        // 5) Tampered ML-DSA-65 signature -> 401 Unauthorized.
        let (p_b64, s_b64) = pq_token.split_once('.').unwrap();
        let mut bad_sig = URL_SAFE_NO_PAD.decode(s_b64).unwrap();
        bad_sig[0] ^= 0xFF;
        let tampered_auth = format!("{SCHEME}{p_b64}.{}", URL_SAFE_NO_PAD.encode(bad_sig));
        let tampered_resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/status")
                .header(header::AUTHORIZATION, &tampered_auth)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(tampered_resp.status(), StatusCode::UNAUTHORIZED);

        // 6) Unregistered ML-DSA-65 key -> 401 Unauthorized.
        let wrong_kp = MlDsa65Keypair::from_seed(&[0x73u8; 32]).unwrap();
        let wrong_auth = format!(
            "{SCHEME}{}",
            mint(
                &wrong_kp,
                Grant {
                    machine: fp_str.clone(),
                    action: MACHINE.into(),
                    expires: now + 300,
                    ..Default::default()
                },
            )
        );
        let wrong_resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/status")
                .header(header::AUTHORIZATION, &wrong_auth)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(wrong_resp.status(), StatusCode::UNAUTHORIZED);

        // 7) Owner ML-DSA-65 cap continues to authenticate alongside the paired peer -> 200 OK.
        let ed_resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/status")
                .header(header::AUTHORIZATION, &owner_auth)
                .header(header::ACCEPT, "application/json")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(ed_resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn the_clean_up_keeps_each_clients_outputs_until_saved_but_no_internal_runs() {
        let dir = tempfile::tempdir().unwrap();
        let worker_id = "worker-unsaved-list-1";
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[0x61u8; 32]).unwrap();
        let key_b = api::machine::capability::MlDsa65Keypair::from_seed(&[0x62u8; 32]).unwrap();
        let auth_a = machine_cap(&key_a, worker_id);
        let auth_b = machine_cap(&key_b, worker_id);
        let actor_a_id = crate::runs::actor_id(VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: true, owns_machine: true,
        });
        let keys = crate::api::auth::Keys::fixed(vec![key_a.verifying_key(), key_b.verifying_key()]);
        let (mut app, runs) =
            test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Ephemeral);

        // Both clients unlock a shared SPKI-bound scope (cl-1387 uniform vault model).
        let scratch_secret = [0x91u8; 32];
        let worker_spki = [0x42u8; 32];
        let scope_id =
            project_vault::wrap::scratch_scope_id(&scratch_secret, &worker_spki).unwrap();
        let scope_key =
            project_vault::wrap::scratch_vault_key(&scratch_secret, &scope_id, &worker_spki)
                .unwrap();
        for auth in [&auth_a, &auth_b] {
            let resp = send(
                &mut app,
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/vault-scopes/{scope_id}/unlock"))
                    .header(header::AUTHORIZATION, auth)
                    .body(Body::from(
                        serde_json::to_vec(&v1::VaultUnlockRequest {
                            key_b64: STANDARD.encode(scope_key.as_bytes()),
                        })
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
        }

        let input_bytes = b"INPUT_FOR_UNSAVED_LIST_TEST";
        let input_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(input_bytes));
        let input_obj = tensorfs::format::ObjectRef {
            sha256: input_hex.clone(),
            length: input_bytes.len() as u64,
        };
        let resp = send(
            &mut app,
            Request::builder()
                .method("PUT")
                .uri(format!("/v1/objects/sha256:{input_hex}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, &scope_id)
                .header(header::CONTENT_LENGTH, input_bytes.len().to_string())
                .body(Body::from(input_bytes.to_vec()))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        drop(resp);

        // Seed a normal user output owned by client A inside the unlocked scope.
        let out_a = b"USER_VIDEO_OUTPUT_FROM_CLIENT_A";
        let digest_a = crate::sealed_vault::within_scope(scope_id.clone(), || {
            seed_completed_run_with_output(
                &runs,
                &actor_a_id,
                "run-client-a-video",
                "prompt-video",
                &input_obj,
                out_a,
            )
        });

        // Also seed canonical ephemeral VLM & prompt-enhancer executions (`_/qwen4/ask`,
        // `_/qwen3/caption`, `_/qwen3.5/ask`, and `_/prompt-enhancer/enhance`) with published
        // outputs: none of them is kept (`cl-1496`).
        crate::sealed_vault::within_scope(scope_id.clone(), || {
            for (run_id, digest_suffix, pkg, ep) in [
                ("run-vlm-rewrite-1", "99", "_/qwen4", "ask"),
                ("run-vlm-caption-1", "98", "_/qwen3", "caption"),
                ("run-vlm-official-1", "97", "_/qwen3.5", "ask"),
                ("run-prompt-enhancer-1", "96", "_/prompt-enhancer", "enhance"),
            ] {
                let vlm_bytes = format!("ephemeral-vlm-output-{run_id}").into_bytes();
                let vlm_raw = tensorfs::sha256::digest(&vlm_bytes);
                let vlm_hex = tensorfs::sha256::hex(&vlm_raw);
                let vlm_obj = tensorfs::format::ObjectRef {
                    sha256: vlm_hex.clone(),
                    length: vlm_bytes.len() as u64,
                };
                let req_digest = format!(
                    "sha256:00000000000000000000000000000000000000000000000000000000000000{digest_suffix}"
                );
                let (vlm_exec, _) = runs
                    .service
                    .engine
                    .accept_runs(
                        &actor_a_id,
                        vec![crate::journal::Accepting {
                            id: run_id,
                            digest: &req_digest,
                            invocation: crate::journal::Invocation {
                                package: pkg.into(),
                                entrypoint: ep.into(),
                                ..Default::default()
                            },
                            objects: std::slice::from_ref(&input_obj),
                            spec: br#"{"prompt":"rewrite"}"#,
                        }],
                        false,
                    )
                    .unwrap()
                    .into_iter()
                    .next()
                    .unwrap()
                    .unwrap();
                let vlm_native = crate::products::retain(
                    &runs.service.engine,
                    &actor_a_id,
                    &vlm_exec.id,
                    &format!("owner:{run_id}:text:0"),
                    &mut std::io::Cursor::new(&vlm_bytes),
                    &vlm_obj,
                )
                .unwrap();
                let vlm_product = crate::stored::RunProduct {
                    output: "text".into(),
                    checkpoint: None,
                    op: crate::stored::RunProductOp::Set as i32,
                    index: 0,
                    content: Some(crate::stored::Ref {
                        digest: vlm_raw.to_vec(),
                        length: vlm_bytes.len() as u64,
                    }),
                    media_type: "text/plain".into(),
                    label: String::new(),
                    source: Some(vlm_native),
                    parts: Vec::new(),
                };
                assert!(runs
                    .service
                    .engine
                    .with_journal(|j| j.claim(&vlm_exec.id, 0))
                    .unwrap());
                runs.service
                    .engine
                    .append_product(&vlm_exec.id, |_| Ok(Some(crate::products::encode(&vlm_product))))
                    .unwrap();
                runs.service
                    .engine
                    .finish(
                        &vlm_exec.id,
                        crate::journal::Outcome::Completed(crate::journal::ResultRecord {
                            value: serde_json::json!({"texts": ["enhanced prompt"]}),
                            artifacts: Vec::new(),
                            asset_bindings: Vec::new(),
                            adjustments: Vec::new(),
                        }),
                    )
                    .unwrap();
                runs.service.engine.end_observation(&vlm_exec.id);
            }
        });

        let unsaved = || {
            crate::sealed_vault::within_scope(scope_id.clone(), || runs.service.engine.read_journal(|j| j.unsaved_output_digests())).unwrap()
        };
        assert_eq!(unsaved().into_iter().map(|hex| format!("sha256:{hex}")).collect::<Vec<_>>(), [digest_a.clone()]);

        // Client A marks its output saved via `POST /v1/outputs/saved`.
        let resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri("/v1/outputs/saved")
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, &scope_id)
                .body(Body::from(
                    serde_json::to_vec(&v1::SavedOutputsRequest {
                        outputs: vec![v1::SavedOutputMark {
                            digest: digest_a,
                            run_id: "run-client-a-video".into(),
                            output: "image".into(),
                        }],
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        drop(resp);

        assert!(unsaved().is_empty());
    }

    /// Regression for `cl-1430`:
    /// 1. `cozy_runtime::slowed::ran` called from an unscoped background thread (like NVML's
    ///    `Peak::watch` thread) on a sealed-vault worker must resolve the already-unlocked scope
    ///    owning `child_id` and record `gpu_throttled` on the run's root execution.
    /// 2. `origin::watched` must propagate `sealed_vault::current_scope()` into its 250 ms
    ///    reporter thread so `engine.observe_waits` succeeds instead of failing with
    ///    `supply Cozy-Project-Scope`.
    #[tokio::test]
    async fn sealed_vault_slowed_warnings_and_origin_watched_inherit_scope() {
        let dir = tempfile::tempdir().unwrap();
        let worker_id = "worker-cl1430-1";
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[0x71u8; 32]).unwrap();
        let auth_a = machine_cap(&key_a, worker_id);
        let actor_a_id = crate::runs::actor_id(VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: true, owns_machine: true,
        });
        let keys = crate::api::auth::Keys::fixed(vec![key_a.verifying_key()]);
        let (mut app, runs) =
            test_router(dir.path(), worker_id, keys, api::config::EncryptObjects::Ephemeral);

        let scratch_secret = [0x92u8; 32];
        let worker_spki = [0x43u8; 32];
        let scope_id =
            project_vault::wrap::scratch_scope_id(&scratch_secret, &worker_spki).unwrap();
        let scope_key =
            project_vault::wrap::scratch_vault_key(&scratch_secret, &scope_id, &worker_spki)
                .unwrap();
        let resp = send(
            &mut app,
            Request::builder()
                .method("POST")
                .uri(format!("/v1/vault-scopes/{scope_id}/unlock"))
                .header(header::AUTHORIZATION, &auth_a)
                .body(Body::from(
                    serde_json::to_vec(&v1::VaultUnlockRequest {
                        key_b64: STANDARD.encode(scope_key.as_bytes()),
                    })
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        let input_bytes = b"INPUT_FOR_CL1430_TEST";
        let input_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(input_bytes));
        let input_obj = tensorfs::format::ObjectRef {
            sha256: input_hex.clone(),
            length: input_bytes.len() as u64,
        };
        let resp = send(
            &mut app,
            Request::builder()
                .method("PUT")
                .uri(format!("/v1/objects/sha256:{input_hex}"))
                .header(header::AUTHORIZATION, &auth_a)
                .header(v1::PROJECT_SCOPE, &scope_id)
                .header(header::CONTENT_LENGTH, input_bytes.len().to_string())
                .body(Body::from(input_bytes.to_vec()))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        // Seed a root execution and an internal child execution in the unlocked sealed vault scope.
        let (root_id, child_id) = crate::sealed_vault::within_scope(scope_id.clone(), || {
            let root_req_digest =
                "sha256:1111111111111111111111111111111111111111111111111111111111111111";
            let (root_exec, _) = runs
                .service
                .engine
                .accept_runs(
                    &actor_a_id,
                    vec![crate::journal::Accepting {
                        id: "root-cl1430",
                        digest: root_req_digest,
                        invocation: crate::journal::Invocation {
                            package: "_/minimax-h3".into(),
                            entrypoint: "shot".into(),
                            ..Default::default()
                        },
                        objects: std::slice::from_ref(&input_obj),
                        spec: br#"{"prompt":"shot"}"#,
                    }],
                    false,
                )
                .unwrap()
                .into_iter()
                .next()
                .unwrap()
                .unwrap();
            assert!(runs
                .service
                .engine
                .with_journal(|j| j.claim(&root_exec.id, 0))
                .unwrap());

            let child_req_digest =
                "sha256:2222222222222222222222222222222222222222222222222222222222222222";
            let (child_exec, _) = runs
                .service
                .engine
                .accept_runs(
                    &actor_a_id,
                    vec![crate::journal::Accepting {
                        id: "child-cl1430",
                        digest: child_req_digest,
                        invocation: crate::journal::Invocation {
                            package: "_/minimax-h3".into(),
                            entrypoint: "fl2va_segment".into(),
                            parent: root_exec.id.clone(),
                            ..Default::default()
                        },
                        objects: std::slice::from_ref(&input_obj),
                        spec: br#"{"segment":0}"#,
                    }],
                    false,
                )
                .unwrap()
                .into_iter()
                .next()
                .unwrap()
                .unwrap();
            assert!(runs
                .service
                .engine
                .with_journal(|j| j.claim(&child_exec.id, 0))
                .unwrap());

            (root_exec.id, child_exec.id)
        });

        // 1. `slowed::ran` on a thread of its own, in the run's scope as the GPU monitor's calls are,
        //    records `gpu_throttled` on the root run's log.
        let engine_for_bg = runs.service.engine.clone();
        let child_for_bg = child_id.clone();
        let scope_for_bg = scope_id.clone();
        std::thread::spawn(move || {
            let used = platform::gpu::Used {
                gpu: 1,
                before_bytes: 0,
                peak_bytes: 0,
                sm_mhz_limit: 1755,
                sm_mhz_mean: 1341,
                sm_mhz_low: 1200,
                throttles: vec!["thermal"],
                throttled_share: 0.75,
                heat_share: 0.75,
                capped_share: 0.0,
                busy_ms: platform::gpu::LOADED_MS + 5_000,
                temperature_max_c: 88,
                power_max_w: 300,
                power_limit_w: 350,
                power_default_w: 350,
            };
            crate::sealed_vault::within_scope(scope_for_bg, || crate::slowed::ran(&engine_for_bg, &child_for_bg, &[used], true, false));
        })
        .join()
        .unwrap();

        let root_logs = crate::sealed_vault::within_scope(scope_id.clone(), || {
            runs.service.engine.logs(&root_id).unwrap()
        });
        assert!(
            root_logs.iter().any(|entry| {
                serde_json::from_slice::<serde_json::Value>(&entry.product)
                    .ok()
                    .is_some_and(|v| v["code"] == "gpu_throttled")
            }),
            "gpu_throttled coded warning must be recorded on the root run"
        );

        // 2. `origin::watched` must propagate `sealed_vault::current_scope()` into its reporter
        //    thread so `engine.observe_waits` succeeds instead of failing with missing scope.
        let engine_for_watch = runs.service.engine.clone();
        let root_for_watch = root_id.clone();
        let expected_scope = scope_id.clone();
        crate::sealed_vault::within_scope(scope_id, || {
            let progress = tensorfs::fetch::Progress::default();
            let observed = std::sync::atomic::AtomicBool::new(false);
            crate::origin::watched(
                &progress,
                &|_, _| {
                    assert_eq!(
                        crate::sealed_vault::current_scope().as_deref(),
                        Some(expected_scope.as_str()),
                        "origin::watched reporter thread must inherit active vault scope"
                    );
                    engine_for_watch
                        .observe_waits(&root_for_watch, None)
                        .expect("observe_waits must succeed inside origin::watched reporter");
                    observed.store(true, std::sync::atomic::Ordering::Release);
                },
                || {},
            );
            assert!(observed.load(std::sync::atomic::Ordering::Acquire));
        });
    }

    #[tokio::test]
    async fn scheduler_replay_is_owner_only_and_returns_valid_report() {
        let dir = tempfile::tempdir().unwrap();
        let owner = api::machine::capability::MlDsa65Keypair::from_seed(&[0x51u8; 32]).unwrap();
        let peer = api::machine::capability::MlDsa65Keypair::from_seed(&[0x52u8; 32]).unwrap();
        let peer_vk = peer.verifying_key();
        let keys = crate::api::auth::Keys::read(
            vec![owner.verifying_key()],
            move || Ok(crate::api::auth::HomeKeys { keys: vec![peer_vk.clone()], tiers: Default::default() }),
            || [(0, None), (0, None)],
        ).unwrap();
        let (mut app, runs) = test_router(dir.path(), "worker-replay-1", keys, api::config::EncryptObjects::Off);
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let cfg: crate::gpu_service::GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "" })).unwrap();
        runs.service.configure_pool(crate::gpu_service::Pool::new(&dir.path().join("gpu"), cfg, store).unwrap()).unwrap();

        let unauth = send(&mut app, Request::builder().method("GET").uri("/v1/scheduler/replay").body(Body::empty()).unwrap()).await;
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
        let peer_resp = send(&mut app, Request::builder().method("GET").uri("/v1/scheduler/replay").header(header::AUTHORIZATION, machine_cap(&peer, "worker-replay-1")).body(Body::empty()).unwrap()).await;
        assert_eq!(peer_resp.status(), StatusCode::FORBIDDEN);
        let ok_resp = send(&mut app, Request::builder().method("GET").uri("/v1/scheduler/replay").header(header::AUTHORIZATION, machine_cap(&owner, "worker-replay-1")).body(Body::empty()).unwrap()).await;
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let report: v1::SchedulerReplayReport = serde_json::from_slice(&axum::body::to_bytes(ok_resp.into_body(), 1 << 20).await.unwrap()).unwrap();
        assert_eq!((report.boot_id, report.hash_matches), (1, true));
        assert!(report.events_replayed >= 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn packages_route_requires_machine_cap_serves_registry_and_refreshes_on_swap() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let owner = api::machine::capability::MlDsa65Keypair::from_seed(&[0x61u8; 32]).unwrap();
        let keys = crate::api::auth::Keys::read(
            vec![owner.verifying_key()],
            || Ok(crate::api::auth::HomeKeys::default()),
            || [(0, None), (0, None)],
        )
        .unwrap();
        let (mut app, runs) =
            test_router(dir.path(), "worker-pkg-1", keys, api::config::EncryptObjects::Off);

        // 1. Unauthenticated -> 401; run-scoped cap -> 403.
        let unauth = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/packages")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let run_cap = format!(
            "{}{}",
            capability::SCHEME,
            capability::mint(
                &owner,
                capability::Grant {
                    machine: "worker-pkg-1".into(),
                    run: "run-1".into(),
                    expires: unix_now() + 300,
                    ..Default::default()
                },
            )
        );
        let run_scoped = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/packages")
                .header(header::AUTHORIZATION, run_cap)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(run_scoped.status(), StatusCode::FORBIDDEN);

        // 2. Missing runtime binary -> 503 packages_unavailable (fail closed).
        runs.service.set_builtins(crate::registry::Builtins::for_binary(
            dir.path().join("missing-runtime"),
            false,
        ));
        let missing = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/packages")
                .header(header::AUTHORIZATION, machine_cap(&owner, "worker-pkg-1"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(missing.status(), StatusCode::SERVICE_UNAVAILABLE);

        // 3. Valid binary -> 200 OK with exact digest and verified schema_hash; repeat hits cache.
        let script = dir.path().join("mock-runtime");
        let counter = dir.path().join("describe-count");
        let write_script = |hash: &str| {
            let doc = serde_json::json!({
                "format": "cozy.describe/1",
                "packages": [{
                    "aliases": ["_/flux-3-klein"],
                    "application": "flux_3_klein:app",
                    "interface": {
                        "format": "cozy.package/1",
                        "package": "_/flux.3-klein",
                        "release": "0.1.0",
                        "family": "flux3-klein",
                        "functions": [{ "name": "generate", "schema_hash": hash }]
                    }
                }]
            })
            .to_string();
            std::fs::write(
                &script,
                format!(
                    "#!/bin/sh\nprintf 'x' >> '{}'\nprintf '%s\\n' '{}'\n",
                    counter.display(),
                    doc
                ),
            )
            .unwrap();
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        };
        write_script("1234567890abcdef");
        let expected_digest = crate::registry::sha256_file(&script).unwrap();
        runs.service
            .set_builtins(crate::registry::Builtins::for_binary(script.clone(), false));

        for _ in 0..2 {
            let resp = send(
                &mut app,
                Request::builder()
                    .method("GET")
                    .uri("/v1/packages")
                    .header(header::AUTHORIZATION, machine_cap(&owner, "worker-pkg-1"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
            let reg: api::registry::Registry = serde_json::from_slice(
                &axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap(),
            )
            .unwrap();
            assert_eq!(reg.packages.len(), 1);
            assert_eq!(reg.packages[0].source.digest(), expected_digest);
            assert_eq!(reg.schema_hash("flux-3-klein", "generate"), Some("1234567890abcdef"));
        }
        assert_eq!(std::fs::read(&counter).unwrap().len(), 1);

        // 4. Hot-swap binary on disk -> refreshes automatically with new digest & schema_hash.
        write_script("fedcba0987654321");
        let refreshed_digest = crate::registry::sha256_file(&script).unwrap();
        assert_ne!(refreshed_digest, expected_digest);
        let resp = send(
            &mut app,
            Request::builder()
                .method("GET")
                .uri("/v1/packages")
                .header(header::AUTHORIZATION, machine_cap(&owner, "worker-pkg-1"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let reg: api::registry::Registry = serde_json::from_slice(
            &axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap(),
        )
        .unwrap();
        assert_eq!(std::fs::read(&counter).unwrap().len(), 2);
        assert_eq!(reg.packages[0].source.digest(), refreshed_digest);
        assert_eq!(reg.schema_hash("flux.3-klein", "generate"), Some("fedcba0987654321"));
    }
}
