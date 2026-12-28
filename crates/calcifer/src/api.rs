//! Calcifer's loopback API (`docs/CALCIFER-API.md`): HTTP/1.1, JSON and SSE for the CLI and a
//! browser. Every request passes the guard chain in order: a loopback peer, this listener's own `Host`
//! and an `Origin`, if any, that matches it; then, on `/v1`, Calcifer's own OS account and its own page
//! or the lock record's bearer (`loopback.rs`, no sessions); then the admission gate a stopping Calcifer
//! closes. Refusals are `api::error::Envelope`s. No CORS header is ever sent.
use std::{
    collections::{HashMap, VecDeque},
    convert::Infallible,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
    },
};

use axum::{
    Json, Router,
    body::Body,
    extract::{
        ConnectInfo, DefaultBodyLimit, FromRequestParts, MatchedPath, Path, Query, Request, State,
        rejection::{BytesRejection, QueryRejection},
    },
    http::{HeaderValue, Method, StatusCode, Uri, header, request::Parts},
    middleware::{self, Next},
    response::{
        IntoResponse, Response,
        sse::{self, KeepAlive, KeepAliveStream, Sse},
    },
    routing::{delete, get, post, put},
};
use api::{
    calcifer::{CalciferActivity, CalciferStatus, Down, Event, Heard, News, PROCESS_HEADER, Run, RunList, Status},
    error::{Envelope, Error, Kind, STOPPING},
    ids::RunId,
};
use futures_util::{StreamExt as _, stream::BoxStream};
use serde::{Deserialize, de::DeserializeOwned};
use sha2::{Digest as _, Sha256};
use tokio::sync::{RwLock, broadcast, watch};
use tracing::{info, warn};

use crate::{
    loopback::Peer,
    Calcifer,
    machines::{self, Machines},
    store::{RunFilter, RunJournal, RunRow, State as RunState, StoreError},
};

// The request fields this request carried that this Calcifer does not read (`parse`), answered as
// `Cozy-Ignored-Fields`: a client newer than Calcifer learns what it lacks.
tokio::task_local! {
    static IGNORED: Arc<std::sync::Mutex<Vec<String>>>;
}

/// `work`, spawned by a request, hearing what it ignores as the request does (`Cozy-Ignored-Fields`).
pub(crate) fn carry_ignored<F: std::future::Future>(work: F) -> impl std::future::Future<Output = F::Output> {
    let held = IGNORED.try_with(Arc::clone).ok();
    async move {
        match held {
            Some(held) => IGNORED.scope(held, work).await,
            None => work.await,
        }
    }
}

/// The header a client reads to learn which of its request's fields this Calcifer did not read.
pub(crate) const IGNORED_FIELDS: &str = "cozy-ignored-fields";

/// A submission's bound: files ride as staged paths, never in the body.
const MAX_BODY: usize = 8 << 20;

/// What every handler shares.
pub(crate) struct Api {
    pub calcifer: Arc<Calcifer>,
    pub machines: Arc<Machines>,
    pub projects: crate::project::Projects,
    /// What this computer last read of each package's releases.
    pub(crate) releases: crate::runs::target::Releases,
    /// Cached Hub model discovery tags kept across restarts (`kept-model-tags.json`).
    pub(crate) model_tags: crate::hub::ModelTags,
    /// Memoized two-layer prompt enhancer service (`cl-1454`).
    pub(crate) enhancer: crate::enhance::EnhancerService,
    /// Locally installed `.wasm` packages under `~/.cozy/packages/<sha256>/`.
    pub(crate) packages: Arc<crate::packages_store::PackagesStore>,
    /// Emailed codes waiting for what arrived (`POST /v1/account/codes`).
    pub(crate) codes: crate::hub::Codes,
    pub(crate) browser_address: std::sync::OnceLock<std::net::SocketAddr>,
    pub(crate) development_web: std::sync::OnceLock<std::net::SocketAddr>,
    /// Who uses this Calcifer (`GET /v1/activity`).
    activity: Activity,
    bearer: [u8; 32],
    /// Shut once Calcifer is stopping: a mutation holds it open while it runs, so the exit can
    /// never land between a submission's check and its commit.
    stopping: Arc<RwLock<bool>>,
    stop: watch::Sender<bool>,
    /// Set once cozy updated itself (cl-978): this Calcifer stops to start the installed binary in its place.
    updated: std::sync::atomic::AtomicBool,
    /// One update of cozy at a time.
    pub(crate) updating: tokio::sync::Mutex<()>,
}

/// Whether `path` is a content-addressed project media route (`/v1/projects/{id}/files/{file}` or `/v1/projects/{id}/thumbs/{sha256}`).
fn is_project_media_path(path: &str) -> bool {
    let Some(rest) = path.strip_prefix("/v1/projects/") else { return false };
    let mut segments = rest.split('/');
    let Some(id) = segments.next() else { return false };
    let Some(kind) = segments.next() else { return false };
    let Some(leaf) = segments.next() else { return false };
    !id.is_empty() && matches!(kind, "files" | "thumbs") && !leaf.is_empty() && segments.next().is_none()
}

/// Calcifer's HTML documents and `/v1/*` JSON/encrypted answers are never kept by a browser (`private, no-store`,
/// `Pragma: no-cache`), and no `/v1/*` answer is used by any page but its own (`Cross-Origin-Resource-Policy: same-origin`):
/// a page on another port of this computer is the same site, and with no resource policy a picture its tab once read could be
/// drawn there without asking Calcifer (web-access, coordinator 11-17).
/// Owner decision (2026-12-17, cl-1399 WL-3): preserve `files::IMMUTABLE` on successful GET/HEAD responses for plain-project
/// content-addressed `/v1/projects/{id}/files/{file}` and `/v1/projects/{id}/thumbs/{sha256}` routes (handlers set
/// `private, no-store` for encrypted projects and `no-store` for 202 pending thumbs); keep `no-store` for encrypted projects
/// and all JSON/API routes. Built page assets under `/assets/*` also keep `files::IMMUTABLE`, and in dev mode Vite's module
/// cache headers under `/node_modules/.vite/deps/` and `/src/` pass through (cl-1399 WL-10).
async fn no_store(request: Request, next: Next) -> Response {
    let read_method = matches!(*request.method(), Method::GET | Method::HEAD);
    let path = request.uri().path();
    let data = path.starts_with("/v1/");
    let page_asset = path.starts_with("/assets/");
    let project_media = is_project_media_path(path);
    let dev_module = !data && (path.starts_with("/node_modules/.vite/deps/") || path.starts_with("/src/"));
    let mut response = next.run(request).await;
    let ok_or_not_modified = response.status().is_success() || response.status() == StatusCode::NOT_MODIFIED;
    let keep_immutable = read_method
        && (page_asset || project_media)
        && ok_or_not_modified
        && response
            .headers()
            .get(header::CACHE_CONTROL)
            .is_some_and(|value| value.as_bytes() == crate::files::IMMUTABLE.as_bytes());
    let keep_dev_cache = read_method
        && dev_module
        && ok_or_not_modified
        && response
            .headers()
            .get(header::CACHE_CONTROL)
            .is_some_and(|value| !value.as_bytes().eq_ignore_ascii_case(b"no-store"));
    if !keep_immutable && !keep_dev_cache {
        response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("private, no-store"));
        response.headers_mut().insert(header::PRAGMA, HeaderValue::from_static("no-cache"));
    }
    if data {
        response.headers_mut().insert(header::HeaderName::from_static("cross-origin-resource-policy"), HeaderValue::from_static("same-origin"));
    }
    response
}

impl Api {
    pub(crate) fn new(
        calcifer: Arc<Calcifer>,
        machines: Arc<Machines>,
        token: &str,
    ) -> Arc<Self> {
        let packages_dir = machines.hubs.home().packages();
        let model_tags = crate::hub::ModelTags::load(&machines.hubs.home().cache_dir());
        let api = Arc::new(Self {
            browser_address: std::sync::OnceLock::new(),
            development_web: std::sync::OnceLock::new(),
            calcifer,
            machines,
            projects: Default::default(),
            releases: Default::default(),
            model_tags,
            enhancer: Default::default(),
            packages: Arc::new(crate::packages_store::PackagesStore::new(packages_dir)),
            codes: Default::default(),
            activity: Activity::default(),
            bearer: Sha256::digest(token).into(),
            stopping: Arc::new(RwLock::new(false)),
            stop: watch::channel(false).0,
            updated: std::sync::atomic::AtomicBool::new(false),
            updating: Default::default(),
        });
        api.calcifer.serve_api(&api);
        crate::project::vault::start(&api);
        api
    }

    /// `down`: admission closes once the mutations in flight are done, then every stream and the
    /// server end. Machines run on. What Calcifer still owes (`resume` takes it up) is answered.
    pub(crate) async fn down(self: &Arc<Self>) -> Result<Vec<String>, Error> {
        self.down_inner(false).await
    }

    /// A service-manager stop keeps mutation admission closed while existing work/views drain.
    #[cfg(unix)]
    pub(crate) async fn shutdown(self: &Arc<Self>) -> Result<Vec<String>, Error> {
        self.down_inner(true).await
    }

    async fn down_inner(self: &Arc<Self>, _keep_admission_closed: bool) -> Result<Vec<String>, Error> {
        // What a page typed in an encrypted project goes in before Calcifer stops.
        // Owner decision (2026-12-13, #4398): unlocked vaults are owned by detached supervisors
        // and stay mounted across Calcifer restarts/shutdowns instead of closing here.
        if !*self.stopping.read().await { crate::project::vault::save_open().await; }
        let mut stopping = self.stopping.write().await;
        *stopping = true;
        let owed = self.calcifer.owed();
        drop(stopping);
        info!(owed = owed.len(), "down: stopping");
        self.stop();
        Ok(owed)
    }

    /// Whether something goes on that a restart for cozy's own update would interrupt (cl-978), but updates themselves: a run, a request being
    /// answered, a project's work or what it still owes, anything else Calcifer does, or a run another computer has going on this one's
    /// engine. A page that only looks reconnects.
    pub(crate) async fn busy(&self) -> Result<bool, Error> {
        let internal = |e: StoreError| Error::internal("store_unreadable", e.to_string());
        let own = |id: &RunId| self.calcifer.store().run(id.as_str()).is_ok_and(|row| row.is_some_and(|row| row.target == ::api::calcifer::hub::job::COZY_UPDATE));
        let runs = self.calcifer.each_store(|store| Ok(!store.unsettled()?.is_empty() || store.unsettled_here()?.iter().any(|id| !own(id)))).map_err(internal)?;
        let going = runs.contains(&true) || self.activity.requests.load(Ordering::Relaxed) > 0 || self.calcifer.does_more_than_update() || crate::project::any_at_work(self);
        Ok(going || self.machines.engine_runs().await)
    }

    /// Puts the cozy `staged` in place for update `run` and stops this Calcifer for it, which starts it (`serve::main`). False: something began
    /// meanwhile, `run` was canceled, or another cozy has the kernels' folder, and nothing has changed. No request that changes anything is let
    /// in while it looks and does it, and none waits behind it: it's now or not at all.
    pub(crate) async fn restart_on(self: &Arc<Self>, staged: &mut Option<::api::update::Staged>, run: &RunId) -> Result<bool, Error> {
        crate::project::vault::save_open().await;
        let Ok(mut stopping) = self.stopping.try_write() else { return Ok(false) };
        let canceled = self.calcifer.store().run(run.as_str()).is_ok_and(|row| row.is_none_or(|row| row.cancel_requested));
        if canceled || self.busy().await? {
            return Ok(false);
        }
        let home = &self.machines.home;
        if let Some(staged) = staged.as_mut() && !staged.ready(home)? {
            return Ok(false);
        }
        if let Some(staged) = staged.take() {
            staged.activate(home).await?;
        }
        *stopping = true;
        self.updated.store(true, Ordering::Relaxed);
        drop(stopping);
        self.stop();
        Ok(true)
    }

    /// Stops this Calcifer for the cozy it updated to, which starts in its place (`serve::main`): as `down` does, admission closed
    /// once mutations in flight are done, again while an encrypted view is still closing.
    pub(crate) async fn restart_updated(self: &Arc<Self>) {
        self.updated.store(true, Ordering::Relaxed);
        loop {
            let mut closed = std::pin::pin!(crate::project::vault::CLOSED.notified());
            closed.as_mut().enable();
            match self.down().await {
                Ok(_) => return,
                Err(e) => warn!(code = %e.code, "restarting on the updated cozy: {}; again once a view closes", e.message),
            }
            tokio::select! {
                () = self.stopped() => return,
                () = closed => {}
                () = tokio::time::sleep(std::time::Duration::from_secs(30)) => {}
            }
        }
    }

    /// Whether this Calcifer stopped for the cozy it updated to.
    pub(crate) fn updated(&self) -> bool {
        self.updated.load(Ordering::Relaxed)
    }

    /// Ends every stream and the server.
    pub(crate) fn stop(&self) {
        self.stop.send_replace(true);
    }

    /// True once Calcifer is stopping: what ends every stream.
    pub(crate) fn stop_signal(&self) -> watch::Receiver<bool> {
        self.stop.subscribe()
    }

    #[cfg(test)]
    pub(crate) async fn is_stopping(&self) -> bool {
        *self.stopping.read().await
    }

    pub(crate) fn stopped(&self) -> impl Future<Output = ()> + use<> {
        let mut stop = self.stop.subscribe();
        async move {
            let _ = stop.wait_for(|stop| *stop).await;
        }
    }

    /// The bearer, compared by digest so the time taken says nothing about the token.
    pub(crate) fn admits(&self, presented: &str) -> bool {
        let presented: [u8; 32] = Sha256::digest(presented).into();
        presented
            .iter()
            .zip(&self.bearer)
            .fold(0, |differ, (a, b)| differ | (a ^ b))
            == 0
    }
}

pub(crate) fn router(api: Arc<Api>) -> Router {
    Router::new()
        .route("/v1/events", get(crate::events::stream))
        .route("/v1/events/{stream}", put(crate::events::show))
        .route("/v1/events/{stream}/saved", post(crate::events::saved))
        .route("/v1/maintenance/source", post(crate::maintenance_source::capture))
        .route("/v1/runs", post(crate::runs::submit).get(list))
        .route("/v1/artifacts/release", post(crate::runs::release_artifact))
        .route("/v1/upcoming", put(crate::runs::prefetch_upcoming).delete(crate::runs::cancel_prefetch))
        .route("/v1/runs/{id}", get(show))
        .route("/v1/runs/{id}/cancel", post(cancel))
        .route("/v1/runs/{id}/events", get(events))
        .route("/v1/runs/{id}/outputs/{name}", get(crate::outputs::serve))
        .route("/v1/runs/{id}/preview", get(crate::previews::serve))
        .route("/v1/runs/{id}/play", get(crate::play::play))
        // A project's address for apps that speak OpenAI's API (cl-1485). Outside the project router: an SDK sends an `Idempotency-Key`
        // with every request, and `project::keyed` holds a whole answer back to keep it, so none would stream.
        .route("/v1/projects/{id}/openai/responses", post(crate::responses::create).layer(DefaultBodyLimit::max(crate::responses::MAX_BODY)))
        .route("/v1/projects/{id}/openai/responses/compact", post(crate::responses::compact).layer(DefaultBodyLimit::max(crate::responses::MAX_BODY)))
        .route("/v1/projects/{id}/openai/models", get(crate::responses::models))
        .route("/v1/prompts/route", post(crate::prompts_route::route))
        .route("/v1/down", post(down))
        .route("/v1/status", get(status))
        .route("/v1/sidecars/provision", post(provision_sidecars))
        .route("/v1/settings", get(crate::reports::show).put(crate::reports::change).patch(crate::reports::patch))
        .route("/v1/appearance", get(appearance).put(set_appearance))
        .route("/v1/activity", get(activity))
        .route("/v1/machines", get(machines::list).post(machines::create))
        .route("/v1/operations/{id}", delete(crate::doing::stop))
        .route("/v1/machines/share", post(machines::share))
        .route("/v1/machines/join", post(machines::join))
        .route("/v1/machines/local/peers/{name}", delete(machines::unshare))
        .route(
            "/v1/machines/{name}",
            get(machines::show).delete(machines::end),
        )
        .route("/v1/machines/{name}/keepalive", post(machines::keepalive))
        .route("/v1/machines/{name}/evict", post(machines::evict))
        .route("/v1/machines/{name}/scheduler/replay", get(machines::scheduler_replay))
        .route("/v1/machines/{name}/logs/{log}", get(machines::logs))
        .route("/v1/machines/{name}/gpus", get(machines::gpus))
        .route("/v1/machines/{name}/gpus/now", get(machines::gpus_now))
        .route("/v1/machines/{name}/packages", get(machines::packages))
        .route("/v1/machines/{name}/models", get(machines::models))
        .route("/v1/machines/{name}/models/remove", post(machines::remove_model))
        .route("/v1/machines/{name}/update", post(crate::update::update))
        .route("/v1/rental-skus", get(machines::rental_skus))
        .route("/v1/rentals", get(machines::rentals))
        .route("/v1/rental-quotes", post(machines::quote))
        .route("/v1/run-quotes", post(crate::runs::quote))
        .route("/v1/run-estimates", post(crate::runs::estimate))
        .route("/v1/targets", get(crate::runs::describe))
        .route("/v1/project-targets", get(crate::runs::describe))
        .route("/v1/tools", get(crate::toolbox::list))
        .route("/v1/tools/list", post(crate::toolbox::change))
        .route("/v1/tools/browse", get(crate::toolbox::browse))
        .route("/v1/tools/catalog", get(crate::toolbox::catalog))
        .route("/v1/packages/installed", get(crate::toolbox::installed_packages))
        .route(
            "/v1/packages/install",
            post(crate::toolbox::install_package)
                .layer(DefaultBodyLimit::max(crate::toolbox::MAX_INSTALL_BODY)),
        )
        .route(
            "/v1/packages/installed/{org}/{name}",
            delete(crate::toolbox::uninstall_package),
        )
        .route("/v1/project-files/held", post(crate::runs::files::project_held_files))
        .route("/v1/files/held", post(crate::runs::files::held_files))
        .route(
            "/v1/project-files/{name}",
            axum::routing::put(crate::runs::files::project_put)
                .head(crate::runs::files::project_head)
                .layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/v1/files/{name}",
            axum::routing::put(crate::runs::files::put)
                .head(crate::runs::files::head)
                .layer(DefaultBodyLimit::disable()),
        )
        .merge(crate::project::routes(&api))
        .merge(crate::hub::routes())
        // Routes go above this line: the bearer and the admission gate guard only those.
        .route_layer(middleware::from_fn_with_state(api.clone(), admit))
        .merge(crate::page::routes())
        .fallback(crate::page::fallback)
        .method_not_allowed_fallback(unknown_route)
        .layer(middleware::from_fn(guard))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .layer(middleware::from_fn(no_store))
        .layer(middleware::from_fn(crate::took::request))
        .with_state(api)
}

/// A refusal, rendered as its envelope with its status (a peer's 429 stays 429), and the wait it states as `Retry-After`.
#[derive(Debug)]
pub(crate) struct Refusal(pub Error);

/// The code of a refusal, beside its answer.
#[derive(Clone)]
pub(crate) struct Refused(pub(crate) String);

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        let code = Refused(self.0.code.clone());
        let status = StatusCode::from_u16(self.0.http_status()).unwrap_or(StatusCode::BAD_REQUEST);
        let wait = self.0.retry_after_s;
        let mut response = (status, Json(Envelope { error: self.0 })).into_response();
        if status == StatusCode::UNAUTHORIZED {
            response.headers_mut().insert(
                header::WWW_AUTHENTICATE,
                HeaderValue::from_static(r#"Bearer realm="cozy""#),
            );
        }
        if let Some(wait) = wait {
            response.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(wait));
        }
        response.extensions_mut().insert(code);
        response
    }
}

pub(crate) fn refuse(kind: Kind, code: &str, message: impl Into<String>) -> Refusal {
    Refusal(Error::new(kind, code, message))
}

impl Refusal {
    pub(crate) fn remedy(self, remedy: &str) -> Self {
        Refusal(self.0.remedy(remedy))
    }
}

impl From<StoreError> for Refusal {
    fn from(e: StoreError) -> Self {
        crate::Error::Store(e).into()
    }
}

/// A key that already names another ask.
pub(crate) fn conflict(key: &str) -> Error {
    Error::new(Kind::Conflict, "idempotency_conflict", format!("The idempotency key {key:?} was already used for a different run."))
        .remedy("Send a different run with a new key.")
}

/// A project journal that can't be read now, by why (`StoreError::Locked`): "unlock it" only when the project is locked.
fn locked(code: &str) -> Error {
    let (code, said) = match code {
        "project_busy" => ("project_busy", "The project's storage is busy for a moment. Try again."),
        "project_view_changed" => ("project_view_changed", "The project was locked and unlocked again while this was asked. Try again."),
        "project_inspection" => ("project_busy", "Cozy is checking the project's storage for a moment. Try again."),
        crate::project::UNSAID => (crate::project::UNSAID, "This project takes nothing new yet: its last lock ended its renders, and Cozy couldn't save that. The project says why, and Cozy keeps trying."),
        "project_acting" => ("project_acting", "The project is busy with another change to it. Try again when that finishes."),
        "project_transition" => ("project_transition", "The project's storage is changing (it's locking, unlocking or converting). Try again when that finishes."),
        // Reached by a run alone (`/v1/runs/{id}`), a locked encrypted project and a plaintext one not open look alike here: nothing
        // here names a locked project's runs (cl-984).
        "project_not_open" | "run_owner_required" => ("project_not_open", "The run's project isn't open in Cozy right now. Unlock it if it's encrypted, or open it, then try again."),
        _ => ("project_locked", "The project is locked or locking. Unlock it to see its run history."),
    };
    Error::new(Kind::Conflict, code, said)
}

impl From<crate::Error> for Refusal {
    fn from(e: crate::Error) -> Self {
        Refusal(match e {
            crate::Error::Store(StoreError::Conflict(key)) => conflict(&key),
            // Only a locked project's journal says "unlock it"; each other refusal says what it is (cl-1064).
            crate::Error::Store(StoreError::Locked(code)) => locked(&code),
            crate::Error::Store(StoreError::UnknownMachine(name)) => Error::new(
                Kind::NotFound,
                "machine_not_found",
                format!("There's no machine named {name:?}."),
            )
            .next("cozy machine ls"),
            crate::Error::Store(e) => Error::new(Kind::Internal, "calcifer_store", e.to_string()),
            crate::Error::Invalid(message) => Error::new(Kind::Validation, "run_invalid", message),
            e @ crate::Error::Input { .. } => {
                Error::new(Kind::Validation, "input_unreadable", e.to_string())
            }
            crate::Error::Refused(e) => e,
        })
    }
}

impl From<QueryRejection> for Refusal {
    fn from(e: QueryRejection) -> Self {
        refuse(Kind::Usage, "query_invalid", e.body_text())
    }
}

impl From<BytesRejection> for Refusal {
    fn from(e: BytesRejection) -> Self {
        if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
            let mut err = Error::new(Kind::Validation, "body_too_large", e.body_text());
            err.status = Some(StatusCode::PAYLOAD_TOO_LARGE.as_u16());
            return Refusal(err);
        }
        refuse(Kind::Validation, "body_unreadable", e.body_text())
    }
}

/// Loopback peer, `Host`, then `Origin`, on every request (`loopback::refusal`).
async fn guard(
    ConnectInfo(peer): ConnectInfo<Peer>,
    request: Request,
    next: Next,
) -> Response {
    let began = std::time::Instant::now();
    let refused = crate::loopback::refusal(&peer, request.headers());
    let checked = began.elapsed();
    let timing = crate::loopback::TIMING.load(std::sync::atomic::Ordering::Relaxed).then(crate::loopback::Timing::default);
    let mut request = request;
    if let Some(timing) = &timing {
        request.extensions_mut().insert(timing.clone());
    }
    let api_route = request.uri().path().starts_with("/v1/");
    let mut response = match refused {
        Some(refusal) => {
            let route = request.extensions().get::<MatchedPath>().map_or("unrouted", MatchedPath::as_str);
            warn!(
                code = refusal.0.code,
                method = %request.method(),
                route,
                "refused request"
            );
            refusal.into_response()
        }
        None => {
            let ignored = Arc::new(std::sync::Mutex::new(vec![]));
            let mut response = IGNORED.scope(ignored.clone(), next.run(request)).await;
            let ignored = ignored.lock().expect("ignored fields").join(",");
            if let (false, Ok(value)) = (ignored.is_empty(), HeaderValue::from_str(&ignored)) {
                response.headers_mut().insert(IGNORED_FIELDS, value);
            }
            response
        }
    };
    let headers = response.headers_mut();
    // Nothing under /v1 is a page: whatever it holds (a package's preview, a run's output, a file of a project) runs in no origin of
    // Calcifer's, even opened as a URL; an SVG, which can carry script, runs none at all.
    if api_route {
        let svg = headers
            .get(header::CONTENT_TYPE)
            .and_then(|kind| kind.to_str().ok())
            .is_some_and(|kind| kind.trim_start().to_ascii_lowercase().starts_with("image/svg"));
        let mut policy = headers.get(header::CONTENT_SECURITY_POLICY).and_then(|policy| policy.to_str().ok()).unwrap_or_default().to_owned();
        for directive in ["sandbox"].into_iter().chain(svg.then_some("script-src 'none'")) {
            if !policy.split(';').any(|held| held.trim() == directive) {
                policy = if policy.is_empty() { directive.to_owned() } else { format!("{policy}; {directive}") };
            }
        }
        if let Ok(policy) = HeaderValue::from_str(&policy) {
            headers.insert(header::CONTENT_SECURITY_POLICY, policy);
        }
    }
    headers.entry(header::CACHE_CONTROL).or_insert(HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    if let Some(said) = timing.and_then(|timing| timing.header(checked, &peer)) {
        headers.insert(header::HeaderName::from_static("server-timing"), said);
    }
    response
}

/// The secret of `Authorization: Bearer`.
pub(crate) fn bearer(headers: &axum::http::HeaderMap) -> Option<&str> {
    headers.get(header::AUTHORIZATION)?.to_str().ok()?.strip_prefix("Bearer ")
}

/// Calcifer's own page or this computer's cozy, as its own account; then the admission gate for every mutation but `down`, held
/// while it runs, and its place among the requests being served. Detached request work keeps both until it's finished.
pub(crate) type MutationLease = Arc<(tokio::sync::OwnedRwLockReadGuard<bool>, Option<Counted>)>;

async fn admit(State(api): State<Arc<Api>>, ConnectInfo(peer): ConnectInfo<Peer>, mut request: Request, next: Next) -> Response {
    // Calcifer's own account, then its own page or this computer's cozy (`loopback::admitted`).
    let began = std::time::Instant::now();
    let (method, path, headers) = (request.method(), request.uri().path(), request.headers());
    let route = request.extensions().get::<MatchedPath>().map_or("unrouted", MatchedPath::as_str);
    let admitted = crate::loopback::admitted(&api, &peer, method, path, route, headers).await;
    if let Some(timing) = request.extensions().get::<crate::loopback::Timing>() {
        timing.admitted(began.elapsed());
    }
    let client = match admitted {
        Ok(admitted) => admitted,
        Err(refusal) => {
            let route = request.extensions().get::<MatchedPath>().map_or("unrouted", MatchedPath::as_str);
            warn!(
                code = refusal.0.code,
                method = %request.method(),
                route,
                "refused request"
            );
            return refusal.into_response();
        }
    };
    let page = client == crate::loopback::Client::Page;
    request.extensions_mut().insert(client);
    let process = request.headers().get(PROCESS_HEADER).and_then(|value| value.to_str().ok()).unwrap_or_default();
    api.activity.note(if page { "page" } else { process });
    // Served until its answer is made (an SSE stream's body is counted via `held_open`, not `requests`); `/v1/activity` counts no one.
    let serving = (request.uri().path() != "/v1/activity").then(|| Counted::of(&api.activity.requests));
    // A read is answered while Calcifer stops: a HEAD's refusal would lose its body.
    if matches!(*request.method(), Method::GET | Method::HEAD) || request.uri().path() == "/v1/down" {
        let response = next.run(request).await;
        let stream = response.headers().get(header::CONTENT_TYPE).is_some_and(|kind| kind.as_bytes().starts_with(b"text/event-stream"));
        return match stream {
            true => api.activity.held_open(response),
            false => response,
        };
    }
    let stopping = api.stopping.clone().read_owned().await;
    if *stopping {
        return refuse(Kind::Unavailable, STOPPING, "Cozy is stopping, so it didn't do that.")
            .remedy("Try again once it's back.")
            .into_response();
    }
    let lease: MutationLease = Arc::new((stopping, serving));
    request.extensions_mut().insert(lease.clone());
    let response = next.run(request).await;
    let stream = response.headers().get(header::CONTENT_TYPE).is_some_and(|kind| kind.as_bytes().starts_with(b"text/event-stream"));
    match stream {
        true => api.activity.held_open(response),
        false => response,
    }
}

/// The `Idempotency-Key` a durable ask is recorded under; required.
pub(crate) struct IdempotencyKey(pub String);

impl<S: Send + Sync> FromRequestParts<S> for IdempotencyKey {
    type Rejection = Refusal;

    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self, Refusal> {
        parts
            .headers
            .get("idempotency-key")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|key| !key.is_empty())
            .map(|key| Self(key.to_owned()))
            .ok_or_else(|| {
                refuse(
                    Kind::Usage,
                    "idempotency_key_required",
                    "This request needs an Idempotency-Key header.",
                )
                .remedy("One key always names the same request, so retrying with it is safe.")
            })
    }
}

/// A JSON body. Fields this Calcifer does not read are logged and ignored, never refused.
pub(crate) fn parse<T: DeserializeOwned>(body: &[u8]) -> Result<T, Refusal> {
    let mut ignored = vec![];
    let value =
        serde_ignored::deserialize(&mut serde_json::Deserializer::from_slice(body), |path| {
            ignored.push(path.to_string())
        })
        .map_err(|e| refuse(Kind::Validation, "body_invalid", e.to_string()))?;
    if !ignored.is_empty() {
        warn!(
            ?ignored,
            "a request carried fields this Calcifer does not read"
        );
        let _ = IGNORED.try_with(|seen| seen.lock().expect("ignored fields").extend(ignored));
    }
    Ok(value)
}

/// A run by its id or its number.
#[derive(Deserialize)]
pub(crate) struct RunPath {
    id: String,
    #[serde(default)]
    run: Option<String>,
}
impl RunPath {
    pub(crate) fn project(&self) -> Option<&str> { self.run.as_ref().map(|_| self.id.as_str()) }
    pub(crate) fn key(&self) -> &str { self.run.as_deref().unwrap_or(&self.id) }
}

/// One of Calcifer's jobs, by its id (cl-1028: a job has no name or number of a person's).
pub(crate) fn find_maintenance(api: &Api, key: &str) -> Result<RunRow, Refusal> {
    let row=api.calcifer.maintenance_store().run(key)?;
    let row=row.ok_or_else(||refuse(Kind::NotFound,"run_not_found","There's no such job going or kept."))?;
    api.calcifer.remember_maintenance_run(row.id.as_str());
    Ok(row)
}

pub(crate) fn find_current(api:&Api,key:&str)->Result<RunRow,Refusal> {
    let Some(scope)=crate::private_io::current() else { return find_maintenance(api,key); };
    let store=api.calcifer.project_store(&scope.storage.project_id)?;
    let row=store.run(key)?.or(match key.parse() { Ok(number)=>store.run_by_number(number)?,Err(_)=>None });
    row.ok_or_else(||refuse(Kind::NotFound,"run_not_found","This project has no such run."))
}

/// The run `KEY-N` names from any scope (cl-987): run N of the project that has or had the key. None when `text` is no such name,
/// or no project here has the key.
pub(crate) async fn named_run(api: &Arc<Api>, text: &str) -> Result<Option<RunRow>, Refusal> {
    let Some((key, number)) = ::api::calcifer::project::run_name(text) else { return Ok(None) };
    let journal = match key.as_str() {
        reserved if ::api::calcifer::project::RESERVED_KEYS.contains(&reserved) => return Ok(None),
        _ => match keyed_project(api, &key).await? {
            Some(id) => crate::store::RunStore::Project(api.projects.store(api, &id).await.map_err(Refusal)?),
            None => return Ok(None),
        },
    };
    let row = journal.run_by_number(number)?.ok_or_else(|| Refusal(Error::new(Kind::NotFound, "run_not_found", format!("There's no run {key}-{number}.")).next("cozy run ls --all")))?;
    Ok(Some(row))
}

/// The project that has or had `key` here. A project's keys are registered as it opens: one not opened since it was unlocked (or
/// since this cozy) opens first. A locked project's are in no index, only in its project.db (Paul 11-15): its key is unknown here.
pub(crate) async fn keyed_project(api: &Arc<Api>, key: &str) -> Result<Option<String>, Refusal> {
    let store = api.calcifer.store();
    if let Some(id) = store.key_owner(key).map_err(store_refusal)? { return Ok(Some(id)); }
    let known = store.known_projects().map_err(store_refusal)?;
    for entry in known.iter().filter(|entry| entry.key.is_empty() && !crate::project::vault::locked_now(&entry.path)) {
        let _ = api.projects.store(api, &entry.id).await;
    }
    store.key_owner(key).map_err(store_refusal)
}

pub(crate) async fn find_scoped(api: &Arc<Api>, project: Option<&str>, key: &str) -> Result<RunRow, Refusal> {
    if let Some(row) = named_run(api, key).await? { return Ok(row); }
    let journal = match project {
        Some(project) => crate::store::RunStore::Project(api.projects.store(api, project).await.map_err(Refusal)?),
        None => crate::store::RunStore::Maintenance(api.calcifer.maintenance_store()),
    };
    // A number is a project's run's; a job of Calcifer's has only its id (cl-1028).
    let row = match journal.run(key)? {
        Some(row) => Some(row),
        None if project.is_some() => match key.parse() { Ok(number) => journal.run_by_number(number)?, Err(_) => None },
        None => None,
    };
    // cozy's own update (cl-978) is no project's: a project's client that asked for it follows it from Calcifer's journal.
    let row = match row {
        None if project.is_some() => api.calcifer.maintenance_store().run(key)?.filter(|row| row.target == ::api::calcifer::hub::job::COZY_UPDATE),
        row => row,
    }.ok_or_else(|| match ::api::calcifer::project::run_name(key) {
        Some((named, _)) => Refusal(Error::new(Kind::NotFound, "run_not_found", format!("No project on this computer has the key {named}.")).next("cozy run ls --all")),
        // A bare number outside any project's folder: run numbers are a project's (cl-1028).
        None if project.is_none() && key.parse::<u64>().is_ok() => Refusal(Error::new(Kind::NotFound, "run_not_found",
            format!("Run {key} is a project's number: run this in its project's folder, or name it KEY-{key}.")).next("cozy run ls --all")),
        None => refuse(Kind::NotFound, "run_not_found", "There's no such run."),
    })?;
    if project.is_none() || row.target == ::api::calcifer::hub::job::COZY_UPDATE { api.calcifer.remember_maintenance_run(row.id.as_str()); }
    Ok(row)
}

/// Run `id` of `project` as it stands, for who waits for its end and may have missed it. An error if the project was locked, its
/// folder isn't where it was, or the run was deleted.
pub(crate) async fn as_it_stands(api: &Arc<Api>, project: Option<&str>, id: &RunId) -> Result<Run, Error> {
    let row = find_scoped(api, project, id.as_str()).await.map_err(|refusal| refusal.0)?;
    api.calcifer.record(&row).map_err(|e| Refusal::from(e).0)
}

#[derive(Default, Deserialize)]
pub(crate) struct Listing {
    status: Option<Status>,
    /// A prefix of the runs' target (`org/pkg`).
    package: Option<String>,
    /// A machine's name, former name or rental id, as a run's `--on` names it.
    machine: Option<String>,
    /// A project's id or name, or its folder on this computer: that project's runs.
    project: Option<String>,
    before: Option<u64>,
    limit: Option<u64>,
}

/// Runs newest first, and how many older ones match.
async fn list(State(_): State<Arc<Api>>, query: Result<Query<Listing>, QueryRejection>) -> Result<Json<RunList>, Refusal> {
    let Query(listing) = query?;
    if listing.project.is_some() { return Err(refuse(Kind::Usage, "project_context_required", "Ask the project for its runs instead.")); }
    // Runs are kept in their projects (cl-1028); Calcifer's jobs are its machines' (`GET /v1/machines`).
    Err(Refusal(Error::new(Kind::Usage, "not_in_a_project", "Runs are kept in their projects. Ask a project for its runs.").next("cozy run ls --all")))
}

pub(crate) async fn project_list(State(api): State<Arc<Api>>, Path(project): Path<String>, query: Result<Query<Listing>, QueryRejection>) -> Result<Json<RunList>, Refusal> {
    list_scoped(&api, &project, query?.0).await
}

async fn list_scoped(api: &Arc<Api>, project: &str, listing: Listing) -> Result<Json<RunList>, Refusal> {
    let journal = crate::store::RunStore::Project(api.projects.store(api, project).await.map_err(|error| {
        if !matches!(error.code.as_str(), "project_locked" | "project_busy" | "project_unknown") {
            warn!(code = %error.code, "cannot open a project for run listing");
        }
        Refusal(error)
    })?);
    let named = match &listing.machine {
        Some(text) => match api.machines.named(text).map_err(Refusal)? {
            Some(row) => Some(row),
            // Its runs are listed while it is off.
            None if text.eq_ignore_ascii_case("local") => None,
            None => return Err(Refusal(machines::not_found(text))),
        },
        None => None,
    };
    let machine = (named.as_ref().map(|row| row.name.clone())).or_else(|| listing.machine.as_ref().map(|_| "local".to_owned()));
    let (rows, older, mut unreadable) = journal.runs(&RunFilter {
        status: listing.status,
        target: listing.package.clone(),
        machine: machine.clone(),
        out_dir: None,
        before: listing.before,
        limit: listing.limit.unwrap_or(50).clamp(1, 1000),
    })?;
    let mut runs = Vec::with_capacity(rows.len());
    for row in &rows {
        match api.calcifer.record(row) {
            Ok(run) => runs.push(run),
            Err(e) => {
                let code = Refusal::from(e).0.into_code();
                warn!(code = %code, "skipping unreadable run in project listing");
                unreadable.push("run_unavailable".into());
            }
        }
    }
    Ok(Json(RunList { runs, older, machine, unreadable, others: vec![] }))
}

#[derive(Deserialize)]
pub(crate) struct Detail {
    detail: Option<String>,
}

/// The run; `?detail=full` adds its measurements and settled calls.
pub(crate) async fn show(
    State(api): State<Arc<Api>>,
    Path(path): Path<RunPath>,
    query: Result<Query<Detail>, QueryRejection>,
) -> Result<Json<Run>, Refusal> {
    let key = path.key();
    let row = find_scoped(&api, path.project(), key).await?;
    if query?.0.detail.as_deref() != Some("full") {
        return Ok(Json(api.calcifer.record(&row)?));
    }
    let mut run = api.calcifer.row_store(&row)?.detail(&row)?;
    let record = api.calcifer.record(&row)?;
    (run.waiting, run.progress, run.queue_position, run.gpu, run.gpu_width) =
        (record.waiting, record.progress, record.queue_position, record.gpu, record.gpu_width);
    (run.name, run.project, run.project_id, run.stalled) = (record.name, record.project, record.project_id, record.stalled);
    let prompt = if row.kind == api::calcifer::Kind::Call { api.calcifer.prompt(&row)? } else { Default::default() };
    run.request = crate::runs::asked(&row, &prompt).map(|asked| api::calcifer::RunAsked { prompt: prompt.asked, ..asked });
    run.report = crate::runs::report::of(&run);
    Ok(Json(run))
}

/// 202 with the run asked to stop; 200 when it had already ended.
pub(crate) async fn cancel(
    State(api): State<Arc<Api>>,
    Path(path): Path<RunPath>,
) -> Result<(StatusCode, Json<Run>), Refusal> {
    let key = path.key();
    let row = find_scoped(&api, path.project(), key).await?;
    if row.state == RunState::Settled {
        return Ok((StatusCode::OK, Json(api.calcifer.record(&row)?)));
    }
    let run = api.calcifer.cancel(&row.id)?;
    let run =
        run.ok_or_else(|| refuse(Kind::NotFound, "run_not_found", format!("There's no run {key}.")))?;
    Ok((StatusCode::ACCEPTED, Json(run)))
}

/// `GET /v1/appearance` (cl-1097): how the page looks everywhere, for every page of this Calcifer; null until it's set.
async fn appearance(State(api): State<Arc<Api>>) -> Result<Json<Option<api::calcifer::Appearance>>, Refusal> {
    api.calcifer.store().appearance().map(Json).map_err(|e| Refusal(Error::internal("calcifer_store", e.to_string())))
}

/// `PUT /v1/appearance` (cl-1097): every page hears it; a project with its own keeps that.
async fn set_appearance(State(api): State<Arc<Api>>, body: Result<axum::body::Bytes, BytesRejection>) -> Result<Json<api::calcifer::Appearance>, Refusal> {
    let asked: api::calcifer::Appearance = parse(&body?)?;
    asked.check().map_err(|why| Refusal(Error::new(Kind::Usage, "appearance_invalid", why)))?;
    api.calcifer.store().set_appearance(&asked).map_err(|e| Refusal(Error::internal("calcifer_store", e.to_string())))?;
    crate::events::appearance(&asked);
    Ok(Json(asked))
}

/// Stops Calcifer after its encrypted mounts close. Busy views refuse without losing custody.
/// Machines keep what they accepted, and the next Calcifer resumes what is owed.
async fn down(State(api): State<Arc<Api>>) -> Result<Json<Down>, Refusal> {
    let owed = api.down().await.map_err(Refusal)?;
    Ok(Json(Down {
        stopping: true,
        owed,
    }))
}

async fn status(State(api): State<Arc<Api>>) -> Result<Json<CalciferStatus>, Refusal> {
    let hub = crate::hub::origin(&api, None)?;
    Ok(Json(CalciferStatus {
        version: ::api::VERSION.into(),
        os: std::env::consts::OS.into(),
        local_usable: platform::Os::CURRENT.local_inference(),
        signed_in: ::api::hub::DeviceKey::is_valid_on_disk(&hub.device_key(api.machines.hubs.home())),
        heap_bytes: platform::heap::held(),
        home: api.machines.user_home.clone(),
        os_user: crate::loopback::own().map(ToString::to_string).unwrap_or_default(),
    }))
}

/// `POST /v1/sidecars/provision` (`cl-1370`): installs or refreshes local GPU sidecars through
/// Engine's single shared sidecar installer under `~/.cozy/sidecars/.install.lock`.
async fn provision_sidecars(
    State(api): State<Arc<Api>>,
    body: Result<axum::body::Bytes, BytesRejection>,
) -> Result<Json<api::sidecars::ProvisionOutcome>, Refusal> {
    let opts: api::sidecars::ProvisionOptions = parse(&body?)?;
    let home = api.machines.hubs.home().clone();
    let exe = platform::exe::running()
        .or_else(|_| std::env::current_exe())
        .ok();
    let outcome = engine::provision_local_sidecars(&home, exe.as_deref(), &opts)
        .await
        .map_err(Refusal)?;
    Ok(Json(outcome))
}

/// Who uses this Calcifer now (cl-962): a `cozy` of another version restarts it only when no page, run or other client does.
async fn activity(State(api): State<Arc<Api>>, headers: axum::http::HeaderMap) -> Result<Json<CalciferActivity>, Refusal> {
    // Calcifer's own runs and each open project's, from their journals.
    let counts = api.calcifer.each_store(|store| Ok((store.unsettled()?.len(), store.unsettled_here()?.len()))).map_err(store_refusal)?;
    let own: usize = counts.iter().map(|(_, here)| here).sum();
    let runs = counts.iter().map(|(runs, _)| runs).sum::<usize>() + own;
    // `local`'s engine runs in this process. A run not sent to it yet outlives a restart.
    let local: u32 = api.calcifer.each_store(|store| store.working("local")).map_err(store_refusal)?.into_iter().sum();
    let here = own + local as usize;
    let asker = headers.get(PROCESS_HEADER).and_then(|value| value.to_str().ok()).unwrap_or_default();
    Ok(Json(CalciferActivity {
        version: ::api::VERSION.into(),
        pages: api.activity.pages.load(Ordering::Relaxed),
        runs: u32::try_from(runs).unwrap_or(u32::MAX),
        here: u32::try_from(here).unwrap_or(u32::MAX),
        requests: api.activity.requests.load(Ordering::Relaxed),
        others_request_ms: api.activity.others(asker),
        now_ms: crate::store::now_ms(),
    }))
}

fn store_refusal(e: StoreError) -> Refusal {
    refuse(Kind::Internal, "store_unreadable", e.to_string())
}

/// Each client's newest request, by the process it names (`PROCESS_HEADER`; a page is `page`, a client that names none ``), the
/// requests being served, and the pages' open streams.
#[derive(Default)]
struct Activity {
    pages: Arc<AtomicU32>,
    requests: Arc<AtomicU32>,
    seen: Mutex<HashMap<String, i64>>,
}

/// One of `Activity`'s counts, held while this lives.
pub(crate) struct Counted(Arc<AtomicU32>);

impl Counted {
    fn of(count: &Arc<AtomicU32>) -> Self {
        count.fetch_add(1, Ordering::Relaxed);
        Self(count.clone())
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Activity {
    /// Clients kept: the newest this many.
    const KEPT: usize = 64;

    fn note(&self, client: &str) {
        let mut seen = self.seen.lock().expect("activity");
        seen.insert(client.to_owned(), crate::store::now_ms());
        if seen.len() > Self::KEPT
            && let Some(oldest) = seen.iter().min_by_key(|(_, at)| **at).map(|(client, _)| client.clone())
        {
            seen.remove(&oldest);
        }
    }

    fn others(&self, asker: &str) -> Option<i64> {
        let seen = self.seen.lock().expect("activity");
        seen.iter().filter(|(client, _)| asker.is_empty() || client.as_str() != asker).map(|(_, at)| *at).max()
    }

    /// `response`, an open SSE stream (page or CLI), counted while its body lives so another
    /// cozy version will not auto-restart Calcifer mid-stream.
    fn held_open(&self, response: Response) -> Response {
        let open = Counted::of(&self.pages);
        let (parts, body) = response.into_parts();
        let body = Body::from_stream(body.into_data_stream().map(move |chunk| {
            let _open = &open;
            chunk
        }));
        Response::from_parts(parts, body)
    }
}

pub(crate) async fn unknown_route(method: Method, uri: Uri) -> Refusal {
    refuse(
        Kind::NotFound,
        "unknown_route",
        format!("Calcifer serves no {method} {}", uri.path()),
    )
}

#[derive(Deserialize)]
pub(crate) struct Resume {
    #[serde(default)]
    starting_after: u64,
}

/// The run's events from `starting_after`: what the store holds after it, the latest live
/// events, then the broadcast as it happens. Durable events go out in the store's order, whatever order
/// they were announced in, so the last `id:` says that everything up to it was sent. The stream ends after the
/// run's terminal event once each of its outputs has landed or carries an `export_error`; Calcifer
/// stopping ends it without one (reconnect from the last `id:`, as `Last-Event-ID` or `?starting_after=`).
pub(crate) async fn events(
    State(api): State<Arc<Api>>,
    Path(path): Path<RunPath>,
    headers: axum::http::HeaderMap,
    query: Result<Query<Resume>, QueryRejection>,
) -> Result<Sse<KeepAliveStream<BoxStream<'static, Result<sse::Event, Infallible>>>>, Refusal> {
    let Query(Resume { starting_after }) = query?;
    let last = headers.get("last-event-id").and_then(|v| v.to_str().ok()?.trim().parse::<u64>().ok());
    let starting_after = starting_after.max(last.unwrap_or(0));
    let key = path.key();
    // Subscribed first: whatever happens after the store is read is in the tail.
    let tail = api.calcifer.subscribe();
    let row = find_scoped(&api, path.project(), key).await?;
    let mut pending = VecDeque::from(
        api.calcifer.row_store(&row)?.events_after(row.id.as_str(), starting_after)?,
    );
    // Replayed events use the live GPU without giving another project's rows a live tail.
    for event in &mut pending {
        if let Event::Created { run, .. } | Event::Queued { run, .. } | Event::InProgress { run, .. } = event {
            api.calcifer.live_gpu(run);
        }
    }
    let owner = api.calcifer.row_owner(&row)?;
    let named = crate::project_of(&row);
    let inert = owner.as_ref().is_some_and(|owner| owner.project_id() != row.owner);
    if !inert { pending.extend(api.calcifer.live(&row.id)); }
    let vault_revoked = crate::project::vault::subscribe_revoked();
    let vault_token = crate::project::vault::readable_token(&row.out_dir);
    let follow = Follow {
        owner,
        named,
        inert,
        vault_revoked: vault_token.is_some().then_some(vault_revoked),
        vault_token,
        _following: (row.state != RunState::Settled).then(|| crate::project::vault::following(&row.out_dir)).flatten(),
        id: row.id,
        pending,
        last: starting_after,
        heard: Heard::default(),
        ended: row.state == RunState::Settled,
        tail,
        stop: api.stop.subscribe(),
        calcifer: api.calcifer.clone(),
    };
    let stream = futures_util::stream::unfold(follow, Follow::next);
    Ok(Sse::new(stream.boxed()).keep_alive(KeepAlive::default()))
}

/// One SSE subscriber's place in its run's stream.
struct Follow {
    owner:Option<crate::project::RunOwner>,
    /// Its project's id and name, which each record it sends names as GET's does: the store's records name none.
    named: Option<(String, String)>,
    inert:bool,
    vault_token: Option<Arc<std::sync::atomic::AtomicBool>>,
    vault_revoked: Option<watch::Receiver<u64>>,
    /// A run still going, followed: its encrypted project stays unlocked meanwhile.
    _following: Option<crate::project::vault::Following>,
    id: RunId,
    pending: VecDeque<Event>,
    /// The highest sequence number sent; a durable event at or below it is already known.
    last: u64,
    /// The words it was sent.
    heard: Heard,
    /// The run has ended (its terminal event was sent, or it had ended when the stream opened).
    ended: bool,
    tail: broadcast::Receiver<(RunId, Event)>,
    stop: watch::Receiver<bool>,
    calcifer: Arc<Calcifer>,
}

impl Follow {
    fn store(&self)->crate::store::Result<crate::store::RunStore<'_>> {match &self.owner {Some(owner)=>owner.store().map(crate::store::RunStore::Project),None=>Ok(crate::store::RunStore::Maintenance(self.calcifer.maintenance_store()))}}

    /// The durable events after the last one sent and before `before`, in the store's order.
    fn stored(&self, before: u64) -> crate::store::Result<Vec<Event>> {
        let mut events = self.store()?.events_after(self.id.as_str(), self.last)?;
        events.retain(|event| event.sequence_number().is_some_and(|n| n < before));
        for event in &mut events {
            if let Event::Created { run, .. }
                | Event::Queued { run, .. }
                | Event::InProgress { run, .. } = event
            {
                self.calcifer.live_gpu(run);
            }
        }
        Ok(events)
    }

    /// Recovers missed durable events and live streamed text after `RecvError::Lagged` without
    /// losing or duplicating `output_text.delta` bytes.
    fn recover_after_lag(&mut self) -> crate::store::Result<()> {
        let mut events = self.stored(u64::MAX)?;
        let terminal_pos = events.iter().position(Event::is_terminal);
        match terminal_pos {
            None => {
                self.pending.extend(events);
                self.pending.extend(self.calcifer.live(&self.id));
            }
            Some(pos) => {
                let tail_events = events.split_off(pos);
                self.pending.extend(events);
                let live_text = self.calcifer.live_text(&self.id);
                if !live_text.is_empty() {
                    self.pending.extend(live_text);
                } else if let Some(Event::Completed { run, .. }) = tail_events.first() {
                    for (item_id, text) in crate::responses::answers(run.result.as_ref()) {
                        let output_index = item_id
                            .split_once('/')
                            .and_then(|(_, n)| n.parse::<u32>().ok())
                            .map_or(0, |n| n.saturating_sub(1));
                        // One that isn't what it heard is the terminal event's to say.
                        let heard = self.heard.words(&item_id);
                        if !heard.is_empty() && text.starts_with(heard) {
                            self.pending.push_back(Event::OutputTextDelta {
                                attempt: self.heard.attempt(),
                                output_index,
                                item_id,
                                delta: text,
                                part_index: Some(0),
                                sequence: Some(0),
                                byte_offset: Some(0),
                            });
                        }
                    }
                }
                self.pending.extend(tail_events);
            }
        }
        Ok(())
    }

    async fn next_event(&mut self) -> Option<(Option<u64>, Event)> {
        loop {
            if self.vault_token.as_ref().is_some_and(|token| !token.load(std::sync::atomic::Ordering::Acquire)) { return None; }
            if let Some(mut event) = self.pending.pop_front() {
                match self.heard.hear(&mut event) {
                    News::On | News::Over => {}
                    News::Known => continue,
                    // Every word so far, this event's too, is said from its start. None are held of a run that ended, whose result
                    // says them.
                    News::Missed => {
                        for event in self.calcifer.live_text(&self.id).into_iter().rev() {
                            self.pending.push_front(event);
                        }
                        continue;
                    }
                }
                if let (Some((id, name)), Event::Created { run, .. } | Event::Queued { run, .. } | Event::InProgress { run, .. }
                    | Event::Completed { run, .. } | Event::Failed { run, .. } | Event::Canceled { run, .. }) = (&self.named, &mut event)
                {
                    (run.project_id, run.project) = (Some(id.clone()), Some(name.clone()));
                }
                self.ended |= event.is_terminal();
                let id = if let Some(sequence) = event.sequence_number() {
                    if sequence <= self.last {
                        continue;
                    }
                    self.last = sequence;
                    Some(sequence)
                } else {
                    None
                };
                return Some((id, event));
            }
            if self.inert { return None; }
            // An ended run's stream waits only for its outputs to land (or a store it cannot read), and says what is stored
            // but not announced yet.
            if self.ended {
                let owed = self.store().and_then(|store| store.outputs_to_export(self.id.as_str()));
                if !owed.is_ok_and(|outputs| !outputs.is_empty()) {
                    self.pending.extend(self.stored(u64::MAX).unwrap_or_default());
                    if self.pending.is_empty() {
                        return None;
                    }
                    continue;
                }
            }
            let received = tokio::select! {
                received = self.tail.recv() => received,
                _ = async {
                    match (self.vault_token.as_ref(), self.vault_revoked.as_mut()) {
                        (Some(token), Some(revoked)) => {
                            while token.load(std::sync::atomic::Ordering::Acquire) {
                                if revoked.changed().await.is_err() {
                                    std::future::pending::<()>().await;
                                }
                            }
                        }
                        _ => std::future::pending::<()>().await,
                    }
                } => return None,
                _ = self.stop.wait_for(|stop| *stop) => return None,
            };
            match received {
                Ok((id, event)) if id == self.id => {
                    // Two tasks can announce in another order than they stored: a file can land before the run's end is
                    // announced (cr-571). What this event skips goes first.
                    if let Some(n) = event.sequence_number().filter(|n| *n > self.last + 1) {
                        match self.stored(n) {
                            Ok(skipped) => self.pending.extend(skipped),
                            Err(e) => {
                                warn!(run = %self.id, "the event stream cannot catch up: {e}");
                                return None;
                            }
                        }
                    }
                    self.pending.push_back(event);
                }
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    if let Err(e) = self.recover_after_lag() {
                        warn!(run = %self.id, "the event stream cannot catch up: {e}");
                        return None;
                    }
                }
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    }

    async fn next(mut self) -> Option<(Result<sse::Event, Infallible>, Self)> {
        let (id, event) = self.next_event().await?;
        let mut sent = sse::Event::default();
        if let Some(sequence) = id {
            sent = sent.id(sequence.to_string());
        }
        let data = serde_json::to_string(&event).expect("an event serializes");
        Some((Ok(sent.data(data)), self))
    }
}

#[cfg(test)]
mod no_store_tests {
    use super::*;

    fn header_str<'a>(response: &'a reqwest::Response, name: &str) -> Option<&'a str> {
        response.headers().get(name).and_then(|value| value.to_str().ok())
    }

    #[tokio::test]
    async fn preserves_immutable_built_assets_while_forcing_no_store_on_html_and_v1() {
        let app = Router::new()
            .route("/", get(|| async { "<!doctype html>" }))
            .route(
                "/assets/index-abc123.js",
                get(|| async {
                    ([(header::CACHE_CONTROL, crate::files::IMMUTABLE)], "console.log(1)")
                }),
            )
            .route(
                "/assets/dev.js",
                get(|| async { ([(header::CACHE_CONTROL, "no-store")], "dev") }),
            )
            .route("/assets/missing.js", get(|| async { StatusCode::NOT_FOUND }))
            .route("/v1/status", get(|| async { "{}" }))
            .route(
                "/v1/projects/p1/files/abc",
                get(|| async { ([(header::CACHE_CONTROL, crate::files::IMMUTABLE)], "secret") }),
            )
            .layer(middleware::from_fn(no_store));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{address}");

        // Built hashed page asset keeps IMMUTABLE and gets no Pragma or CORP.
        let asset = client.get(format!("{base}/assets/index-abc123.js")).send().await.unwrap();
        assert_eq!(asset.status(), StatusCode::OK);
        let asset_cc = header_str(&asset, "cache-control").unwrap();
        assert_eq!(asset_cc, crate::files::IMMUTABLE);
        assert!(asset_cc.contains("immutable"));
        assert!(!asset_cc.contains("no-store"));
        assert_eq!(header_str(&asset, "pragma"), None);
        assert_eq!(header_str(&asset, "cross-origin-resource-policy"), None);

        // Dev-proxied /assets/* (marked no-store) and missing /assets/* stay private, no-store.
        for (path, expected_status) in [
            ("/assets/dev.js", StatusCode::OK),
            ("/assets/missing.js", StatusCode::NOT_FOUND),
        ] {
            let res = client.get(format!("{base}{path}")).send().await.unwrap();
            assert_eq!(res.status(), expected_status, "{path}");
            assert_eq!(header_str(&res, "cache-control"), Some("private, no-store"));
            assert_eq!(header_str(&res, "pragma"), Some("no-cache"));
        }

        // Root HTML stays private, no-store with no CORP.
        let index = client.get(format!("{base}/")).send().await.unwrap();
        assert_eq!(index.status(), StatusCode::OK);
        assert_eq!(header_str(&index, "cache-control"), Some("private, no-store"));
        assert_eq!(header_str(&index, "pragma"), Some("no-cache"));
        assert_eq!(header_str(&index, "cross-origin-resource-policy"), None);

        // JSON/API routes under /v1/* stay strictly private, no-store + CORP same-origin.
        let status_res = client.get(format!("{base}/v1/status")).send().await.unwrap();
        assert_eq!(status_res.status(), StatusCode::OK);
        assert_eq!(header_str(&status_res, "cache-control"), Some("private, no-store"));
        assert_eq!(header_str(&status_res, "pragma"), Some("no-cache"));
        assert_eq!(header_str(&status_res, "cross-origin-resource-policy"), Some("same-origin"));

        // Owner decision (2026-12-17, cl-1399 WL-3): plain-project content-addressed /files/* marked IMMUTABLE keep IMMUTABLE + CORP same-origin.
        let file_res = client.get(format!("{base}/v1/projects/p1/files/abc")).send().await.unwrap();
        assert_eq!(file_res.status(), StatusCode::OK);
        assert_eq!(header_str(&file_res, "cache-control"), Some(crate::files::IMMUTABLE));
        assert_eq!(header_str(&file_res, "pragma"), None);
        assert_eq!(header_str(&file_res, "cross-origin-resource-policy"), Some("same-origin"));

        server.abort();
    }
}

#[cfg(test)]
pub(crate) mod follow_tests {
    use super::*;
    use ::api::{
        calcifer::{Kind as RunKind, MachineKind, MachineState},
        machine as v1,
    };
    use crate::{
        compute_machine::tests::FakeMachine,
        link::Link,
        store::{MachineRow, NewRun, RunJournal, Task, Trust},
    };

    fn delta_ev(delta: &str, sequence: u64, byte_offset: u64) -> Event {
        Event::OutputTextDelta {
            attempt: 1,
            output_index: 0,
            item_id: "text".into(),
            delta: delta.into(),
            part_index: Some(0),
            sequence: Some(sequence),
            byte_offset: Some(byte_offset),
        }
    }

    pub(crate) fn accept_test_run(
        calcifer: &Calcifer,
        dir: &std::path::Path,
        byte: u8,
        key: &str,
    ) -> RunId {
        accept_run(calcifer, calcifer.maintenance_store(), None, v1::RunSpec::default(), dir, byte, key)
    }

    /// `accept_test_run` in `project`'s journal, asking `spec`.
    pub(crate) fn accept_run(
        calcifer: &Calcifer,
        store: &impl RunJournal,
        project: Option<String>,
        spec: v1::RunSpec,
        dir: &std::path::Path,
        byte: u8,
        key: &str,
    ) -> RunId {
        calcifer.maintenance_store().put_machine(&MachineRow {
            name: "pod-test".into(), kind: MachineKind::Rental, trust: Trust::Own,
            hub: String::new(), rental_id: None, endpoint: None, key: dir.join("pod.key"),
            state: MachineState::Ready, served: true, reason: None, tier: None,
        }).unwrap();
        let id = RunId::mint([byte; 12]);
        // A project's runs land in it.
        let out_dir = if project.is_some() { crate::project::landing(dir) } else { dir.join(key) };
        store.submit(key, key, NewRun {
            project, id: id.clone(), kind: RunKind::Call, target: "qwen3/write".into(),
            hub: None, machine: None, pinned: false, spec,
            out_dir, warnings: vec![], inputs: vec![], wants: None, agreed: None,
            stays: vec![], batch: String::new(), job: None, task: Task::None,
        }).unwrap();
        assert!(take(store, &id, "pod-test", "running"));
        id
    }

    /// `machine` takes run `id`, in `state` there. False: it was canceled first.
    fn take(store: &impl RunJournal, id: &RunId, machine: &str, state: &str) -> bool {
        store.place(id.as_str(), machine).unwrap();
        if !store.mark_sent(id.as_str(), machine).unwrap() {
            return false;
        }
        store
            .accept(
                id.as_str(),
                machine,
                &v1::RunState {
                    id: id.to_string(),
                    number: 1,
                    state: state.into(),
                    ..Default::default()
                },
            )
            .unwrap();
        true
    }

    /// The machine run `id` waits for takes it, in `state` there. False: it was canceled first.
    pub(crate) fn begin(calcifer: &Calcifer, id: &RunId, state: &str) -> bool {
        let store = calcifer.run_store(id.as_str()).unwrap();
        let machine = store.run(id.as_str()).unwrap().unwrap().machine.unwrap();
        take(&store, id, &machine, state)
    }

    /// Run `id`, which its machine prepared, waits `why` there, at `place` in its line if it only waits for its turn, as an engine says it.
    pub(crate) async fn waits(calcifer: &Calcifer, id: &RunId, why: &str, place: Option<u32>) {
        let queued = v1::RunState { id: id.to_string(), state: "queued".into(), waiting: why.into(), place, ..Default::default() };
        hear(calcifer, id, "preparing", vec![v1::Event::State(queued)]).await;
    }

    /// The same, and ends it with `outcome`.
    pub(crate) async fn answer(calcifer: &Calcifer, id: &RunId, outcome: v1::Outcome) -> bool {
        let taken = begin(calcifer, id, "running");
        if taken {
            tell(calcifer, id, vec![v1::Event::Outcome(outcome)]).await;
            // Its own driver still waits for the machine, and a lock waits for that one.
            calcifer.wake(id);
        }
        taken
    }

    /// Run `id`'s machine says `said` (thinking or not, and words) before it is lost, or before it ends with `result`.
    pub(crate) async fn attempt(
        calcifer: &Calcifer,
        id: &RunId,
        said: &[(bool, &str)],
        result: Option<serde_json::Value>,
    ) {
        let lost = result.is_none();
        say(calcifer, id, said, result).await;
        if lost {
            lose(calcifer, id);
        }
    }

    /// Run `id`'s machine is lost, and `pod-test` takes it again.
    pub(crate) fn lose(calcifer: &Calcifer, id: &RunId) {
        let store = calcifer.run_store(id.as_str()).unwrap();
        store.requeue_machine("pod-test", "it was lost", &|id| calcifer.unkept(id)).unwrap();
        assert!(take(&store, id, "pod-test", "running"));
    }

    /// Run `id`'s machine says `said`, and ends it with `result`.
    pub(crate) async fn say(calcifer: &Calcifer, id: &RunId, said: &[(bool, &str)], result: Option<serde_json::Value>) {
        let said = said.iter().map(|(thinking, words)| {
            let delta = v1::OutputTextDelta::new("text", 0, (*words).to_owned(), 0);
            if *thinking {
                v1::Event::ReasoningTextDelta(delta.reasoning())
            } else {
                v1::Event::OutputTextDelta(delta)
            }
        });
        let mut events: Vec<v1::Event> = said.collect();
        events.extend(result.as_ref().map(|result| {
            v1::Event::Outcome(v1::Outcome {
                status: "succeeded".into(),
                result: Some(v1::Json::parse(&result.to_string()).unwrap()),
                ..Default::default()
            })
        }));
        tell(calcifer, id, events).await;
    }

    /// Calcifer hears `events` of run `id`, which runs, from its machine.
    pub(crate) async fn tell(calcifer: &Calcifer, id: &RunId, events: Vec<v1::Event>) {
        let running = v1::Event::State(v1::RunState { id: id.to_string(), state: "running".into(), ..Default::default() });
        hear(calcifer, id, "running", std::iter::once(running).chain(events).collect()).await;
    }

    /// Calcifer hears `events` of run `id`, last known in `state`, from its machine.
    async fn hear(calcifer: &Calcifer, id: &RunId, state: &str, events: Vec<v1::Event>) {
        let events = futures_util::stream::iter((1u64..).zip(events).map(|(sequence, event)| {
            Ok(v1::RunEvent {
                sequence,
                at_ms: 1,
                event,
            })
        }));
        let row = calcifer.run_store(id.as_str()).unwrap().run(id.as_str()).unwrap().unwrap();
        let machine = row.machine.clone().unwrap();
        let link = Link::from_machine(Arc::new(FakeMachine::new(&machine)));
        let followed = calcifer
            .follow(
                &row,
                &machine,
                events,
                &link,
                &tokio::sync::Notify::new(),
                false,
                state.into(),
                row.spec.priority,
            )
            .await;
        if let Err(stop) = followed {
            panic!("{stop:?}");
        }
    }

    /// Nothing encrypts Calcifer's own database: no run's words go into it.
    #[tokio::test]
    async fn no_words_go_into_calcifers_own_database() {
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        let id = accept_test_run(&calcifer, dir.path(), 6, "k-own");
        attempt(&calcifer, &id, &[(true, "Hm."), (false, "The fox is quick")], None).await;
        assert!(!calcifer.live(&id).is_empty());
        assert!(calcifer.maintenance_store().words(id.as_str()).unwrap().1.is_empty());
    }

    /// A priority promotion written to SQLite while `deliver()`'s `admit` was in flight must be
    /// reconciled immediately on entering `follow()`, without waiting for a `wake` notification (`cl-1855`).
    #[tokio::test]
    async fn follow_reconciles_priority_promoted_during_deliver_window() {
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        let id = accept_test_run(&calcifer, dir.path(), 7, "k-promote-window");
        calcifer.promote_priority(&id, v1::Priority::Interactive);
        let row = calcifer.run_store(id.as_str()).unwrap().run(id.as_str()).unwrap().unwrap();
        let machine = row.machine.clone().unwrap();
        let fake = Arc::new(FakeMachine::new(&machine));
        let link = Link::from_machine(fake.clone());
        let events = futures_util::stream::iter([Ok(v1::RunEvent {
            sequence: 1,
            at_ms: 1,
            event: v1::Event::Outcome(v1::Outcome {
                status: "succeeded".into(),
                ..Default::default()
            }),
        })]);
        // Pass `sent_priority = Batch` (what `deliver()` sent before promotion landed in SQLite).
        calcifer
            .follow(
                &row,
                &machine,
                events,
                &link,
                &tokio::sync::Notify::new(),
                false,
                "queued".into(),
                v1::Priority::Batch,
            )
            .await
            .unwrap();
        assert_eq!(
            *fake.told.promoted.lock().unwrap(),
            vec![(row.sent_id().as_str().to_owned(), v1::Priority::Interactive)],
            "follow() must immediately forward promotions missed during deliver()"
        );
    }

    fn make_follow(
        calcifer: Arc<Calcifer>,
        id: RunId,
        pending: VecDeque<Event>,
        tail: broadcast::Receiver<(RunId, Event)>,
    ) -> (Follow, watch::Sender<bool>) {
        let (stop_tx, stop_rx) = watch::channel(false);
        let follow = Follow {
            owner: None, named: None, inert: false, vault_token: None, vault_revoked: None,
            _following: None, id, pending, last: 0, heard: Heard::default(),
            ended: false, tail, stop: stop_rx, calcifer,
        };
        (follow, stop_tx)
    }

    fn assert_contiguous(deltas: &[(u64, String)], expected: &str) {
        let mut expected_off = 0u64;
        let mut reconstructed = String::new();
        for (off, chunk) in deltas {
            assert_eq!(*off, expected_off, "non-contiguous byte_offset in {deltas:?}");
            expected_off += chunk.len() as u64;
            reconstructed.push_str(chunk);
        }
        assert_eq!(reconstructed, expected);
    }

    #[tokio::test]
    async fn follow_reconnect_dedups_snapshot_broadcast_overlap_and_preserves_utf8_offsets() {
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        let id = accept_test_run(&calcifer, dir.path(), 1, "k-overlap");

        // Pre-reconnect committed text: 348 ASCII bytes + 4-byte emoji = 352 bytes.
        let mut text = format!("{}🌍", "a".repeat(348));
        assert_eq!(text.len(), 352);
        calcifer.push_words_for_test(&id, 1, &text);

        // Exact `events()` race window: subscribe to broadcast FIRST, commit 3-byte delta "###"
        // into both `live.text` (355 bytes) and `tail` ([off=352, len=3]), then snapshot `live()`.
        let tail = calcifer.subscribe();
        text.push_str("###");
        assert_eq!(text.len(), 355);
        calcifer.push_words_for_test(&id, 1, &text);

        let pending = VecDeque::from(calcifer.live(&id));
        let (mut follow, stop_tx) = make_follow(calcifer.clone(), id.clone(), pending, tail);

        // Fresh multi-byte UTF-8 emoji delta right after snapshot boundary (`off=355..359`).
        text.push('🚀');
        assert_eq!(text.len(), 359);
        calcifer.push_words_for_test(&id, 1, &text);

        let mut deltas = Vec::new();
        while deltas.len() < 2 {
            let (_, ev) = follow.next_event().await.expect("expected event");
            if let Event::OutputTextDelta { delta, byte_offset, .. } = ev {
                deltas.push((byte_offset.expect("byte_offset"), delta));
            }
        }
        assert_eq!(deltas[0].0, 0);
        assert_eq!(deltas[0].1.len(), 355);
        assert!(deltas[0].1.ends_with("🌍###"));
        assert_eq!(deltas[1], (355, "🚀".to_owned()));

        // Partial emoji overlap (`off=355, "🚀🎉!"` -> trims to `off=359, "🎉!"`),
        // misaligned mid-emoji offset (`off=357`, `skip=7` inside `🎉` -> safely discarded),
        // and final contiguous tail (`off=364, " ok"`).
        follow.pending.push_back(delta_ev("🚀🎉!", 90, 355));
        follow.pending.push_back(delta_ev("🚀🎉!", 91, 357));
        follow.pending.push_back(delta_ev(" ok", 92, 364));

        while deltas.len() < 4 {
            let (_, ev) = follow.next_event().await.expect("expected event");
            if let Event::OutputTextDelta {
                delta, byte_offset, ..
            } = ev
            {
                deltas.push((byte_offset.expect("byte_offset"), delta));
            }
        }
        let _ = stop_tx.send(true);

        assert_contiguous(&deltas, &format!("{}🌍###🚀🎉! ok", "a".repeat(348)));
    }

    /// What a follower that was there from the start reads: each piece's attempt, whether it is thinking, its byte and its words.
    async fn read_over(
        first: &[(bool, &str)],
        second: &[(bool, &str)],
        answer: &str,
    ) -> Vec<(u32, bool, u64, String)> {
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        let id = accept_test_run(&calcifer, dir.path(), 3, "k-again");
        let (mut follow, _stop) = make_follow(
            calcifer.clone(),
            id.clone(),
            VecDeque::new(),
            calcifer.subscribe(),
        );
        attempt(&calcifer, &id, first, None).await;
        attempt(
            &calcifer,
            &id,
            second,
            Some(serde_json::json!({ "text": answer })),
        )
        .await;
        let mut read = vec![];
        while let Some((_, event)) = follow.next_event().await {
            match event {
                Event::OutputTextDelta {
                    attempt,
                    delta,
                    byte_offset,
                    ..
                } => read.push((attempt, false, byte_offset.unwrap(), delta)),
                Event::ReasoningTextDelta {
                    attempt,
                    delta,
                    byte_offset,
                    ..
                } => read.push((attempt, true, byte_offset, delta)),
                _ => {}
            }
        }
        read
    }

    #[tokio::test]
    async fn a_run_sent_again_starts_its_words_over_unless_they_are_the_same() {
        let read = read_over(
            &[(false, "The fox"), (false, " is")],
            &[(false, "A cat"), (false, " sat down")],
            "A cat sat down",
        )
        .await;
        let the = |attempt, at, words: &str| (attempt, false, at, words.to_owned());
        assert_eq!(
            read,
            [
                the(1, 0, "The fox"),
                the(1, 7, " is"),
                the(2, 0, "A cat"),
                the(2, 5, " sat down")
            ]
        );

        let read = read_over(
            &[(false, "The fox")],
            &[(false, "The"), (false, " fox is"), (false, " red")],
            "The fox is red",
        )
        .await;
        assert_eq!(
            read,
            [the(1, 0, "The fox"), the(1, 7, " is"), the(1, 10, " red")]
        );

        // It thought less, and then answered: the first's thinking isn't what led to this answer.
        let read = read_over(
            &[(true, "a fox? no")],
            &[(true, "a fox"), (false, "Yes")],
            "Yes",
        )
        .await;
        let thought = |attempt, words: &str| (attempt, true, 0, words.to_owned());
        assert_eq!(
            read,
            [
                thought(1, "a fox? no"),
                thought(2, "a fox"),
                the(2, 0, "Yes")
            ]
        );
    }

    #[tokio::test]
    async fn follow_recovers_streamed_text_across_broadcast_lag_and_completion_without_loss_or_duplication() {
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        let id = accept_test_run(&calcifer, dir.path(), 2, "k-lag");

        let (tx, tail) = broadcast::channel::<(RunId, Event)>(4);
        let (mut follow, _stop_tx) = make_follow(calcifer.clone(), id.clone(), VecDeque::new(), tail);

        // Initial emitted prefix: "Hello 🌍" (10 bytes: 6 + 4).
        let mut live_text = "Hello 🌍".to_owned();
        calcifer.push_words_for_test(&id, 1, &live_text);
        tx.send((id.clone(), delta_ev(&live_text, 0, 0))).unwrap();

        let mut deltas = Vec::new();
        let (_, first) = follow.next_event().await.expect("first delta");
        let Event::OutputTextDelta { delta, byte_offset, .. } = first else {
            panic!("expected OutputTextDelta, got {first:?}");
        };
        deltas.push((byte_offset.expect("byte_offset"), delta));

        // Overflow power-of-two capacity-4 channel with 5 deltas: #1 (" world", 10..16) is dropped
        // (Lagged(1)), #2..#4 ("! ", "🎉", "✨", 16..25) stay buffered and overlap `live()`, while
        // #5 (" ok", 25..28) arrives fresh past `live()` (which holds 25 bytes).
        for (seq, chunk) in [(1u64, " world"), (2, "! "), (3, "🎉"), (4, "✨")] {
            let off = live_text.len() as u64;
            live_text.push_str(chunk);
            calcifer.push_words_for_test(&id, 1, &live_text);
            tx.send((id.clone(), delta_ev(chunk, seq, off))).unwrap();
        }
        assert_eq!(live_text.len(), 25);
        tx.send((id.clone(), delta_ev(" ok", 5, 25))).unwrap();

        // Lag recovery emits `[10..25] " world! 🎉✨"`, discards overlapping #2..#4, then emits
        // fresh `#5` at `[25..28] " ok"`.
        while deltas.len() < 3 {
            let (_, ev) = follow.next_event().await.expect("lag-recovered event");
            if let Event::OutputTextDelta { delta, byte_offset, .. } = ev {
                deltas.push((byte_offset.expect("byte_offset"), delta));
            }
        }
        assert_eq!(deltas[1], (10, " world! 🎉✨".to_owned()));
        assert_eq!(deltas[2], (25, " ok".to_owned()));

        // Second lag across completion AFTER the driver clears `live`: recovers final suffix
        // " done!" (`[28..34]`) from settled `run.result` BEFORE emitting `Completed`.
        live_text.push_str(" ok done!");
        calcifer.clear_live_for_test(&id);
        let outcome = v1::Outcome {
            status: "succeeded".into(),
            result: Some(v1::Json::parse(&serde_json::json!({"text": live_text}).to_string()).unwrap()),
            ..Default::default()
        };
        let settled = calcifer.maintenance_store().settle(id.as_str(), &outcome, 10).unwrap();
        assert!(settled.iter().any(Event::is_terminal));
        for seq in 10u64..15 {
            let _ = tx.send((id.clone(), delta_ev("ignored", seq, 0)));
        }

        let mut saw_completed = false;
        while let Some((_, ev)) = follow.next_event().await {
            match ev {
                Event::OutputTextDelta { delta, byte_offset, .. } => {
                    assert!(!saw_completed, "text delta must arrive before Completed");
                    deltas.push((byte_offset.expect("byte_offset"), delta));
                }
                Event::Completed { .. } => saw_completed = true,
                _ => {}
            }
        }
        assert!(saw_completed, "expected Completed terminal event");
        assert_contiguous(&deltas, "Hello 🌍 world! 🎉✨ ok done!");
    }

    /// A follower reads the run's end and its saved file in the store's order, to the stream's own end, however the two tasks that
    /// announce them come out (cr-571): over HTTP, as `cozy run` and the SDKs read it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_follower_reads_the_end_and_the_saved_file_in_whatever_order_they_are_announced() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(&dir.path().join("cozy"));
        home.open().unwrap();
        std::fs::create_dir_all(home.calcifer()).unwrap();
        let calcifer = Calcifer::open(&home.calcifer()).unwrap();
        let config = ::api::config::Config {
            hub_url: ::api::config::Origin::parse("http://127.0.0.1:9").unwrap(),
            ..Default::default()
        };
        let machines = crate::machines::Machines::start(calcifer.clone(), home, dir.path(), &config);
        let app = router(Api::new(calcifer.clone(), machines, "follow-test")).into_make_service_with_connect_info::<crate::loopback::Peer>();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let open = async |id: &RunId, after: u64| {
            let url = format!("{base}/v1/runs/{id}/events?starting_after={after}");
            client.get(url).bearer_auth("follow-test").send().await.unwrap().error_for_status().unwrap()
        };
        // Each event's number and type, to the stream's end.
        let read = async |mut stream: reqwest::Response| {
            let mut text = String::new();
            let all = async { while let Some(bytes) = stream.chunk().await.unwrap() { text.push_str(std::str::from_utf8(&bytes).unwrap()) } };
            tokio::time::timeout(std::time::Duration::from_secs(20), all).await.expect("the stream never ended");
            let events = text.lines().filter_map(|line| line.strip_prefix("data:")).map(|data| serde_json::from_str::<serde_json::Value>(data).unwrap());
            events.filter_map(|event| Some((event["sequence_number"].as_u64()?, event["type"].as_str()?.to_owned()))).collect::<Vec<_>>()
        };
        let mut wrong = vec![];
        for (byte, steps) in [
            (21, ["store end", "say end", "store file", "say file"]),
            (22, ["store end", "store file", "say end", "say file"]),
            (23, ["store end", "store file", "say file", "say end"]),
        ] {
            let id = accept_test_run(&calcifer, dir.path(), byte, &format!("k-{byte}"));
            let stream = open(&id, 0).await;
            let outcome = v1::Outcome {
                status: "succeeded".into(),
                outputs: vec![v1::Product {
                    output: "image".into(), rev: 1, length: 3, digest: format!("sha256:{}", "c".repeat(64)),
                    media_type: "image/png".into(), ..Default::default()
                }],
                ..Default::default()
            };
            let store = calcifer.maintenance_store();
            let (mut ended, mut saved) = (vec![], vec![]);
            for step in steps {
                match step {
                    "store end" => ended = store.settle(id.as_str(), &outcome, 1).unwrap(),
                    "store file" => saved = store.exported(id.as_str(), "image", 0, 1, &dir.path().join("image.png"), Default::default()).unwrap().unwrap().0,
                    "say end" => calcifer.publish(&id, ended.clone()),
                    _ => calcifer.publish(&id, saved.clone()),
                }
            }
            let events = read(stream).await;
            let last: Vec<&str> = events.iter().rev().take(2).rev().map(|(_, kind)| kind.as_str()).collect();
            // Its last number covers all of it: a follower that comes back has nothing left to read.
            let again = read(open(&id, events.last().unwrap().0).await).await;
            if last != ["run.completed", "output_item.landed"] || !events.is_sorted_by(|a, b| a.0 < b.0) || !again.is_empty() {
                wrong.push(format!("{steps:?}: {events:?}, then {again:?}"));
            }
        }
        server.abort();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
