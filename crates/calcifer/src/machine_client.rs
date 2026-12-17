//! Calcifer's client of one machine's API (`api::machine`). TLS admits exactly the machine's
//! pinned leaf. Control calls and SSE share one HTTP/2 connection; bulk bytes go on [`Bulk`]
//! HTTP/1.1 connections of their own, so parts and ranges move side by side on separate TCP connections. Nothing here
//! judges the machine by its silence: a busy one answers late, never wrongly. Every connection
//! carries TCP keepalive, which the peer's kernel answers however busy its process is, so only a
//! host or path that is gone ends one; bulk callers judge their lanes by measured progress. With a
//! stream open, an HTTP/2 PING its server's connection task answers (however busy its work is):
//! an engine that can't exit (cl-977) leaves its connections open in the kernel, and only an
//! unanswered PING ends them, so its runs are attached again at the service after it.
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex, RwLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use bytes::Bytes;
use futures_util::{Stream, StreamExt as _, TryStreamExt as _};
use reqwest::{Method, RequestBuilder, Response, StatusCode, header};
use rustls::{
    DigitallySignedStruct, SignatureScheme,
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::{CryptoProvider, verify_tls12_signature, verify_tls13_signature},
    pki_types::{CertificateDer, ServerName, UnixTime},
};
use serde::de::DeserializeOwned;
use sha2::{Digest as _, Sha256};
use url::Url;

use api::{
    error::{Envelope, Kind},
    machine::{
        CLIENT_KEM, Event, GpuUse, HELD, HeldAnswer, HeldBytes, HeldObject, HeldRequest, LogLines,
        PREVIEW_STEP, PROJECT_SCOPE, RENTAL_VAULT_SCOPE, Ranges, RunBatch, RunBatchAnswer,
        RunEvent, RunList, RunRequest, RunState, SERVER_NAME, SavedOutputsRequest,
        SavedOutputsResponse, StatusFrame, VaultRecipientRequest, VaultScopeResponse,
        VaultUnlockRequest, VaultWrappedSlot, WorkflowEvent, WorkflowList, WorkflowRequest,
        WorkflowState, capability, parse_held, path,
    },
};

/// A cap is checked when a request opens; an open stream outlives it.
const CAP_SECONDS: i64 = 300;
/// TCP keepalive: a probe after this long without a packet, and again this often; the
/// connection ends once `PROBES` in a row go unanswered by the peer's kernel.
const PROBE: Duration = Duration::from_secs(20);
const PROBES: u32 = 3;
/// How long a machine has to say its frame: one that's connected but doesn't answer (its engine alive and stuck) is slow, and
/// its last picture stands, never a wait with no end (xs-199: a walk's quote waited on one forever).
const STATUS_WAIT: Duration = Duration::from_secs(15);

#[derive(Clone, Debug, thiserror::Error)]
pub(crate) enum Error {
    /// The machine refused: its HTTP status and envelope.
    #[error("the machine refused it ({}): {}", .error.code, .error.message)]
    Refused {
        status: u16,
        error: Box<api::error::Error>,
    },
    /// No connection could be made: refused, reset or timed out while connecting, a name that
    /// does not resolve, or TLS that failed.
    #[error("{0}")]
    Unreachable(String),
    /// A connection was made and broke, or the request failed on it.
    #[error("{0}")]
    Transport(String),
    /// It answered what this API does not say: another service on its port, a proxy's error page.
    #[error("{0}")]
    Answer(String),
}

impl Error {
}

/// Per-pinned-machine observed clock offset (`machine_unix_secs - local_unix_secs`).
/// Updated from every HTTP response's `Date` header (including `401`/`403` refusals).
static CLOCK_OFFSETS: LazyLock<RwLock<HashMap<[u8; 32], i64>>> = LazyLock::new(RwLock::default);

/// Per-pinned-machine `FINGERPRINT_AUTH_V1` capability cache for rentals (0.29 skew window).
static RENTAL_FINGERPRINT_AUTH: LazyLock<RwLock<HashMap<[u8; 32], bool>>> =
    LazyLock::new(RwLock::default);

fn local_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// Records the target machine's clock offset from an HTTP response's RFC 7231 `Date` header.
pub(crate) fn record_clock_from_headers(pin: [u8; 32], headers: &header::HeaderMap) {
    let Some(server_secs) = headers
        .get(header::DATE)
        .and_then(|v| v.to_str().ok())
        .and_then(capability::parse_http_date)
    else {
        return;
    };
    let offset = server_secs.saturating_sub(local_unix_secs());
    CLOCK_OFFSETS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(pin, offset);
}

/// Current Unix seconds on the pinned machine's observed clock (falls back to local clock before
/// any response has been seen).
pub(crate) fn machine_now(pin: [u8; 32]) -> i64 {
    let offset = CLOCK_OFFSETS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pin)
        .copied()
        .unwrap_or(0);
    local_unix_secs().saturating_add(offset)
}

/// Records whether a rental advertises `FINGERPRINT_AUTH_V1` in its `StatusFrame`.
pub(crate) fn record_fingerprint_auth(pin: [u8; 32], supported: bool) {
    RENTAL_FINGERPRINT_AUTH
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(pin, supported);
}

/// How each request is authorized.
#[derive(Clone)]
pub(crate) enum Auth {
    /// Nothing: `status` (on rentals) answers identity and the readiness receipt only; `pair_claim`.
    None,
    /// A fresh machine-scope cap for every request, signed by `key` (`ML-DSA-65`) for the pinned
    /// machine. `m` is ALWAYS `sha256:<pin>` for home/peer machines and new rentals;
    /// `legacy_rental_worker` is `Some(hub_worker_id)` ONLY for rentals when `FINGERPRINT_AUTH_V1`
    /// is absent.
    Key {
        key: Arc<capability::MlDsa65Keypair>,
        pin: [u8; 32],
        legacy_rental_worker: Option<String>,
    },
}

impl Auth {
    fn audience(&self) -> Option<String> {
        match self {
            Auth::None => None,
            Auth::Key {
                pin,
                legacy_rental_worker,
                ..
            } => {
                if let Some(worker) = legacy_rental_worker {
                    let supported = RENTAL_FINGERPRINT_AUTH
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(pin)
                        .copied();
                    if supported == Some(false) {
                        return Some(worker.clone());
                    }
                }
                Some(api::ids::Digest::from_bytes(*pin).to_string())
            }
        }
    }

    fn header(&self) -> Option<String> {
        let token = match self {
            Auth::None => return None,
            Auth::Key { key, pin, .. } => {
                let now = machine_now(*pin);
                let grant = capability::Grant {
                    machine: self.audience()?,
                    action: capability::MACHINE.into(),
                    expires: now + CAP_SECONDS,
                    ..Default::default()
                };
                capability::mint(key, grant)
            }
        };
        Some(format!("{}{token}", capability::SCHEME))
    }
}

/// Per-home cached FIPS 203 ML-KEM-1024 device keypair used for post-quantum rental vault
/// unlock across restarts (`<cozy_home>/keys/device_kem.json`).
static DEVICE_KEMS: LazyLock<Mutex<HashMap<std::path::PathBuf, Arc<project_vault::wrap::MlKem1024Keypair>>>> =
    LazyLock::new(Mutex::default);

/// Loads (or creates on first use with `0o600`) this device's FIPS 203 ML-KEM-1024 keypair at
/// `<home>/keys/device_kem.json`.
pub(crate) fn load_device_kem(
    home: &platform::paths::Home,
) -> Option<Arc<project_vault::wrap::MlKem1024Keypair>> {
    let path = home.keys().join("device_kem.json");
    let mut cache = DEVICE_KEMS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = cache.get(&path) {
        return Some(existing.clone());
    }
    match project_vault::wrap::MlKem1024Keypair::load_or_create(&path) {
        Ok(kp) => {
            let kp = Arc::new(kp);
            cache.insert(path, kp.clone());
            Some(kp)
        }
        Err(error) => {
            tracing::warn!(path = %path.display(), "failed to load/create device ML-KEM-1024 keypair: {error}");
            None
        }
    }
}

/// Remote `Cozy-Project-Scope` binding on a [`Machine`] handle.
#[derive(Clone)]
enum RemoteProjectScope {
    /// Header-only scope ID without key material in RAM (e.g., when a project is locked locally).
    /// Attaches `Cozy-Project-Scope` but NEVER auto-unlocks `423 project_locked`.
    HeaderOnly(String),
    /// Unlocked RAM-only scope derived from `ProjectSecret`. Attaches `Cozy-Project-Scope` and
    /// auto-unlocks `423 project_locked` with `client_key_only: true` once per request.
    Unlocked(crate::project::vault::ProjectWorkerScope),
}

impl RemoteProjectScope {
    fn scope_id(&self) -> &str {
        match self {
            Self::HeaderOnly(id) => id.as_str(),
            Self::Unlocked(scope) => scope.scope_id.as_str(),
        }
    }
}

/// One machine, reached at `address` (`host:port`) — or across multiple candidate peer addresses
/// (LAN, Tailscale/CGNAT, public) — through its pinned leaf.
#[derive(Clone)]
pub(crate) struct Machine {
    origin: Arc<RwLock<Url>>,
    candidates: Arc<Vec<String>>,
    pin: [u8; 32],
    auth: Auth,
    control: reqwest::Client,
    private: Option<crate::private_io::Scope>,
    kem: Option<Arc<project_vault::wrap::MlKem1024Keypair>>,
    project_scope: Option<RemoteProjectScope>,
}

/// What a ranged `GET` of an output answered: the revision, the output's whole length, the
/// range its body carries (`[first, end)`), and the bytes.
/// A run's newest preview, as its machine answered it: its `ETag`, its step (`<position>/<total>`)
/// and its picture.
pub(crate) struct Preview {
    pub tag: String,
    pub step: String,
    pub media_type: String,
    pub body: Bytes,
}

pub(crate) struct Output {
    pub rev: u64,
    pub length: u64,
    pub range: (u64, u64),
    pub media_type: String,
    pub body: std::pin::Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>>,
}

impl Machine {
    pub(crate) fn new(address: &str, pin: [u8; 32], auth: Auth) -> Result<Self, Error> {
        Self::with_addresses(address, &[], pin, auth)
    }

    /// Creates a machine client with a primary `address` and optional additional candidate
    /// `addresses` (ordered LAN -> Tailscale/CGNAT -> public and deduplicated). When more than
    /// one candidate is present, connects race pinned-TLS handshakes in Happy-Eyeballs order and
    /// promote the winning candidate across control and bulk lanes.
    pub(crate) fn with_addresses(
        address: &str,
        extra: &[String],
        pin: [u8; 32],
        auth: Auth,
    ) -> Result<Self, Error> {
        let candidates = api::machine::order_peer_addresses(
            std::iter::once(address.to_owned()).chain(extra.iter().cloned()),
        );
        let initial = candidates.first().map(String::as_str).unwrap_or(address);
        let origin = Url::parse(&format!("https://{initial}/"))
            .map_err(|e| Error::Unreachable(format!("the machine's address {initial}: {e}")))?;
        let control = builder(pin, &[b"h2"]).build().map_err(transport)?;
        Ok(Self {
            origin: Arc::new(RwLock::new(origin)),
            candidates: Arc::new(candidates),
            pin,
            auth,
            control,
            private: None,
            kem: None,
            project_scope: None,
        })
    }

    /// Races pinned-TLS connects across all configured candidate endpoints (Happy Eyeballs) and
    /// updates the shared active origin to the first reachable endpoint presenting `self.pin`.
    pub(crate) async fn select_reachable(&self) -> Result<String, Error> {
        if self.candidates.len() <= 1 {
            return Ok(self.candidates.first().cloned().unwrap_or_default());
        }
        let winner = race_pinned_connect(
            &self.candidates,
            self.pin,
            HAPPY_EYEBALLS_DELAY,
            CONNECT_PROBE_TIMEOUT,
        )
        .await?;
        let url = Url::parse(&format!("https://{winner}/"))
            .map_err(|e| Error::Unreachable(format!("the machine's address {winner}: {e}")))?;
        *self.origin.write().unwrap_or_else(|e| e.into_inner()) = url;
        Ok(winner)
    }

    pub(crate) fn with_private(&self, scope: crate::private_io::Scope) -> Self {
        Self { private: Some(scope), ..self.clone() }
    }

    pub(crate) fn with_kem(&self, kem: Arc<project_vault::wrap::MlKem1024Keypair>) -> Self {
        Self { kem: Some(kem), ..self.clone() }
    }

    pub(crate) fn with_project_scope(
        &self,
        scope: Option<crate::project::vault::ProjectWorkerScope>,
    ) -> Self {
        Self {
            project_scope: scope.map(RemoteProjectScope::Unlocked),
            ..self.clone()
        }
    }

    #[cfg(test)]
    pub(crate) fn with_project_scope_id(&self, scope: impl Into<String>) -> Self {
        Self {
            project_scope: Some(RemoteProjectScope::HeaderOnly(scope.into())),
            ..self.clone()
        }
    }

    /// Which worker this is: its address and certificate pin.
    pub(crate) fn identity(&self) -> String {
        let origin = self.origin.read().unwrap_or_else(|e| e.into_inner());
        format!("{origin}#{}", hex::encode(self.pin))
    }

    /// Probes an unauthenticated `GET /v1/status` identity frame once for a rental whose
    /// `FINGERPRINT_AUTH_V1` support is not yet known, so legacy v0.29.0 rentals cleanly receive
    /// their Hub `worker_id` audience while new rentals and all home/peer machines always use
    /// `sha256:<pin>`. Also syncs the machine's clock offset from `Date`.
    async fn ensure_rental_audience(&self) {
        let Auth::Key {
            pin,
            legacy_rental_worker: Some(_),
            ..
        } = &self.auth
        else {
            return;
        };
        if RENTAL_FINGERPRINT_AUTH
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(pin)
        {
            return;
        }
        let req = self
            .control
            .get(self.url(path::STATUS, &[]))
            .header(header::ACCEPT, "application/json")
            .timeout(STATUS_WAIT);
        if let Ok(resp) = send_with_pin(*pin, req).await
            && let Ok(frame) = json::<StatusFrame>(resp).await
        {
            record_fingerprint_auth(
                *pin,
                frame
                    .node
                    .has_capability(api::machine::node_cap::FINGERPRINT_AUTH_V1),
            );
        }
    }

    /// Sends a request built by `build`, recording the response's `Date` header on every answer
    /// (including `401`/`403` refusals). If refused with `401 capability_expired`, retries once
    /// with a freshly minted capability on the target machine's observed clock. If refused with
    /// `423 machine_locked` (default rental scope locked after worker restart), unwraps the
    /// ML-KEM-1024 wrapped slot using this device's KEM keypair, calls `POST /v1/unlock`, and
    /// retries once seamlessly. If refused with `423 project_locked` (or bodyless `HEAD` `423`)
    /// AND this handle carries an unlocked RAM-only `ProjectWorkerScope`, automatically calls
    /// `POST /v1/vault-scopes/{scope_id}/unlock` with `client_key_only: true` and retries once.
    /// When no `ProjectWorkerScope` is active (local project locked), `423 project_locked` is
    /// NEVER auto-unlocked and is surfaced cleanly.
    async fn send(&self, build: impl Fn() -> RequestBuilder) -> Result<Response, Error> {
        self.ensure_rental_audience().await;
        let first = match send_with_pin(self.pin, build()).await {
            Err(Error::Refused { status: 401, error }) if error.code == "capability_expired" => {
                send_with_pin(self.pin, build()).await
            }
            other => other,
        };
        match first {
            Err(Error::Refused { status: 423, error }) if error.code == "machine_locked" => {
                if self.try_auto_unlock_rental(&error).await? {
                    send_with_pin(self.pin, build()).await
                } else {
                    Err(Error::Refused { status: 423, error })
                }
            }
            Err(Error::Refused { status: 423, error })
                if error.code == "project_locked" || error.code == "http_423" =>
            {
                if self.try_auto_unlock_project(&error).await? {
                    send_with_pin(self.pin, build()).await
                } else {
                    Err(Error::Refused { status: 423, error })
                }
            }
            other => other,
        }
    }

    /// Attempts to auto-unlock the active `client_key_only` remote project scope when a worker
    /// responds with `423 project_locked`.
    ///
    /// Only unlocks when `self.project_scope` holds an unlocked RAM-only `ProjectWorkerScope`
    /// derived from `ProjectSecret` (never via device KEM and never when the local project is
    /// locked).
    async fn try_auto_unlock_project(&self, error: &api::error::Error) -> Result<bool, Error> {
        let Some(RemoteProjectScope::Unlocked(scope)) = self.project_scope.as_ref() else {
            return Ok(false);
        };
        if let Some(refused_scope) = error
            .metadata
            .as_ref()
            .and_then(|meta| meta.get("scope"))
            .and_then(|v| v.as_str())
            && refused_scope != scope.scope_id
        {
            return Ok(false);
        }
        let body = VaultUnlockRequest {
            key_b64: STANDARD.encode(scope.key.as_bytes()),
            client_key_only: true,
            client_kem_pk_b64: None,
        };
        let req = self
            .request(Method::POST, path::VAULT_SCOPE_UNLOCK, &[&scope.scope_id])
            .json(&body);
        send_with_pin(self.pin, req).await?;
        Ok(true)
    }

    /// Attempts to unwrap the `__rental__` scope key from a `423 machine_locked` refusal (or
    /// fresh `GET /v1/status`) using this device's FIPS 203 ML-KEM-1024 keypair and call
    /// `POST /v1/unlock`. Never touches `client_key_only` project vaults.
    async fn try_auto_unlock_rental(&self, error: &api::error::Error) -> Result<bool, Error> {
        let Some(kem) = self.kem.as_ref() else {
            return Ok(false);
        };
        let slot_from_meta = error
            .metadata
            .as_ref()
            .and_then(|meta| meta.get("slot"))
            .and_then(|v| serde_json::from_value::<VaultWrappedSlot>(v.clone()).ok());
        let slot = match slot_from_meta {
            Some(slot) => Some(slot),
            None => {
                let req = self
                    .request(Method::GET, path::STATUS, &[])
                    .timeout(STATUS_WAIT)
                    .header(header::ACCEPT, "application/json");
                let resp = send_with_pin(self.pin, req).await?;
                let frame: StatusFrame = json(resp).await?;
                frame
                    .vault_scopes
                    .into_iter()
                    .find(|s| s.scope == RENTAL_VAULT_SCOPE && !s.client_key_only && s.locked)
                    .and_then(|s| s.slot)
            }
        };
        let Some(slot) = slot else {
            return Ok(false);
        };
        self.unwrap_and_unlock_rental_slot(kem, &slot).await
    }

    /// Proactively unlocks the `__rental__` scope when a `StatusFrame` reports `vault_locked == true`
    /// and carries a wrapped ML-KEM-1024 slot for this device.
    pub(crate) async fn unlock_rental_from_frame(&self, frame: &StatusFrame) -> Result<bool, Error> {
        if !frame.vault_locked {
            return Ok(false);
        }
        let Some(kem) = self.kem.as_ref() else {
            return Ok(false);
        };
        let Some(slot) = frame
            .vault_scopes
            .iter()
            .find(|s| s.scope == RENTAL_VAULT_SCOPE && !s.client_key_only && s.locked)
            .and_then(|s| s.slot.as_ref())
        else {
            return Ok(false);
        };
        self.unwrap_and_unlock_rental_slot(kem, slot).await
    }

    async fn unwrap_and_unlock_rental_slot(
        &self,
        kem: &project_vault::wrap::MlKem1024Keypair,
        slot: &VaultWrappedSlot,
    ) -> Result<bool, Error> {
        let wrapped = project_vault::wrap::WrappedSlot {
            algorithm: slot.algorithm.clone(),
            key_id: slot.key_id.clone(),
            kem_ct_b64: slot.kem_ct_b64.clone(),
            nonce_b64: slot.nonce_b64.clone(),
            wrapped_b64: slot.wrapped_b64.clone(),
        };
        let aad = project_vault::wrap::WorkerKeybag::wrap_aad(RENTAL_VAULT_SCOPE);
        let Ok(key) = project_vault::wrap::unwrap_key_mlkem1024(
            &wrapped,
            kem.secret_key(),
            kem.public_key(),
            &aad,
        ) else {
            return Ok(false);
        };
        let body = VaultUnlockRequest {
            key_b64: STANDARD.encode(*key),
            client_key_only: false,
            client_kem_pk_b64: Some(STANDARD.encode(kem.public_key())),
        };
        let req = self.request(Method::POST, path::UNLOCK, &[]).json(&body);
        send_with_pin(self.pin, req).await?;
        Ok(true)
    }

    /// Feature/authentication probe before any private file bytes cross the wire.
    pub(crate) async fn probe_private(&self) -> Result<(), Error> {
        let capability: api::machine::ProjectExecutionCapabilities =
            json(self.send(|| self.request(Method::GET, path::HEALTH, &[])).await?).await?;
        if !capability.ready() {
            return Err(Error::Refused { status: 409, error: Box::new(api::error::Error::new(
                Kind::Conflict, "project_execution_unavailable", "This worker cannot protect project execution storage.",
            ).next("cozy doctor")) });
        }
        Ok(())
    }

    /// Project `id`'s folder is gone (cl-1031): nothing of it stays on this machine.
    pub(crate) async fn project_gone(&self, id: &str) -> Result<(), Error> {
        self.send(|| self.request(Method::POST, path::PROJECT_GONE, &[id])).await.map(|_| ())
    }

    /// What a lock that couldn't reach this machine owes it (cl-1064): what it ran in vault view `view` is cancelled and retired.
    pub(crate) async fn project_gone_at(&self, view: &std::path::Path) -> Result<(), Error> {
        let body = api::machine::ViewGone { view: view.to_owned() };
        self.send(|| self.request(Method::POST, path::PROJECT_GONE_AT, &[]).json(&body)).await.map(|_| ())
    }

    pub(crate) async fn close_private(&self) -> Result<(), Error> {
        let scope = self.private.as_ref().ok_or_else(|| Error::Answer("closing private storage requires a selected project".into()))?;
        self.send(|| self.request(Method::POST, path::PRIVATE_CLOSE, &[&scope.storage.project_id])).await.map(|_| ())
    }

    fn private_headers(&self, mut request: RequestBuilder) -> RequestBuilder {
        if let Some(scope) = &self.private {
            let mut token = header::HeaderValue::from_str(scope.token())
                .expect("a verified hexadecimal proof token");
            token.set_sensitive(true);
            request = request
                .header(api::machine::LOCAL_PRIVATE_DESCRIPTOR, scope.descriptor_header())
                .header(api::machine::LOCAL_PRIVATE_TOKEN, token);
        }
        if matches!(self.auth, Auth::Key { .. })
            && let Some(kem) = &self.kem
        {
            request = request.header(CLIENT_KEM, STANDARD.encode(kem.public_key()));
        }
        if let Some(scope) = &self.project_scope {
            request = request.header(PROJECT_SCOPE, scope.scope_id());
        }
        request
    }

    /// A bulk lane: HTTP/1.1 connections of its own. Dropping it closes them.
    pub(crate) fn bulk(&self) -> Result<Bulk, Error> {
        let client = builder(self.pin, &[])
            .http1_only()
            .build()
            .map_err(transport)?;
        Ok(Bulk {
            machine: self.clone(),
            client,
        })
    }

    /// The machine's frame. Without a credential (on rentals): identity, version, capabilities and receipt.
    pub(crate) async fn status(&self) -> Result<StatusFrame, Error> {
        let first = async {
            let resp = self
                .send(|| {
                    self.request(Method::GET, path::STATUS, &[])
                        .timeout(STATUS_WAIT)
                        .header(header::ACCEPT, "application/json")
                })
                .await?;
            json(resp).await
        }
        .await;
        match first {
            Err(Error::Unreachable(_)) if self.candidates.len() > 1 => {
                self.select_reachable().await?;
                let resp = self
                    .send(|| {
                        self.request(Method::GET, path::STATUS, &[])
                            .timeout(STATUS_WAIT)
                            .header(header::ACCEPT, "application/json")
                    })
                    .await?;
                json(resp).await
            }
            other => other,
        }
    }

    /// The machine's frame, then again whenever it changes.
    pub(crate) async fn watch(
        &self,
    ) -> Result<impl Stream<Item = Result<StatusFrame, Error>> + Send + 'static, Error> {
        if self.candidates.len() > 1 {
            self.select_reachable().await?;
        }
        let resp = self
            .send(|| {
                self.request(Method::GET, path::STATUS, &[])
                    .header(header::ACCEPT, "text/event-stream")
            })
            .await?;
        let events = sse(resp)?;
        Ok(events.filter_map(|event| async move {
            match event {
                Ok(event) if event.event == "status" => Some(parse(&event.data)),
                Ok(_) => None,
                Err(e) => Some(Err(e)),
            }
        }))
    }

    /// Starts a rental's idle clock over; answers the frame with the new deadline.
    pub(crate) async fn keepalive(&self) -> Result<StatusFrame, Error> {
        json(self.send(|| self.request(Method::POST, path::KEEPALIVE, &[])).await?).await
    }

    pub(crate) async fn remove_model(&self, asked: &api::machine::RemoveModel) -> Result<api::machine::RemovedModel, Error> {
        json(self.send(|| self.request(Method::POST, path::MODELS_REMOVE, &[]).json(asked)).await?).await
    }

    /// Mints a short-lived single-use pairing offer on this machine (`POST /v1/pair/offer`).
    pub(crate) async fn pair_offer(
        &self,
        req: &api::machine::PairOfferRequest,
    ) -> Result<api::machine::PairOfferResponse, Error> {
        json(self.send(|| self.request(Method::POST, path::PAIR_OFFER, &[]).json(req)).await?).await
    }

    /// Tells a paired peer machine to remove this computer's link key from its allowlist
    /// (`POST /v1/pair/leave`). Best-effort on `cozy machine end <peer>`.
    pub(crate) async fn pair_leave(&self) -> Result<(), Error> {
        self.send(|| {
            self.request(Method::POST, path::PAIR_LEAVE, &[])
                .timeout(Duration::from_secs(5))
        })
        .await
        .map(|_| ())
    }

    /// Races pinned-TLS connects across all configured candidate endpoints (verifying leaf cert
    /// SHA-256 == `self.pin` BEFORE sending credentials) and redeems `req` via `POST /v1/pair/claim`.
    /// Returns the winning `host:port` endpoint alongside the machine's claim answer.
    pub(crate) async fn pair_claim(
        &self,
        req: &api::machine::PairClaimRequest,
    ) -> Result<(String, api::machine::PairClaimResponse), Error> {
        let winner = race_pinned_connect(
            &self.candidates,
            self.pin,
            HAPPY_EYEBALLS_DELAY,
            CONNECT_PROBE_TIMEOUT,
        )
        .await?;
        let url = Url::parse(&format!("https://{winner}/"))
            .map_err(|e| Error::Unreachable(format!("the machine's address {winner}: {e}")))?;
        *self.origin.write().unwrap_or_else(|e| e.into_inner()) = url;
        let answer = json(send_with_pin(self.pin, self.request(Method::POST, path::PAIR_CLAIM, &[]).json(req)).await?).await?;
        Ok((winner, answer))
    }

    /// Lists encrypted project vaults and quota usage held by this peer (`GET /v1/vaults`).
    pub(crate) async fn list_vaults(&self) -> Result<api::machine::VaultList, Error> {
        json(self.send(|| self.request(Method::GET, path::VAULTS, &[])).await?).await
    }

    /// Uploads a vault's ciphertext-only portable keybag (`PUT /v1/vaults/{vault_id}/keybag`).
    pub(crate) async fn put_vault_keybag(
        &self,
        vault_id: &str,
        keybag: Vec<u8>,
    ) -> Result<api::machine::VaultKeybagAck, Error> {
        let resp = self
            .send(|| {
                self.request(Method::PUT, path::VAULT_KEYBAG, &[vault_id])
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(keybag.clone())
            })
            .await?;
        json(resp).await
    }

    /// Downloads a vault's ciphertext-only portable keybag (`GET /v1/vaults/{vault_id}/keybag`).
    pub(crate) async fn get_vault_keybag(&self, vault_id: &str) -> Result<Vec<u8>, Error> {
        let response = self.send(|| self.request(Method::GET, path::VAULT_KEYBAG, &[vault_id])).await?;
        Ok(bytes(response).await?.to_vec())
    }

    /// Appends one encrypted CRDT log envelope (`POST /v1/vaults/{vault_id}/log`).
    pub(crate) async fn post_vault_log(
        &self,
        vault_id: &str,
        envelope: &api::machine::VaultLogEnvelope,
    ) -> Result<api::machine::VaultLogAppendAnswer, Error> {
        json(self.send(|| self.request(Method::POST, path::VAULT_LOG, &[vault_id]).json(envelope)).await?)
            .await
    }

    pub(crate) async fn rotate_vault(
        &self,
        vault_id: &str,
        rotation: &api::machine::VaultRotation,
    ) -> Result<api::machine::VaultLogAppendAnswer, Error> {
        json(self.send(|| self.request(Method::POST, path::VAULT_ROTATE, &[vault_id]).json(rotation)).await?)
            .await
    }

    /// Replays sequenced encrypted CRDT log envelopes after `after` (`GET /v1/vaults/{vault_id}/log`).
    pub(crate) async fn get_vault_log(
        &self,
        vault_id: &str,
        after: u64,
        limit: u32,
    ) -> Result<api::machine::VaultLogBatch, Error> {
        let after_s = after.to_string();
        let limit_s = limit.to_string();
        let resp = self
            .send(|| {
                self.request(Method::GET, path::VAULT_LOG, &[vault_id])
                    .query(&[("after", after_s.as_str()), ("limit", limit_s.as_str())])
            })
            .await?;
        json(resp).await
    }

    /// Checks which opaque ciphertext blob identifiers the peer holds (`POST /v1/vaults/{vault_id}/blobs/held`).
    pub(crate) async fn vault_blobs_held(
        &self,
        vault_id: &str,
        blob_ids: &[String],
    ) -> Result<api::machine::VaultBlobsHeldAnswer, Error> {
        let ask = api::machine::VaultBlobsHeldRequest {
            blob_ids: blob_ids.to_vec(),
        };
        json(self.send(|| self.request(Method::POST, path::VAULT_BLOBS_HELD, &[vault_id]).json(&ask)).await?)
            .await
    }

    /// Uploads one streaming framed AEAD ciphertext blob (`PUT /v1/vaults/{vault_id}/blobs/{blob_id}`).
    pub(crate) async fn put_vault_blob(
        &self,
        vault_id: &str,
        blob_id: &str,
        generation: u64,
        length: u64,
        body: impl Into<reqwest::Body>,
    ) -> Result<api::machine::VaultBlobPutAnswer, Error> {
        self.ensure_rental_audience().await;
        let request = self
            .request(Method::PUT, path::VAULT_BLOB, &[vault_id, blob_id])
            .header(api::machine::VAULT_GENERATION_HEADER, generation.to_string())
            .header(header::CONTENT_LENGTH, length)
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .body(body);
        json(send_with_pin(self.pin, request).await?).await
    }

    /// Streams one framed AEAD ciphertext blob from the peer (`GET /v1/vaults/{vault_id}/blobs/{blob_id}`).
    pub(crate) async fn get_vault_blob(
        &self,
        vault_id: &str,
        blob_id: &str,
    ) -> Result<std::pin::Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>>, Error> {
        let response = self.send(|| self.request(Method::GET, path::VAULT_BLOB, &[vault_id, blob_id])).await?;
        Ok(Box::pin(response.bytes_stream().map_err(transport)))
    }

    /// Purges ciphertext for a retired keybag generation (`DELETE /v1/vaults/{vault_id}/generations/{generation}`).
    #[allow(dead_code)]
    pub(crate) async fn delete_vault_generation(
        &self,
        vault_id: &str,
        generation: u64,
    ) -> Result<api::machine::VaultGenerationPurgeAnswer, Error> {
        let gen_str = generation.to_string();
        json(
            self.send(|| self.request(Method::DELETE, path::VAULT_GENERATION, &[vault_id, &gen_str]))
                .await?,
        )
        .await
    }

    /// Submits a run; its state, also when it was accepted before.
    pub(crate) async fn submit(&self, run: &RunRequest) -> Result<RunState, Error> {
        json(self.send(|| self.request(Method::POST, path::RUNS, &[]).json(run)).await?).await
    }

    /// Sends `runs` as one admission (`run-batch/1`): each one's state, or its refusal, in their order; then the events of its
    /// run `runs.follow` from its start, as `events` reads them, on the same answer (cl-1172). None for the events: a machine
    /// that answers the batch alone (before cl-1172), whose events its caller asks for.
    pub(crate) async fn submit_batch(
        &self,
        runs: &RunBatch,
    ) -> Result<(Vec<Result<RunState, Error>>, Option<EventStream>), Error> {
        let response = self
            .send(|| {
                self.request(Method::POST, path::RUNS_BATCH, &[])
                    .header(header::ACCEPT, "text/event-stream, application/json")
                    .json(runs)
            })
            .await?;
        let streams = (response.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()))
            .is_some_and(|v| v.starts_with("text/event-stream"));
        if !streams {
            return Ok((Self::admitted(runs, json(response).await?)?, None));
        }
        let mut events = Box::pin(sse(response)?);
        let answer = match events.next().await {
            Some(Ok(event)) if event.event == ::api::machine::ADMITTED => parse::<RunBatchAnswer>(&event.data)?,
            Some(Err(e)) => return Err(e),
            _ => return Err(Error::Answer("the machine's admission stream did not open with its answer".into())),
        };
        Ok((Self::admitted(runs, answer)?, Some(Box::pin(run_events(events)))))
    }

    fn admitted(runs: &RunBatch, answer: RunBatchAnswer) -> Result<Vec<Result<RunState, Error>>, Error> {
        if answer.runs.len() != runs.runs.len() {
            return Err(Error::Answer(format!("the machine answered {} runs of {} sent", answer.runs.len(), runs.runs.len())));
        }
        Ok((answer.runs.into_iter())
            .map(|admitted| match (admitted.state, admitted.refusal) {
                (_, Some(error)) => Err(Error::Refused { status: error.kind.http_status(), error: Box::new(error) }),
                (Some(state), None) => Ok(state),
                (None, None) => Err(Error::Answer("the machine answered a run with neither its state nor a refusal".into())),
            })
            .collect())
    }

    /// This key's upcoming jobs here, nearest first, replacing its last list (cl-967).
    pub(crate) async fn upcoming(&self, list: &api::machine::Upcoming) -> Result<(), Error> {
        self.send(|| self.request(Method::PUT, path::UPCOMING, &[]).json(list)).await.map(|_| ())
    }

    /// What this key expects demand for here with no job yet, replacing its last set (cl-967).
    pub(crate) async fn prepare(&self, list: &api::machine::Prepare) -> Result<(), Error> {
        self.send(|| self.request(Method::PUT, path::PREPARE, &[]).json(list)).await.map(|_| ())
    }

    /// The runs this key reads, newest first, before the run numbered `before` (0: the newest).
    pub(crate) async fn runs(&self, before: u64, limit: u32) -> Result<RunList, Error> {
        let resp = self
            .send(|| {
                self.request(Method::GET, path::RUNS, &[])
                    .query(&[("before", before), ("limit", u64::from(limit))])
            })
            .await?;
        json(resp).await
    }

    /// The run's log after `after`: its state first, then its events until its outcome. A run
    /// the machine does not have is a 404 refusal.
    pub(crate) async fn events(
        &self,
        id: &str,
        after: u64,
    ) -> Result<impl Stream<Item = Result<RunEvent, Error>> + Send + 'static, Error> {
        let resp = self
            .send(|| {
                let mut request = self
                    .request(Method::GET, path::EVENTS, &[id])
                    .header(header::ACCEPT, "text/event-stream");
                if after > 0 {
                    request = request.header("last-event-id", after.to_string());
                }
                request
            })
            .await?;
        Ok(run_events(sse(resp)?))
    }

    /// The run's newest preview (`path::PREVIEW`); none while it has none. Asking keeps the machine
    /// making them for a while.
    pub(crate) async fn preview(&self, id: &str) -> Result<Option<Preview>, Error> {
        let response = self.send(|| self.request(Method::GET, path::PREVIEW, &[id])).await?;
        if response.status() == StatusCode::NO_CONTENT {
            return Ok(None);
        }
        let text = |name: &str| {
            response.headers().get(name).and_then(|v| v.to_str().ok()).unwrap_or_default().to_owned()
        };
        let (tag, step, media_type) = (text("etag"), text(PREVIEW_STEP), text("content-type"));
        let bytes = response.bytes().await.map_err(transport)?;
        Ok(Some(Preview { tag, step, media_type, body: bytes }))
    }

    /// Cancels the run; an id the machine never received is recorded canceled.
    pub(crate) async fn cancel(&self, id: &str) -> Result<RunState, Error> {
        json(self.send(|| self.request(Method::POST, path::CANCEL, &[id])).await?).await
    }

    /// Immediately purges a terminal run's artifacts, input/output blobs, staging/scratch, and
    /// journal rows on the machine. Tolerates `404` for older engines that do not serve this route.
    pub(crate) async fn purge_artifacts(&self, id: &str) -> Result<(), Error> {
        match self.send(|| self.request(Method::DELETE, path::RUN_ARTIFACTS, &[id])).await {
            Ok(_) => Ok(()),
            Err(Error::Refused { status: 404, .. }) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// Marks exported outputs as durably saved on the client (`POST /v1/outputs/saved`) so
    /// disk-pressure reclaim on the worker may evict saved outputs while never evicting unsaved
    /// ones. Tolerates `404` for older engines.
    pub(crate) async fn mark_outputs_saved(
        &self,
        req: &SavedOutputsRequest,
    ) -> Result<SavedOutputsResponse, Error> {
        if req.outputs.is_empty() {
            return Ok(SavedOutputsResponse::default());
        }
        match self
            .send(|| self.request(Method::POST, path::OUTPUTS_SAVED, &[]).json(req))
            .await
        {
            Ok(resp) => json(resp).await,
            Err(Error::Refused { status: 404, .. }) => Ok(SavedOutputsResponse::default()),
            Err(error) => Err(error),
        }
    }

    /// Unlocks (or initializes) a worker vault scope (`POST /v1/unlock` when `scope` is `None`,
    /// or `POST /v1/vault-scopes/{scope}/unlock` when `Some`).
    pub(crate) async fn unlock_vault(
        &self,
        scope: Option<&str>,
        key: &[u8; 32],
        client_key_only: bool,
    ) -> Result<VaultScopeResponse, Error> {
        let body = VaultUnlockRequest {
            key_b64: STANDARD.encode(key),
            client_key_only,
            client_kem_pk_b64: (!client_key_only)
                .then(|| self.kem.as_ref().map(|k| STANDARD.encode(k.public_key())))
                .flatten(),
        };
        let resp = match scope {
            None => {
                self.send(|| self.request(Method::POST, path::UNLOCK, &[]).json(&body))
                    .await?
            }
            Some(scope) => {
                self.send(|| {
                    self.request(Method::POST, path::VAULT_SCOPE_UNLOCK, &[scope])
                        .json(&body)
                })
                .await?
            }
        };
        json(resp).await
    }

    /// Locks a worker vault scope (`POST /v1/lock` when `scope` is `None`, or
    /// `POST /v1/vault-scopes/{scope}/lock` when `Some`), immediately zeroizing its key in RAM.
    pub(crate) async fn lock_vault(&self, scope: Option<&str>) -> Result<VaultScopeResponse, Error> {
        let resp = match scope {
            None => self.send(|| self.request(Method::POST, path::LOCK, &[])).await?,
            Some(scope) => {
                self.send(|| self.request(Method::POST, path::VAULT_SCOPE_LOCK, &[scope]))
                    .await?
            }
        };
        json(resp).await
    }

    /// Locks a specific remote worker vault scope (`POST /v1/vault-scopes/{scope}/lock`),
    /// flushing its `journal.czvb1`, dropping its SQLite handle, and zeroizing its key in RAM.
    pub(crate) async fn lock_vault_scope(&self, scope: &str) -> Result<VaultScopeResponse, Error> {
        self.lock_vault(Some(scope)).await
    }

    /// Registers an ML-KEM-1024 public key as a recipient for a device-key-wrapped scope.
    pub(crate) async fn register_vault_recipient(
        &self,
        scope: &str,
        public_key: &[u8],
    ) -> Result<(), Error> {
        let body = VaultRecipientRequest {
            public_key_b64: STANDARD.encode(public_key),
        };
        self.send(|| {
            self.request(Method::POST, path::VAULT_SCOPE_RECIPIENTS, &[scope])
                .json(&body)
        })
        .await
        .map(|_| ())
    }

    /// Launches a detached sandboxed `.wasm` workflow (`POST /v1/workflows`).
    pub(crate) async fn create_workflow(&self, req: &WorkflowRequest) -> Result<WorkflowState, Error> {
        json(self.send(|| self.request(Method::POST, path::WORKFLOWS, &[]).json(req)).await?).await
    }

    /// Lists active and recent detached `.wasm` workflows (`GET /v1/workflows`).
    pub(crate) async fn list_workflows(&self) -> Result<WorkflowList, Error> {
        json(self.send(|| self.request(Method::GET, path::WORKFLOWS, &[])).await?).await
    }

    /// Fetches the current snapshot of detached `.wasm` workflow `id` (`GET /v1/workflows/{id}`).
    pub(crate) async fn get_workflow(&self, id: &str) -> Result<WorkflowState, Error> {
        json(self.send(|| self.request(Method::GET, path::WORKFLOW, &[id])).await?).await
    }

    /// Follows detached `.wasm` workflow `id`'s RAM-only SSE event stream after `after`.
    pub(crate) async fn follow_workflow(
        &self,
        id: &str,
        after: u64,
    ) -> Result<impl Stream<Item = Result<WorkflowEvent, Error>> + Send + 'static, Error> {
        let resp = self
            .send(|| {
                let mut request = self
                    .request(Method::GET, path::WORKFLOW, &[id])
                    .header(header::ACCEPT, "text/event-stream");
                if after > 0 {
                    request = request.header("last-event-id", after.to_string());
                }
                request
            })
            .await?;
        let events = sse(resp)?;
        Ok(events.filter_map(|event| async move {
            match event {
                Ok(event)
                    if matches!(
                        event.event.as_str(),
                        "status" | "log" | "step" | "output" | "done" | ""
                    ) =>
                {
                    Some(parse::<WorkflowEvent>(&event.data))
                }
                Ok(_) => None,
                Err(e) => Some(Err(e)),
            }
        }))
    }

    /// Cancels detached `.wasm` workflow `id` (`DELETE /v1/workflows/{id}`).
    pub(crate) async fn cancel_workflow(&self, id: &str) -> Result<WorkflowState, Error> {
        json(self.send(|| self.request(Method::DELETE, path::WORKFLOW, &[id])).await?).await
    }

    /// `[range.0, range.1)` (or all when `range.1 <= range.0`; open-ended when `range.1 == u64::MAX`)
    /// of emitted output `name` of detached `.wasm` workflow `id` at revision `rev` (0: newest)
    /// (`GET /v1/workflows/{id}/outputs/{name}`).
    pub(crate) async fn get_workflow_output(
        &self,
        id: &str,
        name: &str,
        range: (u64, u64),
        rev: u64,
    ) -> Result<Output, Error> {
        read_range(
            self,
            || self.request(Method::GET, path::WORKFLOW_OUTPUT, &[id, name]),
            range,
            rev,
        )
        .await
    }

    /// Creates or extends a remote artifact lease (`POST /v1/artifacts/lease`).
    pub(crate) async fn lease_artifact(
        &self,
        req: &api::machine::ArtifactLeaseRequest,
    ) -> Result<api::machine::ArtifactLease, Error> {
        json(self.send(|| self.request(Method::POST, path::ARTIFACTS_LEASE, &[]).json(req)).await?).await
    }

    /// Explicitly releases a remote artifact lease early (`DELETE /v1/artifacts/lease/{id}`).
    /// Tolerates `404` for already-released leases or older engines without this route.
    pub(crate) async fn release_artifact_lease(&self, id: &str) -> Result<(), Error> {
        match self.send(|| self.request(Method::DELETE, path::ARTIFACT_LEASE, &[id])).await {
            Ok(_) => Ok(()),
            Err(Error::Refused { status: 404, .. }) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// The newest `lines` whole lines (0: all) of a log the machine keeps, of those the ones from `since_ms` on, asked for
    /// as gzip: a machine that knows no gzip answers them plain, and one that knows no `since_ms` answers them all.
    pub(crate) async fn log(&self, name: &str, lines: u64, since_ms: Option<i64>) -> Result<Bytes, Error> {
        let answer = self
            .send(|| {
                let request = self
                    .request(Method::GET, path::LOG, &[name])
                    .header(header::ACCEPT_ENCODING, "gzip")
                    .query(&[("lines", lines)]);
                match since_ms {
                    Some(since) => request.query(&[("since_ms", since)]),
                    None => request,
                }
            })
            .await?;
        let gzip = answer.headers().get(header::CONTENT_ENCODING).is_some_and(|coding| coding.as_bytes().eq_ignore_ascii_case(b"gzip"));
        let body = bytes(answer).await?;
        if !gzip {
            return Ok(body);
        }
        let text = tokio::task::spawn_blocking(move || platform::gzip::unpack(&body)).await.unwrap_or_else(|e| Err(std::io::Error::other(e)));
        text.map(Bytes::from).map_err(|e| Error::Answer(format!("the machine's log doesn't unpack: {e}")))
    }

    /// A log's lines as [`Self::log`] reads them, or those after `after` (a batch's place), then
    /// each batch as the machine appends it.
    pub(crate) async fn follow_log(
        &self,
        name: &str,
        lines: u64,
        after: Option<&str>,
    ) -> Result<impl Stream<Item = Result<LogLines, Error>> + Send + 'static, Error> {
        let resp = self
            .send(|| {
                let request = self.request(Method::GET, path::LOG, &[name]);
                let request = match after {
                    Some(after) => request.header("last-event-id", after),
                    None => request.query(&[("lines", lines)]),
                };
                request.header(header::ACCEPT, "text/event-stream")
            })
            .await?;
        let events = sse(resp)?;
        Ok(events.filter_map(|event| async move {
            match event {
                Ok(event) if event.event == "lines" => Some(parse(&event.data)),
                Ok(_) => None,
                Err(e) => Some(Err(e)),
            }
        }))
    }

    /// Its GPUs' readings, once a second while this stays open (`path::GPUS`, cl-1100).
    pub(crate) async fn follow_gpus(&self) -> Result<impl Stream<Item = Result<GpuUse, Error>> + Send + 'static, Error> {
        let resp = self
            .send(|| {
                self.request(Method::GET, path::GPUS, &[])
                    .header(header::ACCEPT, "text/event-stream")
            })
            .await?;
        let events = sse(resp)?;
        Ok(events.filter_map(|event| async move {
            match event {
                Ok(event) if event.event == "gpus" => Some(parse(&event.data)),
                Ok(_) => None,
                Err(e) => Some(Err(e)),
            }
        }))
    }

    /// The ranges of the object (`sha256:<hex>`) the machine holds for this signer; a stored
    /// object is held whole.
    pub(crate) async fn held(&self, digest: &str) -> Result<Ranges, Error> {
        let held = self.held_many(&[digest.to_owned()]).await?;
        (held.into_iter().next().map(|object| object.ranges))
            .ok_or_else(|| Error::Answer("the machine answered for no object".into()))
    }

    /// What the machine holds of the object (`sha256:<hex>`, `length` bytes) as its upload lands,
    /// until it holds all of it.
    pub(crate) async fn follow_held(
        &self,
        digest: &str,
        length: u64,
    ) -> Result<impl Stream<Item = Result<u64, Error>> + Send + 'static, Error> {
        let resp = self
            .send(|| {
                self.request(Method::GET, path::OBJECT, &[digest])
                    .query(&[("length", length)])
                    .header(header::ACCEPT, "text/event-stream")
            })
            .await?;
        let events = sse(resp)?;
        Ok(events.filter_map(|event| async move {
            match event {
                Ok(event) if event.event == "held" => {
                    Some(parse::<HeldBytes>(&event.data).map(|h| h.held))
                }
                Ok(_) => None,
                Err(e) => Some(Err(e)),
            }
        }))
    }

    /// Uploads a whole object (`PUT /v1/objects/{digest}`) over the control connection with full
    /// `423` auto-unlock retry support.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn put_object(&self, digest: &str, body: Bytes) -> Result<Ranges, Error> {
        let len = body.len() as u64;
        let resp = self
            .send(|| {
                let mut req = self.request(Method::PUT, path::OBJECT, &[digest]);
                if len > 0 {
                    req = req.header(header::CONTENT_RANGE, format!("bytes 0-{}/{len}", len - 1));
                }
                req.header(header::CONTENT_LENGTH, len)
                    .header(header::CONTENT_TYPE, "application/octet-stream")
                    .body(body.clone())
            })
            .await?;
        held(&resp)
    }

    /// Downloads a whole object (`GET /v1/objects/{digest}`) over the control connection.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn get_object(&self, digest: &str) -> Result<Bytes, Error> {
        let resp = self
            .send(|| self.request(Method::GET, path::OBJECT, &[digest]))
            .await?;
        bytes(resp).await
    }

    /// Probes existence and byte length of an object (`HEAD /v1/objects/{digest}`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn head_object(&self, digest: &str) -> Result<u64, Error> {
        let resp = self
            .send(|| self.request(Method::HEAD, path::OBJECT, &[digest]))
            .await?;
        resp.headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or_else(|| Error::Answer("HEAD /v1/objects answered without Content-Length".into()))
    }

    /// Deletes an unreferenced object (`DELETE /v1/objects/{digest}`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn delete_object(&self, digest: &str) -> Result<(), Error> {
        self.send(|| self.request(Method::DELETE, path::OBJECT, &[digest]))
            .await
            .map(|_| ())
    }

    /// What the machine holds of each of `digests`, in one request, in the order asked.
    pub(crate) async fn held_many(&self, digests: &[String]) -> Result<Vec<HeldObject>, Error> {
        let ask = HeldRequest {
            digests: digests.to_vec(),
        };
        let answer: HeldAnswer =
            json(self.send(|| self.request(Method::POST, path::OBJECTS_HELD, &[]).json(&ask)).await?).await?;
        Ok(answer.held)
    }

    /// `range` (`[first, end)`; an empty one: all of it) of an output at revision `rev` (0: its
    /// newest) over the already-warm HTTP/2 control connection. Used for small whole outputs and
    /// tiny probes so they avoid a cold bulk-lane TCP + TLS handshake.
    pub(crate) async fn get_output(
        &self,
        target: &OutputAt,
        range: (u64, u64),
        rev: u64,
    ) -> Result<Output, Error> {
        read_output(
            self,
            || self.request(Method::GET, path::OUTPUT, &[target.run.as_str(), &target.output]),
            target,
            range,
            rev,
        )
        .await
    }

    fn request(&self, method: Method, template: &str, args: &[&str]) -> RequestBuilder {
        self.private_headers(authorized(
            self.control.request(method, self.url(template, args)),
            &self.auth,
        ))
    }

    /// `template` with each `{parameter}` filled from `args`, in order, as one path segment.
    fn url(&self, template: &str, args: &[&str]) -> Url {
        let mut url = self.origin.read().unwrap_or_else(|e| e.into_inner()).clone();
        let mut args = args.iter();
        let mut segments = url.path_segments_mut().expect("an https URL has a path");
        segments.clear();
        let selected = self.private.as_ref().filter(|_| !template.starts_with(api::machine::PROJECT_EXECUTION_PREFIX));
        let path = if let Some(scope) = selected {
            segments.extend(["v1", "project-execution", scope.storage.project_id.as_str()]);
            template.strip_prefix("/v1/").unwrap_or(template.trim_start_matches('/'))
        } else { template.trim_start_matches('/') };
        segments.extend(path.split('/').map(|part| {
                match part.starts_with('{') {
                    true => *args.next().expect("an argument for each parameter"),
                    false => part,
                }
            }));
        drop(segments);
        url
    }
}

/// One output of a run, as `GET /v1/runs/{id}/outputs/{output}?index=&member=` names it: the run as its machine knows it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct OutputAt {
    pub run: crate::store::Sent,
    pub output: String,
    /// A list item's 1-based index; 0 for a single output.
    pub index: u32,
    /// One file of a tree output, by its manifest path; empty: the manifest.
    pub member: String,
}

/// HTTP/1.1 connections of one bulk lane.
#[derive(Clone)]
pub(crate) struct Bulk {
    machine: Machine,
    client: reqwest::Client,
}

impl Bulk {
    async fn handle_bulk_locked(&self, error: &api::error::Error) -> Result<bool, Error> {
        if error.code == "machine_locked" {
            self.machine.try_auto_unlock_rental(error).await
        } else if error.code == "project_locked" {
            self.machine.try_auto_unlock_project(error).await
        } else {
            Ok(false)
        }
    }

    /// Lands many whole objects in one request (`PUT /v1/objects`, cl-1123): `body`, `length` bytes of `OBJECTS_TYPE`. Answers
    /// what the machine holds of each, in their order. When `background` is true, marks the upload
    /// so the machine does not reset its rental idle clock.
    pub(crate) async fn put_objects(
        &self,
        length: u64,
        body: impl Into<reqwest::Body>,
        background: bool,
    ) -> Result<Vec<HeldObject>, Error> {
        self.machine.ensure_rental_audience().await;
        let body: reqwest::Body = body.into();
        let retry_body = body.as_bytes().map(|b| reqwest::Body::from(b.to_vec()));
        let build = |b: reqwest::Body| {
            let mut request = self
                .request(Method::PUT, path::OBJECTS, &[])
                .header(header::CONTENT_LENGTH, length)
                .header(header::CONTENT_TYPE, api::machine::OBJECTS_TYPE);
            if background {
                request = request.header(api::machine::BACKGROUND, "1");
            }
            request.body(b)
        };
        let resp = match send_with_pin(self.machine.pin, build(body)).await {
            Err(Error::Refused { status: 423, error }) if self.handle_bulk_locked(&error).await? => {
                if let Some(b) = retry_body {
                    send_with_pin(self.machine.pin, build(b)).await?
                } else {
                    return Err(Error::Transport(
                        "remote vault scope unlocked; retrying upload".into(),
                    ));
                }
            }
            other => other?,
        };
        let answer: HeldAnswer = json(resp).await?;
        Ok(answer.held)
    }

    /// Lands `[first, first + length)` of the object (`sha256:<hex>`, `total` bytes) from `body`;
    /// answers the ranges held after it. When `background` is true, marks the upload so the
    /// machine does not reset its rental idle clock.
    pub(crate) async fn put(
        &self,
        digest: &str,
        (first, length, total): (u64, u64, u64),
        body: impl Into<reqwest::Body>,
        background: bool,
    ) -> Result<Ranges, Error> {
        self.machine.ensure_rental_audience().await;
        let body: reqwest::Body = body.into();
        let retry_body = body.as_bytes().map(|b| reqwest::Body::from(b.to_vec()));
        let build = |b: reqwest::Body| {
            let mut request = self.request(Method::PUT, path::OBJECT, &[digest]);
            if total > 0 {
                let last = first + length.max(1) - 1;
                request = request.header(
                    header::CONTENT_RANGE,
                    format!("bytes {first}-{last}/{total}"),
                );
            }
            if background {
                request = request.header(api::machine::BACKGROUND, "1");
            }
            request
                .header(header::CONTENT_LENGTH, length)
                .header(header::CONTENT_TYPE, "application/octet-stream")
                .body(b)
        };
        let resp = match send_with_pin(self.machine.pin, build(body)).await {
            Err(Error::Refused { status: 423, error }) if self.handle_bulk_locked(&error).await? => {
                if let Some(b) = retry_body {
                    send_with_pin(self.machine.pin, build(b)).await?
                } else {
                    return Err(Error::Transport(
                        "remote vault scope unlocked; retrying upload".into(),
                    ));
                }
            }
            other => other?,
        };
        held(&resp)
    }

    /// `range` (`[first, end)`; an empty one: all of it) of an output at revision `rev` (0: its
    /// newest). A moved revision is a 412 refusal, a range past its end a 416.
    pub(crate) async fn get(
        &self,
        target: &OutputAt,
        range: (u64, u64),
        rev: u64,
    ) -> Result<Output, Error> {
        read_output(
            &self.machine,
            || self.request(Method::GET, path::OUTPUT, &[target.run.as_str(), &target.output]),
            target,
            range,
            rev,
        )
        .await
    }

    fn request(&self, method: Method, template: &str, args: &[&str]) -> RequestBuilder {
        let url = self.machine.url(template, args);
        self.machine.private_headers(authorized(self.client.request(method, url), &self.machine.auth))
    }
}

async fn read_output(
    machine: &Machine,
    build: impl Fn() -> RequestBuilder,
    target: &OutputAt,
    range: (u64, u64),
    rev: u64,
) -> Result<Output, Error> {
    read_range(
        machine,
        || {
            let mut request = build();
            if target.index > 0 {
                request = request.query(&[("index", target.index)]);
            }
            if !target.member.is_empty() {
                request = request.query(&[("member", &target.member)]);
            }
            request
        },
        range,
        rev,
    )
    .await
}

async fn read_range(
    machine: &Machine,
    build: impl Fn() -> RequestBuilder,
    (first, end): (u64, u64),
    rev: u64,
) -> Result<Output, Error> {
    let response = machine
        .send(|| {
            let mut request = build();
            if end > first {
                let spec = if end == u64::MAX {
                    format!("bytes={first}-")
                } else {
                    format!("bytes={first}-{}", end - 1)
                };
                request = request.header(header::RANGE, spec);
            }
            if rev > 0 {
                request = request.header(header::IF_MATCH, format!("\"{rev}\""));
            }
            request
        })
        .await?;
    output_from_response(response).await
}

async fn output_from_response(response: Response) -> Result<Output, Error> {
    let headers = response.headers();
    let text = |name: header::HeaderName| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned()
    };
    let unexpected = |what: &str| Error::Answer(format!("an output read answered {what}"));
    let rev = text(header::ETAG)
        .trim_matches('"')
        .parse()
        .map_err(|_| unexpected("no revision"))?;
    let media_type = text(header::CONTENT_TYPE);
    let (range, length) = match response.status() {
        StatusCode::PARTIAL_CONTENT => {
            let spelled = text(header::CONTENT_RANGE);
            content_range(&spelled)
                .ok_or_else(|| unexpected(&format!("Content-Range {spelled:?}")))?
        }
        _ => {
            let length = response
                .content_length()
                .ok_or_else(|| unexpected("no length"))?;
            ((0, length), length)
        }
    };
    let body = response.bytes_stream().map_err(transport);
    Ok(Output {
        rev,
        length,
        range,
        media_type,
        body: Box::pin(body),
    })
}

/// `bytes first-last/length` as (`[first, end)`, length).
fn content_range(value: &str) -> Option<((u64, u64), u64)> {
    let (range, length) = value.strip_prefix("bytes ")?.split_once('/')?;
    let (first, last) = range.split_once('-')?;
    let (first, last): (u64, u64) = (first.parse().ok()?, last.parse().ok()?);
    Some(((first, last + 1), length.parse().ok()?))
}

fn authorized(request: RequestBuilder, auth: &Auth) -> RequestBuilder {
    let request = request.header(api::machine::CLIENT, client_name());
    match auth.header() {
        Some(value) => request.header(header::AUTHORIZATION, value),
        None => request,
    }
}

/// This computer's sanitized host name, or `None` when empty.
pub(crate) fn local_device_name() -> Option<String> {
    let name = client_name().trim();
    (!name.is_empty()).then(|| name.to_owned())
}

/// This computer as its machines say it sent each run (`api::machine::CLIENT`, cl-1193): its host name.
fn client_name() -> &'static str {
    static NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NAME.get_or_init(|| {
        #[cfg(unix)]
        let name = rustix::system::uname().nodename().to_string_lossy().into_owned();
        #[cfg(not(unix))]
        let name = std::env::var("COMPUTERNAME").unwrap_or_default();
        name.chars().filter(|c| c.is_ascii_alphanumeric() || " .-_".contains(*c)).take(64).collect()
    })
}

fn builder(pin: [u8; 32], alpn: &[&[u8]]) -> reqwest::ClientBuilder {
    let mut tls = tls(Arc::new(Pinned::new(pin)));
    tls.alpn_protocols = alpn.iter().map(|p| p.to_vec()).collect();
    // A machine's answer never sends this client anywhere else: a pod is not trusted that far.
    tensorfs::fetch::http(&[]).expect("the webpki roots alone")
        .redirect(reqwest::redirect::Policy::none())
        .tls_backend_preconfigured(tls)
        .tcp_nodelay(true)
        .tcp_keepalive(PROBE)
        .tcp_keepalive_interval(PROBE)
        .tcp_keepalive_retries(PROBES)
        .http2_keep_alive_interval(PROBE)
        .http2_keep_alive_timeout(PROBE * PROBES)
        .no_proxy()
}

/// Sends `request`, updating the target machine's observed clock offset from every response's
/// `Date` header (including `401`/`403` refusals): returns a 2xx response, or the machine's refusal.
async fn send_with_pin(pin: [u8; 32], request: RequestBuilder) -> Result<Response, Error> {
    let response = request.send().await.map_err(transport)?;
    record_clock_from_headers(pin, response.headers());
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.bytes().await.unwrap_or_default();
    let error = match serde_json::from_slice::<Envelope>(&body) {
        Ok(envelope) => envelope.error,
        // A HEAD's refusal has no body; another service's is not ours.
        Err(_) if body.is_empty() => api::error::Error::new(
            kind(status),
            format!("http_{}", status.as_u16()),
            status.canonical_reason().unwrap_or("refused"),
        ),
        Err(_) => {
            return Err(Error::Answer(format!(
                "the machine answered {status} without the error envelope: {}",
                String::from_utf8_lossy(&body[..body.len().min(200)])
            )));
        }
    };
    Err(Error::Refused {
        status: status.as_u16(),
        error: Box::new(error),
    })
}

fn kind(status: StatusCode) -> Kind {
    match status.as_u16() {
        401 => Kind::Credential,
        403 => Kind::Forbidden,
        404 => Kind::NotFound,
        409 | 412 => Kind::Conflict,
        507 => Kind::Capacity,
        400..=499 => Kind::Validation,
        503 => Kind::Unavailable,
        _ => Kind::Internal,
    }
}

async fn json<T: DeserializeOwned>(response: Response) -> Result<T, Error> {
    parse(&String::from_utf8_lossy(&bytes(response).await?))
}

fn parse<T: DeserializeOwned>(text: &str) -> Result<T, Error> {
    serde_json::from_str(text)
        .map_err(|e| Error::Answer(format!("the machine answered unreadable JSON: {e}")))
}

async fn bytes(response: Response) -> Result<Bytes, Error> {
    response.bytes().await.map_err(transport)
}

fn held(response: &Response) -> Result<Ranges, Error> {
    let value = response
        .headers()
        .get(HELD)
        .map(|v| v.to_str().unwrap_or("-"));
    value
        .and_then(parse_held)
        .ok_or_else(|| Error::Answer(format!("the machine answered {HELD} {value:?}")))
}

/// A run's events, as the machine streams them: those this build reads.
pub(crate) type EventStream = std::pin::Pin<Box<dyn Stream<Item = Result<RunEvent, Error>> + Send>>;

/// `events`, its SSE read as a run's events: the Responses API's deltas, and each event this build knows.
fn run_events(events: impl Stream<Item = Result<sse::Event, Error>> + Send + 'static) -> impl Stream<Item = Result<RunEvent, Error>> + Send + 'static {
    events.filter_map(|event| async move {
        match event {
            // The Responses API's event object alone (xs-209): live, in no log.
            Ok(event) if event.event == ::api::machine::OUTPUT_TEXT_DELTA => Some(
                parse(&event.data).map(|delta| RunEvent { sequence: 0, at_ms: 0, event: Event::OutputTextDelta(delta) }),
            ),
            Ok(event) if Event::NAMES.contains(&event.event.as_str()) => Some(parse(&event.data)),
            Ok(_) => None,
            Err(e) => Some(Err(e)),
        }
    })
}

fn sse(response: Response) -> Result<impl Stream<Item = Result<sse::Event, Error>> + Send + 'static, Error> {
    let streams = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"));
    if !streams {
        return Err(Error::Answer(
            "the machine answered a stream that is not SSE".into(),
        ));
    }
    let decoded = (response.bytes_stream(), sse::Decoder::default(), false);
    Ok(futures_util::stream::unfold(decoded, |(mut bytes, mut decoder, mut ended)| async move {
        loop {
            match decoder.next() {
                Some(Ok(event)) => return Some((Ok(event), (bytes, decoder, ended))),
                Some(Err(e)) => return Some((Err(Error::Answer(format!("the machine's SSE: {e}"))), (bytes, decoder, true))),
                None if ended => return None,
                None => {}
            }
            match bytes.next().await {
                Some(Ok(chunk)) => decoder.feed(&chunk),
                Some(Err(e)) => return Some((Err(transport(e)), (bytes, decoder, true))),
                None => ended = true,
            }
        }
    }))
}

/// A transport failure with its causes: `Unreachable` when no connection was made.
fn transport(error: reqwest::Error) -> Error {
    let mut message = error.to_string();
    let mut source = std::error::Error::source(&error);
    while let Some(cause) = source {
        message = format!("{message}: {cause}");
        source = cause.source();
    }
    match error.is_connect() {
        true => Error::Unreachable(message),
        false => Error::Transport(message),
    }
}

/// How long `presented_leaf` waits for TCP connect + TLS handshake.
const LEAF_WAIT: Duration = Duration::from_secs(10);
/// Stagger delay between starting successive candidate peer endpoints (Happy Eyeballs).
const HAPPY_EYEBALLS_DELAY: Duration = Duration::from_millis(250);
/// Per-candidate TCP + pinned-TLS handshake timeout when racing multiple peer endpoints.
const CONNECT_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Probes a single `host:port` candidate by completing a TCP connect and TLS 1.3 handshake
/// verified strictly against `pin`.
async fn probe_pinned_connect(address: &str, pin: [u8; 32], timeout: Duration) -> Result<(), Error> {
    let unreachable = |e: std::io::Error| Error::Unreachable(format!("{address}: {e}"));
    let timed_out = || {
        Error::Unreachable(format!(
            "{address}: pinned-TLS connect timed out after {}s",
            timeout.as_secs()
        ))
    };
    let pinned = Arc::new(Pinned::new(pin));
    let connector = tokio_rustls::TlsConnector::from(Arc::new(tls(pinned)));
    let name = ServerName::try_from(SERVER_NAME).expect("a DNS name");
    tokio::time::timeout(timeout, async move {
        let tcp = tokio::net::TcpStream::connect(address)
            .await
            .map_err(unreachable)?;
        connector.connect(name, tcp).await.map_err(unreachable)?;
        Ok(())
    })
    .await
    .map_err(|_| timed_out())?
}

/// Races pinned-TLS connects across `candidates` in staggered Happy-Eyeballs order, returning
/// the first candidate whose TCP connect and pinned-TLS handshake succeed.
///
/// Candidate 0 starts immediately. Subsequent candidates start after `stagger` (or immediately
/// when an earlier in-flight candidate fails fast), so a healthy LAN endpoint wins without
/// opening a Tailscale connection while an unreachable LAN falls back to Tailscale cleanly.
pub(crate) async fn race_pinned_connect(
    candidates: &[String],
    pin: [u8; 32],
    stagger: Duration,
    timeout: Duration,
) -> Result<String, Error> {
    if candidates.is_empty() {
        return Err(Error::Unreachable("no candidate addresses to connect".into()));
    }
    if candidates.len() == 1 {
        probe_pinned_connect(&candidates[0], pin, timeout).await?;
        return Ok(candidates[0].clone());
    }
    let mut set = tokio::task::JoinSet::new();
    let mut next_idx = 0usize;
    let mut errors: Vec<String> = Vec::new();

    let first = candidates[0].clone();
    next_idx += 1;
    set.spawn(async move {
        let res = probe_pinned_connect(&first, pin, timeout).await;
        (first, res)
    });

    while !set.is_empty() || next_idx < candidates.len() {
        if next_idx < candidates.len() {
            tokio::select! {
                joined = set.join_next(), if !set.is_empty() => {
                    match joined {
                        Some(Ok((addr, Ok(())))) => {
                            set.abort_all();
                            return Ok(addr);
                        }
                        Some(Ok((_, Err(err)))) => {
                            errors.push(err.to_string());
                            let cand = candidates[next_idx].clone();
                            next_idx += 1;
                            set.spawn(async move {
                                let res = probe_pinned_connect(&cand, pin, timeout).await;
                                (cand, res)
                            });
                        }
                        Some(Err(join_err)) => {
                            errors.push(format!("connect task failed: {join_err}"));
                        }
                        None => {}
                    }
                }
                () = tokio::time::sleep(stagger) => {
                    let cand = candidates[next_idx].clone();
                    next_idx += 1;
                    set.spawn(async move {
                        let res = probe_pinned_connect(&cand, pin, timeout).await;
                        (cand, res)
                    });
                }
            }
        } else {
            match set.join_next().await {
                Some(Ok((addr, Ok(())))) => {
                    set.abort_all();
                    return Ok(addr);
                }
                Some(Ok((_, Err(err)))) => {
                    errors.push(err.to_string());
                }
                Some(Err(join_err)) => {
                    errors.push(format!("connect task failed: {join_err}"));
                }
                None => break,
            }
        }
    }

    Err(Error::Unreachable(errors.join("; ")))
}

/// The TLS leaf (DER) the machine at `address` presents, whatever it is. Nothing is sent: the
/// handshake is refused once the leaf is seen.
pub(crate) async fn presented_leaf(address: &str) -> Result<Vec<u8>, Error> {
    let unreachable = |e: std::io::Error| Error::Unreachable(format!("{address}: {e}"));
    let timed_out = || Error::Unreachable(format!("{address}: TLS probe timed out after {}s", LEAF_WAIT.as_secs()));
    let pinned = Arc::new(Pinned::new([0; 32]));
    let tcp = tokio::time::timeout(LEAF_WAIT, tokio::net::TcpStream::connect(address))
        .await
        .map_err(|_| timed_out())?
        .map_err(unreachable)?;
    let name = ServerName::try_from(SERVER_NAME).expect("a DNS name");
    let refused = tokio::time::timeout(
        LEAF_WAIT,
        tokio_rustls::TlsConnector::from(Arc::new(tls(pinned.clone()))).connect(name, tcp),
    )
    .await
    .map_err(|_| timed_out())?;
    let seen = pinned.seen.lock().unwrap_or_else(|e| e.into_inner()).take();
    match (seen, refused) {
        (Some(leaf), _) => Ok(leaf),
        (None, Err(e)) => Err(unreachable(e)),
        (None, Ok(_)) => Err(Error::Unreachable(format!("{address} presented no TLS leaf"))),
    }
}

/// TLS that admits exactly the leaf whose sha256 is the pin, whatever its name or dates say.
fn tls(pinned: Arc<Pinned>) -> rustls::ClientConfig {
    rustls::ClientConfig::builder_with_provider(pinned.provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("aws-lc-rs offers TLS 1.3")
        .dangerous()
        .with_custom_certificate_verifier(pinned)
        .with_no_client_auth()
}

#[derive(Debug)]
struct Pinned {
    pin: [u8; 32],
    provider: Arc<CryptoProvider>,
    /// The leaf the peer presented last.
    seen: Mutex<Option<Vec<u8>>>,
}

impl Pinned {
    fn new(pin: [u8; 32]) -> Self {
        Self {
            pin,
            provider: api::tls::pq_crypto_provider(),
            seen: Mutex::default(),
        }
    }
}

impl ServerCertVerifier for Pinned {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        *self.seen.lock().unwrap_or_else(|e| e.into_inner()) = Some(end_entity.to_vec());
        if Sha256::digest(end_entity.as_ref()).as_slice() == self.pin {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::General(
                "the machine presented another TLS leaf than the one pinned".into(),
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Server-sent events, as the WHATWG `text/event-stream` format reads them: lines end at CRLF, LF or
/// CR, a blank line dispatches an event that has data, and a stream's leading BOM is dropped.
mod sse {
    use std::collections::VecDeque;

    /// One dispatched event: its name (`message` when none was given) and its data lines joined by `\n`.
    #[derive(Debug, Default)]
    pub(crate) struct Event {
        pub event: String,
        pub data: String,
    }

    /// Maximum buffered bytes per SSE line or event before rejecting the stream (16 MiB).
    pub(crate) const MAX_BUFFER: usize = 16 * 1024 * 1024;

    /// Events from bytes fed in pieces of any size.
    #[derive(Default)]
    pub(crate) struct Decoder {
        line: Vec<u8>,
        pending: Event,
        after_cr: bool,
        started: bool,
        line_overflow: bool,
        event_overflow: bool,
        ready: VecDeque<Result<Event, String>>,
    }

    impl Decoder {
        pub(crate) fn feed(&mut self, bytes: &[u8]) {
            for &byte in bytes {
                match byte {
                    b'\n' if std::mem::take(&mut self.after_cr) => {}
                    b'\n' | b'\r' => {
                        self.after_cr = byte == b'\r';
                        if std::mem::take(&mut self.line_overflow) {
                            self.line.clear();
                            continue;
                        }
                        let line = std::mem::take(&mut self.line);
                        self.line_ended(&line);
                    }
                    _ => {
                        self.after_cr = false;
                        if self.line_overflow {
                            continue;
                        }
                        if self.line.len() >= MAX_BUFFER {
                            self.line.clear();
                            self.line_overflow = true;
                            self.ready.push_back(Err("an event line exceeded 16 MiB".into()));
                            continue;
                        }
                        self.line.push(byte);
                    }
                }
            }
        }

        /// The next event decoded so far, or a line that is not UTF-8 or exceeds the buffer cap.
        pub(crate) fn next(&mut self) -> Option<Result<Event, String>> {
            self.ready.pop_front()
        }

        fn line_ended(&mut self, line: &[u8]) {
            let Ok(mut line) = std::str::from_utf8(line) else {
                self.ready.push_back(Err("a line that is not UTF-8".into()));
                return;
            };
            if !std::mem::replace(&mut self.started, true) {
                line = line.strip_prefix('\u{feff}').unwrap_or(line);
            }
            if line.is_empty() {
                if std::mem::take(&mut self.event_overflow) {
                    self.pending = Event::default();
                    return;
                }
                let mut event = std::mem::take(&mut self.pending);
                if event.data.pop().is_some() {
                    if event.event.is_empty() {
                        event.event = "message".into();
                    }
                    self.ready.push_back(Ok(event));
                }
                return;
            }
            if self.event_overflow {
                return;
            }
            let (field, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.strip_prefix(' ').unwrap_or(value);
            match field {
                "event" => {
                    if self.pending.data.len().saturating_add(value.len()) > MAX_BUFFER {
                        self.pending = Event::default();
                        self.event_overflow = true;
                        self.ready.push_back(Err("an event exceeded 16 MiB".into()));
                        return;
                    }
                    self.pending.event = value.into();
                }
                "data" => {
                    if self.pending.event.len().saturating_add(self.pending.data.len()).saturating_add(value.len()).saturating_add(1) > MAX_BUFFER {
                        self.pending = Event::default();
                        self.event_overflow = true;
                        self.ready.push_back(Err("an event exceeded 16 MiB".into()));
                        return;
                    }
                    self.pending.data.push_str(value);
                    self.pending.data.push('\n');
                }
                // Comments (an empty field), `id` and `retry`: nothing here reads them.
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::sse::{Decoder, MAX_BUFFER};

    #[test]
    fn sse_decoder_rejects_oversized_line_and_event() {
        let mut decoder = Decoder::default();
        let chunk = vec![b'a'; 1024 * 1024];
        for _ in 0..(MAX_BUFFER / chunk.len() + 1) {
            decoder.feed(&chunk);
        }
        let err = decoder.next().expect("expected overflow error").unwrap_err();
        assert!(err.contains("16 MiB"), "unexpected error: {err}");

        // Oversized multi-line event payload also fails closed.
        let mut decoder = Decoder::default();
        let mut line = Vec::with_capacity(1024 * 1024 + 8);
        line.extend_from_slice(b"data: ");
        line.extend(std::iter::repeat_n(b'x', 1024 * 1024));
        line.push(b'\n');
        for _ in 0..(MAX_BUFFER / (1024 * 1024) + 1) {
            decoder.feed(&line);
        }
        let err = decoder.next().expect("expected event overflow error").unwrap_err();
        assert!(err.contains("16 MiB"), "unexpected error: {err}");
    }

    #[test]
    fn machine_with_addresses_orders_and_deduplicates_candidates() {
        let machine = super::Machine::with_addresses(
            "203.0.113.5:8443",
            &[
                "100.88.12.34:8443".into(),
                "192.168.1.50:8443".into(),
                "100.88.12.34:8443".into(),
            ],
            [0u8; 32],
            super::Auth::None,
        )
        .unwrap();
        assert_eq!(
            machine.candidates.as_slice(),
            &[
                "192.168.1.50:8443".to_owned(),
                "100.88.12.34:8443".to_owned(),
                "203.0.113.5:8443".to_owned(),
            ]
        );
        assert!(machine.identity().starts_with("https://192.168.1.50:8443/#"));
    }

    #[tokio::test]
    async fn race_pinned_connect_rejects_empty_and_unreachable_candidates() {
        let empty = super::race_pinned_connect(
            &[],
            [0u8; 32],
            std::time::Duration::from_millis(50),
            std::time::Duration::from_millis(200),
        )
        .await;
        assert!(matches!(empty, Err(super::Error::Unreachable(_))));

        // Bind then drop an ephemeral port to obtain a reliably closed loopback address.
        let closed_addr = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().to_string()
        };
        let err = super::race_pinned_connect(
            &[closed_addr.clone(), closed_addr],
            [0u8; 32],
            std::time::Duration::from_millis(25),
            std::time::Duration::from_millis(500),
        )
        .await;
        assert!(matches!(err, Err(super::Error::Unreachable(_))));
    }

    async fn spawn_pinned_tls_router(
        router: axum::Router,
    ) -> (String, [u8; 32], tokio::task::AbortHandle) {
        use hyper_util::{
            rt::{TokioExecutor, TokioIo},
            server::conn::auto,
            service::TowerToHyperService,
        };
        use rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject as _};
        use sha2::{Digest as _, Sha256};
        use std::sync::Arc;

        let (cert_pem, key_pem) = api::tls::mint_mldsa65_leaf(api::machine::SERVER_NAME)
            .expect("mint ML-DSA-65 leaf");
        let cert_der = CertificateDer::from_pem_slice(cert_pem.as_bytes()).unwrap();
        let pin: [u8; 32] = Sha256::digest(cert_der.as_ref()).into();
        let key_der = PrivateKeyDer::from_pem_slice(key_pem.as_bytes()).unwrap();
        let provider = api::tls::pq_crypto_provider();
        let mut server_cfg = rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert_der], key_der)
            .unwrap();
        server_cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(server_cfg));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let service = TowerToHyperService::new(router);
        let http = Arc::new(auto::Builder::new(TokioExecutor::new()));
        let task = tokio::spawn(async move {
            loop {
                let (stream, _) = match listener.accept().await {
                    Ok(pair) => pair,
                    Err(_) => break,
                };
                let _ = stream.set_nodelay(true);
                let acceptor = acceptor.clone();
                let http = http.clone();
                let service = service.clone();
                tokio::spawn(async move {
                    if let Ok(tls) = acceptor.accept(stream).await {
                        let _ = http.serve_connection(TokioIo::new(tls), service).await;
                    }
                });
            }
        })
        .abort_handle();
        (addr, pin, task)
    }

    #[tokio::test]
    async fn clock_offset_retry_heals_ahead_and_behind_skew() {
        use axum::{
            Router,
            http::{HeaderMap, StatusCode, header},
            response::{IntoResponse, Response},
            routing::get,
        };
        use api::machine::capability::MlDsa65Keypair;
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        for skew_secs in [2700_i64, -2700_i64] {
            let key = MlDsa65Keypair::from_seed(&[if skew_secs > 0 { 41_u8 } else { 42_u8 }; 32]).unwrap();
            let verifying = key.verifying_key();
            let attempts = Arc::new(AtomicUsize::new(0));
            let expected_pin = Arc::new(std::sync::OnceLock::<[u8; 32]>::new());

            let router = Router::new().route(
                "/v1/status",
                get({
                    let attempts = attempts.clone();
                    let expected_pin = expected_pin.clone();
                    move |headers: HeaderMap| {
                        let attempts = attempts.clone();
                        let expected_pin = expected_pin.clone();
                        async move {
                            attempts.fetch_add(1, Ordering::SeqCst);
                            let real_now = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap()
                                .as_secs() as i64;
                            let server_now = real_now + skew_secs;
                            let date_hdr = api::machine::capability::format_http_date(server_now);
                            let fp = api::ids::Digest::from_bytes(*expected_pin.get().unwrap())
                                .to_string();
                            let token = headers
                                .get(header::AUTHORIZATION)
                                .and_then(|v| v.to_str().ok())
                                .and_then(|v| v.strip_prefix("Cozy-Cap "))
                                .unwrap_or("");
                            let keys = [verifying];
                            let verified = api::machine::capability::verify_for(
                                token,
                                &[fp.as_str()],
                                &keys,
                                server_now,
                                "",
                            );
                            let mut resp: Response = match verified {
                                Ok(_) => {
                                    let mut frame = api::machine::StatusFrame::default();
                                    frame.node.worker_id = fp;
                                    frame.node.phase = api::machine::NodePhase::Ready;
                                    (StatusCode::OK, axum::Json(frame)).into_response()
                                }
                                Err(api::machine::capability::Refusal::Expired) => (
                                    StatusCode::UNAUTHORIZED,
                                    axum::Json(serde_json::json!({
                                        "error": {
                                            "kind": "credential",
                                            "code": "capability_expired",
                                            "message": "expired"
                                        }
                                    })),
                                )
                                    .into_response(),
                                Err(other) => (
                                    StatusCode::UNAUTHORIZED,
                                    axum::Json(serde_json::json!({
                                        "error": {
                                            "kind": "credential",
                                            "code": "capability_invalid",
                                            "message": format!("{other:?}")
                                        }
                                    })),
                                )
                                    .into_response(),
                            };
                            resp.headers_mut()
                                .insert(header::DATE, date_hdr.parse().unwrap());
                            resp
                        }
                    }
                }),
            );

            let (addr, pin, task) = spawn_pinned_tls_router(router).await;
            expected_pin.set(pin).unwrap();

            let machine = super::Machine::new(
                &addr,
                pin,
                super::Auth::Key {
                    key: Arc::new(key),
                    pin,
                    legacy_rental_worker: None,
                },
            )
            .unwrap();

            let frame = machine
                .status()
                .await
                .unwrap_or_else(|e| panic!("skew {skew_secs}s should self-heal via retry: {e}"));
            assert_eq!(frame.node.phase, api::machine::NodePhase::Ready);
            assert_eq!(
                attempts.load(Ordering::SeqCst),
                2,
                "first attempt gets 401 capability_expired + Date, single retry succeeds"
            );

            // Verify play.rs / WebRTC clock helper now tracks the skewed server clock.
            let real_now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs() as i64;
            let observed = super::machine_now(pin);
            let expected = real_now + skew_secs;
            assert!(
                observed.abs_diff(expected) <= 3,
                "machine_now({observed}) should match server clock({expected}) for skew {skew_secs}s"
            );

            task.abort();
        }
    }

    #[tokio::test]
    async fn rental_fingerprint_auth_v1_skew_detection() {
        use axum::{
            Router,
            http::{HeaderMap, StatusCode, header},
            response::{IntoResponse, Response},
            routing::get,
        };
        use api::machine::capability::MlDsa65Keypair;
        use std::sync::Arc;

        for modern in [true, false] {
            let key = MlDsa65Keypair::from_seed(&[if modern { 43_u8 } else { 44_u8 }; 32]).unwrap();
            let verifying = key.verifying_key();
            let expected_pin = Arc::new(std::sync::OnceLock::<[u8; 32]>::new());
            let hub_worker_id = "hub-worker-029";

            let router = Router::new()
                .route(
                    "/v1/status",
                    get({
                        let expected_pin = expected_pin.clone();
                        move || {
                            let expected_pin = expected_pin.clone();
                            async move {
                                let fp = api::ids::Digest::from_bytes(*expected_pin.get().unwrap())
                                    .to_string();
                                let mut frame = api::machine::StatusFrame::default();
                                frame.node.worker_id =
                                    if modern { fp } else { hub_worker_id.into() };
                                frame.node.phase = api::machine::NodePhase::Ready;
                                if modern {
                                    frame.node.capabilities =
                                        vec![api::node_status::node_cap::FINGERPRINT_AUTH_V1.into()];
                                }
                                let now = std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .unwrap()
                                    .as_secs() as i64;
                                let mut resp = (StatusCode::OK, axum::Json(frame)).into_response();
                                resp.headers_mut().insert(
                                    header::DATE,
                                    api::machine::capability::format_http_date(now)
                                        .parse()
                                        .unwrap(),
                                );
                                resp
                            }
                        }
                    }),
                )
                .route(
                    "/v1/runs",
                    get({
                        let expected_pin = expected_pin.clone();
                        move |headers: HeaderMap| {
                            let expected_pin = expected_pin.clone();
                            async move {
                                let fp = api::ids::Digest::from_bytes(*expected_pin.get().unwrap())
                                    .to_string();
                                let required_aud = if modern { fp.as_str() } else { hub_worker_id };
                                let token = headers
                                    .get(header::AUTHORIZATION)
                                    .and_then(|v| v.to_str().ok())
                                    .and_then(|v| v.strip_prefix("Cozy-Cap "))
                                    .unwrap_or("");
                                let now = std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .unwrap()
                                    .as_secs() as i64;
                                let keys = [verifying];
                                let resp: Response = match api::machine::capability::verify_for(
                                    token,
                                    &[required_aud],
                                    &keys,
                                    now,
                                    "",
                                ) {
                                    Ok(_) => (
                                        StatusCode::OK,
                                        axum::Json(serde_json::json!({"runs": []})),
                                    )
                                        .into_response(),
                                    Err(other) => (
                                        StatusCode::UNAUTHORIZED,
                                        axum::Json(serde_json::json!({
                                            "error": {
                                                "kind": "credential",
                                                "code": "capability_invalid",
                                                "message": format!("expected aud={required_aud}: {other:?}")
                                            }
                                        })),
                                    )
                                        .into_response(),
                                };
                                resp
                            }
                        }
                    }),
                );

            let (addr, pin, task) = spawn_pinned_tls_router(router).await;
            expected_pin.set(pin).unwrap();

            let machine = super::Machine::new(
                &addr,
                pin,
                super::Auth::Key {
                    key: Arc::new(key),
                    pin,
                    legacy_rental_worker: Some(hub_worker_id.into()),
                },
            )
            .unwrap();

            // Calling an authenticated endpoint triggers rental FINGERPRINT_AUTH_V1 detection once.
            use super::{Method, path};
            let resp = machine
                .send(|| machine.request(Method::GET, path::RUNS, &[]))
                .await
                .unwrap_or_else(|e| panic!("modern={modern} rental call failed: {e}"));
            assert!(resp.status().is_success());

            task.abort();
        }
    }

    #[tokio::test]
    async fn machine_client_auto_unlocks_mlkem1024_rental_and_never_auto_unlocks_project_scope() {
        use axum::{
            Router,
            body::Bytes,
            http::{HeaderMap, StatusCode},
            response::IntoResponse,
            routing::{get, post},
        };
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        use api::machine::capability::MlDsa65Keypair;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };

        let signing_key = MlDsa65Keypair::from_seed(&[77_u8; 32]).unwrap();
        let kem = Arc::new(project_vault::wrap::MlKem1024Keypair::generate().unwrap());
        let rental_key: [u8; 32] = [0xAB; 32];
        let aad = project_vault::wrap::WorkerKeybag::wrap_aad(api::machine::RENTAL_VAULT_SCOPE);
        let wrapped = project_vault::wrap::wrap_key_mlkem1024(&rental_key, kem.public_key(), &aad)
            .unwrap();
        let api_slot = api::machine::VaultWrappedSlot {
            algorithm: wrapped.algorithm,
            key_id: wrapped.key_id,
            kem_ct_b64: wrapped.kem_ct_b64,
            nonce_b64: wrapped.nonce_b64,
            wrapped_b64: wrapped.wrapped_b64,
        };

        let unlocked = Arc::new(AtomicBool::new(false));
        let unlock_calls = Arc::new(AtomicUsize::new(0));
        let saw_kem_header = Arc::new(AtomicBool::new(false));

        let router = Router::new()
            .route(
                "/v1/runs",
                get({
                    let unlocked = unlocked.clone();
                    let api_slot = api_slot.clone();
                    let saw_kem_header = saw_kem_header.clone();
                    move |headers: HeaderMap| {
                        let unlocked = unlocked.clone();
                        let api_slot = api_slot.clone();
                        let saw_kem_header = saw_kem_header.clone();
                        async move {
                            if headers.contains_key(api::machine::CLIENT_KEM) {
                                saw_kem_header.store(true, Ordering::SeqCst);
                            }
                            if headers.contains_key(api::machine::PROJECT_SCOPE) {
                                // Encrypted project scope: client_key_only, slot: null -> NEVER auto-unlocked!
                                return (
                                    StatusCode::LOCKED,
                                    axum::Json(serde_json::json!({
                                        "error": {
                                            "kind": "conflict",
                                            "code": "project_locked",
                                            "message": "project scope locked",
                                            "metadata": {
                                                "scope": "project:secret",
                                                "client_key_only": true,
                                                "slot": null
                                            }
                                        }
                                    })),
                                )
                                    .into_response();
                            }
                            if !unlocked.load(Ordering::SeqCst) {
                                return (
                                    StatusCode::LOCKED,
                                    axum::Json(serde_json::json!({
                                        "error": {
                                            "kind": "conflict",
                                            "code": "machine_locked",
                                            "message": "rental vault locked after restart",
                                            "metadata": {
                                                "scope": api::machine::RENTAL_VAULT_SCOPE,
                                                "client_key_only": false,
                                                "slot": api_slot
                                            }
                                        }
                                    })),
                                )
                                    .into_response();
                            }
                            (
                                StatusCode::OK,
                                axum::Json(api::machine::RunList {
                                    runs: vec![],
                                    ..Default::default()
                                }),
                            )
                                .into_response()
                        }
                    }
                }),
            )
            .route(
                "/v1/unlock",
                post({
                    let unlocked = unlocked.clone();
                    let unlock_calls = unlock_calls.clone();
                    move |body: Bytes| {
                        let unlocked = unlocked.clone();
                        let unlock_calls = unlock_calls.clone();
                        async move {
                            let req: api::machine::VaultUnlockRequest =
                                serde_json::from_slice(&body).unwrap();
                            let got = STANDARD.decode(&req.key_b64).unwrap();
                            assert_eq!(got.as_slice(), &rental_key);
                            assert!(!req.client_key_only);
                            unlock_calls.fetch_add(1, Ordering::SeqCst);
                            unlocked.store(true, Ordering::SeqCst);
                            (
                                StatusCode::OK,
                                axum::Json(api::machine::VaultScopeResponse {
                                    scope: api::machine::RENTAL_VAULT_SCOPE.into(),
                                    locked: false,
                                    client_key_only: false,
                                }),
                            )
                                .into_response()
                        }
                    }
                }),
            );

        let (addr, pin, task) = spawn_pinned_tls_router(router).await;
        let machine = super::Machine::new(
            &addr,
            pin,
            super::Auth::Key {
                key: Arc::new(signing_key),
                pin,
                legacy_rental_worker: None,
            },
        )
        .unwrap()
        .with_kem(kem);

        // 1. Default rental scope auto-unwraps ML-KEM-1024 slot -> POST /v1/unlock -> retries seamlessly!
        let list = machine.runs(0, 10).await.expect("auto-unlock + retry should succeed");
        assert!(list.runs.is_empty());
        assert_eq!(unlock_calls.load(Ordering::SeqCst), 1);
        assert!(saw_kem_header.load(Ordering::SeqCst));

        // 2. Project-scoped 423 project_locked is NEVER auto-unlocked by device KEM key!
        let project_machine = machine.with_project_scope_id("project:secret");
        let err = project_machine
            .runs(0, 10)
            .await
            .expect_err("project_locked must never be auto-unlocked with device key");
        match err {
            super::Error::Refused { status: 423, error } => {
                assert_eq!(error.code, "project_locked");
            }
            other => panic!("expected 423 project_locked, got {other:?}"),
        }
        assert_eq!(unlock_calls.load(Ordering::SeqCst), 1);

        task.abort();
    }

    #[tokio::test]
    async fn end_to_end_real_engine_project_scope_auto_unlock_lock_and_cross_client_recovery() {
        use api::machine::capability::MlDsa65Keypair;
        use bytes::Bytes;
        use sha2::{Digest as _, Sha256};
        use std::sync::Arc;

        fn scan_dir_contains(dir: &std::path::Path, needle: &[u8]) -> Vec<std::path::PathBuf> {
            let mut hits = Vec::new();
            let Ok(entries) = std::fs::read_dir(dir) else {
                return hits;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    hits.extend(scan_dir_contains(&path, needle));
                } else if let Ok(data) = std::fs::read(&path)
                    && data.windows(needle.len()).any(|w| w == needle)
                {
                    hits.push(path);
                }
            }
            hits
        }

        fn find_keybag_json(dir: &std::path::Path, scope_id: &str) -> Option<serde_json::Value> {
            let mut stack = vec![dir.to_path_buf()];
            while let Some(cur) = stack.pop() {
                let Ok(entries) = std::fs::read_dir(&cur) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path.file_name().and_then(|n| n.to_str()) == Some("keybag.json")
                        && let Ok(bytes) = std::fs::read(&path)
                        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
                        && val.get("scope_id").and_then(|v| v.as_str()) == Some(scope_id)
                    {
                        return Some(val);
                    }
                }
            }
            None
        }

        let dir = tempfile::tempdir().unwrap();
        let key_a = MlDsa65Keypair::from_seed(&[0x31u8; 32]).unwrap();
        let key_b = MlDsa65Keypair::from_seed(&[0x32u8; 32]).unwrap();
        let kem_a = Arc::new(project_vault::wrap::MlKem1024Keypair::generate().unwrap());
        let kem_b = Arc::new(project_vault::wrap::MlKem1024Keypair::generate().unwrap());

        let server = engine::in_process::SealedVaultWorkerServer::start(
            dir.path(),
            vec![key_a.verifying_key(), key_b.verifying_key()],
        )
        .await
        .expect("start real sealed-vault Engine HTTP server");

        let client_a = super::Machine::new(
            server.address(),
            server.cert_pin(),
            super::Auth::Key {
                key: Arc::new(key_a),
                pin: server.cert_pin(),
                legacy_rental_worker: None,
            },
        )
        .unwrap()
        .with_kem(kem_a);

        let client_b = super::Machine::new(
            server.address(),
            server.cert_pin(),
            super::Auth::Key {
                key: Arc::new(key_b),
                pin: server.cert_pin(),
                legacy_rental_worker: None,
            },
        )
        .unwrap()
        .with_kem(kem_b);

        // Create a real ProjectSecret (via Keybag) and derive ProjectWorkerScope in RAM.
        let created = project_vault::Keybag::create(
            "proj-e2e-alpha",
            project_vault::SecretString::from("correct horse battery staple".to_owned()),
        )
        .unwrap();
        let scope_a = crate::project::vault::ProjectWorkerScope::derive(&created.secret)
            .expect("derive worker scope from ProjectSecret");
        assert!(scope_a.scope_id.starts_with("project:"));
        assert!(!scope_a.scope_id.contains("proj-e2e-alpha"));

        // Debug representation must redact the symmetric key.
        let debug_repr = format!("{scope_a:?}");
        assert!(debug_repr.contains("[REDACTED]"));
        assert!(!debug_repr.contains(&hex::encode(scope_a.key.as_bytes())));

        // Unencrypted / locked local folder returns None from worker_scope_for_project.
        assert!(crate::project::vault::worker_scope_for_project(dir.path()).is_none());

        let canary = b"CANARY_TRACK_A_SECRET_OBJECT_BYTES_991122334455";
        let digest_hex = hex::encode(Sha256::digest(canary));
        let digest = format!("sha256:{digest_hex}");

        // 1. Client A with unlocked ProjectSecret sends PUT + GET + HEAD + held via
        //    Machine::with_project_scope(Some(scope)) -> auto-unlocks `project:<opaque_id>`
        //    with `client_key_only: true, slots: {}` on 423 project_locked and succeeds!
        let scoped_a = client_a.with_project_scope(Some(scope_a.clone()));
        let held_ranges = scoped_a
            .put_object(&digest, Bytes::from_static(canary))
            .await
            .expect("PUT /v1/objects/{digest} should auto-unlock project scope and succeed");
        assert_eq!(api::machine::held_bytes(&held_ranges), canary.len() as u64);

        let downloaded = scoped_a
            .get_object(&digest)
            .await
            .expect("GET /v1/objects/{digest} should succeed inside unlocked scope");
        assert_eq!(downloaded.as_ref(), canary);
        assert_eq!(
            scoped_a.head_object(&digest).await.expect("HEAD should succeed"),
            canary.len() as u64
        );
        let held_list = scoped_a
            .held_many(std::slice::from_ref(&digest))
            .await
            .expect("POST /v1/objects/held should succeed");
        assert_eq!(api::machine::held_bytes(&held_list[0].ranges), canary.len() as u64);

        // Verify Bulk::put also respects Cozy-Project-Scope and auto-unlocks!
        let canary_bulk = b"CANARY_TRACK_A_BULK_OBJECT_BYTES_77889900";
        let bulk_digest = format!("sha256:{}", hex::encode(Sha256::digest(canary_bulk)));
        let bulk_lane = scoped_a.bulk().unwrap();
        let bulk_held = bulk_lane
            .put(
                &bulk_digest,
                (0, canary_bulk.len() as u64, canary_bulk.len() as u64),
                canary_bulk.to_vec(),
                false,
            )
            .await
            .expect("Bulk::put should succeed inside unlocked project scope");
        assert_eq!(api::machine::held_bytes(&bulk_held), canary_bulk.len() as u64);

        // 2. Lock the remote project scope -> a Calcifer handle WITHOUT ProjectSecret
        //    (local project locked) gets 423 project_locked and CANNOT auto-unlock!
        let lock_resp = client_a
            .lock_vault_scope(&scope_a.scope_id)
            .await
            .expect("POST /v1/vault-scopes/{scope}/lock should succeed");
        assert!(lock_resp.locked);
        assert!(lock_resp.client_key_only);

        let locked_client_a = client_a.with_project_scope_id(&scope_a.scope_id);
        let err = locked_client_a
            .get_object(&digest)
            .await
            .expect_err("locked Calcifer handle without ProjectSecret must get 423 project_locked");
        match err {
            super::Error::Refused { status: 423, error } => {
                assert_eq!(error.code, "project_locked");
            }
            other => panic!("expected 423 project_locked, got {other:?}"),
        }

        // 3. A second Calcifer client (different Ed25519 key!) holding the same ProjectSecret
        //    derives the exact same ProjectWorkerScope, auto-unlocks on 423 project_locked,
        //    and downloads the exact bytes back!
        let unlocked_secret_b = created
            .keybag
            .unlock(project_vault::Credential::Passphrase(
                project_vault::SecretString::from("correct horse battery staple".to_owned()),
            ))
            .unwrap();
        let scope_b = crate::project::vault::ProjectWorkerScope::derive(&unlocked_secret_b)
            .expect("derive worker scope on client B");
        assert_eq!(scope_a.scope_id, scope_b.scope_id);
        assert_eq!(scope_a.key.as_bytes(), scope_b.key.as_bytes());

        let scoped_b = client_b.with_project_scope(Some(scope_b.clone()));
        let got_from_b = scoped_b
            .get_object(&digest)
            .await
            .expect("client B with ProjectSecret should auto-unlock on 423 and read object");
        assert_eq!(got_from_b.as_ref(), canary);
        let got_bulk_from_b = scoped_b
            .get_object(&bulk_digest)
            .await
            .expect("client B should also read bulk-uploaded object");
        assert_eq!(got_bulk_from_b.as_ref(), canary_bulk);

        // Lock again and verify DELETE auto-unlocks cleanly too when uploader's unlocked handle is used.
        client_b.lock_vault_scope(&scope_b.scope_id).await.unwrap();
        scoped_a
            .delete_object(&bulk_digest)
            .await
            .expect("DELETE /v1/objects/{digest} should auto-unlock and succeed for uploader");
        client_a.lock_vault_scope(&scope_a.scope_id).await.unwrap();

        // 4. On-disk engine scan confirms ZERO plaintext canary bytes and
        //    `"client_key_only": true`, `"slots": {}` in `keybag.json`!
        let engine_dir = server.engine_dir();
        assert!(
            scan_dir_contains(engine_dir, canary).is_empty(),
            "plaintext canary leaked on worker disk!"
        );
        assert!(
            scan_dir_contains(engine_dir, canary_bulk).is_empty(),
            "plaintext bulk canary leaked on worker disk!"
        );
        let keybag = find_keybag_json(engine_dir, &scope_a.scope_id)
            .expect("expected keybag.json for remote project scope");
        assert_eq!(keybag["client_key_only"], serde_json::json!(true));
        assert_eq!(keybag["slots"], serde_json::json!({}));
    }

    #[tokio::test]
    async fn mldsa65_auth_and_pq_tls_negotiates_mlkem1024_and_mldsa65() {
        use api::machine::{
            StatusFrame,
            capability::{MlDsa65Keypair, SCHEME, verify},
            path,
        };
        use axum::{Json, Router, http::HeaderMap, routing::get};
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let kp = Arc::new(MlDsa65Keypair::from_seed(&[0x88u8; 32]).expect("ml-dsa-65 keypair"));
        let expected_vk = kp.verifying_key();
        let verified_mldsa = Arc::new(AtomicBool::new(false));
        let verified_flag = verified_mldsa.clone();
        let vk_for_route = expected_vk.clone();

        let router = Router::new().route(
            path::STATUS,
            get(move |headers: HeaderMap| {
                let verified_flag = verified_flag.clone();
                let vk_for_route = vk_for_route.clone();
                async move {
                    let auth = headers
                        .get(axum::http::header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.strip_prefix(SCHEME))
                        .expect("Cozy-Cap header");
                    let payload_b64 = auth.split_once('.').unwrap().0;
                    let payload = base64::Engine::decode(
                        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
                        payload_b64,
                    )
                    .unwrap();
                    let grant: api::machine::capability::Grant =
                        serde_json::from_slice(&payload).unwrap();
                    assert!(grant.key.starts_with(api::machine::capability::ML_DSA_65_KEY_ID_PREFIX));
                    let now = super::local_unix_secs();
                    let (_g, signer) = verify(
                        auth,
                        &grant.machine,
                        std::slice::from_ref(&vk_for_route),
                        now,
                        "",
                    )
                    .expect("ML-DSA-65 Cozy-Cap must verify");
                    assert_eq!(signer, vk_for_route);
                    verified_flag.store(true, Ordering::SeqCst);
                    Json(StatusFrame::default())
                }
            }),
        );

        let (addr, pin, task) = spawn_pinned_tls_router(router).await;

        // 1) Prove Calcifer's real `tls(Pinned::new(pin))` negotiates pure `NamedGroup::MLKEM1024`
        //    against an ML-DSA-65 X.509 leaf (ZERO ECC!).
        let tcp = tokio::net::TcpStream::connect(&addr).await.unwrap();
        let name = rustls::pki_types::ServerName::try_from(api::machine::SERVER_NAME).unwrap();
        let tls_stream = tokio_rustls::TlsConnector::from(Arc::new(super::tls(Arc::new(
            super::Pinned::new(pin),
        ))))
        .connect(name, tcp)
        .await
        .expect("Calcifer pure PQ TLS handshake");
        assert_eq!(
            tls_stream
                .get_ref()
                .1
                .negotiated_key_exchange_group()
                .map(|g| g.name()),
            Some(rustls::NamedGroup::MLKEM1024),
            "Calcifer pinned TLS client must negotiate pure MLKEM1024"
        );
        drop(tls_stream);

        // 2) Prove `Machine` with `Auth::Key` (`ML-DSA-65`) authenticates over HTTP/2 + pinned PQ TLS.
        let machine = super::Machine::new(
            &addr,
            pin,
            super::Auth::Key {
                key: kp,
                pin,
                legacy_rental_worker: None,
            },
        )
        .unwrap();
        let _status = machine.status().await.expect("ML-DSA-65 status call");
        assert!(verified_mldsa.load(Ordering::SeqCst));

        task.abort();
    }
}
