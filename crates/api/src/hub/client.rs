//! One Hub as one credential: a method per route cozy calls, each named for its operation in
//! `api/openapi.yaml` and given its route as written there.
use std::sync::{
    Arc,
    atomic::{AtomicI64, Ordering},
};

use percent_encoding::{AsciiSet, CONTROLS, utf8_percent_encode};
use reqwest::header::{ACCEPT, HeaderMap, HeaderName, HeaderValue, IF_NONE_MATCH};
use reqwest::{Method, Request, RequestBuilder, Response, StatusCode};
use serde::de::DeserializeOwned;
use serde_json::json;

use platform::paths::Home;
use crate::{config::Origin, error::Error as Refusal};

use crate::hub::{Error, ParsedServerTime, ServerTimeSource};
use crate::hub::datasets::{
    DatasetAnswer, DatasetCard, DatasetDeleted, DatasetGrantsRequest, DatasetGrantsResponse,
    DatasetRelease, DatasetSearch, DatasetSnapshot, DatasetUnpublished, DatasetUpdate, Stretch, Told,
    normalize_sha256,
};
use crate::hub::device::UserSession;
use crate::hub::types::*;

/// `file` as a request's body, each stretch of it told as it goes.
fn told_body(file: std::fs::File, told: Told) -> reqwest::Body {
    use tokio::io::AsyncReadExt as _;
    let file = tokio::fs::File::from_std(file);
    reqwest::Body::wrap_stream(futures_util::stream::try_unfold((file, told), |(mut file, told)| async move {
        let mut part = vec![0; 256 << 10];
        let read = file.read(&mut part).await?;
        part.truncate(read);
        told(Stretch::Moved(read as u64));
        Ok::<_, std::io::Error>((read > 0).then_some((part, (file, told))))
    }))
}

/// Who a request speaks as.
#[derive(Clone)]
pub enum Credential {
    Anonymous,
    /// A signed-in user: a Bearer from device-key login, minted again when stale or refused.
    User(Arc<UserSession>),
    /// A fixed Bearer: an enrollment's email-proven token, for the calls only it may make.
    Bearer(String),
    /// A rental pod's machine, on the worker routes: each request signed by the key of the leaf
    /// the Hub pinned to its attempt. It holds no Hub secret.
    Worker { id: String, sign: WorkerSigner },
}

/// Signs a worker request's [`worker_message`] with the machine's leaf key:
/// NIST FIPS 204 `ML-DSA-65` (3309 bytes raw, encoded as unpadded base64url).
pub type WorkerSigner = Arc<dyn Fn(&[u8]) -> Result<Vec<u8>, String> + Send + Sync>;

/// The text a worker request signs (Tensorhub `internal/workerauth`): the domain, method, request
/// URI, worker id, Unix seconds and the body's SHA-256, one per line.
pub fn worker_message(method: &str, uri: &str, worker: &str, unix: u64, body: &[u8]) -> Vec<u8> {
    use sha2::Digest;
    let body = hex::encode(sha2::Sha256::digest(body));
    ["cozy.worker-request/1", method, uri, worker, &unix.to_string(), &body].join("\n").into_bytes()
}

/// One Hub, at its origin, and the credential every call speaks as.
#[derive(Clone)]
pub struct Client {
    origin: String,
    http: reqwest::Client,
    /// Optional dedicated bulk-transfer client (no 30s read_timeout) for presigned object PUT/GET.
    bulk_http: Option<reqwest::Client>,
    credential: Credential,
    /// Signed seconds to add to local Unix time when signing `Credential::Worker` requests
    /// (`worker.clock_skew` resync, th-439). Shared across clones and clients for the same Hub.
    worker_clock_offset_s: Arc<AtomicI64>,
    at_once: bool,
}

/// Explicit model/checkpoint JSON representation; legacy Hubs may ignore this on reads.
const MODEL_MEDIA_TYPE: &str = "application/vnd.cozy.model+json;version=2";

/// What a path parameter escapes: the `url` crate's path-segment set, so a value stays one segment.
const SEGMENT: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'#')
    .add(b'<')
    .add(b'>')
    .add(b'?')
    .add(b'`')
    .add(b'{')
    .add(b'}')
    .add(b'/')
    .add(b'%');

impl Client {
    /// A client of the Hub at `origin` speaking as `credential`, over `http` ([`crate::hub::http`]).
    pub fn connect(origin: &str, http: reqwest::Client, credential: Credential) -> Self {
        let origin = origin.trim_end_matches('/').to_owned();
        Self {
            origin,
            http,
            bulk_http: None,
            credential,
            worker_clock_offset_s: Arc::new(AtomicI64::new(0)),
            at_once: false,
        }
    }

    /// Whether a person waits for its calls, at a computer that may have no network: while no connection came about a moment ago, none
    /// is tried then.
    pub fn at_once(mut self, at_once: bool) -> Self {
        self.at_once = at_once;
        self
    }

    /// Shares a worker clock offset (signed seconds added to local Unix time when signing
    /// `Credential::Worker` requests) across clients talking to the same Hub (th-439).
    pub fn with_worker_clock_offset(mut self, offset_s: Arc<AtomicI64>) -> Self {
        self.worker_clock_offset_s = offset_s;
        self
    }

    /// Current signed worker clock offset in seconds (Hub clock minus local clock).
    pub fn worker_clock_offset_s(&self) -> i64 {
        self.worker_clock_offset_s.load(Ordering::Acquire)
    }

    /// Attaches a dedicated bulk-transfer HTTP client (from [`crate::hub::bulk_http`], without a
    /// 30 s `read_timeout`) used for presigned object-storage PUTs and GETs.
    pub fn with_bulk_http(mut self, bulk_http: reqwest::Client) -> Self {
        self.bulk_http = Some(bulk_http);
        self
    }

    /// `hub` as this computer's signed-in user, over `http`; refused when it holds no device key
    /// there, `login` (asked only then) signing it in.
    pub fn signed_in(
        hub: &Origin,
        home: &Home,
        http: reqwest::Client,
        login: impl FnOnce() -> String,
    ) -> Result<Self, Refusal> {
        let session = UserSession::open(hub, home, login)?;
        Ok(Self::connect(
            hub,
            http,
            Credential::User(Arc::new(session)),
        ))
    }

    /// The same Hub, anonymously: for the exchanges that mint a credential.
    pub fn anonymous(&self) -> Self {
        self.with(Credential::Anonymous)
    }

    /// The same Hub as another credential, over the same connections.
    pub fn with(&self, credential: Credential) -> Self {
        Self {
            origin: self.origin.clone(),
            http: self.http.clone(),
            bulk_http: self.bulk_http.clone(),
            credential,
            worker_clock_offset_s: self.worker_clock_offset_s.clone(),
            at_once: self.at_once,
        }
    }

    pub(crate) fn origin(&self) -> &str {
        &self.origin
    }

    /// The HTTP client it calls the Hub over, with the Hub's roots.
    pub(crate) fn http(&self) -> &reqwest::Client {
        &self.http
    }

    /// The HTTP client for bulk presigned storage transfers (no short `read_timeout` when configured).
    pub(crate) fn bulk_http(&self) -> &reqwest::Client {
        self.bulk_http.as_ref().unwrap_or(&self.http)
    }

    pub fn credential(&self) -> &Credential {
        &self.credential
    }

    pub async fn get_protected_resource_metadata(&self) -> Result<ProtectedResource, Error> {
        self.json(self.at(Method::GET, "/.well-known/oauth-protected-resource", &[]))
            .await
    }

    pub async fn get_current_account(&self) -> Result<Account, Error> {
        self.json(self.at(Method::GET, "/v1/accounts/current", &[]))
            .await
    }

    pub async fn register_account(&self, account: &str) -> Result<Account, Error> {
        let request = self.at(Method::PUT, "/v1/accounts/{account}", &[account]);
        self.json(request.json(&json!({}))).await
    }

    /// Revokes every device key of the account but the caller's: an email-proven Bearer's call.
    pub async fn revoke_other_device_keys(&self) -> Result<(), Error> {
        self.send(self.at(Method::DELETE, "/v1/auth/v1/device-keys", &[]))
            .await
            .map(drop)
    }

    pub(crate) async fn begin_device_key_enrollment(
        &self,
        email: &str,
        public_key: &str,
        label: &str,
    ) -> Result<DeviceKeyEnrollment, Error> {
        let body = json!({"email": email, "public_key": public_key, "label": label});
        let request = self.at(Method::POST, "/v1/auth/v1/device-keys/enroll/begin", &[]);
        self.json(request.json(&body)).await
    }

    /// POSTs `body` to `path` under AuthKit's mount: a step AuthKit itself named for a sign-in,
    /// which only AuthKit's contract holds, so it is the one call `at`'s routes don't list.
    /// `path` is plain segments (`account/recovery/confirm`); the caller checks it.
    pub async fn authkit_step(&self, path: &str, body: &serde_json::Value) -> Result<(), Error> {
        let url = format!("{}/v1/auth/v1/{path}", self.origin);
        let request = self.http.request(Method::POST, url).header(ACCEPT, "application/json");
        self.send(request.json(body)).await.map(drop)
    }

    pub(crate) async fn finish_device_key_enrollment(
        &self,
        enrollment_id: &str,
        code: &str,
        signature: &str,
    ) -> Result<AuthResult, Error> {
        let body = json!({"enrollment_id": enrollment_id, "code": code, "signature": signature});
        let request = self.at(Method::POST, "/v1/auth/v1/device-keys/enroll/finish", &[]);
        self.json(request.json(&body)).await
    }

    pub(crate) async fn begin_device_key_login(
        &self,
        device_key_id: &str,
    ) -> Result<DeviceKeyChallenge, Error> {
        let request = self.at(Method::POST, "/v1/auth/v1/device-keys/login/begin", &[]);
        self.json(request.json(&json!({"device_key_id": device_key_id})))
            .await
    }

    pub(crate) async fn finish_device_key_login(
        &self,
        challenge_id: &str,
        signature: &str,
    ) -> Result<AuthResult, Error> {
        let request = self.at(Method::POST, "/v1/auth/v1/device-keys/login/finish", &[]);
        self.json(request.json(&json!({"challenge_id": challenge_id, "signature": signature})))
            .await
    }

    pub async fn revoke_sign_in_key(&self, id: &str) -> Result<(), Error> {
        self.send(self.at(Method::DELETE, "/v1/auth/v1/me/sign-in-keys/{id}", &[id]))
            .await
            .map(drop)
    }

    pub async fn get_credit(&self) -> Result<CreditResponse, Error> {
        self.json(self.at(Method::GET, "/v1/credit", &[])).await
    }

    pub async fn get_execution_environment(&self) -> Result<ExecutionEnvironment, Error> {
        self.json(self.at(Method::GET, "/v1/execution-environment", &[]))
            .await
    }

    /// Searches Hub models, optionally appending `include=expert` (`expert`, plus LoRA `triggers` and `strength`).
    #[allow(clippy::too_many_arguments)]
    pub async fn search_models_with_expert(
        &self,
        q: Option<&str>,
        family: Option<&str>,
        tags: &[String],
        no_tags: &[String],
        limit: u32,
        offset: u32,
        role: Option<&str>,
        include_expert: bool,
    ) -> Result<ModelSearch, Error> {
        let request = self.at(Method::GET, "/v1/models", &[]);
        let tagged = tags
            .iter()
            .map(|t| ("tag", t.as_str()))
            .chain(no_tags.iter().map(|t| ("no_tag", t.as_str())));
        let include = include_expert.then_some("expert");
        self.json(
            request
                .query(&[("q", q), ("family", family), ("role", role), ("include", include)])
                .query(&tagged.collect::<Vec<_>>())
                .query(&[("limit", limit), ("offset", offset)]),
        )
        .await
    }

    pub async fn get_model(&self, org: &str, name: &str) -> Result<ModelCard, Error> {
        self.json(model_media(self.at(Method::GET, "/v1/models/{org}/{name}", &[org, name])))
            .await
    }

    /// Fetches official Cozy prompting guides from TensorHub (`GET /v1/guides`,
    /// `cozy.package.guides/1`, filtered by `?package=&family=`).
    pub async fn lineage_guides(
        &self,
        lineage: Option<&str>,
        family: Option<&str>,
    ) -> Result<crate::guides::LineageGuideRegistry, Error> {
        let trimmed_lineage = lineage.map(str::trim).filter(|s| !s.is_empty());
        let package_param = trimmed_lineage.map(crate::guides::package_query_for_lineage);
        let mut params: Vec<(&str, String)> = Vec::new();
        if let Some(pkg) = package_param {
            params.push(("package", pkg));
        }
        if let Some(lineage) = trimmed_lineage {
            params.push(("lineage", lineage.to_owned()));
        }
        if let Some(family) = family.map(str::trim).filter(|s| !s.is_empty()) {
            params.push(("family", family.to_owned()));
        }
        let request = self.at(Method::GET, "/v1/guides", &[]).query(&params);
        let raw: serde_json::Value = self.json(request).await?;
        let mut registry = crate::guides::LineageGuideRegistry::from_hub_json(raw)
            .map_err(Error::Answer)?;
        if let Some(want) = trimmed_lineage
            && !want.contains('/')
        {
            let canonical = crate::guides::find(want)
                .map(|g| g.lineage.as_str())
                .unwrap_or(want);
            registry
                .guides
                .retain(|g| g.lineage.eq_ignore_ascii_case(canonical) || g.lineage.eq_ignore_ascii_case(want));
        }
        Ok(registry)
    }

    /// Fetches official lineage prompt guides from TensorHub, falling back gracefully to the
    /// embedded offline `crates/api/guides/lineages.json` registry if the Hub is unreachable or
    /// predates `GET /v1/guides`.
    pub async fn lineage_guides_or_embedded(
        &self,
        lineage: Option<&str>,
        family: Option<&str>,
    ) -> (crate::guides::LineageGuideRegistry, bool) {
        if let Ok(live) = self.lineage_guides(lineage, family).await {
            return (live, true);
        }
        let embedded = crate::guides::registry();
        let want_lineage = lineage
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|raw| {
                crate::guides::find(raw)
                    .map(|g| g.lineage.as_str())
                    .unwrap_or(raw)
                    .to_ascii_lowercase()
            });
        let want_family = family
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);
        let guides = embedded
            .guides
            .iter()
            .filter(|g| {
                want_lineage
                    .as_deref()
                    .is_none_or(|want| g.lineage.eq_ignore_ascii_case(want))
                    && want_family
                        .as_deref()
                        .is_none_or(|want| g.family.eq_ignore_ascii_case(want))
            })
            .cloned()
            .collect();
        (
            crate::guides::LineageGuideRegistry {
                schema: embedded.schema.clone(),
                version: embedded.version,
                guides,
            },
            false,
        )
    }

    /// Its owner's edit of a model: its discovery family (empty clears it) and its tags, each field given set.
    pub async fn update_model(&self, org: &str, name: &str, edit: &ModelUpdate) -> Result<ModelAnswer, Error> {
        let request = self.at(Method::PATCH, "/v1/models/{org}/{name}", &[org, name]);
        self.json(request.json(edit)).await
    }

    /// Sets a model's display metadata: its triggers, each kept whole (none clears them), and
    /// recommended strength (`Some(None)` clears it); a `None` field is left as it is.
    pub async fn set_model_display(
        &self,
        org: &str,
        name: &str,
        triggers: Option<&[String]>,
        strength: Option<Option<f64>>,
    ) -> Result<ModelAnswer, Error> {
        let mut body = serde_json::Map::new();
        if let Some(triggers) = triggers {
            body.insert("triggers".into(), json!(triggers));
        }
        if let Some(strength) = strength {
            body.insert("strength".into(), json!(strength));
        }
        let request = self.at(Method::PATCH, "/v1/models/{org}/{name}/display", &[org, name]);
        self.json(request.json(&body)).await
    }

    /// Records that org/name mirrors `source`: an admin's, into a parked org or crediting a root model.
    pub async fn mirror_model(
        &self,
        org: &str,
        name: &str,
        source: &str,
    ) -> Result<ModelMirror, Error> {
        let request = self.at(Method::PUT, "/v1/models/{org}/{name}/mirror", &[org, name]);
        self.json(request.json(&json!({"source": source}))).await
    }

    /// Records checkpoint `sha256:<hex>` (its tree, `length` bytes) as a checkpoint of org/name: the Hub
    /// takes it when the account may read its whole closure, so nothing uploads.
    pub async fn create_model_checkpoint(
        &self,
        org: &str,
        name: &str,
        checkpoint: &str,
        length: i64,
    ) -> Result<ModelCheckpoint, Error> {
        let request = self.at(Method::POST, "/v1/models/{org}/{name}/checkpoints", &[org, name]);
        let sha256 = checkpoint.trim_start_matches("sha256:");
        self.json(request.json(&json!({"checkpoint": {"sha256": sha256, "length": length}}))).await
    }

    /// Sets an org's display name, links and claim handles (a platform admin); each given field
    /// replaces the stored one, and an org that does not exist yet is parked.
    pub async fn edit_org(
        &self,
        org: &str,
        name: Option<&str>,
        links: Option<&[String]>,
        handles: Option<&[String]>,
    ) -> Result<OrgPage, Error> {
        let mut body = serde_json::Map::new();
        if let Some(name) = name {
            body.insert("display_name".into(), json!(name));
        }
        if let Some(links) = links {
            body.insert("links".into(), json!(links));
        }
        if let Some(handles) = handles {
            body.insert("handles".into(), json!(handles));
        }
        let request = self.at(Method::PUT, "/v1/orgs/{org}", &[org]);
        self.json(request.json(&body)).await
    }

    /// Claims a parked org: its code and where to post it, until a handle's page shows it.
    pub async fn claim_org(&self, org: &str) -> Result<OrgClaim, Error> {
        self.json(self.at(Method::POST, "/v1/orgs/{org}/claim", &[org]))
            .await
    }

    pub async fn delete_model(&self, org: &str, name: &str) -> Result<(), Error> {
        self.send(self.at(Method::DELETE, "/v1/models/{org}/{name}", &[org, name]))
            .await
            .map(drop)
    }

    pub async fn delete_model_checkpoint(
        &self,
        org: &str,
        name: &str,
        checkpoint: &str,
    ) -> Result<(), Error> {
        let request = self.at(
            Method::DELETE,
            "/v1/models/{org}/{name}/checkpoints/{checkpoint}",
            &[org, name, checkpoint],
        );
        self.send(request).await.map(drop)
    }

    /// Deletes release `release`; its version is never published again.
    pub async fn delete_model_release(&self, org: &str, name: &str, release: &str) -> Result<(), Error> {
        let request = self.at(
            Method::DELETE,
            "/v1/models/{org}/{name}/releases/{release}",
            &[org, name, release],
        );
        self.send(request).await.map(drop)
    }

    /// Publish a release with one checkpoint per lane. Owners may unpublish it later.
    pub async fn publish_model_release(
        &self,
        org: &str,
        name: &str,
        release: &str,
        checkpoints: &[String],
    ) -> Result<ModelRelease, Error> {
        let request = self.at(
            Method::PUT,
            "/v1/models/{org}/{name}/releases/{release}",
            &[org, name, release],
        );
        self.json(model_media(request).json(&json!({"checkpoints": checkpoints}))).await
    }

    /// Withdraw public access while retaining the release and its checkpoints for its owner.
    pub async fn unpublish_model_release(&self, org: &str, name: &str, release: &str) -> Result<crate::calcifer::hub::ModelUnpublished, Error> {
        let request = self.at(Method::POST, "/v1/models/{org}/{name}/releases/{release}/unpublish", &[org, name, release]);
        self.json(model_media(request)).await
    }

    // ---------------------------------------------------------------- datasets (`tensorhub#1701`)

    /// Lists public datasets, and (when signed in) the caller's and its orgs' private datasets.
    pub async fn list_datasets(
        &self,
        q: Option<&str>,
        tags: &[String],
        no_tags: &[String],
        limit: u32,
        offset: u32,
    ) -> Result<DatasetSearch, Error> {
        let request = self.at(Method::GET, "/v1/datasets", &[]);
        let tagged = tags
            .iter()
            .map(|t| ("tag", t.as_str()))
            .chain(no_tags.iter().map(|t| ("no_tag", t.as_str())));
        self.json(
            request
                .query(&[("q", q)])
                .query(&tagged.collect::<Vec<_>>())
                .query(&[("limit", limit), ("offset", offset)]),
        )
        .await
    }

    /// Returns a dataset card, its releases, and (to authorized readers) its snapshots.
    pub async fn get_dataset(&self, org: &str, name: &str) -> Result<DatasetCard, Error> {
        self.json(self.at(Method::GET, "/v1/datasets/{org}/{name}", &[org, name]))
            .await
    }

    /// Updates a dataset's description, license, and tags.
    pub async fn update_dataset(
        &self,
        org: &str,
        name: &str,
        edit: &DatasetUpdate,
    ) -> Result<DatasetAnswer, Error> {
        let request = self.at(Method::PATCH, "/v1/datasets/{org}/{name}", &[org, name]);
        self.json(request.json(edit)).await
    }

    /// Deletes a dataset from TensorHub.
    pub async fn delete_dataset(&self, org: &str, name: &str) -> Result<DatasetDeleted, Error> {
        self.json(self.at(Method::DELETE, "/v1/datasets/{org}/{name}", &[org, name]))
            .await
    }

    /// Commits an uploaded `cozy.dataset.tree/1` blob as an immutable snapshot of `{org}/{name}`.
    pub async fn commit_dataset_snapshot(
        &self,
        org: &str,
        name: &str,
        sha256: &str,
        length: i64,
    ) -> Result<DatasetSnapshot, Error> {
        let bare = normalize_sha256(sha256).map_err(Error::Answer)?;
        let request = self.at(
            Method::POST,
            "/v1/datasets/{org}/{name}/snapshots",
            &[org, name],
        );
        self.json(request.json(&json!({"snapshot": {"sha256": bare, "length": length}})))
            .await
    }

    /// Deletes an unreleased snapshot from `{org}/{name}`.
    pub async fn delete_dataset_snapshot(
        &self,
        org: &str,
        name: &str,
        snapshot: &str,
    ) -> Result<(), Error> {
        let request = self.at(
            Method::DELETE,
            "/v1/datasets/{org}/{name}/snapshots/{snapshot}",
            &[org, name, snapshot],
        );
        self.send(request).await.map(drop)
    }

    /// Publishes `{release}` pointing to `snapshot` (`sha256:<64 hex>`).
    pub async fn publish_dataset_release(
        &self,
        org: &str,
        name: &str,
        release: &str,
        snapshot: &str,
    ) -> Result<DatasetRelease, Error> {
        let bare = normalize_sha256(snapshot).map_err(Error::Answer)?;
        let request = self.at(
            Method::PUT,
            "/v1/datasets/{org}/{name}/releases/{release}",
            &[org, name, release],
        );
        self.json(request.json(&json!({"snapshot": format!("sha256:{bare}")})))
            .await
    }

    /// Deletes release `{release}` from `{org}/{name}`; its version is retired permanently.
    pub async fn delete_dataset_release(
        &self,
        org: &str,
        name: &str,
        release: &str,
    ) -> Result<(), Error> {
        let request = self.at(
            Method::DELETE,
            "/v1/datasets/{org}/{name}/releases/{release}",
            &[org, name, release],
        );
        self.send(request).await.map(drop)
    }

    /// Makes a dataset's public releases (or a named release) private while retaining snapshots.
    pub async fn unpublish_dataset(
        &self,
        org: &str,
        name: &str,
        release: Option<&str>,
    ) -> Result<DatasetUnpublished, Error> {
        match release {
            Some(rel) => {
                let request = self.at(
                    Method::POST,
                    "/v1/datasets/{org}/{name}/releases/{release}/unpublish",
                    &[org, name, rel],
                );
                self.json(request).await
            }
            None => {
                let request = self.at(
                    Method::POST,
                    "/v1/datasets/{org}/{name}/unpublish",
                    &[org, name],
                );
                self.json(request.json(&json!({}))).await
            }
        }
    }

    /// Requests batch presigned `dataset_cas` GET URLs for one or more datasets/snapshots.
    pub async fn dataset_grants(
        &self,
        req: &DatasetGrantsRequest,
    ) -> Result<DatasetGrantsResponse, Error> {
        let request = self.at(Method::POST, "/v1/datasets/grants", &[]);
        self.json(request.json(req)).await
    }

    /// Uploads an in-memory blob into `dataset_cas` using TensorHub's HEAD -> presigned PUT -> HEAD
    /// promotion protocol. Returns `Ok(true)` if bytes were uploaded, `Ok(false)` if already held.
    pub async fn upload_dataset_blob(&self, sha256: &str, bytes: &[u8]) -> Result<bool, Error> {
        let sha = normalize_sha256(sha256).map_err(Error::Answer)?;
        let len = bytes.len() as u64;
        self.upload_dataset_blob_with(&sha, len, || Ok(reqwest::Body::from(bytes.to_vec())))
            .await
    }

    /// Streams a local file into `dataset_cas` using TensorHub's HEAD -> presigned PUT -> HEAD
    /// promotion protocol. Returns `Ok(true)` if bytes were uploaded, `Ok(false)` if already held.
    pub async fn upload_dataset_blob_file(
        &self,
        sha256: &str,
        length: u64,
        path: &std::path::Path,
        told: &Told,
    ) -> Result<bool, Error> {
        let sha = normalize_sha256(sha256).map_err(Error::Answer)?;
        let path = path.to_path_buf();
        let mut sent = false;
        self.upload_dataset_blob_with(&sha, length, move || {
            // Sent to another place as well, it moves once more.
            if std::mem::replace(&mut sent, true) { told(Stretch::Due(length)); }
            let file = std::fs::File::open(&path)
                .map_err(|e| Error::Call(format!("open {}: {e}", path.display())))?;
            Ok(told_body(file, told.clone()))
        })
        .await
    }

    /// Executes the `dataset_cas` upload protocol (`HEAD /dataset-blobs/{aa}/{bb}/{sha}` ->
    /// `404` + `Location` -> presigned `PUT` with `if-none-match: *` and `x-amz-checksum-sha256` ->
    /// confirming `HEAD` promotion). Uses raw `http.request` (not `.at`) since `openapi.yaml`
    /// documents `GET`/`PUT` on the blob endpoint while `HEAD` shares `GET`'s route.
    async fn upload_dataset_blob_with(
        &self,
        sha: &str,
        length: u64,
        mut make_body: impl FnMut() -> Result<reqwest::Body, Error>,
    ) -> Result<bool, Error> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let raw_digest = hex::decode(sha).map_err(|e| Error::Answer(e.to_string()))?;
        let checksum_b64 = STANDARD.encode(raw_digest);
        let blob_url = format!("{}/dataset-blobs/{}/{}/{sha}", self.origin, &sha[..2], &sha[2..4]);

        let mut sent_places: Vec<String> = Vec::new();
        loop {
            let head_req = self.http.request(Method::HEAD, &blob_url);
            let head_resp = self.send_raw(head_req).await?;
            match head_resp.status() {
                StatusCode::OK => return Ok(!sent_places.is_empty()),
                StatusCode::NOT_FOUND | StatusCode::GONE => {
                    let location = head_resp
                        .headers()
                        .get(reqwest::header::LOCATION)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned)
                        .ok_or_else(|| {
                            Error::Answer(format!(
                                "HEAD {blob_url} returned {} without upload Location header",
                                head_resp.status()
                            ))
                        })?;
                    let target = resolve_location(&self.origin, &location)?;
                    let place = target.split('?').next().unwrap_or_default().to_owned();
                    if sent_places.contains(&place) {
                        return Err(Error::Answer(format!(
                            "confirming HEAD {blob_url} did not promote blob sha256:{sha}"
                        )));
                    }
                    let body = make_body()?;
                    // Presigned storage URLs carry their own signature; NEVER attach Hub
                    // credentials (even on same-origin MinIO/S3, which rejects Authorization +
                    // X-Amz-Signature) and NEVER apply a 30s read_timeout to multi-GB uploads.
                    let put_req = self
                        .bulk_http()
                        .request(Method::PUT, &target)
                        .header(reqwest::header::CONTENT_LENGTH, length)
                        .header("x-amz-checksum-sha256", &checksum_b64)
                        .header(IF_NONE_MATCH, "*")
                        .body(body)
                        .build()
                        .map_err(|e| Error::Call(e.to_string()))?;
                    let put_resp = self
                        .bulk_http()
                        .execute(put_req)
                        .await
                        .map_err(|e| Error::unanswered(&e))?;
                    match put_resp.status() {
                        StatusCode::OK
                        | StatusCode::CREATED
                        | StatusCode::NO_CONTENT
                        | StatusCode::PRECONDITION_FAILED => {
                            sent_places.push(place);
                        }
                        _ => return Err(Error::refused(put_resp).await),
                    }
                }
                _ => return Err(Error::refused(head_resp).await),
            }
        }
    }

    pub async fn search_packages(
        &self,
        q: Option<&str>,
        limit: u32,
    ) -> Result<PackageSearch, Error> {
        self.search_packages_page(q, limit, 0).await
    }

    pub async fn search_packages_page(&self, q: Option<&str>, limit: u32, offset: u32) -> Result<PackageSearch, Error> {
        let request = self.at(Method::GET, "/v1/packages", &[]);
        self.json(request.query(&[("q", q)]).query(&[("limit", limit), ("offset", offset)]))
            .await
    }

    pub async fn get_package(&self, org: &str, name: &str) -> Result<PackageCard, Error> {
        self.json(self.at(Method::GET, "/v1/packages/{org}/{name}", &[org, name]))
            .await
    }

    pub async fn delete_package(&self, org: &str, name: &str) -> Result<PackageDeletion, Error> {
        self.json(self.at(Method::DELETE, "/v1/packages/{org}/{name}", &[org, name]))
            .await
    }

    /// The exact files of `release` for this machine's CPU architecture, behind presigned URLs.
    pub async fn get_package_download_plan(
        &self,
        org: &str,
        name: &str,
        release: &str,
        cpu_arch: Option<&str>,
    ) -> Result<PackageInstallPlan, Error> {
        let request = self.at(
            Method::POST,
            "/v1/packages/{org}/{name}/download",
            &[org, name],
        );
        let query = [
            ("release", Some(release)),
            ("cpu_arch", cpu_arch),
        ];
        self.json(request.query(&query).json(&json!({}))).await
    }

    /// Declares a release's files, and its benchmarks when it has any (cl-1024); an upload grant for each file the Hub lacks.
    pub async fn begin_package_release(
        &self,
        org: &str,
        name: &str,
        release: &str,
        files: &[PackageDeclaredFile],
        benchmarks: &[PackageBenchmark],
    ) -> Result<PackageReleaseGrants, Error> {
        let request = self.at(
            Method::POST,
            "/v1/packages/{org}/{name}/publish/{release}",
            &[org, name, release],
        );
        let body = match benchmarks.is_empty() {
            true => json!({"files": files}),
            false => json!({"files": files, "benchmarks": benchmarks}),
        };
        self.json(request.json(&body)).await
    }

    /// Verifies and commits a declared release, and answers its card; one already committed answers the same.
    pub async fn finalize_package_release(
        &self,
        org: &str,
        name: &str,
        release: &str,
        publication_id: &str,
    ) -> Result<PackageRelease, Error> {
        let body = json!({"publication_id": publication_id});
        let request = self.at(
            Method::POST,
            "/v1/packages/{org}/{name}/publish/{release}/finalize",
            &[org, name, release],
        );
        self.json(request.json(&body)).await
    }

    pub async fn get_package_release(
        &self,
        org: &str,
        name: &str,
        release: &str,
    ) -> Result<PackageRelease, Error> {
        let request = self.at(
            Method::GET,
            "/v1/packages/{org}/{name}/releases/{release}",
            &[org, name, release],
        );
        self.json(request).await
    }

    pub async fn yank_package_release(
        &self,
        org: &str,
        name: &str,
        release: &str,
    ) -> Result<PackageYank, Error> {
        let request = self.at(
            Method::DELETE,
            "/v1/packages/{org}/{name}/releases/{release}",
            &[org, name, release],
        );
        self.json(request.json(&json!({}))).await
    }

    pub async fn unyank_package_release(
        &self,
        org: &str,
        name: &str,
        release: &str,
    ) -> Result<PackageYank, Error> {
        let request = self.at(
            Method::POST,
            "/v1/packages/{org}/{name}/releases/{release}/unyank",
            &[org, name, release],
        );
        self.json(request.json(&json!({}))).await
    }

    /// Prices `request` at the offer a rental of it would buy.
    pub async fn quote_rental(&self, request: &RentalRequest) -> Result<RentalQuote, Error> {
        self.json(
            self.at(Method::POST, "/v1/rental-quotes", &[])
                .json(request),
        )
        .await
    }

    /// The products buyable now, with their GPU counts and prices.
    pub async fn list_rental_skus(&self) -> Result<Vec<RentalSku>, Error> {
        self.json(self.at(Method::GET, "/v1/rental-skus", &[]))
            .await
    }

    pub async fn get_rental_sku_status(
        &self,
        name: &str,
        accelerator_count: u32,
    ) -> Result<RentalSkuStatus, Error> {
        let request = self.at(Method::GET, "/v1/rental-skus/{name}", &[name]);
        self.json(request.query(&[("accelerator_count", accelerator_count)]))
            .await
    }

    /// Rents `request`; the same `key` again answers the same rental.
    pub async fn create_rental(&self, key: &str, request: &RentalRequest) -> Result<Rental, Error> {
        let request = self
            .at(Method::POST, "/v1/rentals", &[])
            .header("idempotency-key", key)
            .json(request);
        self.json(request).await
    }

    /// The caller's rentals in `state` (`live`, or `all` with the ended ones).
    pub async fn list_rentals(&self, state: &str) -> Result<RentalListing, Error> {
        self.json(
            self.at(Method::GET, "/v1/rentals", &[])
                .query(&[("state", state)]),
        )
        .await
    }

    pub async fn get_rental(&self, id: &str) -> Result<Rental, Error> {
        self.json(self.at(Method::GET, "/v1/rentals/{id}", &[id]))
            .await
    }

    /// Wakes a parked rental, optionally carrying an opaque client-sealed portable volume key.
    pub async fn wake_rental(
        &self,
        id: &str,
        request: &RentalWakeRequest,
    ) -> Result<Rental, Error> {
        self.json(
            self.at(Method::POST, "/v1/rentals/{id}/wake", &[id])
                .json(request),
        )
        .await
    }

    /// Tells the rental's Hub that this client's runs are live on its machine, on `boot_id`, now: a sign of the machine's life when
    /// the Hub neither hears it check in nor reaches it (cl-977).
    pub async fn vouch_rental(&self, id: &str, boot_id: &str) -> Result<(), Error> {
        self.send(self.at(Method::POST, "/v1/rentals/{id}/vouch", &[id]).json(&json!({ "boot_id": boot_id })))
            .await
            .map(drop)
    }

    /// Releases the rental: its person's end (`owner_stop`), or with `by_pod` its machine's own idle
    /// release, which this client heard and passes on (`released_by_pod`).
    pub async fn release_rental(&self, id: &str, by_pod: bool) -> Result<(), Error> {
        let request = self.at(Method::DELETE, "/v1/rentals/{id}", &[id]);
        let cause: &[(&str, &str)] = if by_pod { &[("cause", "released_by_pod")] } else { &[] };
        self.send(request.query(cause)).await.map(drop)
    }

    pub async fn get_software(&self) -> Result<Software, Error> {
        self.json(self.at(Method::GET, "/v1/software", &[])).await
    }

    pub async fn get_worker_authorized_keys(&self) -> Result<WorkerAuthorizedKeys, Error> {
        self.json(self.at(Method::GET, "/v1/worker/rental/authorized-keys", &[]))
            .await
    }

    pub async fn report_worker_speed(&self, report: &WorkerSpeedReport) -> Result<(), Error> {
        let request = self
            .at(Method::POST, "/v1/worker/rental/speed", &[])
            .json(report);
        self.send(request).await.map(drop)
    }

    /// A report of a slow link alone, which the Hub answers.
    pub async fn report_worker_slow_link(&self, report: &WorkerSpeedReport) -> Result<WorkerSlowLinkAnswer, Error> {
        self.json(self.at(Method::POST, "/v1/worker/rental/speed", &[]).json(report)).await
    }

    /// A machine ends its own rental. `cause`, why nothing can run on it (`Broken::code`): a Hub that never called it ready replaces it for
    /// GPUs it can't open (th-482), and an older one doesn't read it.
    pub async fn release_worker_rental(&self, worker_id: &str, cause: Option<&str>) -> Result<(), Error> {
        let request = self.at(Method::POST, "/v1/worker/rental/release", &[]);
        let mut body = json!({"worker_id": worker_id});
        if let Some(cause) = cause {
            body["cause"] = cause.into();
        }
        self.send(request.json(&body))
            .await
            .map(drop)
    }

    /// `method` at `route`, its `{parameters}` filled from `args` in order.
    fn at(&self, method: Method, route: &str, args: &[&str]) -> RequestBuilder {
        let mut args = args
            .iter()
            .map(|arg| utf8_percent_encode(arg, SEGMENT).to_string());
        let path: Vec<String> = route
            .split('/')
            .map(|part| match part.starts_with('{') {
                true => args.next().expect("an argument per parameter"),
                false => part.to_owned(),
            })
            .collect();
        let url = format!("{}{}", self.origin, path.join("/"));
        self.http
            .request(method, url)
            .header(ACCEPT, "application/json")
    }

    async fn json<T: DeserializeOwned>(&self, request: RequestBuilder) -> Result<T, Error> {
        read(self.send(request).await?).await
    }

    /// Sends `request` as the credential. A refused Bearer logs in again, once; the first answer
    /// stands when the second Bearer cannot be had. A worker request refused with
    /// `worker.clock_skew` adjusts this client's Hub clock offset and retries once immediately.
    /// A 4xx or 5xx is the Hub's refusal.
    async fn send(&self, request: RequestBuilder) -> Result<Response, Error> {
        let request = request.build().map_err(|e| Error::Call(e.to_string()))?;
        let retry_for_clock = matches!(self.credential, Credential::Worker { .. })
            .then(|| request.try_clone())
            .flatten();
        let response = self.send_built(request).await?;
        if !response.status().is_client_error() && !response.status().is_server_error() {
            return Ok(response);
        }
        let (status, path) = (response.status(), response.url().path().to_owned());
        let (error, server_time) = Error::refused_with_server_time(response).await;
        if status == StatusCode::UNAUTHORIZED
            && matches!(&error, Error::Hub { code, .. } if code == "worker.clock_skew")
            && let Some(again) = retry_for_clock
            && self.sync_worker_clock(server_time)
        {
            let retried = self.send_built(again).await?;
            if !retried.status().is_client_error() && !retried.status().is_server_error() {
                return Ok(retried);
            }
            let status = retried.status();
            let error = Error::refused(retried).await;
            if status.is_server_error() {
                failed(status, &path, &error);
            }
            return Err(error);
        }
        if status.is_server_error() {
            failed(status, &path, &error);
        }
        Err(error)
    }

    /// Sends `request` with credential presentation and a single 401 refresh retry for `Credential::User`,
    /// returning the raw HTTP response regardless of status code.
    async fn send_raw(&self, request: RequestBuilder) -> Result<Response, Error> {
        let request = request.build().map_err(|e| Error::Call(e.to_string()))?;
        self.send_built(request).await
    }

    async fn send_built(&self, request: Request) -> Result<Response, Error> {
        if !names_the_hubs(request.url().path()) {
            return Err(Error::Hub {
                status: 404, code: "not_found".into(), message: "The Hub has nothing by that name.".into(), remedy: String::new(),
                retry_after_s: None, metadata: None,
            });
        }
        let again = matches!(self.credential, Credential::User(_))
            .then(|| request.try_clone())
            .flatten();
        let (request, bearer) = self.present(request).await?;
        let mut response = self.execute(request).await?;
        if let (Credential::User(session), Some(again), Some(bearer)) =
            (&self.credential, again, bearer)
            && response.status() == StatusCode::UNAUTHORIZED
        {
            session.refused(&bearer).await;
            match self.present(again).await {
                Ok((again, _)) => response = self.execute(again).await?,
                Err(error) => tracing::warn!(%error, "presenting the credential again"),
            }
        }
        Ok(response)
    }

    fn local_unix_secs() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_secs())
    }

    fn worker_signing_unix(&self) -> u64 {
        let local = Self::local_unix_secs();
        let offset = self.worker_clock_offset_s.load(Ordering::Acquire);
        match local.checked_add_signed(offset) {
            Some(unix) if unix > 0 => unix,
            _ => local,
        }
    }

    fn sync_worker_clock(&self, server_time: ParsedServerTime) -> bool {
        match server_time {
            ParsedServerTime::Valid(server_unix_s, source) => {
                let Some(local_unix_s) = i64::try_from(Self::local_unix_secs()).ok() else {
                    return false;
                };
                let Some(new_offset_s) = server_unix_s.checked_sub(local_unix_s) else {
                    return false;
                };
                let previous_offset_s = self
                    .worker_clock_offset_s
                    .swap(new_offset_s, Ordering::AcqRel);
                let source_name = match source {
                    ServerTimeSource::Body => "server_time",
                    ServerTimeSource::DateHeader => "date_header",
                };
                tracing::warn!(
                    origin = %self.origin,
                    source = source_name,
                    server_time = server_unix_s,
                    local_time = local_unix_s,
                    previous_offset_s,
                    new_offset_s,
                    "the Hub rejected a worker request for clock skew; adjusted worker signing clock offset and retrying once"
                );
                true
            }
            ParsedServerTime::Invalid => {
                tracing::warn!(
                    origin = %self.origin,
                    "the Hub returned worker.clock_skew with a malformed or out-of-range server timestamp; ignoring and not retrying"
                );
                false
            }
            ParsedServerTime::Missing => {
                tracing::warn!(
                    origin = %self.origin,
                    "the Hub returned worker.clock_skew without server_time or Date header; not retrying"
                );
                false
            }
        }
    }

    async fn execute(&self, request: Request) -> Result<Response, Error> {
        let (method, path) = (request.method().clone(), request.url().path().to_owned());
        if self.at_once && tensorfs::fetch::just_unreached(&self.origin) {
            return Err(Error::Unreached(format!("Couldn't reach {} a moment ago", self.origin)));
        }
        let again = (method == Method::GET).then(|| request.try_clone()).flatten();
        let mut answered = self.http.execute(request).await;
        let hung_up = answered.as_ref().is_err_and(hung_up);
        if let (true, Some(again)) = (hung_up, again) {
            answered = self.http.execute(again).await;
        }
        let answered = answered.map_err(|e| Error::unanswered(&e));
        match answered {
            Err(Error::Unreached(_)) if self.at_once => tensorfs::fetch::unreached(&self.origin, true),
            Err(Error::Unreached(_)) => {}
            _ => tensorfs::fetch::unreached(&self.origin, false),
        }
        let response = answered.inspect_err(|error| tracing::warn!(%method, path = asks(&path), "the Hub did not answer: {error}"))?;
        crate::hub::workload::observe(response.url(), response.headers());
        Ok(response)
    }

    /// `request` with the credential's headers, and the user's Bearer among them.
    async fn present(&self, mut request: Request) -> Result<(Request, Option<String>), Error> {
        let (headers, bearer) = match &self.credential {
            Credential::Anonymous => (vec![], None),
            Credential::User(session) => {
                // Login is itself a call through this client: boxed, as the future recurses.
                let token = Box::pin(session.bearer(&self.anonymous())).await?.token;
                (
                    vec![("authorization", format!("Bearer {token}"))],
                    Some(token),
                )
            }
            Credential::Bearer(token) => (vec![("authorization", format!("Bearer {token}"))], None),
            Credential::Worker { id, sign } => {
                use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
                let unix = self.worker_signing_unix();
                let url = request.url();
                let uri = match url.query() {
                    Some(query) => format!("{}?{query}", url.path()),
                    None => url.path().to_owned(),
                };
                let body = request.body().and_then(|body| body.as_bytes()).unwrap_or_default();
                let message = worker_message(request.method().as_str(), &uri, id, unix, body);
                let signature = sign(&message).map_err(Error::Credential)?;
                let headers = vec![
                    ("x-cozy-worker-id", id.clone()),
                    ("x-cozy-worker-time", unix.to_string()),
                    ("x-cozy-worker-signature", URL_SAFE_NO_PAD.encode(signature)),
                ];
                (headers, None)
            }
        };
        for (name, value) in headers {
            let value = HeaderValue::from_str(&value)
                .map_err(|_| Error::Credential(format!("an unusable {name} value")))?;
            request
                .headers_mut()
                .insert(HeaderName::from_static(name), value);
        }
        Ok((request, bearer))
    }
}

/// Whether each model, package or dataset that `path` names can be the Hub's (`model_ref::hubs`). One that can't isn't asked for.
fn names_the_hubs(path: &str) -> bool {
    let mut parts = path.trim_start_matches('/').split('/').skip(1);
    match (parts.next(), parts.next(), parts.next()) {
        (Some("models" | "packages" | "datasets"), Some(org), Some(name)) => crate::model_ref::hubs(org, name),
        _ => true,
    }
}

/// What a log line says of a call to `path`: `/v1/packages`, without the package.
fn asks(path: &str) -> &str {
    path.match_indices('/').nth(2).map_or(path, |(at, _)| &path[..at])
}

fn failed(status: StatusCode, path: &str, error: &Error) {
    let code = if let Error::Hub { code, .. } = error { code } else { "" };
    tracing::warn!(%status, path = asks(path), code, "the Hub failed");
}

/// Replace the generic JSON preference; appending another Accept value leaves the
/// first value authoritative to a server using Header.Get.
fn model_media(request: RequestBuilder) -> RequestBuilder {
    request.headers(HeaderMap::from_iter([(ACCEPT, HeaderValue::from_static(MODEL_MEDIA_TYPE))]))
}

fn resolve_location(origin: &str, location: &str) -> Result<String, Error> {
    if location.starts_with("http://") || location.starts_with("https://") {
        return Ok(location.to_owned());
    }
    let base = url::Url::parse(origin)
        .map_err(|e| Error::Answer(format!("invalid Hub origin {origin:?}: {e}")))?;
    base.join(location)
        .map(|u| u.to_string())
        .map_err(|e| Error::Answer(format!("invalid upload Location {location:?}: {e}")))
}

/// An answer's body as `T`; a shape it cannot read names its field (`lanes.bf16.bytes: …`).
async fn read<T: DeserializeOwned>(response: Response) -> Result<T, Error> {
    let body = response.bytes().await.map_err(|e| Error::unanswered(&e))?;
    let mut json = serde_json::Deserializer::from_slice(&body);
    let read = serde_path_to_error::deserialize(&mut json).map_err(|e| {
        match e.path().to_string().as_str() {
            "." => e.into_inner().to_string(),
            path => format!("{path}: {}", e.into_inner()),
        }
    });
    read.and_then(|answer| json.end().map(|()| answer).map_err(|e| e.to_string()))
        .map_err(Error::Answer)
}

/// Whether the Hub closed the connection before it said anything, as it does to one that was kept open too long: a question that changes nothing
/// can be asked once more. One that couldn't be opened, or on which the Hub is silent, isn't that.
fn hung_up(why: &reqwest::Error) -> bool {
    let mut causes = std::iter::successors(Some(why as &(dyn std::error::Error + 'static)), |cause| cause.source());
    why.is_request() && !why.is_connect() && !why.is_timeout()
        && causes.any(|cause| {
            let closed = |io: &std::io::Error| matches!(io.kind(), std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::BrokenPipe);
            cause.downcast_ref::<std::io::Error>().is_some_and(closed) || cause.to_string().contains("connection closed before message completed")
        })
}

#[cfg(test)]
mod catalog_tests {
    #[tokio::test]
    async fn model_cards_negotiate_the_canonical_checkpoint_representation() {
        use std::io::{BufRead as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let received = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = String::new();
            let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" { break; }
                request.push_str(&line);
            }
            let accept = request.lines().find_map(|line| line.split_once(':').filter(|(name, _)| name.eq_ignore_ascii_case("accept")).map(|(_, value)| value.trim()));
            let body = match accept {
                Some(MODEL_MEDIA_TYPE) => r#"{"model":{"org":"author","name":"adapter","kind":"lora"},"releases":[],"checkpoints":[]}"#,
                _ => r#"{"model":{"org":"author","name":"adapter","role":"lora"},"releases":[],"commits":[]}"#,
            };
            write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.cozy.model+json;version=2\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            request
        });
        let client = Client::connect(&format!("http://{address}"), reqwest::Client::new(), Credential::Anonymous);
        let card = client.get_model("author", "adapter").await.unwrap();
        assert_eq!(card.model.kind, Some(crate::model_ref::ModelKind::Lora));
        let request = received.join().unwrap().to_ascii_lowercase();
        assert!(request.starts_with("get /v1/models/author/adapter "));
        assert!(request.contains("accept: application/vnd.cozy.model+json;version=2"));
        assert_eq!(request.lines().filter(|line| line.starts_with("accept:")).count(), 1);
    }

    use super::*;
    use std::io::{BufRead as _, Write as _};

    /// A Hub that closes a connection as it's asked on it is asked once more, if that changes nothing.
    #[tokio::test]
    async fn a_question_the_hub_hung_up_on_is_asked_once_more() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        // It hangs up on the first of two GETs, on the POST, and on both tries of the last GET.
        let asked = std::thread::spawn(move || {
            let mut asked = vec![];
            for answers in [false, true, false, false, false] {
                let (mut socket, _) = listener.accept().unwrap();
                let mut lines = std::io::BufReader::new(socket.try_clone().unwrap()).lines().map(Result::unwrap);
                asked.push(lines.next().unwrap());
                lines.find(String::is_empty);
                if answers {
                    write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}").unwrap();
                }
            }
            asked
        });
        let client = Client::connect(&format!("http://{address}"), reqwest::Client::new(), Credential::Anonymous);
        let ask = |method: Method| client.execute(reqwest::Client::new().request(method, format!("http://{address}/v1/software")).build().unwrap());
        assert_eq!(ask(Method::GET).await.unwrap().status(), StatusCode::OK);
        assert!(ask(Method::POST).await.is_err());
        assert!(ask(Method::GET).await.is_err());
        let asked = asked.join().unwrap();
        assert_eq!(asked.iter().map(|line| line.split(' ').next().unwrap()).collect::<Vec<_>>(), ["GET", "GET", "POST", "GET", "GET"]);
    }

    #[tokio::test]
    async fn package_catalog_preserves_offset_and_authoritative_updated_at() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let received = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = String::new();
            std::io::BufReader::new(socket.try_clone().unwrap()).read_line(&mut request).unwrap();
            let body = r#"{"packages":[{"org":"author","name":"image","created_at":"2025-01-01T00:00:00Z","updated_at":"2026-11-10T12:34:56Z"}],"search":{"total":41}}"#;
            write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            request
        });
        let client = Client::connect(&format!("http://{address}"), reqwest::Client::new(), Credential::Anonymous);
        let page = client.search_packages_page(Some("image"), 10, 20).await.unwrap();
        assert_eq!(page.packages[0].updated_at.as_deref(), Some("2026-11-10T12:34:56Z"));
        let request = received.join().unwrap();
        let uri = request.split_whitespace().nth(1).unwrap();
        let url = url::Url::parse(&format!("http://{address}{uri}")).unwrap();
        let query: std::collections::BTreeMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(query["q"], "image");
        assert_eq!(query["limit"], "10");
        assert_eq!(query["offset"], "20");
    }

    #[tokio::test]
    async fn role_and_offset_are_sent_to_the_hub_before_paging() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let received = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = String::new();
            let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
            reader.read_line(&mut request).unwrap();
            let body = r#"{"models":[],"search":{"total":0,"role":"lora"}}"#;
            write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            request
        });
        let client = Client::connect(&format!("http://{address}"), reqwest::Client::new(), Credential::Anonymous);
        let answer = client.search_models_with_expert(Some("fox"), Some("sdxl"), &["art".into()], &["nsfw".into()], 10, 20, Some("lora"), false).await.unwrap();
        assert_eq!(answer.search.role.as_deref(), Some("lora"));
        let request = received.join().unwrap();
        let path = request.split_whitespace().nth(1).unwrap();
        let url = url::Url::parse(&format!("http://{address}{path}")).unwrap();
        let query: std::collections::BTreeMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(query["role"], "lora");
        assert_eq!(query["offset"], "20");
        assert_eq!(query["limit"], "10");
        assert_eq!(query["q"], "fox");
        assert_eq!(query["family"], "sdxl");
        assert_eq!(query["tag"], "art");
        assert_eq!(query["no_tag"], "nsfw");
        assert!(!query.contains_key("include"));
    }

    #[tokio::test]
    async fn include_expert_query_param_is_sent_and_parsed_on_search() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let received = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = String::new();
            let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
            reader.read_line(&mut request).unwrap();
            let body = r#"{"models":[{"org":"crody","name":"nova-anime-xl","role":"model","family":"sdxl","tags":["anime"],"expert":{"summary":"Anime SDXL","capabilities":["t2i"],"styles":["anime"],"prompting":{"dialect":"illustrious"}}}],"search":{"total":1}}"#;
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            request
        });
        let client = Client::connect(
            &format!("http://{address}"),
            reqwest::Client::new(),
            Credential::Anonymous,
        );
        let answer = client
            .search_models_with_expert(None, None, &[], &[], 200, 0, None, true)
            .await
            .unwrap();
        assert_eq!(answer.models.len(), 1);
        let expert = answer.models[0].expert.as_ref().expect("expert parsed");
        assert_eq!(expert.summary.as_deref(), Some("Anime SDXL"));
        assert_eq!(
            expert.prompting.as_ref().and_then(|p| p.dialect.as_deref()),
            Some("illustrious")
        );
        let request = received.join().unwrap();
        let path = request.split_whitespace().nth(1).unwrap();
        let url = url::Url::parse(&format!("http://{address}{path}")).unwrap();
        let query: std::collections::BTreeMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(query["include"], "expert");
        assert_eq!(query["limit"], "200");
    }

    #[tokio::test]
    async fn lineage_guides_parses_v50_package_guides_and_falls_back_on_404() {
        // 1. Live v0.50.0 Hub serving `cozy.package.guides/1` filtered by `?package=`.
        let klein_builtin = crate::builtins::find("_/flux.3-klein").expect("flux.3-klein builtin");
        let klein_manifest = klein_builtin.interface_value();
        let body = serde_json::json!({
            "schema": crate::guides::PACKAGE_GUIDES_SCHEMA,
            "guides": [{
                "package": "_/flux.3-klein",
                "release": crate::RELEASE,
                "family": "flux3-klein",
                "summary": klein_builtin.summary,
                "prompting": klein_manifest["prompting"],
                "updated_at": "2026-12-16T00:00:00Z"
            }]
        })
        .to_string();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let received = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = String::new();
            std::io::BufReader::new(socket.try_clone().unwrap())
                .read_line(&mut request)
                .unwrap();
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            request
        });
        let client = Client::connect(
            &format!("http://{address}"),
            reqwest::Client::new(),
            Credential::Anonymous,
        );
        let (reg, from_hub) = client
            .lineage_guides_or_embedded(Some("flux-3-klein"), None)
            .await;
        assert!(from_hub, "v0.50.0 cozy.package.guides/1 response must parse live");
        assert_eq!(reg.schema, crate::guides::PACKAGE_GUIDES_SCHEMA);
        assert_eq!(reg.guides.len(), 1);
        assert_eq!(reg.guides[0].lineage, "flux-3-klein");
        let request = received.join().unwrap();
        let path = request.split_whitespace().nth(1).unwrap();
        let url = url::Url::parse(&format!("http://{address}{path}")).unwrap();
        let query: std::collections::BTreeMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(query["package"], "_/flux.3-klein");
        assert_eq!(query["lineage"], "flux-3-klein");

        // 2. Pre-guides v0.49.2 Hub returning 404 degrades gracefully to offline embedded registry.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = String::new();
            let _ = std::io::BufReader::new(socket.try_clone().unwrap()).read_line(&mut request);
            let body = r#"{"error":{"code":"not_found","message":"no such route"}}"#;
            let _ = write!(
                socket,
                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        });
        let client = Client::connect(
            &format!("http://{address}"),
            reqwest::Client::new(),
            Credential::Anonymous,
        );
        let (fallback, from_hub) = client
            .lineage_guides_or_embedded(Some("qwen-image-2"), None)
            .await;
        server.join().unwrap();
        assert!(!from_hub, "404 must degrade to offline embedded registry");
        assert_eq!(fallback.guides.len(), 1);
        assert_eq!(fallback.guides[0].lineage, "qwen-image-2");
    }

    /// Without a network a person waits for one connection, not for one at every question, and is asked for again soon after.
    #[tokio::test]
    async fn a_connection_that_did_not_come_about_is_known_for_as_long_as_one_is_given() {
        use std::io::{Read as _, Write as _};
        let address = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let client = Client::connect(&format!("http://{address}"), reqwest::Client::new(), Credential::Anonymous);
        let waited_for = client.clone().at_once(true);
        assert!(matches!(waited_for.get_software().await, Err(Error::Unreached(_))));

        let listen = std::net::TcpListener::bind(address).unwrap();
        std::thread::spawn(move || for socket in listen.incoming() {
            let mut socket = socket.unwrap();
            let _ = socket.read(&mut [0; 4096]);
            let _ = write!(socket, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy");
        });
        assert!(matches!(waited_for.get_software().await, Err(Error::Unreached(why)) if why.contains("a moment ago")));
        assert!(matches!(client.get_software().await, Err(Error::Hub { status: 503, .. })), "others try each time");
        tokio::time::sleep(std::time::Duration::from_millis(5_100)).await;
        for _ in 0..2 {
            assert!(matches!(waited_for.get_software().await, Err(Error::Hub { status: 503, .. })), "a busy Hub is reached");
        }
    }
}
