//! `VaultPeer`-gated zero-knowledge encrypted project vault sync HTTP endpoints (`/v1/vaults/*`).
//!
//! Every endpoint requires a valid machine-scope `Cozy-Cap`, a local machine with
//! `machine.vault_enabled = true` (rentals always return `404 vault_sync_disabled`), and a
//! caller whose signing key holds `PeerTier::VaultPeer` (`Compute` peers receive
//! `403 vault_tier_required`).
use std::{
    fs::OpenOptions,
    io::{Read, Write},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use api::{error::Error, machine::PeerTier};
use axum::{
    body::{Body, Bytes},
    extract::{rejection::QueryRejection, DefaultBodyLimit, Path, Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
    Json, Router,
};
use futures_util::{stream, Stream, StreamExt};
use platform::durable;
use serde::Deserialize;

use super::{
    auth::{Authority, StreamAuthority},
    capability,
    http::Refusal,
    v1::{self, path},
    MachineIdentity,
};
use crate::{
    machine::lifecycle::Lifecycle,
    vault_store::{VaultStore, MAX_ENVELOPE_BYTES, MAX_KEYBAG_BYTES},
};

type Answer = Result<Response, Refusal>;

const BLOB_READ_CHUNK: usize = 256 << 10;

#[derive(Clone)]
struct VaultApi {
    authority: Authority,
    lifecycle: Arc<Lifecycle>,
    vault_store: Option<Arc<VaultStore>>,
}

impl VaultApi {
    /// Authenticates `Cozy-Cap`, enforces machine scope, verifies local vault sync enablement,
    /// and requires `PeerTier::VaultPeer`.
    fn authorize(
        &self,
        headers: &HeaderMap,
    ) -> Result<(Arc<VaultStore>, StreamAuthority), Refusal> {
        let token = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix(capability::SCHEME))
            .ok_or_else(|| {
                Error::credential("capability_absent", "the call carries no Cozy-Cap")
            })?;
        let (grant, actor) = self
            .authority
            .verify(token, unix_now(), "")
            .map_err(|refusal| match refusal {
                capability::Refusal::Expired => {
                    Error::credential("capability_expired", refusal.to_string())
                }
                refusal => Error::credential("capability_invalid", refusal.to_string()),
            })?;
        if grant.action != capability::MACHINE {
            return Err(Error::forbidden(
                "capability_scope",
                "vault sync requires a machine-scope Cozy-Cap",
            )
            .into());
        }
        if !self.lifecycle.is_local() {
            return Err(Error::not_found(
                "vault_sync_disabled",
                "vault sync is disabled on this machine",
            )
            .into());
        }
        let Some(store) = self.vault_store.as_ref() else {
            return Err(Error::not_found(
                "vault_sync_disabled",
                "vault sync is disabled on this machine",
            )
            .into());
        };
        let allowed = self.authority.keys.owns(&actor.public_key)
            || self.authority.keys.tier_for_actor(&actor.public_key) == Some(PeerTier::VaultPeer);
        if !allowed {
            return Err(Error::forbidden(
                "vault_tier_required",
                "vault sync requires a vault_peer trust tier",
            )
            .into());
        }
        let stream_auth = StreamAuthority::new(self.authority.keys.clone(), actor, None);
        Ok((Arc::clone(store), stream_auth))
    }
}

pub(super) fn router(identity: Arc<MachineIdentity>) -> Router {
    let state = VaultApi {
        authority: identity.authority.clone(),
        lifecycle: identity.lifecycle.clone(),
        vault_store: identity.vault_store.clone(),
    };
    router_with_state(state)
}

pub(crate) fn router_for_peer(
    authority: Authority,
    lifecycle: Arc<Lifecycle>,
    vault_store: Option<Arc<VaultStore>>,
) -> Router {
    router_with_state(VaultApi {
        authority,
        lifecycle,
        vault_store,
    })
    .layer(axum::middleware::from_fn(super::http::date_header_middleware))
}

#[rustfmt::skip]
fn router_with_state(state: VaultApi) -> Router {
    let log_limit = DefaultBodyLimit::max(MAX_ENVELOPE_BYTES + 4096);
    Router::new()
        .route(path::VAULTS, get(list_vaults))
        .route(path::VAULT_KEYBAG, put(put_keybag).get(get_keybag))
        .route(path::VAULT_ROTATE, post(rotate).layer(DefaultBodyLimit::max(2 * MAX_ENVELOPE_BYTES)))
        .route(path::VAULT_LOG, post(post_log).layer(log_limit).get(get_log))
        .route(path::VAULT_BLOBS_HELD, post(blobs_held))
        .route(path::VAULT_BLOB, put(put_blob).get(get_blob))
        .route(path::VAULT_GENERATION, delete(delete_generation))
        .with_state(state)
}

async fn run_blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, Error> + Send + 'static,
) -> Result<T, Refusal> {
    let result = tokio::task::spawn_blocking(f)
        .await
        .map_err(|_| Error::internal("vault_operation_stopped", "vault operation stopped"))?;
    result.map_err(Refusal::from)
}

fn parse_query<T>(query: Result<Query<T>, QueryRejection>) -> Result<T, Refusal> {
    query
        .map(|Query(value)| value)
        .map_err(|err| Error::validation("invalid_request", err.body_text()).into())
}

/// `GET /v1/vaults`
async fn list_vaults(State(api): State<VaultApi>, headers: HeaderMap) -> Answer {
    let (store, _) = api.authorize(&headers)?;
    let list = run_blocking(move || store.list_vaults()).await?;
    Ok((StatusCode::OK, Json(list)).into_response())
}

/// `PUT /v1/vaults/{vault_id}/keybag`, in place of the one it was made from: that one's `ETag` as `If-Match`, or `If-None-Match: *`
/// where there was none. Refused (`vault_keybag_changed`) once another computer has replaced it. Answers the new one's `ETag`.
async fn put_keybag(
    State(api): State<VaultApi>,
    Path(vault_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Answer {
    let (store, _) = api.authorize(&headers)?;
    if body.is_empty() || body.len() > MAX_KEYBAG_BYTES {
        return Err(Error::validation(
            "vault_keybag_invalid",
            format!("keybag must be between 1 and {MAX_KEYBAG_BYTES} bytes"),
        )
        .into());
    }
    let replaces = match (headers.get(header::IF_MATCH), headers.get(header::IF_NONE_MATCH)) {
        (Some(tag), None) => Some(tag.to_str().unwrap_or_default().to_owned()),
        (None, Some(none)) if none.as_bytes() == b"*" => None,
        _ => return Err(unnamed_keybag().into()),
    };
    let tag = [(header::ETAG, crate::vault_store::keybag_tag(&body))];
    let ack = run_blocking(move || store.put_keybag(&vault_id, &body, replaces.as_deref())).await?;
    Ok((StatusCode::OK, tag, Json(ack)).into_response())
}

/// `GET /v1/vaults/{vault_id}/keybag`, with the `ETag` one that replaces it names.
async fn get_keybag(
    State(api): State<VaultApi>,
    Path(vault_id): Path<String>,
    headers: HeaderMap,
) -> Answer {
    let (store, _) = api.authorize(&headers)?;
    let raw = run_blocking(move || store.get_keybag(&vault_id)).await?;
    let headers = [
        (header::CONTENT_TYPE, "application/json".to_owned()),
        (header::ETAG, crate::vault_store::keybag_tag(&raw)),
    ];
    Ok((StatusCode::OK, headers, raw).into_response())
}

fn unnamed_keybag() -> Error {
    Error::validation(
        "vault_keybag_unmatched",
        "Update Cozy on the computer that syncs: it doesn't say which keybag this one replaces.",
    )
}

/// Commit a key rotation without exposing an incomplete generation to readers.
async fn rotate(
    State(api): State<VaultApi>,
    Path(vault_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Answer {
    let (store, _) = api.authorize(&headers)?;
    let rotation: v1::VaultRotation = serde_json::from_slice(&body)
        .map_err(|_| Error::validation("invalid_request", "invalid vault rotation"))?;
    if rotation.replaces.is_empty() {
        return Err(unnamed_keybag().into());
    }
    let answer = run_blocking(move || store.rotate(&vault_id, &rotation)).await?;
    Ok((StatusCode::OK, Json(answer)).into_response())
}

/// `POST /v1/vaults/{vault_id}/log`
async fn post_log(
    State(api): State<VaultApi>,
    Path(vault_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Answer {
    let (store, _) = api.authorize(&headers)?;
    let envelope: v1::VaultLogEnvelope = serde_json::from_slice(&body).map_err(|err| {
        Error::validation(
            "invalid_request",
            format!("invalid log envelope JSON: {}", executor_api::misread(&err)),
        )
    })?;
    let answer = run_blocking(move || store.append_log(&vault_id, &envelope)).await?;
    let status = if answer.created {
        StatusCode::CREATED
    } else {
        StatusCode::OK
    };
    Ok((status, Json(answer)).into_response())
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct LogQuery {
    after: u64,
    limit: u32,
}

/// `GET /v1/vaults/{vault_id}/log?after={seq}&limit={n}`
async fn get_log(
    State(api): State<VaultApi>,
    Path(vault_id): Path<String>,
    headers: HeaderMap,
    query: Result<Query<LogQuery>, QueryRejection>,
) -> Answer {
    let (store, _) = api.authorize(&headers)?;
    let query = parse_query(query)?;
    let batch = run_blocking(move || store.read_log(&vault_id, query.after, query.limit)).await?;
    Ok((StatusCode::OK, Json(batch)).into_response())
}

/// `POST /v1/vaults/{vault_id}/blobs/held`
async fn blobs_held(
    State(api): State<VaultApi>,
    Path(vault_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Answer {
    let (store, _) = api.authorize(&headers)?;
    let req: v1::VaultBlobsHeldRequest = serde_json::from_slice(&body).map_err(|err| {
        Error::validation("invalid_request", format!("invalid blobs/held JSON: {}", executor_api::misread(&err)))
    })?;
    let held = run_blocking(move || store.blobs_held(&vault_id, &req.blob_ids)).await?;
    Ok((StatusCode::OK, Json(v1::VaultBlobsHeldAnswer { held })).into_response())
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct BlobPutQuery {
    generation: Option<u64>,
}

fn parse_blob_generation(query: BlobPutQuery, headers: &HeaderMap) -> Result<Option<u64>, Refusal> {
    if let Some(generation) = query.generation {
        return Ok(Some(generation));
    }
    let Some(raw) = headers.get(v1::VAULT_GENERATION_HEADER) else {
        return Ok(None);
    };
    let text = raw.to_str().map_err(|_| {
        Error::validation(
            "vault_invalid_generation",
            "cozy-vault-generation header must be a positive integer",
        )
    })?;
    let parsed = text.trim().parse::<u64>().map_err(|_| {
        Error::validation(
            "vault_invalid_generation",
            "cozy-vault-generation header must be a positive integer",
        )
    })?;
    Ok(Some(parsed))
}

enum WriteCmd {
    Chunk(Bytes),
    Finish,
}

/// RAII cleanup guard for a staged `.tmp-*` blob file until ownership transfers to `commit_blob`.
struct StagedGuard {
    path: Option<std::path::PathBuf>,
}

impl StagedGuard {
    fn new(path: std::path::PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> &std::path::Path {
        self.path.as_deref().expect("staged path still held")
    }

    fn into_path(mut self) -> std::path::PathBuf {
        self.path.take().expect("staged path still held")
    }
}

impl Drop for StagedGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// `PUT /v1/vaults/{vault_id}/blobs/{blob_id}`
async fn put_blob(
    State(api): State<VaultApi>,
    Path((vault_id, blob_id)): Path<(String, String)>,
    headers: HeaderMap,
    query: Result<Query<BlobPutQuery>, QueryRejection>,
    body: Body,
) -> Answer {
    let (store, authority) = api.authorize(&headers)?;
    let query = parse_query(query)?;
    let generation = parse_blob_generation(query, &headers)?;

    let prepared = {
        let store = Arc::clone(&store);
        let vault_id = vault_id.clone();
        let blob_id = blob_id.clone();
        run_blocking(move || store.prepare_blob_upload(&vault_id, &blob_id, generation)).await?
    };

    let max_bytes = prepared.remaining_quota_bytes;
    if let Some(content_length) = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
    {
        if content_length > max_bytes {
            return Err(Error::capacity(
                "vault_quota_exceeded",
                format!(
                    "vault ciphertext storage quota exceeded ({content_length} > {max_bytes} remaining bytes)"
                ),
            )
            .into());
        }
    }

    let staged = {
        let store = Arc::clone(&store);
        let vault_id = vault_id.clone();
        StagedGuard::new(run_blocking(move || store.stage_blob_path(&vault_id)).await?)
    };

    let (sender, mut receiver) = tokio::sync::mpsc::channel::<WriteCmd>(4);
    let write_path = staged.path().to_path_buf();
    let writer = tokio::task::spawn_blocking(move || -> Result<u64, Error> {
        let write_result = (|| -> Result<u64, Error> {
            let mut file =
                durable::Mode::mode(OpenOptions::new().write(true).create_new(true), 0o600)
                    .open(&write_path)
                    .map_err(|err| {
                        Error::internal("vault_store_io", format!("vault blob stage: {err}"))
                    })?;
            let mut written = 0u64;
            let mut finished = false;
            while let Some(cmd) = receiver.blocking_recv() {
                match cmd {
                    WriteCmd::Chunk(chunk) => {
                        written = written.checked_add(chunk.len() as u64).ok_or_else(|| {
                            Error::capacity(
                                "vault_quota_exceeded",
                                "vault ciphertext storage quota exceeded",
                            )
                        })?;
                        if written > max_bytes {
                            return Err(Error::capacity(
                                "vault_quota_exceeded",
                                format!(
                                    "vault ciphertext storage quota exceeded ({written} > {max_bytes} remaining bytes)"
                                ),
                            ));
                        }
                        file.write_all(&chunk).map_err(|err| {
                            Error::internal("vault_store_io", format!("vault blob write: {err}"))
                        })?;
                    }
                    WriteCmd::Finish => {
                        finished = true;
                        break;
                    }
                }
            }
            if !finished {
                return Err(Error::validation(
                    "request_body_aborted",
                    "blob upload stream closed before completion",
                ));
            }
            file.sync_all().map_err(|err| {
                Error::internal("vault_store_io", format!("vault blob sync: {err}"))
            })?;
            Ok(written)
        })();
        if write_result.is_err() {
            let _ = std::fs::remove_file(&write_path);
        }
        write_result
    });

    let mut frames = authority.wrap(Box::pin(body.into_data_stream().map(|frame| {
        frame.map_err(|err| Error::validation("request_body_failed", err.to_string()))
    })));
    let mut stream_err = None;
    while let Some(frame) = frames.next().await {
        match frame {
            Ok(chunk) => {
                if sender.send(WriteCmd::Chunk(chunk)).await.is_err() {
                    break;
                }
            }
            Err(err) => {
                stream_err = Some(err);
                break;
            }
        }
    }
    if stream_err.is_none() {
        let _ = sender.send(WriteCmd::Finish).await;
    }
    drop(sender);

    let written = writer
        .await
        .map_err(|_| Error::internal("vault_operation_stopped", "vault blob write stopped"))?;
    if let Some(err) = stream_err {
        return Err(err.into());
    }
    let written = written?;
    let staged_path = staged.into_path();

    let answer = run_blocking(move || {
        store.commit_blob(
            &vault_id,
            &blob_id,
            Some(prepared.generation),
            &staged_path,
            written,
        )
    })
    .await?;
    let status = if answer.created {
        StatusCode::CREATED
    } else {
        StatusCode::OK
    };
    Ok((status, Json(answer)).into_response())
}

/// `GET /v1/vaults/{vault_id}/blobs/{blob_id}`
async fn get_blob(
    State(api): State<VaultApi>,
    Path((vault_id, blob_id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Answer {
    let (store, authority) = api.authorize(&headers)?;
    let (file, length) = run_blocking(move || store.open_blob(&vault_id, &blob_id)).await?;

    let (sender, receiver) = tokio::sync::mpsc::channel::<Result<Bytes, Error>>(4);
    tokio::task::spawn_blocking(move || {
        let mut reader = file;
        let mut buf = vec![0u8; BLOB_READ_CHUNK];
        let mut left = length;
        while left > 0 {
            let want = (left as usize).min(buf.len());
            let next = loop {
                match reader.read(&mut buf[..want]) {
                    Ok(0) => {
                        break Err(Error::internal(
                            "vault_blob_short",
                            "the ciphertext blob ended before its recorded length",
                        ));
                    }
                    Ok(n) => break Ok(Bytes::copy_from_slice(&buf[..n])),
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(err) => break Err(Error::internal("vault_store_io", err.to_string())),
                }
            };
            left = match &next {
                Ok(chunk) => left.saturating_sub(chunk.len() as u64),
                Err(_) => 0,
            };
            if sender.blocking_send(next).is_err() {
                return;
            }
        }
    });

    let body_stream = authority.wrap(Box::pin(channel_stream(receiver)));
    let mut response = Response::new(Body::from_stream(body_stream));
    let resp_headers = response.headers_mut();
    resp_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    resp_headers.insert(header::CONTENT_LENGTH, HeaderValue::from(length));
    Ok(response)
}

/// `DELETE /v1/vaults/{vault_id}/generations/{generation}`
async fn delete_generation(
    State(api): State<VaultApi>,
    Path((vault_id, generation_raw)): Path<(String, String)>,
    headers: HeaderMap,
) -> Answer {
    let (store, _) = api.authorize(&headers)?;
    let generation = generation_raw.parse::<u64>().map_err(|_| {
        Error::validation(
            "vault_invalid_generation",
            "generation path parameter must be a positive integer",
        )
    })?;
    let purged = run_blocking(move || store.delete_generation(&vault_id, generation)).await?;
    Ok((StatusCode::OK, Json(purged)).into_response())
}

fn channel_stream<T: Send + 'static>(
    receiver: tokio::sync::mpsc::Receiver<T>,
) -> impl Stream<Item = T> + Send + 'static {
    stream::unfold(receiver, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    })
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::auth::{HomeKeys, Keys};
    use api::error::Envelope;
    use aws_lc_rs::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
    use axum::http::{Method, Request};
    use base64::{
        engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
        Engine as _,
    };
    use api::machine::capability::MlDsa65Keypair;
    use http_body_util::BodyExt;
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use tower_service::Service;

    const WORKER_ID: &str = "vault-test-worker";

    fn mint_machine_cap(key: &MlDsa65Keypair) -> String {
        let token = capability::mint(
            key,
            capability::Grant {
                machine: WORKER_ID.into(),
                action: capability::MACHINE.into(),
                expires: unix_now() + 300,
                ..Default::default()
            },
        );
        format!("{}{}", capability::SCHEME, token)
    }

    fn build_keys(compute: &MlDsa65Keypair, vault_peer: &MlDsa65Keypair) -> Keys {
        let c_vk = compute.verifying_key();
        let v_vk = vault_peer.verifying_key();
        let mut tiers = HashMap::new();
        tiers.insert(URL_SAFE_NO_PAD.encode(c_vk.as_bytes()), PeerTier::Compute);
        tiers.insert(URL_SAFE_NO_PAD.encode(v_vk.as_bytes()), PeerTier::VaultPeer);
        let home = HomeKeys {
            keys: vec![c_vk, v_vk],
            tiers,
        };
        Keys::read(vec![], move || Ok(home.clone()), || [(0, None); 2]).expect("keys")
    }

    async fn send(
        app: &mut Router,
        method: Method,
        uri: &str,
        auth: Option<&str>,
        body: Vec<u8>,
    ) -> (StatusCode, Vec<u8>) {
        let mut builder = Request::builder().method(method).uri(uri);
        if let Some(auth) = auth {
            builder = builder.header(header::AUTHORIZATION, auth);
        }
        if uri.ends_with("/keybag") {
            builder = builder.header(header::IF_NONE_MATCH, "*");
        }
        let req = builder.body(Body::from(body)).unwrap();
        let ready =
            std::future::poll_fn(|cx| <Router as Service<Request<Body>>>::poll_ready(app, cx))
                .await;
        ready.unwrap();
        let resp = <Router as Service<Request<Body>>>::call(app, req)
            .await
            .unwrap();
        let status = resp.status();
        let bytes = resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec();
        (status, bytes)
    }

    fn hex_id(byte: u8) -> String {
        format!("{byte:02x}").repeat(32)
    }

    fn sample_envelope(byte: u8, generation: u64) -> v1::VaultLogEnvelope {
        v1::VaultLogEnvelope {
            envelope_id: hex_id(byte),
            generation,
            kind: "delta".into(),
            nonce: "11".repeat(12),
            ciphertext: STANDARD.encode([0x42u8; 32]),
        }
    }

    #[tokio::test]
    async fn compute_tier_refused_403_and_vault_peer_allowed_full_lifecycle() {
        let dir = tempfile::tempdir().unwrap();
        let compute_key = MlDsa65Keypair::from_seed(&[1u8; 32]).unwrap();
        let vault_key = MlDsa65Keypair::from_seed(&[2u8; 32]).unwrap();
        let keys = build_keys(&compute_key, &vault_key);
        let lifecycle =
            Lifecycle::open(dir.path().join("idle.json"), false, true, 900_000).unwrap();
        let store = Arc::new(
            VaultStore::open(
                &dir.path().join("vaults"),
                crate::vault_store::DEFAULT_QUOTA_BYTES,
            )
            .unwrap(),
        );
        let mut app = router_with_state(VaultApi {
            authority: Authority {
                worker_id: WORKER_ID.into(),
                fingerprint: WORKER_ID.into(),
                rental: false,
                boot_id: "boot-1".into(),
                keys,
            },
            lifecycle,
            vault_store: Some(store),
        });

        let vault_id = hex_id(0xaa);
        let blob_id = hex_id(0xbb);
        let compute_auth = mint_machine_cap(&compute_key);
        let vault_auth = mint_machine_cap(&vault_key);

        // Unauthenticated caller receives 401 capability_absent.
        let (status, raw) = send(&mut app, Method::GET, "/v1/vaults", None, vec![]).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let err: Envelope = serde_json::from_slice(&raw).unwrap();
        assert_eq!(err.error.code, "capability_absent");

        // Compute-tier peer is refused with 403 vault_tier_required on every vault endpoint.
        for (method, uri, body) in [
            (Method::GET, "/v1/vaults".to_owned(), vec![]),
            (
                Method::PUT,
                format!("/v1/vaults/{vault_id}/keybag"),
                br#"{"generation":1}"#.to_vec(),
            ),
            (Method::GET, format!("/v1/vaults/{vault_id}/keybag"), vec![]),
            (
                Method::POST,
                format!("/v1/vaults/{vault_id}/rotate"),
                vec![],
            ),
            (
                Method::POST,
                format!("/v1/vaults/{vault_id}/log"),
                serde_json::to_vec(&sample_envelope(0x01, 1)).unwrap(),
            ),
            (
                Method::GET,
                format!("/v1/vaults/{vault_id}/log?after=0"),
                vec![],
            ),
            (
                Method::POST,
                format!("/v1/vaults/{vault_id}/blobs/held"),
                br#"{"blob_ids":[]}"#.to_vec(),
            ),
            (
                Method::PUT,
                format!("/v1/vaults/{vault_id}/blobs/{blob_id}?generation=1"),
                b"CZVB1-blob".to_vec(),
            ),
            (
                Method::GET,
                format!("/v1/vaults/{vault_id}/blobs/{blob_id}"),
                vec![],
            ),
            (
                Method::DELETE,
                format!("/v1/vaults/{vault_id}/generations/1"),
                vec![],
            ),
        ] {
            let (status, raw) = send(&mut app, method, &uri, Some(&compute_auth), body).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "uri={uri}");
            let err: Envelope = serde_json::from_slice(&raw).unwrap();
            assert_eq!(err.error.code, "vault_tier_required", "uri={uri}");
        }

        // VaultPeer succeeds across the full lifecycle.
        let keybag_g1 = br#"{"format_version":1,"generation":1,"slot":"enc-g1"}"#.to_vec();
        let (status, raw) = send(
            &mut app,
            Method::PUT,
            &format!("/v1/vaults/{vault_id}/keybag"),
            Some(&vault_auth),
            keybag_g1.clone(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let ack: v1::VaultKeybagAck = serde_json::from_slice(&raw).unwrap();
        assert_eq!(ack.generation, 1);

        let (status, raw) = send(
            &mut app,
            Method::GET,
            &format!("/v1/vaults/{vault_id}/keybag"),
            Some(&vault_auth),
            vec![],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(raw, keybag_g1);

        // A keybag that doesn't say which one it replaces is refused.
        let bare = Request::builder().method(Method::PUT).uri(format!("/v1/vaults/{vault_id}/keybag")).header(header::AUTHORIZATION, &vault_auth);
        let bare = <Router as Service<Request<Body>>>::call(&mut app, bare.body(Body::from(keybag_g1.clone())).unwrap()).await.unwrap();
        assert_eq!(bare.status(), StatusCode::BAD_REQUEST);

        // Append CRDT envelope and verify idempotent retry.
        let env1 = sample_envelope(0x10, 1);
        let (status, raw) = send(
            &mut app,
            Method::POST,
            &format!("/v1/vaults/{vault_id}/log"),
            Some(&vault_auth),
            serde_json::to_vec(&env1).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let append1: v1::VaultLogAppendAnswer = serde_json::from_slice(&raw).unwrap();
        assert_eq!(append1.seq, 1);
        assert!(append1.created);

        let (status, raw) = send(
            &mut app,
            Method::POST,
            &format!("/v1/vaults/{vault_id}/log"),
            Some(&vault_auth),
            serde_json::to_vec(&env1).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let append1_dup: v1::VaultLogAppendAnswer = serde_json::from_slice(&raw).unwrap();
        assert_eq!(append1_dup.seq, 1);
        assert!(!append1_dup.created);

        let (status, raw) = send(
            &mut app,
            Method::GET,
            &format!("/v1/vaults/{vault_id}/log?after=0"),
            Some(&vault_auth),
            vec![],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let batch: v1::VaultLogBatch = serde_json::from_slice(&raw).unwrap();
        assert_eq!(batch.latest_seq, 1);
        assert_eq!(batch.entries.len(), 1);
        assert_eq!(batch.entries[0].envelope, env1);

        // Blob upload, held check, and download.
        let blob_bytes = b"CZVB1-framed-ciphertext-payload".to_vec();
        let (status, raw) = send(
            &mut app,
            Method::PUT,
            &format!("/v1/vaults/{vault_id}/blobs/{blob_id}"),
            Some(&vault_auth),
            blob_bytes.clone(),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let put_ans: v1::VaultBlobPutAnswer = serde_json::from_slice(&raw).unwrap();
        assert_eq!(put_ans.generation, 1);
        assert!(put_ans.created);

        let (status, raw) = send(
            &mut app,
            Method::POST,
            &format!("/v1/vaults/{vault_id}/blobs/held"),
            Some(&vault_auth),
            serde_json::to_vec(&v1::VaultBlobsHeldRequest {
                blob_ids: vec![hex_id(0xcc), blob_id.clone()],
            })
            .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let held: v1::VaultBlobsHeldAnswer = serde_json::from_slice(&raw).unwrap();
        assert_eq!(held.held, vec![blob_id.clone()]);

        let (status, raw) = send(
            &mut app,
            Method::GET,
            &format!("/v1/vaults/{vault_id}/blobs/{blob_id}"),
            Some(&vault_auth),
            vec![],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(raw, blob_bytes);

        // List vaults.
        let (status, raw) = send(
            &mut app,
            Method::GET,
            "/v1/vaults",
            Some(&vault_auth),
            vec![],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let list: v1::VaultList = serde_json::from_slice(&raw).unwrap();
        assert_eq!(list.vaults.len(), 1);
        assert_eq!(list.vaults[0].vault_id, vault_id);
        assert_eq!(list.vaults[0].generation, 1);
        assert_eq!(list.vaults[0].latest_seq, 1);

        // Advance to generation 2, confirm downgrade refused, and purge retired generation 1.
        let (status, _) = send(
            &mut app,
            Method::PUT,
            &format!("/v1/vaults/{vault_id}/keybag"),
            Some(&vault_auth),
            br#"{"format_version":1,"generation":2,"slot":"enc-g2"}"#.to_vec(),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        let mut rotation = v1::VaultRotation {
            expected_seq: 1,
            keybag: r#"{"format_version":1,"generation":2,"slot":"enc-g2"}"#.into(),
            replaces: String::new(),
            snapshot: v1::VaultLogEnvelope {
                kind: "snapshot".into(),
                ..sample_envelope(0x98, 2)
            },
            blob_ids: vec![],
        };
        let (status, raw) = send(
            &mut app,
            Method::POST,
            &format!("/v1/vaults/{vault_id}/rotate"),
            Some(&vault_auth),
            serde_json::to_vec(&rotation).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let err: Envelope = serde_json::from_slice(&raw).unwrap();
        assert_eq!(err.error.code, "vault_keybag_unmatched");
        rotation.replaces = crate::vault_store::keybag_tag(&keybag_g1);
        let (status, _) = send(
            &mut app,
            Method::POST,
            &format!("/v1/vaults/{vault_id}/rotate"),
            Some(&vault_auth),
            serde_json::to_vec(&rotation).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let (status, raw) = send(
            &mut app,
            Method::PUT,
            &format!("/v1/vaults/{vault_id}/keybag"),
            Some(&vault_auth),
            keybag_g1,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        let err: Envelope = serde_json::from_slice(&raw).unwrap();
        assert_eq!(err.error.code, "vault_generation_downgrade");

        let (status, raw) = send(
            &mut app,
            Method::DELETE,
            &format!("/v1/vaults/{vault_id}/generations/1"),
            Some(&vault_auth),
            vec![],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let purged: v1::VaultGenerationPurgeAnswer = serde_json::from_slice(&raw).unwrap();
        assert_eq!(purged.deleted_envelopes, 1);
        assert_eq!(purged.deleted_blobs, 1);
    }

    #[tokio::test]
    async fn disabled_or_rental_returns_404_vault_sync_disabled() {
        let dir = tempfile::tempdir().unwrap();
        let compute_key = MlDsa65Keypair::from_seed(&[3u8; 32]).unwrap();
        let vault_key = MlDsa65Keypair::from_seed(&[4u8; 32]).unwrap();
        let vault_auth = mint_machine_cap(&vault_key);

        // Case 1: Local machine with vault sync disabled (`vault_store: None`).
        let local =
            Lifecycle::open(dir.path().join("local-idle.json"), false, true, 900_000).unwrap();
        let mut disabled_app = router_with_state(VaultApi {
            authority: Authority {
                worker_id: WORKER_ID.into(),
                fingerprint: WORKER_ID.into(),
                rental: false,
                boot_id: "boot-disabled".into(),
                keys: build_keys(&compute_key, &vault_key),
            },
            lifecycle: local,
            vault_store: None,
        });
        let (status, raw) = send(
            &mut disabled_app,
            Method::GET,
            "/v1/vaults",
            Some(&vault_auth),
            vec![],
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let err: Envelope = serde_json::from_slice(&raw).unwrap();
        assert_eq!(err.error.code, "vault_sync_disabled");

        // Case 2: Ephemeral rental pod (`!lifecycle.is_local()`) refuses even if store were attached.
        let rental =
            Lifecycle::open(dir.path().join("rental-idle.json"), true, true, 900_000).unwrap();
        let store =
            Arc::new(VaultStore::open(&dir.path().join("rental-vaults"), 1024 * 1024).unwrap());
        let mut rental_app = router_with_state(VaultApi {
            authority: Authority {
                worker_id: WORKER_ID.into(),
                fingerprint: WORKER_ID.into(),
                rental: true,
                boot_id: "boot-rental".into(),
                keys: build_keys(&compute_key, &vault_key),
            },
            lifecycle: rental,
            vault_store: Some(store),
        });
        let (status, raw) = send(
            &mut rental_app,
            Method::GET,
            "/v1/vaults",
            Some(&vault_auth),
            vec![],
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let err: Envelope = serde_json::from_slice(&raw).unwrap();
        assert_eq!(err.error.code, "vault_sync_disabled");
    }

    fn dir_contains_bytes(root: &std::path::Path, needle: &[u8]) -> bool {
        let Ok(entries) = std::fs::read_dir(root) else {
            return false;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if dir_contains_bytes(&path, needle) {
                    return true;
                }
            } else if let Ok(data) = std::fs::read(&path) {
                if data.windows(needle.len()).any(|window| window == needle) {
                    return true;
                }
            }
        }
        false
    }

    #[tokio::test]
    async fn zero_knowledge_plaintext_canary_never_appears_on_disk_in_vaults_dir() {
        let dir = tempfile::tempdir().unwrap();
        let vaults_root = dir.path().join("vaults");
        let compute_key = MlDsa65Keypair::from_seed(&[5u8; 32]).unwrap();
        let vault_key = MlDsa65Keypair::from_seed(&[6u8; 32]).unwrap();
        let vault_auth = mint_machine_cap(&vault_key);

        let lifecycle =
            Lifecycle::open(dir.path().join("idle.json"), false, true, 900_000).unwrap();
        let store = Arc::new(VaultStore::open(&vaults_root, 16 << 20).unwrap());
        let mut app = router_with_state(VaultApi {
            authority: Authority {
                worker_id: WORKER_ID.into(),
                fingerprint: WORKER_ID.into(),
                rental: false,
                boot_id: "boot-zk".into(),
                keys: build_keys(&compute_key, &vault_key),
            },
            lifecycle,
            vault_store: Some(store),
        });

        let canary = b"ZERO_KNOWLEDGE_CANARY_PROMPT_84729104";
        let vault_id = hex_id(0x55);
        let blob_id = hex_id(0x66);

        // Encrypt the canary with AES-256-GCM before sending to the vault peer.
        let key = LessSafeKey::new(UnboundKey::new(&AES_256_GCM, &[0x99u8; 32]).unwrap());
        let nonce_env = [0x12u8; 12];
        let mut env_ct = canary.to_vec();
        key.seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce_env),
            Aad::from(b"cozy-vault-doc/1"),
            &mut env_ct,
        )
        .unwrap();
        let mut env_hasher = Sha256::new();
        env_hasher.update(nonce_env);
        env_hasher.update(&env_ct);
        let env_id: String = env_hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();

        let nonce_blob = [0x34u8; 12];
        let mut blob_ct = canary.to_vec();
        key.seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce_blob),
            Aad::from(b"cozy-vault-blob/1"),
            &mut blob_ct,
        )
        .unwrap();
        let mut framed_blob = b"CZVB1".to_vec();
        framed_blob.push(1);
        framed_blob.extend_from_slice(&(blob_ct.len() as u32).to_be_bytes());
        framed_blob.extend_from_slice(&nonce_blob);
        framed_blob.extend_from_slice(&blob_ct);

        let (status, _) = send(
            &mut app,
            Method::PUT,
            &format!("/v1/vaults/{vault_id}/keybag"),
            Some(&vault_auth),
            br#"{"format_version":1,"generation":1,"passphrase_envelope":"ciphertext"}"#.to_vec(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let envelope = v1::VaultLogEnvelope {
            envelope_id: env_id,
            generation: 1,
            kind: "delta".into(),
            nonce: nonce_env.iter().map(|b| format!("{b:02x}")).collect(),
            ciphertext: STANDARD.encode(&env_ct),
        };
        let (status, _) = send(
            &mut app,
            Method::POST,
            &format!("/v1/vaults/{vault_id}/log"),
            Some(&vault_auth),
            serde_json::to_vec(&envelope).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);

        let (status, _) = send(
            &mut app,
            Method::PUT,
            &format!("/v1/vaults/{vault_id}/blobs/{blob_id}"),
            Some(&vault_auth),
            framed_blob,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);

        assert!(
            !dir_contains_bytes(&vaults_root, canary),
            "raw plaintext canary must NEVER appear anywhere on disk under vaults/"
        );
    }

    #[tokio::test]
    async fn put_blob_rejects_oversized_content_length_and_streams_without_tmp_leaks() {
        let dir = tempfile::tempdir().unwrap();
        let vaults_root = dir.path().join("vaults");
        let compute_key = MlDsa65Keypair::from_seed(&[7u8; 32]).unwrap();
        let vault_key = MlDsa65Keypair::from_seed(&[8u8; 32]).unwrap();
        let vault_auth = mint_machine_cap(&vault_key);

        let lifecycle =
            Lifecycle::open(dir.path().join("idle.json"), false, true, 900_000).unwrap();
        let store = Arc::new(VaultStore::open(&vaults_root, 256).unwrap());
        let mut app = router_with_state(VaultApi {
            authority: Authority {
                worker_id: WORKER_ID.into(),
                fingerprint: WORKER_ID.into(),
                rental: false,
                boot_id: "boot-quota".into(),
                keys: build_keys(&compute_key, &vault_key),
            },
            lifecycle,
            vault_store: Some(store),
        });

        let vault_id = hex_id(0x88);
        let blob_id = hex_id(0x99);
        let (status, _) = send(
            &mut app,
            Method::PUT,
            &format!("/v1/vaults/{vault_id}/keybag"),
            Some(&vault_auth),
            br#"{"generation":1}"#.to_vec(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        // Pre-upload Content-Length exceeding remaining quota fails 507 without staging any .tmp-* file.
        let req = Request::builder()
            .method(Method::PUT)
            .uri(format!("/v1/vaults/{vault_id}/blobs/{blob_id}"))
            .header(header::AUTHORIZATION, &vault_auth)
            .header(header::CONTENT_LENGTH, "1024")
            .body(Body::from(vec![0u8; 1024]))
            .unwrap();
        let ready =
            std::future::poll_fn(|cx| <Router as Service<Request<Body>>>::poll_ready(&mut app, cx))
                .await;
        ready.unwrap();
        let resp = <Router as Service<Request<Body>>>::call(&mut app, req)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INSUFFICIENT_STORAGE);
        let raw = resp.into_body().collect().await.unwrap().to_bytes();
        let err: Envelope = serde_json::from_slice(&raw).unwrap();
        assert_eq!(err.error.code, "vault_quota_exceeded");
        assert!(!vaults_root.join(&vault_id).join("blobs").exists());

        // Streaming body without Content-Length that exceeds remaining quota fails 507 and cleans up .tmp-*.
        let (status, raw) = send(
            &mut app,
            Method::PUT,
            &format!("/v1/vaults/{vault_id}/blobs/{blob_id}"),
            Some(&vault_auth),
            vec![0xabu8; 512],
        )
        .await;
        assert_eq!(status, StatusCode::INSUFFICIENT_STORAGE);
        let err: Envelope = serde_json::from_slice(&raw).unwrap();
        assert_eq!(err.error.code, "vault_quota_exceeded");
        let blobs_dir = vaults_root.join(&vault_id).join("blobs");
        let leftover: Vec<_> = std::fs::read_dir(&blobs_dir).unwrap().flatten().collect();
        assert!(
            leftover.is_empty(),
            "aborted over-quota upload must leave zero .tmp-* files"
        );
    }
}
