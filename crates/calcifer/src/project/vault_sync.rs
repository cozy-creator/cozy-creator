//! Client-side zero-knowledge encrypted project vault sync and clone (`#4559` Part 5).
//!
//! All encryption, decryption, and HKDF subkey derivation happen strictly on the client using
//! `project_vault::sync::SyncKeys` derived from the local project's unlocked `ProjectSecret`.
//! Paired `VaultPeer` machines receive only opaque identifiers, ciphertext-only portable
//! keybags, AES-256-GCM CRDT envelopes, and 64 KiB framed AEAD media blobs.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::{self, File},
    io::{self, BufReader, BufWriter, Write as _},
    path::{Path as FsPath, PathBuf},
    sync::{Arc, LazyLock, Mutex},
};

use api::{
    calcifer::project::{
        VaultCloneRequest, VaultCloneResult, VaultPeerSyncState, VaultSyncRequest, VaultSyncResult,
        VaultSyncStatus,
    },
    error::{Error, Kind},
    machine as v1,
};
use automerge::{AutoCommit, ChangeHash};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State, rejection::BytesRejection},
    http::StatusCode,
    response::{IntoResponse as _, Response},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures_util::StreamExt as _;
use project_vault::{
    Credential, KEYBAG_FILE, Keybag, ProjectSecret, SecretString,
    sync::{EnvelopeKind, SealedEnvelope, SyncKeys, opaque_vault_id},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use tokio::io::AsyncWriteExt as _;
use tokio_util::io::ReaderStream;

use super::{crdt, db, folder, now_ms, vault};
use crate::{
    api::{Api, Refusal, parse},
    machine_client::{self, Machine},
};

#[cfg(test)]
#[path = "vault_sync_tests.rs"]
mod tests;

const SYNC_PAYLOAD_VERSION: u32 = 1;
const HELD_BATCH_LIMIT: usize = 10_000;
const LOG_PAGE_LIMIT: u32 = 256;

/// Per-project async serialization gate so concurrent `POST /v1/projects/{id}/vault/sync`
/// requests never race to emit duplicate envelopes or clobber `vault_sync:v1` cursors.
static SYNC_LOCKS: LazyLock<Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>> =
    LazyLock::new(Default::default);

fn project_sync_lock(root: &FsPath) -> Arc<tokio::sync::Mutex<()>> {
    let mut locks = SYNC_LOCKS.lock().unwrap_or_else(|e| e.into_inner());
    locks
        .entry(root.to_path_buf())
        .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
        .clone()
}

/// Zeroizing wrapper for [`VaultCloneRequest`] so plaintext passphrases and recovery secrets
/// are scrubbed on every early error path (matching `vault::ScrubAsk`).
struct ScrubCloneRequest(VaultCloneRequest);

impl std::ops::Deref for ScrubCloneRequest {
    type Target = VaultCloneRequest;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ScrubCloneRequest {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ScrubCloneRequest {
    fn drop(&mut self) {
        drop(self.0.passphrase.take().map(SecretString::from));
        drop(self.0.recovery_secret.take().map(SecretString::from));
    }
}

/// Persisted per-project sync cursors stored inside `project.db`'s `meta` table (`vault_sync:v1`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SyncMetaStore {
    #[serde(default)]
    last_sync_machine: Option<String>,
    #[serde(default)]
    last_sync_at_ms: Option<i64>,
    #[serde(default)]
    peers: BTreeMap<String, PeerSyncCursor>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PeerSyncCursor {
    #[serde(default)]
    last_synced_seq: u64,
    #[serde(default)]
    synced_heads: Vec<String>,
    #[serde(default)]
    applied_envelopes: BTreeSet<String>,
    #[serde(default)]
    pushed_media_digest: String,
    #[serde(default)]
    last_sync_at_ms: i64,
    #[serde(default)]
    last_remote_bytes: Option<u64>,
    #[serde(default)]
    last_remote_quota_bytes: Option<u64>,
}

/// Plaintext payload sealed inside an AES-256-GCM [`SealedEnvelope`] under `K_doc`.
/// Never visible to the peer machine.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct SyncEnvelopePayload {
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    project_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    project_key: Option<String>,
    /// Base64-encoded Automerge snapshot (`save()`) or incremental delta (`save_after()`).
    automerge_b64: String,
    /// Media files present in the project (`bare_64_hex_sha256` -> bare extension).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    media_files: BTreeMap<String, String>,
    /// Project asset version metadata preserved across sync and clone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lock_assets: Option<BTreeMap<String, folder::Asset>>,
    /// Project file row metadata preserved across sync and clone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lock_files: Option<BTreeMap<String, folder::File>>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub(super) struct StatusQuery {
    machine: Option<String>,
}

/// `POST /v1/projects/{id}/vault/sync`
pub(super) async fn sync(
    State(api): State<Arc<Api>>,
    Path(named): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let ask: VaultSyncRequest = parse(&body?)?;
    let machine = ask.machine.trim().to_owned();
    if machine.is_empty() {
        return Err(Refusal(
            Error::validation(
                "vault_sync_machine",
                "Specify a paired VaultPeer machine name.",
            )
            .next("cozy machine ls"),
        ));
    }
    let root = vault::location(&api, &named).map_err(Refusal)?;
    let sync_lock = project_sync_lock(&root);
    let _sync_guard = sync_lock.lock().await;

    // Acquire vault admission only for bounded local context extraction; never hold it across
    // remote peer network calls so `cozy vault lock` / idle expiry is never blocked by network I/O.
    let ctx = {
        let _read = vault::admit_root(&root).await.map_err(Refusal)?;
        vault::sync_context(&root).map_err(Refusal)?
    };
    let (row, client) = api.machines.vault_peer(&machine).await.map_err(Refusal)?;
    let keys = Arc::new(ctx.keys);
    let result = sync_project_dir_with_gate(
        Some(&root),
        &ctx.view,
        keys,
        &ctx.keybag_bytes,
        &row.name,
        &client,
    )
    .await
    .map_err(Refusal)?;
    if result.pulled_deltas > 0 || result.downloaded_blobs > 0 {
        crate::events::project_stirred(&ctx.project_id);
    }
    Ok(vault::private(
        (StatusCode::OK, Json(result)).into_response(),
    ))
}

/// `GET /v1/projects/{id}/vault/status`
pub(super) async fn status(
    State(api): State<Arc<Api>>,
    Path(named): Path<String>,
    Query(query): Query<StatusQuery>,
) -> Result<Response, Refusal> {
    let root = vault::location(&api, &named).map_err(Refusal)?;
    let local = vault::status_of(&root);
    if !local.encrypted {
        let project_id = vault::plain_project_id(&root).unwrap_or_default();
        let reply = VaultSyncStatus {
            project_id,
            vault_id: String::new(),
            encrypted: false,
            state: local.state,
            generation: 0,
            local_deltas: 0,
            local_blobs: 0,
            last_sync_machine: None,
            last_sync_at_ms: None,
            last_synced_seq: 0,
            peers: vec![],
        };
        return Ok(vault::private(
            (StatusCode::OK, Json(reply)).into_response(),
        ));
    }

    let keybag = Keybag::load(&root.join(KEYBAG_FILE))
        .map_err(|e| Refusal(Error::unavailable("vault_key", e.to_string())))?;
    let info = keybag.info();
    let project_id = info.project_id;
    let generation = info.generation;
    let vault_id = opaque_vault_id(&project_id);

    // Release vault admission as soon as local DB/media inspection finishes, before network probes.
    let (local_deltas, local_blobs, meta) = if let Some(view_dir) = local.view.clone() {
        let _read = vault::admit_root(&root).await.map_err(Refusal)?;
        tokio::task::spawn_blocking(move || -> Result<(u64, u64, SyncMetaStore), Error> {
            let snapshot = db::read_sync_snapshot(&view_dir.join(db::DB))?;
            let blobs = scan_local_media(&view_dir)?.len() as u64;
            let meta = parse_sync_meta(snapshot.sync_meta.as_deref());
            Ok((snapshot.local_deltas, blobs, meta))
        })
        .await
        .map_err(|_| {
            Refusal(Error::internal(
                "vault_sync_join",
                "vault status task stopped",
            ))
        })?
        .map_err(Refusal)?
    } else {
        (0, 0, SyncMetaStore::default())
    };

    let mut peer_names: BTreeSet<String> = meta.peers.keys().cloned().collect();
    if let Some(asked) = query
        .machine
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        peer_names.insert(asked.to_owned());
    }

    let mut peers = Vec::with_capacity(peer_names.len());
    for peer_name in peer_names {
        let cached = meta.peers.get(&peer_name).cloned().unwrap_or_default();
        let mut state = VaultPeerSyncState {
            machine: peer_name.clone(),
            last_synced_seq: cached.last_synced_seq,
            last_sync_at_ms: cached.last_sync_at_ms,
            remote_latest_seq: None,
            remote_bytes: cached.last_remote_bytes,
            remote_quota_bytes: cached.last_remote_quota_bytes,
            remote_error: None,
        };
        match api.machines.vault_peer(&peer_name).await {
            Ok((row, client)) => {
                state.machine = row.name.clone();
                match client.list_vaults().await {
                    Ok(list) => {
                        let summary = list.vaults.iter().find(|v| v.vault_id == vault_id);
                        state.remote_latest_seq = Some(summary.map_or(0, |v| v.latest_seq));
                        state.remote_bytes = Some(summary.map_or(0, |v| v.bytes));
                        state.remote_quota_bytes = Some(list.quota_bytes);
                    }
                    Err(err) => {
                        let translated = translate_peer_error(&row.name, err);
                        state.remote_error = Some(translated.into_message());
                    }
                }
            }
            Err(err) => {
                state.remote_error = Some(err.into_message());
            }
        }
        peers.push(state);
    }

    let last_synced_seq = meta
        .last_sync_machine
        .as_deref()
        .and_then(|name| meta.peers.get(name))
        .map(|cursor| cursor.last_synced_seq)
        .unwrap_or_else(|| {
            meta.peers
                .values()
                .map(|cursor| cursor.last_synced_seq)
                .max()
                .unwrap_or(0)
        });

    let reply = VaultSyncStatus {
        project_id,
        vault_id,
        encrypted: true,
        state: local.state,
        generation,
        local_deltas,
        local_blobs,
        last_sync_machine: meta.last_sync_machine,
        last_sync_at_ms: meta.last_sync_at_ms,
        last_synced_seq,
        peers,
    };
    Ok(vault::private(
        (StatusCode::OK, Json(reply)).into_response(),
    ))
}

/// `POST /v1/vaults/clone`
pub(super) async fn clone_vault(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let mut ask = ScrubCloneRequest(parse(&body?)?);
    let machine = ask.machine.trim().to_owned();
    if machine.is_empty() {
        return Err(Refusal(
            Error::validation(
                "vault_sync_machine",
                "Specify a paired VaultPeer machine name.",
            )
            .next("cozy machine ls"),
        ));
    }
    let vault_id = ask.vault_id.trim().to_ascii_lowercase();
    if !valid_hex_64(&vault_id) {
        return Err(Refusal(Error::validation(
            "vault_id_invalid",
            "vault_id must be a 64-character lowercase hex identifier",
        )));
    }
    let raw_dest = ask.dest_dir.clone();
    if raw_dest.as_os_str().is_empty() || !raw_dest.is_absolute() {
        let said = format!(
            "{} is a relative path. Give the absolute path of a folder on Cozy's computer.",
            raw_dest.display()
        );
        return Err(Refusal(Error::new(Kind::Usage, "project_path", said)));
    }
    super::refuse_own_folder(&raw_dest).map_err(Refusal)?;
    super::refuse_encrypted_parent(&raw_dest).map_err(Refusal)?;
    ensure_empty_dest(&raw_dest).map_err(Refusal)?;
    let credential = credential_from_clone(&mut ask).map_err(Refusal)?;
    let unencrypted = ask.unencrypted;
    drop(ask);

    let engine = if unencrypted {
        None
    } else {
        Some(tokio::task::block_in_place(|| vault::preflight_creation(&api)).map_err(Refusal)?)
    };

    let (row, client) = api.machines.vault_peer(&machine).await.map_err(Refusal)?;
    let (keybag, secret, keys) = fetch_and_unlock_keybag(&client, &row.name, &vault_id, credential)
        .await
        .map_err(Refusal)?;
    let keys = Arc::new(keys);

    // Create and canonicalize the destination folder only after remote auth + keybag unlock succeed.
    let (dest_dir, created_dir) = {
        let _making = api.projects.making.lock().expect("making lock");
        super::refuse_own_folder(&raw_dest).map_err(Refusal)?;
        super::refuse_encrypted_parent(&raw_dest).map_err(Refusal)?;
        ensure_empty_dest(&raw_dest).map_err(Refusal)?;
        let created_dir = !raw_dest.exists();
        fs::create_dir_all(&raw_dest)
            .map_err(|e| Refusal(Error::unavailable("project_io", e.to_string())))?;
        if created_dir && let Err(e) = platform::durable::make_private_dir(&raw_dest) {
            let _ = fs::remove_dir(&raw_dest);
            return Err(Refusal(Error::internal(
                "project_folder_private",
                e.to_string(),
            )));
        }
        let dest_dir = match platform::durable::canonical(&raw_dest) {
            Ok(path) => path,
            Err(e) => {
                if created_dir {
                    let _ = fs::remove_dir(&raw_dest);
                }
                return Err(Refusal(Error::unavailable("project_io", e.to_string())));
            }
        };
        if let Err(err) = super::refuse_own_folder(&dest_dir)
            .and_then(|()| super::refuse_encrypted_parent(&dest_dir))
        {
            if created_dir {
                let _ = fs::remove_dir(&dest_dir);
            }
            return Err(Refusal(err));
        }
        (dest_dir, created_dir)
    };

    let mut result = if let Some(engine) = engine {
        let api_for_mount = api.clone();
        let dest_for_mount = dest_dir.clone();
        let view_dir = match tokio::task::spawn_blocking(move || {
            vault::prepare_cloned_mount(&api_for_mount, &dest_for_mount, keybag, secret, &engine)
        })
        .await
        .map_err(|_| Error::internal("vault_clone_join", "vault clone mount stopped"))
        .and_then(|res| res)
        {
            Ok(view_dir) => view_dir,
            Err(err) => {
                cleanup_failed_clone(&dest_dir, created_dir);
                return Err(Refusal(err));
            }
        };
        match materialize_cloned_view(&dest_dir, &view_dir, keys, &row.name, &client, true).await {
            Ok(res) => res,
            Err(err) => {
                let api_abort = api.clone();
                let dest_abort = dest_dir.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    vault::abort_cloned_mount(&api_abort, &dest_abort);
                })
                .await;
                cleanup_failed_clone(&dest_dir, created_dir);
                return Err(Refusal(err));
            }
        }
    } else {
        match materialize_cloned_view(&dest_dir, &dest_dir, keys, &row.name, &client, false).await {
            Ok(res) => res,
            Err(err) => {
                cleanup_failed_clone(&dest_dir, created_dir);
                return Err(Refusal(err));
            }
        }
    };

    // Register the cloned project in Calcifer's index so `cozy open` and `cozy status` see it immediately.
    if let Ok(project) = api.projects.open(&api, &dest_dir) {
        result.code = project.code.clone();
        result.key = project.key.lock().expect("project key").clone();
    }

    Ok(vault::private(
        (StatusCode::CREATED, Json(result)).into_response(),
    ))
}

fn cleanup_failed_clone(dest_dir: &FsPath, created_dir: bool) {
    let _ = fs::remove_dir_all(dest_dir.join(vault::BACKING));
    let _ = fs::remove_file(dest_dir.join(KEYBAG_FILE));
    let _ = fs::remove_file(dest_dir.join(db::DB));
    let _ = fs::remove_file(dest_dir.join(db::WAL));
    let _ = fs::remove_file(dest_dir.join("project.db-shm"));
    let _ = fs::remove_dir_all(dest_dir.join(folder::FILES));
    if created_dir {
        let _ = fs::remove_dir(dest_dir);
    }
}

async fn admit_opt(root: Option<&FsPath>) -> Result<Option<vault::Read>, Error> {
    match root {
        Some(root) => vault::admit_root(root).await.map(Some),
        None => Ok(None),
    }
}

/// Core bidirectional encrypted vault sync engine operating on a readable project `view_dir`
/// (`project.db` + `files/`), without a vault transition gate (for direct in-process tests).
#[cfg(test)]
pub(crate) async fn sync_project_dir(
    view_dir: &FsPath,
    keys: Arc<SyncKeys>,
    keybag_bytes: &[u8],
    machine_name: &str,
    client: &Machine,
) -> Result<VaultSyncResult, Error> {
    sync_project_dir_with_gate(None, view_dir, keys, keybag_bytes, machine_name, client).await
}

/// Core bidirectional encrypted vault sync engine. When `gate_root` is `Some`, acquires
/// `vault::admit_root` ONLY around bounded local filesystem/SQLite steps and releases it before
/// every remote peer HTTP call.
async fn sync_project_dir_with_gate(
    gate_root: Option<&FsPath>,
    view_dir: &FsPath,
    keys: Arc<SyncKeys>,
    keybag_bytes: &[u8],
    machine_name: &str,
    client: &Machine,
) -> Result<VaultSyncResult, Error> {
    let vault_id = keys.vault_id();
    let generation = keys.generation();
    let project_id = keys.project_id().to_owned();
    let db_path = view_dir.join(db::DB);

    // 1. Query peer vault list first: enforces VaultPeer authorization (403 on Compute peers)
    //    before transmitting any keybag, envelope, or blob ciphertext.
    let initial_list = client
        .list_vaults()
        .await
        .map_err(|err| translate_peer_error(machine_name, err))?;
    let remote_summary = initial_list
        .vaults
        .iter()
        .find(|v| v.vault_id == vault_id)
        .cloned();
    let remote_latest_seq = remote_summary.as_ref().map_or(0, |v| v.latest_seq);
    let remote_gen = remote_summary.as_ref().map_or(0, |v| v.generation);

    // 2. Snapshot local project state before pulling (bounded local admission).
    let (mut snapshot, pre_pull_media) = {
        let _read = admit_opt(gate_root).await?;
        let db_for_read = db_path.clone();
        let view_for_scan = view_dir.to_path_buf();
        tokio::task::spawn_blocking(move || {
            let snapshot = db::read_sync_snapshot(&db_for_read)?;
            let media = scan_local_media(&view_for_scan)?;
            Ok::<_, Error>((snapshot, media))
        })
        .await
        .map_err(|_| Error::internal("vault_sync_join", "vault sync read task stopped"))??
    };

    let meta_store = parse_sync_meta(snapshot.sync_meta.as_deref());
    let mut cursor = meta_store
        .peers
        .get(machine_name)
        .cloned()
        .unwrap_or_default();

    // If the peer's log sequence moved backwards (e.g. peer store was recreated), reset cursor.
    if remote_latest_seq < cursor.last_synced_seq {
        cursor.last_synced_seq = 0;
        cursor.synced_heads.clear();
        cursor.applied_envelopes.clear();
        cursor.pushed_media_digest.clear();
    }

    let local_heads_before_pull: BTreeSet<String> = snapshot.doc.heads().into_iter().collect();
    let cursor_heads_set: BTreeSet<String> = cursor.synced_heads.iter().cloned().collect();
    let had_local_crdt_changes =
        remote_latest_seq == 0 || local_heads_before_pull != cursor_heads_set;
    let pre_pull_media_digest = media_inventory_digest(&pre_pull_media);
    let had_local_media_changes =
        remote_latest_seq == 0 || pre_pull_media_digest != cursor.pushed_media_digest;

    #[cfg(test)]
    tests::checkpoint(view_dir, tests::Step::Listed).await;
    // 3. Pull any newer encrypted envelopes from the peer (network only, no local gate held).
    let mut pulled_deltas = 0u64;
    let mut pulled_automerge_chunks: Vec<Vec<u8>> = Vec::new();
    let mut pulled_media_files: BTreeMap<String, String> = BTreeMap::new();
    let mut pulled_assets: BTreeMap<String, folder::Asset> = BTreeMap::new();
    let mut pulled_files: BTreeMap<String, folder::File> = BTreeMap::new();
    let mut pulled_code: Option<String> = None;
    let mut pulled_key: Option<String> = None;

    if remote_latest_seq > cursor.last_synced_seq {
        let mut after = cursor.last_synced_seq;
        loop {
            let batch = client
                .get_vault_log(&vault_id, after, LOG_PAGE_LIMIT)
                .await
                .map_err(|err| translate_peer_error(machine_name, err))?;
            for entry in &batch.entries {
                cursor.last_synced_seq = cursor.last_synced_seq.max(entry.seq);
                after = after.max(entry.seq);
                if cursor
                    .applied_envelopes
                    .contains(&entry.envelope.envelope_id)
                {
                    continue;
                }
                let sealed = wire_to_sealed(&entry.envelope)?;
                let plaintext = keys.open_envelope(&sealed).map_err(|e| {
                    Error::new(
                        Kind::Credential,
                        "vault_decrypt_failed",
                        format!("could not authenticate remote vault envelope: {e}"),
                    )
                })?;
                let payload: SyncEnvelopePayload =
                    serde_json::from_slice(&plaintext).map_err(|e| {
                        Error::validation(
                            "vault_envelope_invalid",
                            format!("corrupt decrypted sync envelope payload: {e}"),
                        )
                    })?;
                if payload.version != SYNC_PAYLOAD_VERSION {
                    return Err(Error::validation(
                        "vault_sync_version",
                        format!(
                            "unsupported vault sync payload version {}; update cozy",
                            payload.version
                        ),
                    ));
                }
                let am_bytes = STANDARD.decode(&payload.automerge_b64).map_err(|e| {
                    Error::validation(
                        "vault_envelope_invalid",
                        format!("invalid Automerge base64 in sync envelope: {e}"),
                    )
                })?;
                if !am_bytes.is_empty() {
                    pulled_automerge_chunks.push(am_bytes);
                }
                for (sha, ext) in payload.media_files {
                    pulled_media_files.insert(sha, ext);
                }
                if let Some(assets) = payload.lock_assets {
                    for (k, v) in assets {
                        pulled_assets.insert(k, v);
                    }
                }
                if let Some(files) = payload.lock_files {
                    for (k, v) in files {
                        pulled_files.insert(k, v);
                    }
                }
                if payload.project_code.is_some() {
                    pulled_code = payload.project_code;
                }
                if payload.project_key.is_some() {
                    pulled_key = payload.project_key;
                }
                cursor
                    .applied_envelopes
                    .insert(entry.envelope.envelope_id.clone());
                pulled_deltas += 1;
            }
            if !batch.has_more || batch.entries.is_empty() {
                break;
            }
        }
    }

    // 4. Download and stream-decrypt any missing or corrupt media blobs referenced by pulled envelopes.
    let mut downloaded_blobs = 0u64;
    let mut downloaded_bytes = 0u64;
    for (sha256, ext) in &pulled_media_files {
        if !valid_hex_64(sha256) || !valid_bare_ext(ext) {
            continue;
        }
        let dest = view_dir.join(folder::FILES).join(format!("{sha256}.{ext}"));
        let already_valid = {
            let _read = admit_opt(gate_root).await?;
            folder::valid_cas_file(&dest)
        };
        if already_valid {
            continue;
        }
        let blob_id = keys.opaque_blob_id(sha256);
        let bytes = download_and_decrypt_blob(
            gate_root,
            client,
            machine_name,
            &vault_id,
            &blob_id,
            sha256,
            &dest,
            Arc::clone(&keys),
        )
        .await?;
        downloaded_blobs += 1;
        downloaded_bytes += bytes;
    }

    #[cfg(test)]
    tests::checkpoint(view_dir, tests::Step::Merge).await;
    // 5. Commit pulled Automerge deltas + lock metadata into local `project.db` (bounded local gate).
    if pulled_deltas > 0 {
        let _read = admit_opt(gate_root).await?;
        let db_for_merge = db_path.clone();
        snapshot = tokio::task::spawn_blocking(move || {
            db::apply_synced_merge(
                &db_for_merge,
                &pulled_automerge_chunks,
                &pulled_assets,
                &pulled_files,
                pulled_code.as_deref(),
                pulled_key.as_deref(),
                None,
            )
        })
        .await
        .map_err(|_| Error::internal("vault_sync_join", "vault sync merge task stopped"))??;
    }

    // 6. Ensure the peer holds the current generation's ciphertext-only portable keybag.
    if remote_summary.is_none() || remote_gen < generation {
        client
            .put_vault_keybag(&vault_id, keybag_bytes.to_vec())
            .await
            .map_err(|err| translate_peer_error(machine_name, err))?;
    }

    // 7. Scan local `files/`, dedupe against remote `POST /blobs/held`, and stream-upload missing blobs.
    let local_media = {
        let _read = admit_opt(gate_root).await?;
        let view_for_rescan = view_dir.to_path_buf();
        tokio::task::spawn_blocking(move || scan_local_media(&view_for_rescan))
            .await
            .map_err(|_| Error::internal("vault_sync_join", "vault media scan stopped"))??
    };
    let local_blobs = local_media.len() as u64;

    let mut media_with_ids: Vec<(String, String, String, PathBuf)> =
        Vec::with_capacity(local_media.len());
    for (sha256, ext) in &local_media {
        let blob_id = keys.opaque_blob_id(sha256);
        let path = view_dir.join(folder::FILES).join(format!("{sha256}.{ext}"));
        media_with_ids.push((sha256.clone(), ext.clone(), blob_id, path));
    }

    let mut remote_held = HashSet::new();
    for chunk in media_with_ids.chunks(HELD_BATCH_LIMIT) {
        let ids: Vec<String> = chunk.iter().map(|(_, _, id, _)| id.clone()).collect();
        if ids.is_empty() {
            continue;
        }
        let ans = client
            .vault_blobs_held(&vault_id, &ids)
            .await
            .map_err(|err| translate_peer_error(machine_name, err))?;
        for held_id in ans.held {
            remote_held.insert(held_id);
        }
    }

    let mut uploaded_blobs = 0u64;
    let mut uploaded_bytes = 0u64;
    for (_, _, blob_id, plain_path) in &media_with_ids {
        if remote_held.contains(blob_id) {
            continue;
        }
        let ans = upload_encrypted_blob(
            gate_root,
            client,
            machine_name,
            &vault_id,
            blob_id,
            generation,
            plain_path,
            Arc::clone(&keys),
        )
        .await?;
        if ans.created {
            uploaded_blobs += 1;
            uploaded_bytes += ans.bytes;
        }
    }

    // 8. Push a new encrypted Automerge snapshot or delta envelope if local state advanced.
    let mut pushed_deltas = 0u64;
    let need_push = remote_latest_seq == 0
        || had_local_crdt_changes
        || had_local_media_changes
        || uploaded_blobs > 0;
    if need_push {
        let (kind, am_bytes) = if remote_latest_seq == 0 || cursor.synced_heads.is_empty() {
            (EnvelopeKind::Snapshot, snapshot.doc.doc.save())
        } else if had_local_crdt_changes {
            let base_heads = parse_change_hashes(&cursor.synced_heads);
            if base_heads.is_empty() {
                (EnvelopeKind::Snapshot, snapshot.doc.doc.save())
            } else {
                (
                    EnvelopeKind::Delta,
                    snapshot.doc.doc.save_after(&base_heads),
                )
            }
        } else {
            (EnvelopeKind::Delta, Vec::new())
        };

        let payload = SyncEnvelopePayload {
            version: SYNC_PAYLOAD_VERSION,
            project_code: snapshot.project_code.clone(),
            project_key: snapshot.project_key.clone(),
            automerge_b64: STANDARD.encode(&am_bytes),
            media_files: local_media.clone(),
            lock_assets: Some(snapshot.lock.assets.clone()),
            lock_files: Some(snapshot.lock.files.clone()),
        };
        let payload_bytes = serde_json::to_vec(&payload)
            .map_err(|e| Error::internal("vault_sync_encode", e.to_string()))?;
        let sealed = keys
            .seal_envelope(kind, &payload_bytes)
            .map_err(|e| Error::internal("vault_encrypt_failed", e.to_string()))?;
        let wire_env = sealed_to_wire(sealed);
        let ans = client
            .post_vault_log(&vault_id, &wire_env)
            .await
            .map_err(|err| translate_peer_error(machine_name, err))?;
        cursor.last_synced_seq = cursor.last_synced_seq.max(ans.seq);
        cursor.applied_envelopes.insert(ans.envelope_id);
        if ans.created {
            pushed_deltas += 1;
        }
    }

    // 9. Refresh remote usage and atomically merge this peer's sync cursor into `project.db`.
    let final_list = client
        .list_vaults()
        .await
        .map_err(|err| translate_peer_error(machine_name, err))?;
    let final_summary = final_list.vaults.iter().find(|v| v.vault_id == vault_id);
    let final_remote_seq = final_summary.map_or(cursor.last_synced_seq, |v| v.latest_seq);
    let remote_bytes = final_summary.map_or(0, |v| v.bytes);
    let remote_quota_bytes = final_list.quota_bytes;
    let synced_at_ms = now_ms();

    cursor.synced_heads = snapshot.doc.heads();
    cursor.pushed_media_digest = media_inventory_digest(&local_media);
    cursor.last_sync_at_ms = synced_at_ms;
    cursor.last_remote_bytes = Some(remote_bytes);
    cursor.last_remote_quota_bytes = Some(remote_quota_bytes);

    {
        let _read = admit_opt(gate_root).await?;
        let db_for_meta = db_path;
        let peer_name = machine_name.to_owned();
        let peer_cursor = cursor;
        tokio::task::spawn_blocking(move || {
            db::update_sync_meta(&db_for_meta, move |existing| {
                let mut store = parse_sync_meta(existing);
                store.last_sync_machine = Some(peer_name.clone());
                store.last_sync_at_ms = Some(synced_at_ms);
                store.peers.insert(peer_name, peer_cursor);
                serde_json::to_string(&store)
                    .map_err(|e| Error::internal("vault_sync_meta", e.to_string()))
            })
        })
        .await
        .map_err(|_| Error::internal("vault_sync_join", "vault sync cursor write stopped"))??;
    }

    Ok(VaultSyncResult {
        project_id,
        vault_id,
        machine: machine_name.to_owned(),
        generation,
        pushed_deltas,
        pulled_deltas,
        uploaded_blobs,
        downloaded_blobs,
        uploaded_bytes,
        downloaded_bytes,
        remote_latest_seq: final_remote_seq,
        local_deltas: snapshot.local_deltas,
        local_blobs,
        remote_bytes,
        remote_quota_bytes,
        synced_at_ms,
    })
}

/// Fetches a vault's portable keybag from `client`, verifies its `vault_id` binding, unlocks
/// `ProjectSecret` locally with `credential`, and derives zero-knowledge [`SyncKeys`].
pub(crate) async fn fetch_and_unlock_keybag(
    client: &Machine,
    machine_name: &str,
    vault_id: &str,
    credential: Credential,
) -> Result<(Keybag, ProjectSecret, SyncKeys), Error> {
    let raw_keybag = client
        .get_vault_keybag(vault_id)
        .await
        .map_err(|err| translate_peer_error(machine_name, err))?;
    let expected_vault_id = vault_id.to_owned();
    tokio::task::spawn_blocking(move || {
        let keybag = Keybag::from_bytes(&raw_keybag)
            .map_err(|e| Error::validation("vault_keybag_invalid", e.to_string()))?;
        let computed = opaque_vault_id(keybag.project_id());
        if computed != expected_vault_id {
            return Err(Error::validation(
                "vault_keybag_mismatch",
                "the peer returned a keybag whose project identity does not match the requested vault_id",
            ));
        }
        let secret = keybag.unlock(credential).map_err(|e| match e {
            project_vault::Error::Unlock | project_vault::Error::Recovery => {
                Error::new(Kind::Credential, "vault_unlock_failed", e.to_string())
            }
            other => Error::unavailable("vault_key", other.to_string()),
        })?;
        let keys = SyncKeys::derive(&secret)
            .map_err(|e| Error::unavailable("vault_key", e.to_string()))?;
        Ok((keybag, secret, keys))
    })
    .await
    .map_err(|_| Error::internal("vault_clone_join", "vault keybag unlock task stopped"))?
}

/// Pulls all encrypted log envelopes and referenced media blobs from `client`, decrypts them
/// strictly on the client using `keys`, and materializes a working local Cozy project in `view_dir`.
pub(crate) async fn materialize_cloned_view(
    logical_root: &FsPath,
    view_dir: &FsPath,
    keys: Arc<SyncKeys>,
    machine_name: &str,
    client: &Machine,
    encrypted: bool,
) -> Result<VaultCloneResult, Error> {
    let vault_id = keys.vault_id();
    let generation = keys.generation();
    let project_id = keys.project_id().to_owned();

    #[cfg(test)]
    tests::checkpoint(logical_root, tests::Step::CloneLog).await;
    let mut after = 0u64;
    let mut deltas_applied = 0u64;
    let mut am_chunks: Vec<Vec<u8>> = Vec::new();
    let mut media_files: BTreeMap<String, String> = BTreeMap::new();
    let mut lock = folder::Lock::default();
    let mut project_code: Option<String> = None;
    let mut project_key: Option<String> = None;
    let mut applied_envelopes: BTreeSet<String> = BTreeSet::new();

    loop {
        let batch = client
            .get_vault_log(&vault_id, after, LOG_PAGE_LIMIT)
            .await
            .map_err(|err| translate_peer_error(machine_name, err))?;
        for entry in &batch.entries {
            after = after.max(entry.seq);
            let sealed = wire_to_sealed(&entry.envelope)?;
            let plaintext = keys.open_envelope(&sealed).map_err(|e| {
                Error::new(
                    Kind::Credential,
                    "vault_decrypt_failed",
                    format!("could not authenticate remote vault envelope: {e}"),
                )
            })?;
            let payload: SyncEnvelopePayload = serde_json::from_slice(&plaintext).map_err(|e| {
                Error::validation(
                    "vault_envelope_invalid",
                    format!("corrupt decrypted sync envelope payload: {e}"),
                )
            })?;
            if payload.version != SYNC_PAYLOAD_VERSION {
                return Err(Error::validation(
                    "vault_sync_version",
                    format!(
                        "unsupported vault sync payload version {}; update cozy",
                        payload.version
                    ),
                ));
            }
            let am_bytes = STANDARD.decode(&payload.automerge_b64).map_err(|e| {
                Error::validation(
                    "vault_envelope_invalid",
                    format!("invalid Automerge base64 in sync envelope: {e}"),
                )
            })?;
            if !am_bytes.is_empty() {
                am_chunks.push(am_bytes);
            }
            for (sha, ext) in payload.media_files {
                media_files.insert(sha, ext);
            }
            if let Some(assets) = payload.lock_assets {
                for (k, v) in assets {
                    lock.assets.insert(k, v);
                }
            }
            if let Some(files) = payload.lock_files {
                for (k, v) in files {
                    if folder::valid_sha256(&k) && folder::valid_ext(&v.ext) {
                        lock.files.insert(k, folder::File { row: true, ..v });
                    }
                }
            }
            if payload.project_code.is_some() {
                project_code = payload.project_code;
            }
            if payload.project_key.is_some() {
                project_key = payload.project_key;
            }
            applied_envelopes.insert(entry.envelope.envelope_id.clone());
            deltas_applied += 1;
        }
        if !batch.has_more || batch.entries.is_empty() {
            break;
        }
    }

    if deltas_applied == 0 {
        return Err(Error::new(
            Kind::NotFound,
            "vault_empty",
            format!("vault {vault_id} on {machine_name} has no synced project log entries yet"),
        ));
    }

    // Download and stream-decrypt every referenced media blob directly into `view_dir/files/`.
    let mut blobs_downloaded = 0u64;
    let mut bytes_downloaded = 0u64;
    for (sha256, ext) in &media_files {
        if !valid_hex_64(sha256) || !valid_bare_ext(ext) {
            continue;
        }
        let dest = view_dir.join(folder::FILES).join(format!("{sha256}.{ext}"));
        let blob_id = keys.opaque_blob_id(sha256);
        let plain_bytes = download_and_decrypt_blob(
            None,
            client,
            machine_name,
            &vault_id,
            &blob_id,
            sha256,
            &dest,
            Arc::clone(&keys),
        )
        .await?;
        blobs_downloaded += 1;
        bytes_downloaded += plain_bytes;
    }

    let remote_list = client.list_vaults().await.ok();
    let remote_summary = remote_list
        .as_ref()
        .and_then(|l| l.vaults.iter().find(|v| v.vault_id == vault_id));
    let remote_bytes = remote_summary.map(|v| v.bytes);
    let remote_quota_bytes = remote_list.as_ref().map(|l| l.quota_bytes);

    let db_path = view_dir.join(db::DB);
    let machine_owned = machine_name.to_owned();
    let media_digest = media_inventory_digest(&media_files);
    let code_for_db = project_code.clone();
    let key_for_db = project_key.clone();
    tokio::task::spawn_blocking(move || -> Result<(), Error> {
        let mut am = AutoCommit::new();
        for chunk in &am_chunks {
            am.load_incremental(chunk)
                .map_err(|e| Error::validation("project_crdt", e.to_string()))?;
        }
        let doc = crdt::Document::from_automerge(am, &db_path)?;
        let heads = doc.heads();
        let synced_at_ms = now_ms();
        let mut peers = BTreeMap::new();
        peers.insert(
            machine_owned.clone(),
            PeerSyncCursor {
                last_synced_seq: after,
                synced_heads: heads,
                applied_envelopes,
                pushed_media_digest: media_digest,
                last_sync_at_ms: synced_at_ms,
                last_remote_bytes: remote_bytes,
                last_remote_quota_bytes: remote_quota_bytes,
            },
        );
        let meta = SyncMetaStore {
            last_sync_machine: Some(machine_owned),
            last_sync_at_ms: Some(synced_at_ms),
            peers,
        };
        let meta_json = serde_json::to_string(&meta)
            .map_err(|e| Error::internal("vault_sync_meta", e.to_string()))?;
        db::create_from_synced(
            &db_path,
            doc,
            &lock,
            code_for_db.as_deref(),
            key_for_db.as_deref(),
            &meta_json,
        )
    })
    .await
    .map_err(|_| Error::internal("vault_clone_join", "vault clone database task stopped"))??;

    Ok(VaultCloneResult {
        project_id,
        code: project_code.unwrap_or_default(),
        key: project_key.unwrap_or_default(),
        vault_id,
        machine: machine_name.to_owned(),
        path: logical_root.to_path_buf(),
        encrypted,
        generation,
        deltas_applied,
        blobs_downloaded,
        bytes_downloaded,
    })
}

/// Stream-encrypts `plain_path` with `SyncKeys::seal_blob_stream` (64 KiB AEAD frames) into a
/// temporary ciphertext file under bounded local admission, releases the local gate, and streams
/// the resulting ciphertext to `PUT /v1/vaults/{vault_id}/blobs/{blob_id}`.
#[allow(clippy::too_many_arguments)]
async fn upload_encrypted_blob(
    gate_root: Option<&FsPath>,
    client: &Machine,
    machine_name: &str,
    vault_id: &str,
    blob_id: &str,
    generation: u64,
    plain_path: &FsPath,
    keys: Arc<SyncKeys>,
) -> Result<v1::VaultBlobPutAnswer, Error> {
    let (tmp_ct, enc_len) = {
        let _read = admit_opt(gate_root).await?;
        let src_path = plain_path.to_path_buf();
        let blob_id_owned = blob_id.to_owned();
        tokio::task::spawn_blocking(move || -> Result<(tempfile::NamedTempFile, u64), Error> {
            let mut tmp = tempfile::NamedTempFile::new()
                .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
            let src = folder::open_regular(&src_path)
                .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
            {
                let mut writer = BufWriter::new(tmp.as_file_mut());
                keys.seal_blob_stream(&blob_id_owned, BufReader::new(src), &mut writer)
                    .map_err(|e| Error::internal("vault_encrypt_failed", e.to_string()))?;
                writer
                    .flush()
                    .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
            }
            let len = tmp
                .as_file()
                .metadata()
                .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?
                .len();
            Ok((tmp, len))
        })
        .await
        .map_err(|_| Error::internal("vault_sync_join", "vault blob encrypt task stopped"))??
    };

    let file = tokio::fs::File::open(tmp_ct.path())
        .await
        .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
    let body = reqwest::Body::wrap_stream(ReaderStream::new(file));
    let answer = client
        .put_vault_blob(vault_id, blob_id, generation, enc_len, body)
        .await
        .map_err(|err| translate_peer_error(machine_name, err))?;
    drop(tmp_ct);
    Ok(answer)
}

struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
}

impl<W: io::Write> io::Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Streams encrypted blob bytes from `GET /v1/vaults/{vault_id}/blobs/{blob_id}` (with no local
/// vault gate held), then acquires bounded local admission to authenticate and stream-decrypt
/// every 64 KiB AEAD chunk via `SyncKeys::open_blob_stream`, verify plaintext SHA-256 against
/// `expected_sha256`, and atomically persist to `dest_path`.
#[allow(clippy::too_many_arguments)]
async fn download_and_decrypt_blob(
    gate_root: Option<&FsPath>,
    client: &Machine,
    machine_name: &str,
    vault_id: &str,
    blob_id: &str,
    expected_sha256: &str,
    dest_path: &FsPath,
    keys: Arc<SyncKeys>,
) -> Result<u64, Error> {
    let mut stream = client
        .get_vault_blob(vault_id, blob_id)
        .await
        .map_err(|err| translate_peer_error(machine_name, err))?;

    let tmp_ct = tempfile::NamedTempFile::new()
        .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
    {
        let std_file = tmp_ct
            .reopen()
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        let mut async_file = tokio::fs::File::from_std(std_file);
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|err| translate_peer_error(machine_name, err))?;
            async_file
                .write_all(&chunk)
                .await
                .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        }
        async_file
            .flush()
            .await
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
    }

    let _read = admit_opt(gate_root).await?;
    let dest = dest_path.to_path_buf();
    let blob_id_owned = blob_id.to_owned();
    let expected = expected_sha256.to_owned();
    let plain_len = tokio::task::spawn_blocking(move || -> Result<u64, Error> {
        let parent = dest
            .parent()
            .ok_or_else(|| Error::internal("vault_sync_io", "blob path has no parent directory"))?;
        fs::create_dir_all(parent)
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        let ct_file = File::open(tmp_ct.path())
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        let mut tmp_plain = tempfile::NamedTempFile::new_in(parent)
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        let (plain_len, actual_sha256) = {
            let mut hw = HashingWriter {
                inner: BufWriter::new(tmp_plain.as_file_mut()),
                hasher: Sha256::new(),
            };
            let plain_len = keys
                .open_blob_stream(&blob_id_owned, BufReader::new(ct_file), &mut hw)
                .map_err(|e| {
                    Error::new(
                        Kind::Credential,
                        "vault_decrypt_failed",
                        format!("could not authenticate remote media blob: {e}"),
                    )
                })?;
            hw.flush()
                .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
            (plain_len, hex::encode(hw.hasher.finalize()))
        };
        if actual_sha256 != expected {
            return Err(Error::validation(
                "vault_blob_digest_mismatch",
                format!(
                    "decrypted media blob digest mismatch (expected {expected}, got {actual_sha256})"
                ),
            ));
        }
        tmp_plain
            .as_file()
            .sync_all()
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        tmp_plain
            .persist(&dest)
            .map_err(|e| Error::unavailable("vault_sync_io", e.error.to_string()))?;
        drop(tmp_ct);
        Ok(plain_len)
    })
    .await
    .map_err(|_| Error::internal("vault_sync_join", "vault blob decrypt task stopped"))??;

    Ok(plain_len)
}

/// Scans `view_dir/files/` for valid regular content-addressed media files `<64-hex-sha256>.<ext>`.
/// Never follows symlinks and skips corrupt 0-byte non-empty-hash files.
fn scan_local_media(view_dir: &FsPath) -> Result<BTreeMap<String, String>, Error> {
    let files_dir = view_dir.join(folder::FILES);
    let mut found = BTreeMap::new();
    let entries = match fs::read_dir(&files_dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(found),
        Err(err) => return Err(Error::unavailable("vault_sync_io", err.to_string())),
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        let path = entry.path();
        if !folder::valid_cas_file(&path) {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if file_name.starts_with('.') {
            continue;
        }
        let Some((stem, ext)) = file_name.split_once('.') else {
            continue;
        };
        let ext = ext.to_ascii_lowercase();
        if valid_hex_64(stem) && valid_bare_ext(&ext) {
            found.insert(stem.to_owned(), ext);
        }
    }
    Ok(found)
}

fn media_inventory_digest(media: &BTreeMap<String, String>) -> String {
    let mut hash = Sha256::new();
    for (sha, ext) in media {
        hash.update(sha.as_bytes());
        hash.update(b".");
        hash.update(ext.as_bytes());
        hash.update(b"\n");
    }
    hex::encode(hash.finalize())
}

fn parse_sync_meta(raw: Option<&str>) -> SyncMetaStore {
    raw.and_then(|text| serde_json::from_str(text).ok())
        .unwrap_or_default()
}

fn parse_change_hashes(heads: &[String]) -> Vec<ChangeHash> {
    heads
        .iter()
        .filter_map(|head| head.parse::<ChangeHash>().ok())
        .collect()
}

fn sealed_to_wire(sealed: SealedEnvelope) -> v1::VaultLogEnvelope {
    v1::VaultLogEnvelope {
        envelope_id: sealed.envelope_id,
        generation: sealed.generation,
        kind: sealed.kind.as_str().to_owned(),
        nonce: sealed.nonce,
        ciphertext: sealed.ciphertext,
    }
}

fn wire_to_sealed(wire: &v1::VaultLogEnvelope) -> Result<SealedEnvelope, Error> {
    let kind = match wire.kind.as_str() {
        "delta" => EnvelopeKind::Delta,
        "snapshot" => EnvelopeKind::Snapshot,
        other => {
            return Err(Error::validation(
                "vault_envelope_invalid",
                format!("unsupported vault log envelope kind {other:?}"),
            ));
        }
    };
    Ok(SealedEnvelope {
        envelope_id: wire.envelope_id.clone(),
        generation: wire.generation,
        kind,
        nonce: wire.nonce.clone(),
        ciphertext: wire.ciphertext.clone(),
    })
}

fn credential_from_clone(ask: &mut ScrubCloneRequest) -> Result<Credential, Error> {
    match (ask.passphrase.take(), ask.recovery_secret.take()) {
        (Some(p), None) if !p.is_empty() => Ok(Credential::Passphrase(SecretString::from(p))),
        (None, Some(r)) if !r.is_empty() => Ok(Credential::Recovery(SecretString::from(r))),
        (Some(p), Some(r)) => {
            drop(SecretString::from(p));
            drop(SecretString::from(r));
            Err(Error::validation(
                "vault_credential",
                "provide either a passphrase or a recovery secret, not both",
            ))
        }
        (p, r) => {
            drop(p.map(SecretString::from));
            drop(r.map(SecretString::from));
            Err(Error::validation(
                "vault_credential",
                "a passphrase or recovery secret is required to clone an encrypted vault",
            ))
        }
    }
}

fn ensure_empty_dest(dest: &FsPath) -> Result<(), Error> {
    if dest.join(db::DB).exists() || dest.join(KEYBAG_FILE).exists() {
        return Err(Error::new(
            Kind::Conflict,
            "project_exists",
            format!("{} already contains a Cozy project.", dest.display()),
        ));
    }
    match fs::read_dir(dest) {
        Ok(mut entries) => {
            if entries.next().is_some() {
                return Err(api::calcifer::project::folder_not_empty(dest));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(Error::unavailable(
            "project_io",
            format!("Could not read {}: {err}", dest.display()),
        )),
    }
}

fn valid_hex_64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn valid_bare_ext(ext: &str) -> bool {
    !ext.is_empty() && ext.len() <= 16 && ext.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn translate_peer_error(machine: &str, err: machine_client::Error) -> Error {
    match err {
        machine_client::Error::Refused { status: 403, error }
            if error.code == "vault_tier_required" =>
        {
            Error::new(
                Kind::Forbidden,
                "vault_tier_required",
                format!(
                    "{machine} refused vault sync: this machine is not paired as a vault_peer."
                ),
            )
            .remedy("Re-pair this machine with `--vault-sync` to allow encrypted vault sync.")
            .next("cozy machine share --vault-sync")
        }
        machine_client::Error::Refused { status: 404, error }
            if error.code == "vault_sync_disabled" =>
        {
            Error::new(
                Kind::Conflict,
                "vault_sync_disabled",
                format!("{machine} has vault sync disabled."),
            )
            .remedy(
                "Enable `vault_enabled = true` under `[machine]` on a trusted personal peer (rentals never allow vault sync).",
            )
        }
        machine_client::Error::Refused { error, .. } => *error,
        other => Error::unavailable("machine_unreachable", format!("{machine}: {other}")),
    }
}
