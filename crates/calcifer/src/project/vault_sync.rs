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
    calcifer::{
        OperationKind,
        project::{
            VaultCloneRequest, VaultCloneResult, VaultCopyKey, VaultCopyKeys, VaultPeerSyncState, VaultSyncRequest,
            VaultSyncResult, VaultSyncStatus,
        },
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
    CreatedKeybag, Credential, KEYBAG_FILE, Keybag, KeybagSlots, ProjectSecret, SecretString,
    sync::{EnvelopeKind, SealedEnvelope, SyncKeys, opaque_vault_id},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use tokio::io::AsyncWriteExt as _;
use tokio_util::io::ReaderStream;

use super::{crdt, db, folder, history, now_ms, vault};
use crate::{
    api::{Api, Refusal, parse},
    machine_client::{self, Machine},
};

#[cfg(test)]
#[path = "vault_sync_tests.rs"]
mod tests;

const SYNC_PAYLOAD_VERSION: u32 = 2;
const HELD_BATCH_LIMIT: usize = 10_000;
const LOG_PAGE_LIMIT: u32 = 256;
/// Fallback ceiling when an older envelope omits authenticated file lengths (4 GiB).
const MAX_UNBOUNDED_BLOB_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Exact canonical `CZVB1` ciphertext byte length for a plaintext file of `plain_len` bytes.
fn sealed_blob_len(plain_len: u64) -> u64 {
    let chunk = project_vault::blob::BLOB_CHUNK_BYTES as u64;
    let frames = if plain_len == 0 { 1 } else { plain_len.div_ceil(chunk) };
    project_vault::blob::HEADER_BYTES
        .saturating_add(plain_len)
        .saturating_add(frames.saturating_mul(project_vault::blob::FRAME_OVERHEAD_BYTES))
}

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
    /// For each passphrase or recovery slot this project made ([`KeybagSlots`]), the ones it came after: those it replaced, and
    /// those a copy was known to hold when it did. A slot doesn't say when it was made, so a sync overwrites only what the
    /// project's own came after. A change that was recorded and never saved is no slot of the project's, so it overwrites nothing.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    came_after: CameAfter,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct PeerSyncCursor {
    #[serde(default)]
    generation: u64,
    #[serde(default)]
    last_synced_seq: u64,
    /// The entry at `last_synced_seq`: the peer's count alone doesn't say that its log is still the one that was synced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_envelope: Option<String>,
    #[serde(default)]
    synced_heads: Vec<String>,
    #[serde(default)]
    // Only our own acknowledged appends beyond a gap need separate tracking.
    applied_envelopes: BTreeSet<String>,
    #[serde(default)]
    pushed_media_digest: String,
    #[serde(default)]
    last_sync_at_ms: i64,
    #[serde(default)]
    last_remote_bytes: Option<u64>,
    #[serde(default)]
    last_remote_quota_bytes: Option<u64>,
    /// What the copy's keybag held then. None: not looked at yet, or for another key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    keybag: Option<KeybagSlots>,
}

impl PeerSyncCursor {
    pub(super) fn heads_changed(&self, doc: &crdt::Document) -> bool {
        let local: BTreeSet<_> = doc.heads().into_iter().collect();
        local != self.synced_heads.iter().cloned().collect()
    }
}

fn slots(keybag: &Keybag) -> Result<KeybagSlots, Error> {
    keybag.slots().map_err(|e| Error::unavailable("vault_key", e.to_string()))
}

/// Records what the project in `view_dir` is about to replace in its keybag `old`, before it saves `new`. A decrypted project has none,
/// and may still have copies from before. Answers the machines whose copies that leaves out of date.
pub(super) fn keybag_replaced(view_dir: &FsPath, old: Option<&Keybag>, new: &Keybag) -> Result<Vec<String>, Error> {
    let (old, new) = (old.map(slots).transpose()?, slots(new)?);
    let mut copies = vec![];
    db::update_sync_meta(&view_dir.join(db::DB), |existing| {
        let mut store = parse_sync_meta(existing);
        let slot: [fn(&KeybagSlots) -> &String; 2] = [|slots| &slots.passphrase, |slots| &slots.recovery];
        for of in slot {
            let old = old.as_ref().map(of);
            if old == Some(of(&new)) {
                continue;
            }
            let mut before = old.and_then(|old| store.came_after.get(old)).cloned().unwrap_or_default();
            before.extend(old.cloned());
            before.extend(store.peers.values().filter_map(|cursor| cursor.keybag.as_ref()).map(|held| of(held).clone()));
            store.came_after.insert(of(&new).clone(), before);
        }
        // `old`'s stay: it is still the project's if `new` is never saved.
        store.came_after.retain(|kept, _| slot.iter().any(|of| kept == of(&new) || old.as_ref().is_some_and(|old| kept == of(old))));
        copies = store.peers.keys().cloned().collect();
        serde_json::to_string(&store).map_err(|e| Error::internal("vault_sync_meta", e.to_string()))
    })?;
    Ok(copies)
}

/// New keys for the project in `view_dir`, recorded there as coming after `old`'s, and the machines whose copies that leaves out of date.
pub(super) fn new_generation(view_dir: &FsPath, old: &Keybag, passphrase: SecretString) -> Result<(CreatedKeybag, Vec<String>), Error> {
    recorded(view_dir, Some(old), old.new_generation(passphrase))
}

/// As [`new_generation`], for a project that isn't encrypted and may have been before. It keeps its `code`, opened after that or not.
pub(super) fn first_generation(view_dir: &FsPath, project_id: &str, code: &str, generation: u64, passphrase: SecretString) -> Result<(CreatedKeybag, Vec<String>), Error> {
    let created = Keybag::create_generation(project_id, generation, passphrase)
        .and_then(|mut created| created.keybag.set_code(code).map(|()| created));
    recorded(view_dir, None, created)
}

fn recorded(view_dir: &FsPath, old: Option<&Keybag>, created: project_vault::Result<CreatedKeybag>) -> Result<(CreatedKeybag, Vec<String>), Error> {
    let created = created.map_err(|e| Error::unavailable("vault_key", e.to_string()))?;
    let copies = keybag_replaced(view_dir, old, &created.keybag)?;
    Ok((created, copies))
}

type CameAfter = BTreeMap<String, BTreeSet<String>>;

/// How the slots a copy holds stand to the project's. `held` is none for a keybag this build can't read, or for another
/// key: it may be all that opens the copy's content.
fn copy_keys(ours: &KeybagSlots, held: Option<&KeybagSlots>, came_after: &CameAfter) -> VaultCopyKeys {
    let slot = |ours: &String, held: Option<&String>| match held {
        Some(held) if held == ours => VaultCopyKey::Current,
        Some(held) if came_after.get(ours).is_some_and(|before| before.contains(held)) => VaultCopyKey::Outdated,
        _ => VaultCopyKey::Different,
    };
    VaultCopyKeys {
        passphrase: slot(&ours.passphrase, held.map(|held| &held.passphrase)),
        recovery: slot(&ours.recovery, held.map(|held| &held.recovery)),
    }
}

fn too_old(machine_name: &str) -> Error {
    Error::conflict(
        "vault_keybag_unsupported",
        format!("The Cozy on {machine_name} is too old to sync with: it can't tell whether another computer is changing this project's keys."),
    ).remedy(format!("Update Cozy on {machine_name}, then sync again."))
}

fn other_key(machine_name: &str) -> Error {
    Error::conflict(
        "vault_copy_other_key",
        format!("The copy of this project on {machine_name} is from another computer, which encrypted the project with a key of its own. Nothing was sent. That computer's project and its copy stay as they are."),
    ).remedy("To keep a copy of this project too, sync it to another machine. With only this one, make it a project of its own first: decrypt it, open a copy of its folder in Cozy and encrypt that. To go on with the other computer's, clone it with that computer's passphrase.")
}

const CURRENT: VaultCopyKeys = VaultCopyKeys { passphrase: VaultCopyKey::Current, recovery: VaultCopyKey::Current };

/// Gives the copy this project's keybag when it holds none, and otherwise only the slots that came after the copy's: the other
/// stays as the copy has it. The project's key is the same in both, so none of its content is sent again. Another computer's sync
/// may change the copy's meanwhile: what it left is read and merged anew. Answers what the copy opens with then, and its slots.
/// Where the copy is of the project under another key, or the machine can't compare, nothing more may be sent.
async fn publish_keybag(
    view_dir: &FsPath,
    client: &Machine,
    machine_name: &str,
    vault_id: &str,
    raw: &[u8],
    came_after: &CameAfter,
) -> Result<(VaultCopyKeys, Option<KeybagSlots>), Error> {
    let unreadable = |e: project_vault::Error| Error::unavailable("vault_key", e.to_string());
    let ours = Keybag::from_bytes(raw).map_err(unreadable)?;
    let mut refused: Option<(_, Error)> = None;
    loop {
        let mut keys = CURRENT;
        let (publish, replaces) = match client.get_vault_keybag(vault_id).await {
            Ok((_, None)) => return Err(too_old(machine_name)),
            Ok((held, tag)) => {
                let held = Keybag::from_bytes(&held).ok();
                if held.as_ref().is_some_and(|held| held.info().key_id != ours.info().key_id) {
                    return Err(other_key(machine_name));
                }
                let theirs = held.as_ref().map(slots).transpose()?;
                keys = copy_keys(&slots(&ours)?, theirs.as_ref(), came_after);
                let replaces = |key: &mut VaultCopyKey| {
                    let outdated = *key == VaultCopyKey::Outdated;
                    if outdated {
                        *key = VaultCopyKey::Current;
                    }
                    outdated
                };
                let (passphrase, recovery) = (replaces(&mut keys.passphrase), replaces(&mut keys.recovery));
                match held {
                    Some(held) if passphrase || recovery => (ours.clone().with_slots_of(&held, !passphrase, !recovery).map_err(unreadable)?, tag),
                    _ => return Ok((keys, theirs)),
                }
            }
            Err(machine_client::Error::Refused { status: 404, error }) if error.code == "vault_keybag_not_found" => (ours.clone(), None),
            Err(err) => return Err(translate_peer_error(machine_name, err)),
        };
        // Refused, though nobody replaced what it names.
        if let Some((_, why)) = refused.take_if(|(named, _)| *named == replaces) {
            return Err(why);
        }
        #[cfg(test)]
        tests::checkpoint(view_dir, tests::Step::Held).await;
        match client.put_vault_keybag(vault_id, publish.to_bytes().map_err(unreadable)?, replaces.as_ref()).await {
            Ok(Some(_)) => return Ok((keys, Some(slots(&publish)?))),
            Ok(None) => return Err(too_old(machine_name)),
            Err(machine_client::Error::Refused { error, .. }) if error.code == "vault_keybag_changed" => {
                crate::private_io::diagnose(view_dir, || format!("another computer changed the keys of the copy on {machine_name} during this sync"));
                refused = Some((replaces, *error));
            }
            Err(err) => return Err(translate_peer_error(machine_name, err)),
        }
    }
}

/// Within one generation, only a contiguous log may advance the cursor. After
/// rotation its first entry is a complete snapshot at a globally monotonic seq.
fn check_sequence(after: u64, entry: &v1::VaultLogEntry, generation: u64) -> Result<(), Error> {
    if entry.envelope.generation != generation {
        return Err(Error::conflict(
            "vault_generation_mismatch",
            "The backup changed generation. Reopen it with the current keys.",
        ));
    }
    let first_snapshot =
        after == 0 && generation > 1 && entry.envelope.kind == "snapshot" && entry.seq > 0;
    if !first_snapshot && after.checked_add(1) != Some(entry.seq) {
        return Err(Error::conflict(
            "vault_log_gap",
            "The peer returned a non-contiguous log. Retry sync before making further changes.",
        ));
    }
    Ok(())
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
    /// Authenticated plaintext lengths for media files (`bare_64_hex_sha256` -> byte length).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    media_lengths: BTreeMap<String, u64>,
    /// Legacy v1 asset version metadata (v2 emits `None`; canonical assets live in Automerge `ROOT["assets"]`).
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
    // That a project is, and neither which nor how far, as when one is encrypted (`vault_operation`).
    let _listed = api.calcifer.listed(&row.name, None, OperationKind::Sync, "", 0);
    let keys = Arc::new(ctx.keys);
    let result = sync_project_dir_with_gate(
        Project::Vault { root: &root, api: &api, id: &ctx.project_id },
        &ctx.view,
        keys,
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
    let ours = slots(&keybag).map_err(Refusal)?;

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
            keys: None,
        };
        let mut held = cached.keybag.map(|held| (cached.generation, Some(held)));
        match api.machines.vault_peer(&peer_name).await {
            Ok((row, client)) => {
                state.machine = row.name.clone();
                match client.list_vaults().await {
                    Ok(list) => {
                        let summary = list.vaults.iter().find(|v| v.vault_id == vault_id);
                        state.remote_latest_seq = Some(summary.map_or(0, |v| v.latest_seq));
                        state.remote_bytes = Some(summary.map_or(0, |v| v.bytes));
                        state.remote_quota_bytes = Some(list.quota_bytes);
                        match summary {
                            Some(summary) => {
                                if let Ok((raw, _)) = client.get_vault_keybag(&vault_id).await {
                                    let held_slots = Keybag::from_bytes(&raw).ok()
                                        .filter(|held| summary.generation < generation || held.info().key_id == keybag.info().key_id)
                                        .and_then(|held| held.slots().ok());
                                    held = Some((summary.generation, held_slots));
                                }
                            }
                            None => held = None,
                        }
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
        state.keys = held.map(|(held_generation, held)| match held {
            // The next sync gives a copy of an earlier generation this one's keybag whole, unless it holds what another computer set.
            None if held_generation < generation => VaultCopyKeys { passphrase: VaultCopyKey::Outdated, recovery: VaultCopyKey::Outdated },
            held => copy_keys(&ours, held.as_ref().filter(|_| held_generation <= generation), &meta.came_after),
        });
        // Locked, the project can't say what its own came after.
        state.keys = state.keys.filter(|keys| {
            local.view.is_some() || ![keys.passphrase, keys.recovery].contains(&VaultCopyKey::Different)
        });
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
    vault::stay_in_ram();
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
        let api_for_preflight = Arc::clone(&api);
        Some(
            tokio::task::spawn_blocking(move || vault::preflight_creation(&api_for_preflight))
                .await
                .map_err(|_| {
                    Refusal(Error::internal(
                        "vault_clone_join",
                        "vault preflight task stopped",
                    ))
                })?
                .map_err(Refusal)?,
        )
    };

    let (row, client) = api.machines.vault_peer(&machine).await.map_err(Refusal)?;
    // That a project is, and neither which nor how far, as when one is encrypted (`vault_operation`).
    let _listed = api.calcifer.listed(&row.name, None, OperationKind::Sync, "", 0);
    let (keybag, secret, keys) = fetch_and_unlock_keybag(&client, &row.name, &vault_id, credential)
        .await
        .map_err(Refusal)?;
    let keys = Arc::new(keys);

    // A clone owns only its private sibling until publication. In particular, no error
    // handler may unlink anything under a user-supplied path shared with another request.
    let (dest_dir, stage) = stage_clone(&raw_dest).map_err(Refusal)?;
    let mut result = if let Some(engine) = engine {
        let stage_path = stage.path().to_path_buf();
        let owner = Arc::clone(&api);
        let (mounted, keybag, secret) = tokio::task::spawn_blocking(move || {
            let mounted = vault::stage_cloned_mount(&owner, &stage_path, &keybag, &secret, &engine)?;
            Ok::<_, Error>((mounted, keybag, secret))
        })
        .await
        .map_err(|_| {
            Refusal(Error::internal(
                "vault_clone_join",
                "vault clone mount task stopped",
            ))
        })?
        .map_err(Refusal)?;
        let result =
            materialize_cloned_view(&dest_dir, mounted.view(), keys, &row.name, &client, true)
                .await;
        tokio::task::spawn_blocking(move || mounted.close())
            .await
            .map_err(|_| {
                Refusal(Error::internal(
                    "vault_clone_join",
                    "vault clone unmount task stopped",
                ))
            })?
            .map_err(Refusal)?;
        let result = result.map_err(Refusal)?;
        publish_clone(&api, stage, &dest_dir).map_err(Refusal)?;
        // No runtime paths or mount registrations point at the stage after the rename.
        let api_for_open = Arc::clone(&api);
        let dest_for_open = dest_dir.clone();
        tokio::task::spawn_blocking(move || {
            vault::open_cloned_mount(&api_for_open, &dest_for_open, keybag, secret)
        })
        .await
        .map_err(|_| {
            Refusal(Error::internal(
                "vault_clone_join",
                "vault clone open task stopped",
            ))
        })?
        .map_err(Refusal)?;
        result
    } else {
        let result =
            materialize_cloned_view(&dest_dir, stage.path(), keys, &row.name, &client, false)
                .await
                .map_err(Refusal)?;
        publish_clone(&api, stage, &dest_dir).map_err(Refusal)?;
        result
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

fn stage_clone(raw: &FsPath) -> Result<(PathBuf, tempfile::TempDir), Error> {
    let (Some(raw_parent), Some(name)) = (raw.parent(), raw.file_name()) else {
        return Err(Error::validation(
            "project_path",
            "Choose a project directory.",
        ));
    };
    let parent = if raw_parent.as_os_str().is_empty() {
        FsPath::new(".")
    } else {
        raw_parent
    };
    let abs_parent = std::path::absolute(parent).map_err(clone_io)?;
    let abs_dest = abs_parent.join(name);
    // Run guards before creating any missing parent directories so a refused target
    // (e.g. under an encrypted project or a `.cozy-*` folder) leaves no stray directories.
    super::refuse_own_folder(&abs_dest)?;
    super::refuse_encrypted_parent(&abs_dest)?;
    if let Some(existing) = abs_parent.ancestors().find(|dir| dir.exists()) {
        let canonical_existing = platform::durable::canonical(existing).map_err(clone_io)?;
        super::refuse_encrypted_parent(&canonical_existing)?;
    }
    ensure_empty_dest(&abs_dest)?;
    fs::create_dir_all(&abs_parent).map_err(clone_io)?;
    let parent = platform::durable::canonical(&abs_parent).map_err(clone_io)?;
    let dest = parent.join(name);
    super::refuse_own_folder(&dest)?;
    super::refuse_encrypted_parent(&dest)?;
    ensure_empty_dest(&dest)?;
    let stage = tempfile::Builder::new()
        .prefix(".cozy-clone-")
        .tempdir_in(parent)
        .map_err(clone_io)?;
    platform::durable::make_private_dir(stage.path()).map_err(clone_io)?;
    Ok((dest, stage))
}

fn clone_io(err: impl std::fmt::Display) -> Error {
    Error::unavailable("project_io", err.to_string())
}

fn publish_clone(api: &Api, stage: tempfile::TempDir, dest: &FsPath) -> Result<(), Error> {
    let _making = api.projects.making.lock().expect("making lock");
    super::refuse_own_folder(dest)?;
    super::refuse_encrypted_parent(dest)?;
    ensure_empty_dest(dest)?;
    platform::durable::sync_dir(stage.path()).map_err(clone_io)?;
    // POSIX directory rename atomically refuses a nonempty target. Windows refuses
    // even empty directories, so remove just the empty directory there.
    #[cfg(windows)]
    if dest.exists() {
        fs::remove_dir(dest).map_err(clone_io)?;
    }
    if let Err(err) = fs::rename(stage.path(), dest) {
        ensure_empty_dest(dest)?;
        return Err(clone_io(err));
    }
    let _ = stage.keep();
    platform::durable::sync_dir(dest.parent().expect("clone parent")).map_err(clone_io)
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
    sync_project_dir_with_gate(Project::Plain(keybag_bytes, None), view_dir, keys, machine_name, client).await
}

/// Changes what the project remembers of its copy on `machine_name`.
async fn remember(gate_root: Option<&FsPath>, view_dir: &FsPath, machine_name: &str, change: impl FnOnce(&mut PeerSyncCursor)) -> Result<(), Error> {
    let _read = admit_opt(gate_root).await?;
    db::update_sync_meta(&view_dir.join(db::DB), |existing| {
        let mut store = parse_sync_meta(existing);
        if let Some(cursor) = store.peers.get_mut(machine_name) {
            change(cursor);
        }
        serde_json::to_string(&store).map_err(|e| Error::internal("vault_sync_meta", e.to_string()))
    })
}

/// The tag of the copy's keybag, for a rotation to name. It replaces only a passphrase and recovery secret this project's own came
/// after, as [`publish_keybag`] does: any other stays, and is remembered, so that one set here from then on replaces it.
async fn replaced_keybag(
    gate_root: Option<&FsPath>,
    view_dir: &FsPath,
    client: &Machine,
    machine_name: &str,
    vault_id: &str,
    raw: &[u8],
    meta: &SyncMetaStore,
) -> Result<String, Error> {
    let ours = slots(&Keybag::from_bytes(raw).map_err(|e| Error::unavailable("vault_key", e.to_string()))?)?;
    let (held, tag) = client.get_vault_keybag(vault_id).await.map_err(|err| translate_peer_error(machine_name, err))?;
    let tag = tag.as_ref().and_then(|tag| tag.to_str().ok()).ok_or_else(|| too_old(machine_name))?.to_owned();
    let held = Keybag::from_bytes(&held).and_then(|keybag| keybag.slots()).map_err(|_| {
        Error::conflict("vault_keybag_unknown", format!("The keys of the copy on {machine_name} were made by a newer Cozy, and this one can't read them. Nothing was sent, and the copy still opens as it did."))
            .remedy("Update Cozy on this computer, then sync again.")
    })?;
    let keys = copy_keys(&ours, Some(&held), &meta.came_after);
    let (named, set) = match (keys.passphrase == VaultCopyKey::Different, keys.recovery == VaultCopyKey::Different) {
        (false, false) => return Ok(tag),
        _ if !meta.peers.contains_key(machine_name) => return Err(other_key(machine_name)),
        (true, false) => ("passphrase", "a new passphrase here (cozy vault passphrase)"),
        (false, true) => ("recovery secret", "a new recovery secret here (cozy vault recovery)"),
        (true, true) => ("passphrase and recovery secret", "a new passphrase and a new recovery secret here (cozy vault passphrase, cozy vault recovery)"),
    };
    remember(gate_root, view_dir, machine_name, |cursor| cursor.keybag = Some(held)).await?;
    Err(Error::conflict("vault_copy_keys", format!("The copy on {machine_name} has a different {named}, and Cozy can't tell whether it's newer. Nothing was sent, and the copy still opens as it did."))
        .remedy(format!("To replace it, set {set}, then sync again.")))
}

/// What a sync reads its project's keybag from.
#[derive(Clone, Copy)]
enum Project<'a> {
    /// The unlocked vault at this root, admitted for each local step.
    Vault { root: &'a FsPath, api: &'a Api, id: &'a str },
    /// A readable directory, with its keybag's bytes, and the project if it's open.
    #[cfg(test)]
    Plain(&'a [u8], Option<&'a Arc<super::Project>>),
}

impl Project<'_> {
    /// It, where Cozy has it open: its walk goes on by what a merge makes of it.
    fn open(&self) -> Option<Arc<super::Project>> {
        match self {
            Project::Vault { api, id, .. } => api.projects.open_now(id),
            #[cfg(test)]
            Project::Plain(_, open) => open.cloned(),
        }
    }
}

/// Core bidirectional encrypted vault sync engine. For a [`Project::Vault`], acquires
/// `vault::admit_root` ONLY around bounded local filesystem/SQLite steps and releases it before
/// every remote peer HTTP call.
async fn sync_project_dir_with_gate(
    project: Project<'_>,
    view_dir: &FsPath,
    keys: Arc<SyncKeys>,
    machine_name: &str,
    client: &Machine,
) -> Result<VaultSyncResult, Error> {
    let gate_root = match project {
        Project::Vault { root, .. } => Some(root),
        #[cfg(test)]
        Project::Plain(..) => None,
    };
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
    if remote_gen > generation {
        return Err(Error::conflict(
            "vault_generation_mismatch",
            "The backup has newer project keys. Restore the current generation before syncing.",
        ));
    }
    let rotating = remote_gen > 0 && generation > remote_gen;
    if rotating
        && remote_summary
            .as_ref()
            .is_some_and(|peer| !peer.atomic_rotation)
    {
        return Err(Error::conflict(
            "vault_rotation_unsupported",
            format!(
                "Update Cozy on {machine_name} to publish a rotated backup. The previous generation is still active."
            ),
        ));
    }

    #[cfg(test)]
    tests::checkpoint(view_dir, tests::Step::Asked).await;
    // 2. Snapshot local project state before pulling (bounded local admission): the keybag with the record of what it came after,
    // which one change to the passphrase or recovery secret writes together.
    let (mut snapshot, pre_pull_media, keybag) = {
        let _read = admit_opt(gate_root).await?;
        let keybag = match project {
            Project::Vault { root, .. } => vault::sync_context(root)?.keybag_bytes,
            #[cfg(test)]
            Project::Plain(keybag, _) => keybag.to_vec(),
        };
        if Keybag::from_bytes(&keybag).map_err(|e| Error::unavailable("vault_key", e.to_string()))?.info().generation != generation {
            return Err(Error::conflict("vault_generation_mismatch", "The project's keys changed as this sync began. Sync again."));
        }
        let db_for_read = db_path.clone();
        let view_for_scan = view_dir.to_path_buf();
        tokio::task::spawn_blocking(move || {
            let snapshot = db::read_sync_snapshot(&db_for_read)?;
            let media = scan_local_media(&view_for_scan)?;
            Ok::<_, Error>((snapshot, media, keybag))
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

    // An earlier `project.db` was put back while a sync ran, which then kept its place in it: that names edits this one lacks.
    if !snapshot.doc.has(&cursor.synced_heads) {
        cursor = PeerSyncCursor::default();
    }
    // The peer's store may have been replaced, or an older copy of it put back, and another computer may have synced to it since:
    // the entry this one stopped at isn't there then.
    let stopped_at = if (1..=remote_latest_seq).contains(&cursor.last_synced_seq) {
        let log = client.get_vault_log(&vault_id, cursor.last_synced_seq - 1, 1).await;
        let mut entries = log.map_err(|err| translate_peer_error(machine_name, err))?.entries;
        entries.pop().map(|entry| entry.envelope.envelope_id)
    } else {
        None
    };
    // A place from before an entry's id was kept with it. It counts for new keys: what the old ones wrote can't be read again.
    let unknown = rotating && cursor.last_envelope.is_none();
    let another_log = remote_latest_seq < cursor.last_synced_seq || (stopped_at != cursor.last_envelope && !unknown);
    let mut replaced = another_log && cursor.last_envelope.is_some() && cursor.generation == generation;
    // Legacy cursors could have skipped a concurrent push or acknowledged unsent
    // local edits. Replay once on upgrade, and publish what the log lacks. Also reset
    // for another log or a committed rotation whose local ack was interrupted.
    if another_log || (!rotating && cursor.generation != generation) {
        cursor = PeerSyncCursor::default();
    }

    if rotating && cursor.last_synced_seq != remote_latest_seq {
        return Err(Error::conflict(
            "vault_rotation_pending",
            "This backup has unread edits under the previous keys. Restore and reconcile that generation before rotating.",
        ));
    }
    if unknown {
        // Known from here on: if this rotation is refused, the next try has to find the same log.
        remember(gate_root, view_dir, machine_name, |cursor| cursor.last_envelope.clone_from(&stopped_at)).await?;
    }
    // A changed passphrase or recovery secret goes first: nothing that stops the rest of this sync holds it back. During a
    // rotation the old keybag and log stay active until every upload has been verified, and the new ones replace both at once.
    let mut copy_opens_with = None;
    let mut replaces = String::new();
    if rotating {
        replaces = replaced_keybag(gate_root, view_dir, client, machine_name, &vault_id, &keybag, &meta_store).await?;
    } else {
        let (keys, held) =
            publish_keybag(view_dir, client, machine_name, &vault_id, &keybag, &meta_store.came_after).await?;
        cursor.keybag = held;
        copy_opens_with = Some(keys);
    }
    // Lazy one-time migration for a pre-`ROOT["assets"]` local `project.db` when there are
    // no newer remote envelopes to pull (when pulling, `apply_synced_merge` migrates atomically).
    if remote_latest_seq <= cursor.last_synced_seq
        && !snapshot.doc.has_assets_namespace()
        && !snapshot.lock.assets.is_empty()
    {
        let _read = admit_opt(gate_root).await?;
        let db_for_migrate = db_path.clone();
        if let Some(migrated) = tokio::task::spawn_blocking(move || {
            db::migrate_assets_if_needed(&db_for_migrate)
        })
        .await
        .map_err(|_| Error::internal("vault_sync_join", "vault sync migrate task stopped"))??
        {
            snapshot = migrated;
        }
    }

    let began = cursor.synced_heads.clone();
    let mut had_local_crdt_changes = cursor.heads_changed(&snapshot.doc);
    let mut renamed = vec![];
    let pre_pull_media_digest = media_inventory_digest(&pre_pull_media);
    let had_local_media_changes =
        remote_latest_seq == 0 || pre_pull_media_digest != cursor.pushed_media_digest;

    #[cfg(test)]
    tests::checkpoint(view_dir, tests::Step::Listed).await;
    // 3. Pull any newer encrypted envelopes from the peer (network only, no local gate held).
    let PulledLog {
        deltas_applied: pulled_deltas,
        am_chunks: pulled_am_chunks,
        media_files: mut pulled_media_files,
        media_lengths: pulled_media_lengths,
        legacy_lock_assets: pulled_legacy_assets,
        lock_files: mut pulled_lock_files,
        project_code: pulled_project_code,
        project_key: pulled_project_key,
    } = if remote_latest_seq > cursor.last_synced_seq {
        let log = pull_log(client, machine_name, &keys, &mut cursor).await?;
        // Read from its start, the log says itself what it holds. Only the rest is sent: all of a large project is more than one entry takes.
        if cursor.synced_heads.is_empty() {
            cursor.synced_heads = heads_of(&log.am_chunks)?;
        }
        log
    } else {
        PulledLog::default()
    };
    // An entry this computer sent behind one it hadn't read, and that isn't in the log, now read to its end.
    if !cursor.applied_envelopes.is_empty() {
        cursor.applied_envelopes.clear();
        cursor.synced_heads.clear();
        (replaced, had_local_crdt_changes) = (true, true);
    }

    if pulled_deltas > 0 {
        leave_purged(&snapshot.doc, &pulled_am_chunks, &mut pulled_media_files, &mut pulled_lock_files)?;
    }

    // 4. Download and stream-decrypt any missing or corrupt media blobs referenced by pulled envelopes.
    let mut downloaded_blobs = 0u64;
    let mut downloaded_bytes = 0u64;
    let stage_dir = view_dir.join(folder::FILES);
    for (sha256, ext) in &pulled_media_files {
        if !valid_hex_64(sha256) || !valid_bare_ext(ext) {
            continue;
        }
        let dest = stage_dir.join(format!("{sha256}.{ext}"));
        let already_valid = {
            let _read = admit_opt(gate_root).await?;
            folder::valid_cas_file(&dest)
        };
        if already_valid {
            continue;
        }
        let expected_sealed_len = pulled_media_lengths
            .get(sha256)
            .copied()
            .or_else(|| pulled_lock_files.get(sha256).filter(|f| f.length > 0).map(|f| f.length))
            .map(sealed_blob_len);
        let blob_id = keys.opaque_blob_id(sha256);
        let bytes = download_and_decrypt_blob(
            gate_root,
            client,
            machine_name,
            &vault_id,
            &blob_id,
            sha256,
            &stage_dir,
            Some(&dest),
            expected_sealed_len,
            Arc::clone(&keys),
        )
        .await?;
        downloaded_blobs += 1;
        downloaded_bytes += bytes;
    }

    #[cfg(test)]
    tests::checkpoint(view_dir, tests::Step::Merge).await;
    // 5. Commit pulled Automerge deltas + file metadata into local `project.db` (bounded local gate).
    if pulled_deltas > 0 {
        let read = admit_opt(gate_root).await?;
        let folder = folder::Folder::at(view_dir);
        let open = project.open();
        let merge_cursor = cursor.clone();
        (snapshot, had_local_crdt_changes, renamed) =
            tokio::task::spawn_blocking(move || {
                let _read = read.map(vault::Read::here);
                let merge = |follow: &mut db::Follow<'_>| {
                    folder.beside(|| {
                        let merged = db::apply_synced_merge(
                            &folder.db(),
                            &pulled_am_chunks,
                            &pulled_legacy_assets,
                            &pulled_lock_files,
                            pulled_project_code.as_deref(),
                            pulled_project_key.as_deref(),
                            &began,
                            &merge_cursor,
                            follow,
                        )?;
                        history::merged(&folder, merged.0.doc.ops()?);
                        Ok(merged)
                    })
                };
                let merged = match &open {
                    Some(project) => project.merged(merge),
                    None => merge(&mut |_, commit| commit()),
                };
                if let (Ok(_), Some(project)) = (&merged, &open) {
                    super::upscales::follow(&project.id, &project.folder)?;
                }
                merged
            })
            .await
            .map_err(|_| Error::internal("vault_sync_join", "vault sync merge task stopped"))??;
    }

    // 6. Scan local `files/`, dedupe against remote `POST /blobs/held`, and stream-upload missing blobs.
    let (local_media, local_media_lengths) = {
        let _read = admit_opt(gate_root).await?;
        let view_for_rescan = view_dir.to_path_buf();
        tokio::task::spawn_blocking(move || -> Result<_, Error> {
            let media = scan_local_media(&view_for_rescan)?;
            let lengths = scan_local_media_lengths(&view_for_rescan, &media);
            Ok((media, lengths))
        })
        .await
        .map_err(|_| Error::internal("vault_sync_join", "vault media scan stopped"))??
    };
    let local_blobs = local_media.len() as u64;
    // What stays on a machine was never in the project's folder, so no backup has it either.
    let stays = |sha: &str| snapshot.lock.files.get(sha).is_some_and(folder::File::stays);
    if rotating
        && (pre_pull_media
            .keys()
            .any(|sha| !local_media.contains_key(sha))
            || snapshot
                .lock
                .assets
                .values()
                .flat_map(folder::Asset::files)
                .any(|sha| !stays(sha) && !local_media.contains_key(folder::hex_of(sha))))
    {
        return Err(Error::conflict(
            "vault_rotation_media",
            "Restore missing project media before rotating the backup.",
        ));
    }

    let mut media_with_ids: Vec<(String, String, String, PathBuf)> =
        Vec::with_capacity(local_media.len());
    for (sha256, ext) in &local_media {
        let blob_id = keys.opaque_blob_id(sha256);
        let path = view_dir.join(folder::FILES).join(format!("{sha256}.{ext}"));
        media_with_ids.push((sha256.clone(), ext.clone(), blob_id, path));
    }

    let mut remote_held = HashSet::new();
    for chunk in media_with_ids.chunks(HELD_BATCH_LIMIT) {
        if rotating {
            break;
        }
        let ids: Vec<String> = chunk.iter().map(|(_, _, id, _)| id.clone()).collect();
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
    for (sha, _, blob_id, plain_path) in &media_with_ids {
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
        if rotating {
            // Authenticate the durable peer copy, including the plaintext CAS hash.
            // No unencrypted copy is written during this verification.
            let expected_sealed_len = local_media_lengths.get(sha).copied().map(sealed_blob_len);
            download_and_decrypt_blob(
                None,
                client,
                machine_name,
                &vault_id,
                blob_id,
                sha,
                &stage_dir,
                None,
                expected_sealed_len,
                Arc::clone(&keys),
            )
            .await?;
        }
        if ans.created {
            uploaded_blobs += 1;
            uploaded_bytes += ans.bytes;
        }
    }

    // 7. Push a new encrypted Automerge snapshot or delta envelope if local state advanced.
    let mut pushed_deltas = 0u64;
    let need_push = remote_latest_seq == 0
        || rotating
        || had_local_crdt_changes
        || had_local_media_changes
        || uploaded_blobs > 0;
    if need_push {
        let (kind, am_bytes) =
            if rotating || remote_latest_seq == 0 || cursor.synced_heads.is_empty() {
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
            media_lengths: local_media_lengths.clone(),
            lock_assets: None,
            lock_files: Some(snapshot.lock.files.clone()),
        };
        let payload_bytes = serde_json::to_vec(&payload)
            .map_err(|e| Error::internal("vault_sync_encode", e.to_string()))?;
        let sealed = keys
            .seal_envelope(kind, &payload_bytes)
            .map_err(|e| Error::internal("vault_encrypt_failed", e.to_string()))?;
        if rotating {
            // Verify this is an independently loadable snapshot before publication.
            let restored = keys
                .open_envelope(&sealed)
                .map_err(|e| Error::internal("vault_rotation_snapshot", e.to_string()))?;
            let mut reloaded = AutoCommit::load(&am_bytes)
                .map_err(|e| Error::internal("vault_rotation_snapshot", e.to_string()))?;
            if restored != payload_bytes || reloaded.get_heads() != snapshot.doc.doc.get_heads() {
                return Err(Error::conflict(
                    "vault_rotation_snapshot",
                    "The new backup snapshot failed verification.",
                ));
            }
        }
        let wire_env = sealed_to_wire(sealed);
        let expected_id = wire_env.envelope_id.clone();
        let ans = if rotating {
            let rotation = v1::VaultRotation {
                last_entry: stopped_at,
                keybag: String::from_utf8(keybag.clone()).map_err(|_| {
                    Error::validation("vault_keybag_invalid", "Invalid portable keybag.")
                })?,
                replaces: replaces.clone(),
                snapshot: wire_env,
                blob_ids: media_with_ids.into_iter().map(|(_, _, id, _)| id).collect(),
            };
            client.rotate_vault(&vault_id, &rotation).await
        } else {
            client.post_vault_log(&vault_id, &wire_env).await
        }
        .map_err(|err| translate_peer_error(machine_name, err))?;
        if ans.envelope_id != expected_id || ans.seq == 0 {
            return Err(Error::conflict(
                "vault_ack_invalid",
                "The peer did not acknowledge the uploaded envelope.",
            ));
        }
        // Another replica may have appended between our read and our write. Remember
        // our own envelope, but leave the cursor before the unseen entries for retry.
        // The copy may have been replaced since it was read: with as many entries, another one is behind this.
        let same_log = rotating || still_there(client, machine_name, &vault_id, cursor.last_synced_seq, cursor.last_envelope.as_ref()).await?;
        if same_log && cursor.last_synced_seq.checked_add(1) == Some(ans.seq) {
            cursor.last_synced_seq = ans.seq;
            cursor.last_envelope = Some(ans.envelope_id);
        } else {
            cursor.applied_envelopes.insert(ans.envelope_id);
        }
        if ans.created {
            pushed_deltas += 1;
        }
        if rotating {
            cursor.keybag = Keybag::from_bytes(&keybag).and_then(|keybag| keybag.slots()).ok();
            copy_opens_with = Some(CURRENT);
        }
    }

    #[cfg(test)]
    tests::checkpoint(view_dir, tests::Step::Place).await;
    // 8. Refresh remote usage and atomically merge this peer's sync cursor into `project.db`.
    let final_list = client
        .list_vaults()
        .await
        .map_err(|err| translate_peer_error(machine_name, err))?;
    let final_summary = final_list.vaults.iter().find(|v| v.vault_id == vault_id);
    let final_remote_seq = final_summary.map_or(cursor.last_synced_seq, |v| v.latest_seq);
    let remote_bytes = final_summary.map_or(0, |v| v.bytes);
    let remote_quota_bytes = final_list.quota_bytes;
    let synced_at_ms = now_ms();

    cursor.generation = generation;
    cursor.synced_heads = snapshot.doc.heads();
    if need_push {
        cursor.pushed_media_digest = media_inventory_digest(&local_media);
    } else if !pulled_media_files.is_empty() {
        let mut synced_media = pre_pull_media;
        for sha in pulled_media_files.keys() {
            if let Some(ext) = local_media.get(sha) {
                synced_media.insert(sha.clone(), ext.clone());
            }
        }
        cursor.pushed_media_digest = media_inventory_digest(&synced_media);
    }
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
        renamed,
        keys: copy_opens_with,
        replaced,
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
    let (raw_keybag, _) = client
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

#[derive(Default)]
struct PulledLog {
    deltas_applied: u64,
    am_chunks: Vec<Vec<u8>>,
    media_files: BTreeMap<String, String>,
    media_lengths: BTreeMap<String, u64>,
    legacy_lock_assets: Vec<BTreeMap<String, folder::Asset>>,
    lock_files: BTreeMap<String, folder::File>,
    project_code: Option<String>,
    project_key: Option<String>,
}

/// Whether entry `seq` of the copy's log is still `last`: if the copy was replaced, another is there, or none.
async fn still_there(client: &Machine, machine_name: &str, vault_id: &str, seq: u64, last: Option<&String>) -> Result<bool, Error> {
    // Nothing read yet, or a place from before an entry's id was kept with it.
    if seq == 0 || last.is_none() {
        return Ok(true);
    }
    let log = client.get_vault_log(vault_id, seq - 1, 1).await.map_err(|err| translate_peer_error(machine_name, err))?;
    Ok(log.entries.last().map(|entry| &entry.envelope.envelope_id) == last)
}

/// Replay in peer sequence order for both sync and clone. The caller persists
/// this provisional cursor only after the document and media have been applied.
async fn pull_log(
    client: &Machine,
    machine_name: &str,
    keys: &SyncKeys,
    cursor: &mut PeerSyncCursor,
) -> Result<PulledLog, Error> {
    let vault_id = keys.vault_id();
    let initial_after = cursor.last_synced_seq;
    let mut after = initial_after;
    let mut pages: u64 = 0;
    let mut max_pages: Option<u64> = None;
    let mut limit = LOG_PAGE_LIMIT;
    let mut seen_envelopes: HashSet<String> = HashSet::new();
    let mut deltas_applied = 0;
    let mut am_chunks = Vec::new();
    let mut media_files = BTreeMap::new();
    let mut media_lengths = BTreeMap::new();
    let mut legacy_lock_assets = Vec::new();
    let mut lock_files = BTreeMap::new();
    let mut project_code = None;
    let mut project_key = None;
    loop {
        let (follows, last) = (after, cursor.last_envelope.clone());
        let batch = match client.get_vault_log(&vault_id, after, limit).await {
            // Each entry lists all of the project's files, so an answer may be too large with fewer than were asked for.
            Err(machine_client::Error::Answer(_)) if limit > 1 => {
                limit /= 4;
                continue;
            }
            batch => batch.map_err(|err| translate_peer_error(machine_name, err))?,
        };
        if !still_there(client, machine_name, &vault_id, follows, last.as_ref()).await? {
            return Err(Error::conflict("vault_copy_replaced", format!("The copy on {machine_name} was replaced while it was being read. Nothing was taken from it.")).remedy("Sync again."));
        }
        if batch.entries.len() > LOG_PAGE_LIMIT as usize {
            return Err(Error::conflict(
                "vault_log_page_too_large",
                format!(
                    "The peer returned {} log entries, exceeding the requested limit of {LOG_PAGE_LIMIT}.",
                    batch.entries.len()
                ),
            ));
        }
        pages = pages.saturating_add(1);
        let page_cap = *max_pages.get_or_insert_with(|| {
            batch
                .latest_seq
                .saturating_sub(initial_after)
                .saturating_add(u64::from(LOG_PAGE_LIMIT))
        });
        if pages > page_cap {
            return Err(Error::conflict(
                "vault_log_too_many_pages",
                "The peer log exceeded the page bound advertised by its initial sequence.",
            ));
        }
        for entry in &batch.entries {
            check_sequence(after, entry, keys.generation())?;
            after = entry.seq;
            cursor.last_envelope = Some(entry.envelope.envelope_id.clone());
            if !seen_envelopes.insert(entry.envelope.envelope_id.clone()) {
                return Err(Error::conflict(
                    "vault_log_duplicate",
                    "The peer repeated an envelope within one sync pull.",
                ));
            }
            if cursor.applied_envelopes.remove(&entry.envelope.envelope_id) {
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
            let payload: SyncEnvelopePayload = serde_json::from_slice(&plaintext).map_err(|e| {
                Error::validation(
                    "vault_envelope_invalid",
                    format!("corrupt decrypted sync envelope payload: {}", super::unparsed(&e)),
                )
            })?;
            if !matches!(payload.version, 1 | SYNC_PAYLOAD_VERSION) {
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
            for (sha, len) in payload.media_lengths {
                media_lengths.insert(sha, len);
            }
            if payload.version == 1
                && let Some(assets) = payload.lock_assets
                && !assets.is_empty()
            {
                legacy_lock_assets.push(assets);
            }
            if let Some(files) = payload.lock_files {
                for (k, v) in files {
                    if folder::valid_sha256(&k) && folder::valid_ext(&v.ext) {
                        lock_files.insert(k, folder::File { row: true, ..v });
                    }
                }
            }
            if payload.project_code.is_some() {
                project_code = payload.project_code;
            }
            if payload.project_key.is_some() {
                project_key = payload.project_key;
            }
            deltas_applied += 1;
        }
        if !batch.has_more || batch.entries.is_empty() {
            if after < batch.latest_seq || batch.has_more {
                return Err(Error::conflict(
                    "vault_log_gap",
                    "The peer log ended before its advertised sequence.",
                ));
            }
            break;
        }
        #[cfg(test)]
        tests::checkpoint(FsPath::new(&vault_id), tests::Step::Part).await;
    }

    cursor.last_synced_seq = after;
    Ok(PulledLog {
        deltas_applied,
        am_chunks,
        media_files,
        media_lengths,
        legacy_lock_assets,
        lock_files,
        project_code,
        project_key,
    })
}

/// What `chunks` hold by themselves. A change that needs one they don't have isn't counted.
fn heads_of(chunks: &[Vec<u8>]) -> Result<Vec<String>, Error> {
    let mut held = AutoCommit::new();
    for chunk in chunks {
        held.load_incremental(chunk).map_err(|e| Error::validation("project_crdt", e.to_string()))?;
    }
    Ok(held.get_heads().iter().map(ToString::to_string).collect())
}

/// What was deleted for good stays gone, though an older entry of the log or another computer still has it.
fn leave_purged(doc: &crdt::Document, chunks: &[Vec<u8>], media: &mut BTreeMap<String, String>, files: &mut BTreeMap<String, folder::File>) -> Result<(), Error> {
    let gone = doc.purged_files(chunks)?;
    files.retain(|file, _| !gone.contains(file));
    media.retain(|hex, _| !gone.contains(&format!("sha256:{hex}")));
    Ok(())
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
    let mut cursor = PeerSyncCursor::default();
    let PulledLog {
        deltas_applied,
        am_chunks,
        mut media_files,
        media_lengths,
        legacy_lock_assets,
        mut lock_files,
        project_code,
        project_key,
    } = pull_log(client, machine_name, &keys, &mut cursor).await?;
    if deltas_applied == 0 {
        return Err(Error::new(
            Kind::NotFound,
            "vault_empty",
            format!("vault {vault_id} on {machine_name} has no synced project log entries yet"),
        ));
    }

    leave_purged(&crdt::Document::new(view_dir), &am_chunks, &mut media_files, &mut lock_files)?;

    // Download and stream-decrypt every referenced media blob directly into `view_dir/files/`.
    let mut blobs_downloaded = 0u64;
    let mut bytes_downloaded = 0u64;
    let stage_dir = view_dir.join(folder::FILES);
    for (sha256, ext) in &media_files {
        if !valid_hex_64(sha256) || !valid_bare_ext(ext) {
            continue;
        }
        let dest = stage_dir.join(format!("{sha256}.{ext}"));
        let expected_sealed_len = media_lengths
            .get(sha256)
            .copied()
            .or_else(|| lock_files.get(sha256).filter(|f| f.length > 0).map(|f| f.length))
            .map(sealed_blob_len);
        let blob_id = keys.opaque_blob_id(sha256);
        let plain_bytes = download_and_decrypt_blob(
            None,
            client,
            machine_name,
            &vault_id,
            &blob_id,
            sha256,
            &stage_dir,
            Some(&dest),
            expected_sealed_len,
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
        let mut doc = crdt::Document::from_automerge(am, &db_path)?;
        let (heads, sides) = (doc.heads(), doc.doc.get_heads());
        let mut lock = folder::Lock {
            files: lock_files,
            ..Default::default()
        };
        if !doc.has_assets_namespace() && !legacy_lock_assets.is_empty() {
            let sources: Vec<&BTreeMap<String, folder::Asset>> = legacy_lock_assets.iter().collect();
            doc.import_legacy_assets(&sources, &lock.files, false)?;
        }
        if doc.has_assets_namespace() {
            doc.coalesce_asset_conflicts()?;
        }
        // Copies nobody has merged yet are parted here as a sync parts them.
        doc.settle_names(&sides)?;
        doc.settle_boxes(&sides)?;
        if doc.has_assets_namespace() {
            lock.assets = doc.project_assets(&BTreeMap::new())?;
        }
        doc.reconcile_take_pins(&mut lock)?;
        let synced_at_ms = now_ms();
        let mut peers = BTreeMap::new();
        peers.insert(
            machine_owned.clone(),
            PeerSyncCursor {
                generation,
                last_synced_seq: cursor.last_synced_seq,
                last_envelope: cursor.last_envelope,
                synced_heads: heads,
                applied_envelopes: cursor.applied_envelopes,
                pushed_media_digest: media_digest,
                last_sync_at_ms: synced_at_ms,
                last_remote_bytes: remote_bytes,
                last_remote_quota_bytes: remote_quota_bytes,
                keybag: None,
            },
        );
        let meta = SyncMetaStore {
            last_sync_machine: Some(machine_owned),
            last_sync_at_ms: Some(synced_at_ms),
            peers,
            came_after: CameAfter::new(),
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
            let parent = src_path
                .parent()
                .ok_or_else(|| Error::internal("vault_sync_io", "media file has no parent directory"))?;
            let mut tmp = tempfile::NamedTempFile::new_in(parent)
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
    stage_dir: &FsPath,
    dest_path: Option<&FsPath>,
    expected_sealed_len: Option<u64>,
    keys: Arc<SyncKeys>,
) -> Result<u64, Error> {
    let mut stream = client
        .get_vault_blob(vault_id, blob_id)
        .await
        .map_err(|err| translate_peer_error(machine_name, err))?;

    fs::create_dir_all(stage_dir)
        .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
    let tmp_ct = tempfile::NamedTempFile::new_in(stage_dir)
        .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
    {
        let std_file = tmp_ct
            .reopen()
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        let mut async_file = tokio::fs::File::from_std(std_file);
        let max_bytes = expected_sealed_len.unwrap_or(MAX_UNBOUNDED_BLOB_BYTES);
        let mut received: u64 = 0;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|err| translate_peer_error(machine_name, err))?;
            received = received.saturating_add(chunk.len() as u64);
            if received > max_bytes {
                return Err(Error::conflict(
                    "vault_blob_size",
                    format!(
                        "The peer's ciphertext blob exceeded its expected {max_bytes}-byte bound."
                    ),
                ));
            }
            async_file
                .write_all(&chunk)
                .await
                .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        }
        if let Some(expected_len) = expected_sealed_len
            && received != expected_len
        {
            return Err(Error::conflict(
                "vault_blob_size",
                format!(
                    "The peer's ciphertext blob length ({received} bytes) did not match the authenticated length ({expected_len} bytes)."
                ),
            ));
        }
        async_file
            .flush()
            .await
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
    }

    let _read = admit_opt(gate_root).await?;
    let dest = dest_path.map(FsPath::to_path_buf);
    let blob_id_owned = blob_id.to_owned();
    let expected = expected_sha256.to_owned();
    let plain_len = tokio::task::spawn_blocking(move || -> Result<u64, Error> {
        let mut tmp_plain = if let Some(path) = dest.as_ref() {
            let parent = path.parent().ok_or_else(|| Error::internal("vault_sync_io", "blob path has no parent directory"))?;
            fs::create_dir_all(parent).map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
            Some(tempfile::NamedTempFile::new_in(parent).map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?)
        } else {
            None
        };
        let ct_file = File::open(tmp_ct.path())
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        let (plain_len, actual_sha256) = {
            let mut sink = io::sink();
            let output: &mut dyn io::Write = match tmp_plain.as_mut() {
                Some(file) => file.as_file_mut(),
                None => &mut sink,
            };
            let mut hw = HashingWriter {
                inner: BufWriter::new(output),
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
        if let (Some(tmp_plain), Some(dest)) = (tmp_plain, dest) {
        tmp_plain
            .as_file()
            .sync_all()
            .map_err(|e| Error::unavailable("vault_sync_io", e.to_string()))?;
        tmp_plain
            .persist(&dest)
            .map_err(|e| Error::unavailable("vault_sync_io", e.error.to_string()))?;
        }
        drop(tmp_ct);
        Ok(plain_len)
    })
    .await
    .map_err(|_| Error::internal("vault_sync_join", "vault blob decrypt task stopped"))??;

    Ok(plain_len)
}

/// Reads plaintext byte lengths of regular CAS files already validated by [`scan_local_media`].
fn scan_local_media_lengths(
    view_dir: &FsPath,
    media: &BTreeMap<String, String>,
) -> BTreeMap<String, u64> {
    let files_dir = view_dir.join(folder::FILES);
    let mut lengths = BTreeMap::new();
    for (sha256, ext) in media {
        if let Ok(meta) = fs::symlink_metadata(files_dir.join(format!("{sha256}.{ext}")))
            && meta.is_file()
        {
            lengths.insert(sha256.clone(), meta.len());
        }
    }
    lengths
}

/// Scans `view_dir/files/` for valid regular content-addressed media files `<64-hex-sha256>.<ext>`.
/// Never follows symlinks and skips corrupt 0-byte non-empty-hash files. One that can't be looked at is an error, or a backup would lack it.
fn scan_local_media(view_dir: &FsPath) -> Result<BTreeMap<String, String>, Error> {
    let files_dir = view_dir.join(folder::FILES);
    let mut found = BTreeMap::new();
    let unread = |err: io::Error| Error::unavailable("vault_sync_io", err.to_string());
    let entries = match fs::read_dir(&files_dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(found),
        Err(err) => return Err(unread(err)),
    };
    for entry in entries {
        let path = entry.map_err(unread)?.path();
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => continue,
            // It went while the others were looked at.
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(unread(err)),
        }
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

/// Whether the project was ever synced with another machine.
pub(super) fn synced(folder: &folder::Folder) -> Result<bool, Error> {
    Ok(!parse_sync_meta(db::sync_meta(&folder.db())?.as_deref()).peers.is_empty())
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
        (Some(p), None) if !p.is_empty() => Ok(Credential::Passphrase(vault::secret(p))),
        (None, Some(r)) if !r.is_empty() => Ok(Credential::Recovery(vault::secret(r))),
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
    if dest.is_symlink() {
        return Err(Error::conflict(
            "project_path",
            "Choose a project directory that is not a symbolic link.",
        ));
    }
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
