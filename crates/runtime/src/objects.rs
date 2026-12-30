//! A machine's run objects (inputs, outputs, trees, products, local package sources) live in its
//! TensorFS store, with its models (or in `CZVB1`-encrypted `sealed/` files when encrypted object
//! storage is active). The store's own retention keeps them:
//!
//! - an object a signer wrote, or a run was handed, is a use under its own digest (`storage::keep`):
//!   kept for the store's TTL after its last use;
//! - a run's output is a use under its owner's name (`trees::put`), kept the same way;
//! - while the machine runs it holds what the journal needs now and every output (`root`), so the
//!   store's eviction on a low disk never takes them. An output goes last: only once the disk is
//!   still low after the store evicted what it could, and nothing used it for `IDLE` (`make_room`).
//!
//! An upload is the store's partial (`Store::partial`) in plaintext/private mode, or a streaming
//! `CZVB1` encrypted upload (`PendingSealedObject` / `EncryptedPartial`) in encrypted mode so zero
//! plaintext bytes ever touch disk. A run names only objects its own signer wrote, so another
//! signer's object is neither readable nor reported as held, and a signer resumes only an upload it
//! began.
use crate::{
    ephemeral::Part,
    execution::Engine,
    journal::{Artifact, Execution, HeldMemo, ResultRecord},
    project_objects::DeleteObjectOutcome,
    reclaim::Disk,
    sealed_vault::{PendingScopeClientSealed, PendingScopeObject, ScopeEncryptedPartial},
    storage,
};
use platform::durable::create_dir_below;
use project_vault::blob::{BLOB_CHUNK_BYTES, BLOB_MAGIC, MIN_SEALED_BYTES};
use sha2::Digest as _;
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{self, Read as _, Write as _},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, Weak},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tensorfs::format::ObjectRef;
use tensorfs::sha256;
use tensorfs::store::{Partial, Stretch};

/// The largest memoized result record this machine holds for reuse.
const MEMO_RESULT_BYTES: usize = 1 << 20;

/// Byte ranges `[start, end)`, sorted and apart.
pub(crate) type Ranges = Vec<(u64, u64)>;

/// Metadata for a verified object stored for an actor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObjectStat {
    pub sha256: String,
    pub length: u64,
    pub client_sealed: bool,
}

pub(crate) struct Objects {
    engine: Arc<Engine>,
    /// Uploads under way, by (vault_scope, signer, digest).
    uploads: Mutex<HashMap<(String, String, String), Weak<Upload>>>,
    /// Resumable encrypted ranged partials across sequential HTTP PUT requests, by (vault_scope, actor, sha256).
    encrypted_partials: Mutex<HashMap<(String, String, String), Arc<ScopeEncryptedPartial>>>,
    /// Who began the last upload of each digest not yet stored, and its length: the one signer
    /// who may take up what it left.
    begun: Mutex<HashMap<String, (String, u64)>>,
}

/// Why a write was refused, as the API's typed reason.
#[derive(Debug)]
pub struct Refused {
    pub code: &'static str,
    pub message: String,
    pub(crate) locked: Option<crate::sealed_vault::VaultLockedError>,
}
fn refused(code: &'static str, message: impl Into<String>) -> Refused {
    Refused {
        code,
        message: message.into(),
        locked: None,
    }
}
/// What the project in use waits for, if `error` is that its disk is full. Of its records that leaves no more than that a write failed.
pub(crate) fn project_full(error: &io::Error) -> Option<String> {
    (platform::durable::quota_or_space(error) || crate::journal::unwritten(error)).then(crate::reclaim::project_disk_full).flatten()
}
impl From<io::Error> for Refused {
    fn from(error: io::Error) -> Self {
        if let Some(locked) = crate::sealed_vault::downcast_locked(&error) {
            return Refused {
                code: "vault_locked",
                message: error.to_string(),
                locked: Some(locked.clone()),
            };
        }
        // All are waited out by whoever asked, which says why.
        if crate::project_objects::held_open(&error) || crate::private_io::silent(&error) {
            return refused("file_held", error.to_string());
        }
        match project_full(&error) {
            Some(why) => refused("machine_disk_full", why),
            None => refused("object_storage_failed", error.to_string()),
        }
    }
}

enum UploadBacking {
    Plain(Partial),
    Encrypted(Arc<ScopeEncryptedPartial>),
}

pub(crate) enum UploadWriter {
    Plain(Stretch),
    Encrypted,
}

/// One object's upload, shared by the writes that carry its ranges.
pub(crate) struct Upload {
    vault_scope: String,
    actor: String,
    storage: Arc<storage::Store>,
    private: Option<api::machine::LocalPrivateStorage>,
    object: ObjectRef,
    /// The backing partial (TensorFS plaintext or encrypted `CZVB1` segments), until settle takes it: later writes
    /// land nowhere, and a new upload starts afresh.
    backing: Mutex<Option<UploadBacking>>,
    /// The bytes held, for those following the upload as it lands.
    landed: tokio::sync::watch::Sender<u64>,
    /// One settle at a time.
    settling: Mutex<()>,
}

impl Upload {
    /// A writer for one request's bytes; None once the upload ended.
    pub(crate) fn writer(&self) -> Option<UploadWriter> {
        match self.backing.lock().unwrap().as_ref()? {
            UploadBacking::Plain(partial) => Some(UploadWriter::Plain(partial.writer())),
            UploadBacking::Encrypted(_) => Some(UploadWriter::Encrypted),
        }
    }

    /// Lands `data` at `offset` through `writer`.
    pub(crate) fn write_at(
        &self,
        writer: &mut Option<UploadWriter>,
        offset: u64,
        data: &[u8],
    ) -> Result<(), Refused> {
        if offset.checked_add(data.len() as u64).is_none_or(|end| end > self.object.length) {
            return Err(refused(
                "object_length_exceeded",
                "more bytes than the object's declared length",
            ));
        }
        let Some(writer) = writer.as_mut() else {
            return Ok(());
        };
        match writer {
            UploadWriter::Plain(stretch) => {
                stretch.write_at(offset, data).map_err(store_refused)?;
                self.landed
                    .send_replace(self.held().iter().map(|(s, e)| e - s).sum());
            }
            UploadWriter::Encrypted => {
                let backing = self.backing.lock().unwrap();
                if let Some(UploadBacking::Encrypted(partial)) = backing.as_ref() {
                    let total = partial.write_at(offset, data).map_err(|err| match err.kind() {
                        io::ErrorKind::InvalidInput => {
                            refused("object_length_exceeded", err.to_string())
                        }
                        _ => Refused::from(err),
                    })?;
                    self.landed.send_replace(total);
                }
            }
        }
        Ok(())
    }

    /// The bytes held, now and as more land.
    pub(crate) fn follow(&self) -> tokio::sync::watch::Receiver<u64> {
        self.landed.subscribe()
    }

    /// What has landed; all of it once the upload ended.
    pub(crate) fn held(&self) -> Ranges {
        match self.backing.lock().unwrap().as_ref() {
            Some(UploadBacking::Plain(partial)) => partial.held(),
            Some(UploadBacking::Encrypted(partial)) => partial.held(),
            None => whole(self.object.length),
        }
    }
}

/// Single-pass streaming writer for a whole-object PUT in encrypted mode or with `Cozy-Sealed: czvb1`.
pub(crate) struct WholeStreamUpload {
    vault_scope: String,
    actor: String,
    object: ObjectRef,
    client_sealed: bool,
    private: Option<api::machine::LocalPrivateStorage>,
    written: u64,
    sink: Option<WholeStreamSink>,
}

enum WholeStreamSink {
    WorkerSealed(PendingScopeObject),
    ClientSealedEphemeral(PendingScopeClientSealed),
    ClientSealedStore {
        store: Arc<storage::Store>,
        tmp_path: PathBuf,
        file: Option<File>,
        hasher: sha2::Sha256,
        magic_buf: Vec<u8>,
    },
}

impl WholeStreamUpload {
    pub(crate) fn write(&mut self, data: &[u8]) -> Result<(), Refused> {
        let next = self
            .written
            .checked_add(data.len() as u64)
            .ok_or_else(|| refused("object_length_exceeded", "object length overflow"))?;
        if next > self.object.length {
            return Err(refused(
                "object_length_exceeded",
                "more bytes than the object's declared length",
            ));
        }
        let sink = self
            .sink
            .as_mut()
            .ok_or_else(|| refused("object_storage_failed", "upload already finished"))?;
        match sink {
            WholeStreamSink::WorkerSealed(pending) => {
                pending.write_plaintext(data)?;
            }
            WholeStreamSink::ClientSealedEphemeral(pending) => {
                pending.write_ciphertext(data).map_err(|err| match err.kind() {
                    io::ErrorKind::InvalidData => refused("invalid_sealed_blob", err.to_string()),
                    io::ErrorKind::InvalidInput => {
                        refused("object_length_exceeded", err.to_string())
                    }
                    _ => Refused::from(err),
                })?;
            }
            WholeStreamSink::ClientSealedStore {
                file,
                hasher,
                magic_buf,
                ..
            } => {
                if magic_buf.len() < BLOB_MAGIC.len() {
                    let need = (BLOB_MAGIC.len() - magic_buf.len()).min(data.len());
                    magic_buf.extend_from_slice(&data[..need]);
                    if magic_buf.len() == BLOB_MAGIC.len() && magic_buf.as_slice() != BLOB_MAGIC {
                        return Err(refused(
                            "invalid_sealed_blob",
                            "Cozy-Sealed: czvb1 payload does not start with CZVB1 magic",
                        ));
                    }
                }
                let f = file
                    .as_mut()
                    .ok_or_else(|| refused("object_storage_failed", "upload already finished"))?;
                f.write_all(data)?;
                use sha2::Digest as _;
                hasher.update(data);
            }
        }
        self.written = next;
        Ok(())
    }

    pub(crate) fn finish(self, objects: &Objects) -> Result<Ranges, Refused> {
        let private = self.private.clone();
        crate::private_io::within(private, || self.finish_in(objects))
    }

    fn finish_in(self, objects: &Objects) -> Result<Ranges, Refused> { self.finish_in_with_hooks(objects, || {}, || {}) }
    fn finish_in_with_hooks(mut self, objects: &Objects, after_put: impl FnOnce(), after_keep: impl FnOnce()) -> Result<Ranges, Refused> {
        if self.written != self.object.length {
            return Err(refused(
                "object_truncated",
                format!(
                    "expected {} bytes, received {}",
                    self.object.length, self.written
                ),
            ));
        }
        let object = self.object.clone();
        let actor = self.actor.clone();
        let client_sealed = self.client_sealed;
        let sink = self
            .sink
            .take()
            .ok_or_else(|| refused("object_storage_failed", "upload already finished"))?;
        let _custody = objects.guard();
        let mut _pin = None;
        match sink {
            WholeStreamSink::WorkerSealed(pending) => {
                pending.finish(Some(&object)).map_err(|err| match err.kind() {
                    io::ErrorKind::InvalidData => {
                        refused("object_digest_mismatch", err.to_string())
                    }
                    _ => Refused::from(err),
                })?;
            }
            WholeStreamSink::ClientSealedEphemeral(pending) => {
                pending.finish().map_err(|err| match err.kind() {
                    io::ErrorKind::InvalidData if err.to_string().contains("digest") => {
                        refused("object_digest_mismatch", err.to_string())
                    }
                    io::ErrorKind::InvalidData => refused("invalid_sealed_blob", err.to_string()),
                    _ => Refused::from(err),
                })?;
            }
            WholeStreamSink::ClientSealedStore {
                store,
                tmp_path,
                mut file,
                hasher,
                magic_buf,
            } => {
                if let Some(mut f) = file.take() {
                    f.flush()?;
                }
                if self.written < MIN_SEALED_BYTES || magic_buf.as_slice() != BLOB_MAGIC {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(refused(
                        "invalid_sealed_blob",
                        "Cozy-Sealed: czvb1 payload is not a valid CZVB1 blob",
                    ));
                }
                use sha2::Digest as _;
                let digest = hasher.finalize();
                let mut raw = [0u8; 32];
                raw.copy_from_slice(&digest);
                if sha256::hex(&raw) != object.sha256 {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(refused(
                        "object_digest_mismatch",
                        format!("the bytes uploaded as sha256:{} do not match that digest", object.sha256),
                    ));
                }
                let src = File::open(&tmp_path)?;
                let put = store.put_pinned(src, Some(&object)).map_err(storage::io_error);
                let _ = fs::remove_file(&tmp_path);
                let (_, pin) = put?;
                _pin = Some(pin);
                after_put();
                storage::keep(&store, &object)?;
                after_keep();
            }
        }
        objects
            .encrypted_partials
            .lock()
            .unwrap()
            .remove(&(self.vault_scope.clone(), actor.clone(), object.sha256.clone()));
        objects
            .engine
            .bind_object_sealed(&actor, &object, client_sealed)?;
        objects.engine.root_objects(std::slice::from_ref(&object))?;
        Ok(whole(object.length))
    }
}

impl Drop for WholeStreamUpload {
    fn drop(&mut self) {
        if let Some(WholeStreamSink::ClientSealedStore { tmp_path, mut file, .. }) = self.sink.take() {
            drop(file.take());
            if !tmp_path.as_os_str().is_empty() {
                let _ = fs::remove_file(&tmp_path);
            }
        }
    }
}

fn whole(length: u64) -> Ranges {
    match length {
        0 => vec![],
        length => vec![(0, length)],
    }
}

/// A store refusal as this API's.
fn store_refused(refusal: tensorfs::err::Refusal) -> Refused {
    use tensorfs::err::Code;
    let code = match refusal.code {
        Code::CAPACITY_EXHAUSTED => "machine_disk_full",
        Code::OBJECT_ID_MISMATCH => "object_digest_mismatch",
        _ => "object_storage_failed",
    };
    refused(code, refusal.detail)
}

/// The journal's time `age` ago.
fn since(age: Duration) -> i64 {
    let before = SystemTime::now().checked_sub(age).unwrap_or(UNIX_EPOCH);
    before
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Holds what the journal needs now (`Journal::needed_objects`) and every run's held output,
/// and nothing else. An output whose document and files all went unused for `unused`, and
/// that no run needs, is let go, least recently used first, until those let go cover `room`
/// bytes: the store then keeps it as cache. Called with the object custody held.
fn root(engine: &Engine, unused: Duration, room: u64) -> io::Result<Vec<ObjectRef>> {
    let store = match crate::private_io::current() {
        Some(scope) => crate::private_io::store(&scope)?,
        None => engine.run_store().clone(),
    };
    let encrypted = crate::private_io::current().is_none() && engine.is_encrypted_fallback();
    let unsaved = engine.read_journal(|j| j.unsaved_output_digests())?;
    let mut keep = engine.needed_objects(since(crate::reclaim::IDLE))?;
    let mut spare = vec![];
    for record in engine.read_journal(|j| j.native_outputs())? {
        let request =
            crate::stored::decode::<crate::stored::NativeByteRetentionRequest>(&record).ok();
        let Some(manifest) = request.and_then(|r| r.source?.manifest) else {
            continue;
        };
        let manifest = ObjectRef {
            sha256: sha256::hex(&manifest.digest),
            length: manifest.length,
        };
        let Some(roots) = crate::trees::roots_for(engine, &manifest) else {
            continue;
        };
        // Owner decision (2026-12-16): NEVER evict an unsaved output under any circumstance,
        // and never expire rental outputs by a TTL timer.
        let has_unsaved = roots.iter().any(|r| unsaved.contains(&r.sha256));
        if has_unsaved || (encrypted && room == 0) {
            keep.extend(roots);
            continue;
        }
        let scope = if encrypted {
            engine.active_scope().ok()
        } else {
            None
        };
        let used = roots
            .iter()
            .filter_map(|root| {
                let path = if encrypted {
                    scope.as_ref()?.object_path(&root.sha256)
                } else {
                    store.path(root).ok()?
                };
                fs::metadata(path).ok()?.modified().ok()
            })
            .max();
        let mut free = used.is_none_or(|at| at.elapsed().is_ok_and(|idle| idle >= unused));
        for root in &roots {
            free = free && engine.object_releasable(&root.sha256, since(unused))?;
        }
        match free {
            true => spare.push((used, roots)),
            false => keep.extend(roots),
        }
    }
    spare.sort_by_key(|(used, _)| *used);
    let mut freed = 0u64;
    for (_, roots) in spare {
        match freed >= room {
            true => keep.extend(roots),
            false => freed = freed.saturating_add(roots.iter().map(|root| root.length).sum()),
        }
    }
    engine.reroot_objects(&keep)?;
    Ok(keep)
}

/// Recomputes live object roots after a purge and updates the store's holds/leases.
/// Caller MUST hold `engine.hold_objects()`.
pub(crate) fn reroot_live(engine: &Engine) -> io::Result<Vec<ObjectRef>> {
    let room = if engine.is_encrypted_fallback() { 0 } else { u64::MAX };
    root(engine, crate::reclaim::TTL, room)
}

/// At the machine's start, before anything is admitted: what must not be evicted is held (`root`).
pub(crate) fn restore(engine: &Engine) -> io::Result<()> {
    let _custody = engine.hold_objects();
    let room = if engine.is_encrypted_fallback() { 0 } else { u64::MAX };
    root(engine, crate::reclaim::TTL, room)?;
    Ok(())
}

impl Objects {
    pub(crate) fn new(engine: Arc<Engine>) -> Self {
        Self {
            engine,
            uploads: Mutex::default(),
            encrypted_partials: Mutex::default(),
            begun: Mutex::default(),
        }
    }

    /// The store the objects are held in.
    pub(crate) fn store(&self) -> io::Result<Arc<storage::Store>> {
        match crate::private_io::current() {
            Some(scope) => crate::private_io::store(&scope),
            None => Ok(self.engine.run_store().clone()),
        }
    }

    /// Excludes root release while a Write or an acceptance takes references.
    pub(crate) fn guard(&self) -> crate::execution::Custody<'_> {
        self.engine.hold_objects()
    }

    /// Renews `objects`, each here, and holds them, so nothing evicts them before their run is
    /// journaled; called with `guard` held.
    pub(crate) fn retain(&self, objects: &[ObjectRef]) -> io::Result<()> {
        self.retain_with_hook(objects, || {})
    }

    fn retain_with_hook(&self, objects: &[ObjectRef], after_keep: impl FnOnce()) -> io::Result<()> {
        if crate::private_io::current().is_none() && self.engine.is_encrypted_fallback() {
            let scope = self.engine.active_scope()?;
            for object in objects {
                if !scope.has_sealed(&object.sha256) {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("object {} is absent", object.id()),
                    ));
                }
            }
            return self.engine.root_objects(objects);
        }
        let store = self.store()?;
        let mut _pins = Vec::with_capacity(objects.len());
        for object in objects {
            let Some(pin) = store.pin_if_present(object).map_err(storage::io_error)? else {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("object {} is absent", object.id()),
                ));
            };
            storage::keep(&store, object)?;
            _pins.push(pin);
        }
        after_keep();
        self.engine.root_objects(objects)
    }

    /// Marks outputs as durably saved on the client (`POST /v1/outputs/saved`) so disk-pressure
    /// reclaim may evict them if space runs low, while unsaved outputs remain permanently protected.
    /// Non-owner callers may only mark digests produced by runs they own.
    pub(crate) fn mark_outputs_saved(
        &self,
        actor: &str,
        is_owner: bool,
        marks: &[api::machine::SavedOutputMark],
    ) -> Result<usize, Refused> {
        let key = resource_actor(actor);
        let mut normalized = Vec::with_capacity(marks.len());
        for mark in marks {
            let digest = if mark.digest.starts_with("sha256:") {
                valid(&mark.digest)?
            } else if mark.digest.len() == 64
                && mark.digest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            {
                mark.digest.clone()
            } else {
                return Err(refused(
                    "invalid_request",
                    "saved output digest must be sha256:<64 lowercase hex>",
                ));
            };
            normalized.push((digest, mark.run_id.clone(), mark.output.clone()));
        }
        if !is_owner && !normalized.is_empty() {
            let allowed = self
                .engine
                .read_journal(|j| j.actor_output_digests(actor))?;
            if normalized
                .iter()
                .any(|(digest, _, _)| !allowed.contains(digest))
            {
                return Err(refused(
                    "output_save_forbidden",
                    "caller may only mark outputs of their own runs as saved",
                ));
            }
        }
        let now_ms = crate::machine::lifecycle::now_ms();
        let count = self
            .engine
            .with_journal(|j| j.mark_outputs_saved(&key, &normalized, now_ms))?;
        if count > 0 {
            crate::activity::status_changed();
        }
        Ok(count)
    }

    /// Holds what is needed now without any TTL-based deletion of rental/encrypted runs, inputs,
    /// or outputs (Owner decision 2026-12-16).
    pub(crate) fn sweep(&self) -> io::Result<()> {
        if self.engine.is_encrypted_fallback() {
            if let Some(vault) = self.engine.sealed_vault() {
                for scope_id in vault.unlocked_scopes() {
                    crate::sealed_vault::within_scope(scope_id, || {
                        let _custody = self.guard();
                        let _ = root(&self.engine, crate::reclaim::TTL, 0);
                    });
                }
            }
            return Ok(());
        }
        let _custody = self.guard();
        root(&self.engine, crate::reclaim::TTL, u64::MAX)?;
        Ok(())
    }

    /// The project in use has deleted the files `gone` for good (cl-1882). What's here of its files only saves its next run some work, and a crop or
    /// latents of that file go by a name of their own: so all goes but what an unfinished run needs, an output that nobody has yet
    /// and what may have been used since `since_ms`, by a run that's being sent; the files themselves go in any case but the first. Whether anything of
    /// what's over was kept, to be looked at again.
    pub(crate) fn clear_project(&self, since_ms: i64, gone: &[String]) -> io::Result<bool> {
        let scope = crate::private_io::current().ok_or_else(crate::private_io::denied)?;
        let _custody = self.guard();
        let busy = self.engine.forget_objects(&scope, since_ms, gone)?;
        let keep = root(&self.engine, Duration::ZERO, u64::MAX)?;
        self.store()?.collect_garbage(u64::MAX, Duration::ZERO).map_err(storage::io_error)?;
        // Which parts made a file whole (`products`), by its hash.
        let kept = |list: &Path| {
            let parts = fs::read(list).ok().and_then(|bytes| serde_json::from_slice::<Vec<serde_json::Value>>(&bytes).ok()).unwrap_or_default();
            parts.iter().any(|part| keep.iter().any(|object| part["sha256"] == object.sha256.as_str()))
        };
        for list in fs::read_dir(crate::private_io::root(&scope)?.join("parts")).into_iter().flatten().flatten().map(|entry| entry.path()) {
            if !kept(&list) { fs::remove_file(&list)?; }
        }
        Ok(busy)
    }

    /// Disk-pressure reclaim: frees at least `short` bytes by evicting ONLY saved outputs,
    /// uploaded inputs not referenced by live runs, and settled workflow intermediates —
    /// NEVER an unsaved output.
    pub(crate) fn make_room_for(&self, short: u64) -> io::Result<(usize, u64)> {
        if short == 0 {
            return Ok((0, 0));
        }
        if crate::private_io::current().is_none() && self.engine.is_encrypted_fallback() {
            let Some(vault) = self.engine.sealed_vault() else {
                return Ok((0, 0));
            };
            let mut total_count = 0usize;
            let mut total_bytes = 0u64;
            for scope_id in vault.unlocked_scopes() {
                if total_bytes >= short {
                    break;
                }
                let remaining = short - total_bytes;
                let (n, b) = crate::sealed_vault::within_scope(scope_id, || -> io::Result<(usize, u64)> {
                    let _custody = self.guard();
                    let scope = self.engine.active_scope()?;
                    let mut protected = self.engine.read_journal(|j| j.unsaved_output_digests())?;
                    // Also protect native_outputs tree manifests/members that have not been marked saved.
                    for record in self.engine.read_journal(|j| j.native_outputs())? {
                        let req = crate::stored::decode::<crate::stored::NativeByteRetentionRequest>(&record).ok();
                        let Some(manifest) = req.and_then(|r| r.source?.manifest) else {
                            continue;
                        };
                        let manifest_ref = ObjectRef {
                            sha256: sha256::hex(&manifest.digest),
                            length: manifest.length,
                        };
                        if let Some(roots) = crate::trees::roots_for(&self.engine, &manifest_ref) {
                            let all_saved = roots.iter().all(|r| {
                                r.sha256 == manifest_ref.sha256
                                    || self.engine.read_journal(|j| j.is_output_saved(&r.sha256)).unwrap_or(false)
                            });
                            if !all_saved {
                                for r in roots {
                                    protected.insert(r.sha256);
                                }
                            }
                        }
                    }
                    let candidates = self.engine.read_journal(|j| j.evictable_objects(&protected))?;
                    let mut count = 0usize;
                    let mut freed = 0u64;
                    for obj in candidates {
                        if freed >= remaining {
                            break;
                        }
                        let path = scope.object_path(&obj.sha256);
                        let disk_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(obj.length);
                        scope.remove_sealed(&obj.sha256);
                        self.engine.with_journal(|j| j.evict_object_record(&obj.sha256))?;
                        count += 1;
                        freed = freed.saturating_add(disk_bytes.max(obj.length));
                    }
                    Ok((count, freed))
                })?;
                total_count += n;
                total_bytes = total_bytes.saturating_add(b);
            }
            return Ok((total_count, total_bytes));
        }
        let freed = self.store()?.make_room(0).map_err(storage::io_error)?.bytes;
        if freed >= short {
            return Ok((0, 0));
        }
        {
            let _custody = self.guard();
            root(&self.engine, crate::reclaim::IDLE, short - freed)?;
        }
        let freed = self.store()?.make_room(0).map_err(storage::io_error)?;
        Ok((freed.objects as usize, freed.bytes))
    }

    /// A disk still low after every cache: evicts saved outputs, uploaded inputs, and settled
    /// workflow intermediates (NEVER unsaved outputs) least recently used first until space is ok.
    pub(crate) fn make_room(&self) -> io::Result<(usize, u64)> {
        let probe_path = if self.engine.is_encrypted_fallback() {
            self.engine
                .sealed_vault()
                .map_or(self.engine.root.as_path(), |v| v.vault_root())
                .to_path_buf()
        } else {
            self.store()?.root().to_path_buf()
        };
        let Some(short) = Disk::measure(&probe_path)?.short() else {
            return Ok((0, 0));
        };
        self.make_room_for(short)
    }

    /// Existence and plaintext length (plus `client_sealed` tag) of a stored object this signer
    /// wrote, without ever exposing raw filesystem paths.
    pub(crate) fn stat(&self, actor: &str, digest: &str) -> io::Result<Option<ObjectStat>> {
        let key = resource_actor(actor);
        let actor = key.as_str();
        let Some(hex) = hex(digest) else {
            return Ok(None);
        };
        let shared_project_scope = crate::private_io::current().is_none()
            && self.engine.sealed_vault().is_some()
            && crate::sealed_vault::current_scope()
                .is_some_and(|s| s.starts_with("project:"));
        let meta = match self.engine.object_meta(actor, &hex)? {
            None if shared_project_scope => self.engine.read_journal(|j| j.object_meta_any(&hex))?,
            meta => meta,
        };
        let Some((length, client_sealed)) = meta else {
            return Ok(None);
        };
        let present =
            if crate::private_io::current().is_none() && self.engine.is_encrypted_fallback() {
                self.engine.active_scope()?.has_sealed(&hex)
            } else {
                self.store()?
                    .path(&ObjectRef {
                        sha256: hex.clone(),
                        length,
                    })
                    .map_err(storage::io_error)?
                    .is_file()
            };
        Ok(present.then_some(ObjectStat {
            sha256: hex,
            length,
            client_sealed,
        }))
    }

    /// Opens a stored object this signer wrote as an O(1)-seekable [`Part`] and its [`ObjectStat`].
    ///
    /// Worker-encrypted objects return `Part::Encrypted(DecryptingFileReader)` (64 KiB RAM);
    /// opaque client-sealed `Cozy-Sealed: czvb1` objects return raw ciphertext bytes via `Part::File`.
    pub(crate) fn open(&self, actor: &str, digest: &str) -> io::Result<Option<(Part, ObjectStat)>> {
        let Some(stat) = self.stat(actor, digest)? else {
            return Ok(None);
        };
        let object = ObjectRef {
            sha256: stat.sha256.clone(),
            length: stat.length,
        };
        let part = if stat.client_sealed {
            self.engine.open_client_sealed_part(&object)
        } else {
            self.engine.open_run_part(None, &object)
        };
        match part {
            Ok(part) => Ok(Some((part, stat))),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Materializes a stored object this signer wrote to `dest` with mode `0o400`: hard-links
    /// plaintext objects when possible, or stream-decrypts `Part::Encrypted` in 64 KiB chunks so
    /// raw ciphertext never leaks to callers expecting plaintext files.
    pub(crate) fn materialize_to(
        &self,
        actor: &str,
        digest: &str,
        dest: &Path,
    ) -> io::Result<Option<u64>> {
        let Some(stat) = self.stat(actor, digest)? else {
            return Ok(None);
        };
        let object = ObjectRef {
            sha256: stat.sha256.clone(),
            length: stat.length,
        };
        if crate::private_io::current().is_none() && self.engine.is_encrypted_fallback() {
            if dest.is_file() {
                return Ok(Some(stat.length));
            }
            let mut part = if stat.client_sealed {
                self.engine.open_client_sealed_part(&object)?
            } else {
                self.engine.open_run_part(None, &object)?
            };
            let parent = dest.parent().unwrap_or(Path::new("."));
            let tmp = parent.join(format!(".mat-{}", &crate::uuid::simple()[..16]));
            let mut out = platform::durable::Mode::mode(
                OpenOptions::new().write(true).create_new(true),
                0o600,
            )
            .open(&tmp)?;
            let mut buf = zeroize::Zeroizing::new(vec![0u8; BLOB_CHUNK_BYTES]);
            let copy = (|| -> io::Result<()> {
                loop {
                    let n = part.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    out.write_all(&buf[..n])?;
                }
                out.flush()?;
                platform::durable::set_file_mode(&out, 0o400)?;
                Ok(())
            })();
            drop(out);
            if let Err(err) = copy {
                let _ = fs::remove_file(&tmp);
                return Err(err);
            }
            if let Err(err) = fs::rename(&tmp, dest) {
                let _ = fs::remove_file(&tmp);
                if !dest.is_file() {
                    return Err(err);
                }
            }
            return Ok(Some(stat.length));
        }

        let src = self.store()?.own(&object).map_err(storage::io_error)?;
        if !src.is_file() {
            return Ok(None);
        }
        if let Err(error) = fs::hard_link(&src, dest) {
            if error.kind() != io::ErrorKind::AlreadyExists {
                fs::copy(&src, dest)?;
                let _ = platform::durable::set_mode(dest, 0o400);
            }
        }
        Ok(Some(stat.length))
    }

    /// Reads the plaintext bytes of a stored object this signer wrote (decrypting via
    /// `DecryptingFileReader` when encrypted object storage is active).
    pub(crate) fn read(&self, actor: &str, digest: &str) -> io::Result<Option<Vec<u8>>> {
        let Some((mut part, stat)) = self.open(actor, digest)? else {
            return Ok(None);
        };
        let mut bytes = Vec::with_capacity(usize::try_from(stat.length).unwrap_or(0));
        part.read_to_end(&mut bytes)?;
        Ok(Some(bytes))
    }

    /// Deletes `actor`'s ownership of `digest`. Refuses `InUse` (`409 Conflict`) if pinned by a
    /// live run, and unlinks backing bytes immediately when no other actor, run, or lease holds it.
    pub(crate) fn delete(
        &self,
        actor: &str,
        digest: &str,
    ) -> Result<DeleteObjectOutcome, Refused> {
        let key = resource_actor(actor);
        let actor = key.as_str();
        let hex = valid(digest)?;
        let _custody = self.guard();
        let outcome = self
            .engine
            .delete_object(actor, &hex)?;
        if let DeleteObjectOutcome::Deleted {
            unreferenced: Some(ref obj),
        } = outcome
        {
            let keep = reroot_live(&self.engine)?;
            let keep_set: std::collections::HashSet<&str> =
                keep.iter().map(|o| o.sha256.as_str()).collect();
            if !keep_set.contains(obj.sha256.as_str()) {
                if crate::private_io::current().is_none() && self.engine.is_encrypted_fallback() {
                    if let Ok(scope) = self.engine.active_scope() {
                        scope.remove_sealed(&obj.sha256);
                    }
                }
                let store = self.store()?;
                let _ = store.retire_objects(
                    std::slice::from_ref(obj),
                    std::slice::from_ref(&obj.sha256),
                    &keep,
                );
            }
        }
        Ok(outcome)
    }

    /// The success a memoized computation left for this signer, its files materialized into `run`'s
    /// custody as that run's own result; None when there is none or a file is gone (the memo
    /// goes with it).
    pub(crate) fn recall(
        &self,
        actor: &str,
        computation: &str,
        run: &str,
    ) -> io::Result<Option<ResultRecord>> {
        if self.engine.is_zero_trace() || self.engine.is_encrypted_fallback() {
            return Ok(None);
        }
        let scope = self.engine.private_storage(run)?;
        crate::private_io::within(scope, || self.recall_in(actor, computation, run))
    }

    fn recall_in(
        &self,
        actor: &str,
        computation: &str,
        run: &str,
    ) -> io::Result<Option<ResultRecord>> {
        let private = crate::private_io::current();
        let blob_scope = self.engine.blob_scope_for_actor(actor, private.as_ref());
        let key = resource_actor(actor);
        let scoped_actor = key.as_str();
        // Fast O(1) in-memory memo cache hit (`cl-1495`): pure JSON/text hits return immediately;
        // binary artifacts verify liveness and honor ephemeral-blob vs durable-disk custody!
        if let Some(mut cached) =
            self.engine
                .recall_memo_in_memory_for(actor, private.as_ref(), computation)
        {
            if cached.artifacts.is_empty() {
                return Ok(Some(cached));
            }
            if self.engine.is_ephemeral_child(run) {
                let blobs = self.engine.blobs();
                let mut ok = true;
                for artifact in &mut cached.artifacts {
                    let digest = format!("sha256:{}", artifact.sha256);
                    if let Some(bk) =
                        crate::blob_store::BlobId::from_digest_str(&artifact.sha256)
                            .map(|id| blob_scope.key(id))
                            .filter(|bk| blobs.contains(bk))
                    {
                        blobs.pin_for_owner(&bk, run);
                        artifact.path = bk.id.artifact_path();
                        continue;
                    }
                    if let Some(bytes) = self.read(actor, &digest)? {
                        if bytes.len() as u64 == artifact.length {
                            let media_type = cached
                                .asset_bindings
                                .iter()
                                .find(|b| b.relative_path == artifact.name)
                                .map(|b| b.media_type.as_str())
                                .unwrap_or("application/octet-stream");
                            let meta =
                                blobs.put_bytes(&blob_scope, Some(run), &bytes, media_type)?;
                            artifact.path = meta.id.artifact_path();
                            continue;
                        }
                    }
                    ok = false;
                    break;
                }
                if ok {
                    return Ok(Some(cached));
                }
                self.engine
                    .evict_memo_in_memory_for(actor, private.as_ref(), computation);
            } else {
                // Durable top-level run MUST materialize durable files in `results/<run>/`
                // (never persisting ephemeral `blob:<hex>` references into SQLite!).
                let root = self.engine.custody_root(run)?;
                let custody = root.join("results").join(run);
                let blobs = self.engine.blobs();
                let mut ok = true;
                for (index, artifact) in cached.artifacts.iter_mut().enumerate() {
                    let digest = format!("sha256:{}", artifact.sha256);
                    let name = format!("{index}-{}", artifact.sha256);
                    let dest = custody.join(&name);
                    if artifact.path.starts_with("blob:") {
                        let Some(bk) =
                            crate::blob_store::BlobId::from_digest_str(&artifact.sha256)
                                .map(|id| blob_scope.key(id))
                                .filter(|bk| blobs.contains(bk))
                        else {
                            ok = false;
                            break;
                        };
                        let bytes = blobs.read_bytes(&bk)?;
                        if bytes.len() as u64 != artifact.length {
                            ok = false;
                            break;
                        }
                        create_dir_below(&root, &custody)?;
                        let tmp = custody.join(format!("{index}.memo.pending"));
                        let mut out = platform::durable::Mode::mode(
                            fs::OpenOptions::new().write(true).create_new(true),
                            0o600,
                        )
                        .open(&tmp)?;
                        std::io::Write::write_all(&mut out, &bytes)?;
                        platform::durable::set_file_mode(&out, 0o400)?;
                        if !self.engine.is_zero_trace() {
                            out.sync_all()?;
                        }
                        drop(out);
                        fs::rename(&tmp, &dest)?;
                        artifact.path = format!("results/{run}/{name}");
                    } else {
                        if self
                            .stat(actor, &digest)?
                            .is_none_or(|st| st.length != artifact.length)
                        {
                            ok = false;
                            break;
                        }
                        create_dir_below(&root, &custody)?;
                        if self
                            .materialize_to(actor, &digest, &dest)?
                            .is_none_or(|len| len != artifact.length)
                        {
                            ok = false;
                            break;
                        }
                        artifact.path = format!("results/{run}/{name}");
                    }
                }
                if ok {
                    if !self.engine.is_zero_trace() {
                        platform::durable::sync_dir(&custody)?;
                        platform::durable::sync_dir(&root.join("results"))?;
                    }
                    return Ok(Some(cached));
                }
                let _ = fs::remove_dir_all(&custody);
                self.engine
                    .evict_memo_in_memory_for(actor, private.as_ref(), computation);
            }
        }
        let actor = scoped_actor;
        let _custody = self.guard();
        let Some(raw) = self.engine.memo_of(actor, computation)? else {
            return Ok(None);
        };
        let Ok(mut record) = serde_json::from_slice::<ResultRecord>(&raw) else {
            return Ok(None);
        };
        if record.artifacts.is_empty() {
            return Ok(Some(record));
        }
        if self.engine.is_ephemeral_child(run) {
            let blobs = self.engine.blobs();
            for artifact in &mut record.artifacts {
                let digest = format!("sha256:{}", artifact.sha256);
                if let Some(bk) = crate::blob_store::BlobId::from_digest_str(&artifact.sha256)
                    .map(|id| blob_scope.key(id))
                    .filter(|bk| blobs.contains(bk))
                {
                    blobs.pin_for_owner(&bk, run);
                    artifact.path = bk.id.artifact_path();
                    continue;
                }
                let Some(bytes) = self.read(actor, &digest)? else {
                    self.engine
                        .drop_held_memos(&artifact.sha256)?;
                    return Ok(None);
                };
                if bytes.len() as u64 != artifact.length {
                    self.engine
                        .drop_held_memos(&artifact.sha256)?;
                    return Ok(None);
                }
                let media_type = record
                    .asset_bindings
                    .iter()
                    .find(|b| b.relative_path == artifact.name)
                    .map(|b| b.media_type.as_str())
                    .unwrap_or("application/octet-stream");
                let meta = blobs.put_bytes(&blob_scope, Some(run), &bytes, media_type)?;
                artifact.path = meta.id.artifact_path();
            }
            return Ok(Some(record));
        }
        let root = self.engine.custody_root(run)?;
        let custody = root.join("results").join(run);
        for (index, artifact) in record.artifacts.iter_mut().enumerate() {
            let digest = format!("sha256:{}", artifact.sha256);
            if self
                .stat(actor, &digest)?
                .is_none_or(|st| st.length != artifact.length)
            {
                self.engine
                    .drop_held_memos(&artifact.sha256)?;
                return Ok(None);
            }
            create_dir_below(&root, &custody)?;
            let name = format!("{index}-{}", artifact.sha256);
            if self
                .materialize_to(actor, &digest, &custody.join(&name))?
                .is_none_or(|len| len != artifact.length)
            {
                self.engine
                    .drop_held_memos(&artifact.sha256)?;
                return Ok(None);
            }
            artifact.path = format!("results/{run}/{name}");
        }
        Ok(Some(record))
    }

    /// A memoizable run's success `result`, its files kept for its signer, to hold under its
    /// computation while this machine holds every file it names. A tree's members are not held
    /// as one result, nor is a record over `MEMO_RESULT_BYTES`.
    pub(crate) fn keep(
        &self,
        record: &Execution,
        result: &ResultRecord,
    ) -> io::Result<Option<HeldMemo>> {
        if self.engine.is_zero_trace() || self.engine.is_encrypted_fallback() {
            return Ok(None);
        }
        crate::private_io::within(record.invocation.local_private.clone(), || {
            self.keep_in(record, result)
        })
    }

    fn keep_in(
        &self,
        record: &Execution,
        result: &ResultRecord,
    ) -> io::Result<Option<HeldMemo>> {
        let Some(submission) = &record.submission else {
            return Ok(None);
        };
        if result
            .asset_bindings
            .iter()
            .any(|b| b.media_type == api::tree::MEDIA)
        {
            return Ok(None);
        }
        let bound: Vec<_> = result
            .artifacts
            .iter()
            .filter(|a| {
                result
                    .asset_bindings
                    .iter()
                    .any(|b| b.relative_path == a.name)
            })
            .collect();
        let held = ResultRecord {
            value: result.value.clone(),
            artifacts: bound
                .iter()
                .map(|a| Artifact {
                    path: String::new(),
                    ..(*a).clone()
                })
                .collect(),
            asset_bindings: result.asset_bindings.clone(),
            adjustments: result.adjustments.clone(),
        };
        let raw = serde_json::to_vec(&held)?;
        if raw.len() > MEMO_RESULT_BYTES {
            return Ok(None);
        }
        if bound.iter().any(|a| a.path.starts_with("blob:")) {
            // Ephemeral child media artifacts live in Engine's zero-copy `BlobStore`: cache via
            // `cache_memo_in_memory_for` which pins under a tracked `memo:...` owner and releases
            // deterministically on eviction, purge, project close, or vault lock (`cl-1495`).
            self.engine.cache_memo_in_memory_for(
                &submission.actor,
                record.invocation.local_private.as_ref(),
                &record.memo.computation,
                result.clone(),
            );
            return Ok(None);
        }
        for artifact in &bound {
            let object = ObjectRef {
                sha256: artifact.sha256.clone(),
                length: artifact.length,
            };
            self.adopt(
                &submission.actor,
                &record.id,
                &self.engine.custody_root(&record.id)?.join(&artifact.path),
                &object,
            )?;
        }
        Ok(Some(HeldMemo {
            actor: resource_actor(&submission.actor),
            computation: record.memo.computation.clone(),
            record: raw,
            objects: bound.iter().map(|a| a.sha256.clone()).collect(),
        }))
    }

    /// A file this machine produced for the signer (a child run's result) as its object, so a
    /// later run of that signer may be handed it.
    pub(crate) fn adopt(&self, actor: &str, parent: &str, file: &Path, object: &ObjectRef) -> io::Result<()> {
        self.adopt_with_hooks(actor, parent, file, object, || {}, || {})
    }

    fn adopt_with_hooks(
        &self, actor: &str, parent: &str, file: &Path, object: &ObjectRef,
        after_put: impl FnOnce(), after_keep: impl FnOnce(),
    ) -> io::Result<()> {
        let scope = self.engine.private_storage(parent)?;
        let _custody = crate::private_io::within(scope.clone(), || self.guard());
        let key = crate::private_io::within(scope.clone(), || resource_actor(actor));
        let _pin = if scope.is_none() && self.engine.is_encrypted_fallback() {
            self.engine.put_run_object(Some(parent), File::open(file)?, Some(object))?;
            None
        } else {
            let store = self.engine.store_for(parent)?;
            let (_, pin) = store.put_file_pinned(file, Some(object)).map_err(storage::io_error)?;
            after_put();
            storage::keep(&store, object)?;
            after_keep();
            Some(pin)
        };
        crate::private_io::within(scope, || {
            self.engine
                .with_journal(|j| j.adopt_object(&key, parent, object))
        })?;
        self.engine
            .root_objects_for(parent, std::slice::from_ref(object))?;
        Ok(())
    }

    /// The stored object this signer wrote, its roots renewed so a run naming it soon finds it;
    /// called with `guard` held.
    fn renew(&self, actor: &str, digest: &str) -> io::Result<Option<u64>> {
        let Some(stat) = self.stat(actor, digest)? else {
            return Ok(None);
        };
        let object = ObjectRef {
            sha256: stat.sha256,
            length: stat.length,
        };
        self.retain(std::slice::from_ref(&object))?;
        self.engine
            .bind_object_sealed(actor, &object, stat.client_sealed)?;
        Ok(Some(stat.length))
    }

    /// Begins a single-pass streaming upload for a whole-object PUT when encrypted object storage
    /// is active or `client_sealed` (`Cozy-Sealed: czvb1`) is set. Returns `Ok(None)` if already
    /// stored for `actor`.
    pub(crate) fn begin_whole_stream(
        &self,
        actor: &str,
        digest: &str,
        length: u64,
        client_sealed: bool,
    ) -> Result<Option<WholeStreamUpload>, Refused> {
        let key = resource_actor(actor);
        let actor = key.as_str();
        let hex = valid(digest)?;
        if client_sealed && length < MIN_SEALED_BYTES {
            return Err(refused(
                "invalid_sealed_blob",
                "Cozy-Sealed: czvb1 payload is shorter than a valid CZVB1 blob",
            ));
        }
        let _custody = self.guard();
        if self.renew(actor, digest)? == Some(length) {
            return Ok(None);
        }
        let private = crate::private_io::current();
        let vault_scope = crate::sealed_vault::current_scope().unwrap_or_default();
        let object = ObjectRef {
            sha256: hex.clone(),
            length,
        };
        let sink = if private.is_none() && self.engine.is_encrypted_fallback() {
            let scope = self.engine.active_scope()?;
            if client_sealed {
                WholeStreamSink::ClientSealedEphemeral(scope.begin_client_sealed(&hex, length)?)
            } else {
                WholeStreamSink::WorkerSealed(scope.begin_object_seal(&hex)?)
            }
        } else if client_sealed {
            let store = self.store()?;
            let tmp_dir = store.root().join("tmp");
            create_dir_below(store.root(), &tmp_dir)?;
            let tmp_path = tmp_dir.join(format!("cs-{}-{}", &hex[..12], &crate::uuid::simple()[..12]));
            let file = platform::durable::Mode::mode(
                OpenOptions::new().write(true).create_new(true),
                0o600,
            )
            .open(&tmp_path)?;
            WholeStreamSink::ClientSealedStore {
                store,
                tmp_path,
                file: Some(file),
                hasher: sha2::Sha256::new(),
                magic_buf: Vec::with_capacity(BLOB_MAGIC.len()),
            }
        } else {
            return Err(refused(
                "object_storage_failed",
                "begin_whole_stream called for non-sealed plaintext upload",
            ));
        };
        Ok(Some(WholeStreamUpload {
            vault_scope,
            actor: actor.to_string(),
            object,
            client_sealed,
            private,
            written: 0,
            sink: Some(sink),
        }))
    }

    /// Whether a whole-object PUT should stream through [`Self::begin_whole_stream`].
    pub(crate) fn should_stream_whole(&self, client_sealed: bool) -> bool {
        client_sealed
            || (crate::private_io::current().is_none() && self.engine.is_encrypted_fallback())
    }

    /// The ranges of `digest` (`sha256:<hex>`) this signer holds: all of it once stored, else
    /// what its upload has landed, under way or cut. An upload whose ranges cover it is settled
    /// first, so whole always means stored; bytes that differ from the digest are dropped, and
    /// held no more.
    pub(crate) fn held(&self, actor: &str, digest: &str) -> Result<Ranges, Refused> {
        let key = resource_actor(actor);
        let actor = key.as_str();
        let hex = valid(digest)?;
        // Under custody a settle of this upload has not begun or has stored the object (`upload`).
        let vault_scope = crate::sealed_vault::current_scope().unwrap_or_default();
        let upload = {
            let _custody = self.guard();
            if let Some(length) = self.renew(actor, digest)? {
                return Ok(whole(length));
            }
            self.uploads
                .lock()
                .unwrap()
                .get(&(vault_scope.clone(), actor.to_string(), hex.clone()))
                .and_then(Weak::upgrade)
        };
        let begun = self
            .begun
            .lock()
            .unwrap()
            .get(&begun_key(&vault_scope, actor, &hex))
            .filter(|(by, _)| by == actor)
            .map(|(_, length)| *length);
        let upload = match (upload, begun) {
            (Some(upload), _) => upload,
            // One this signer began and was cut from: what the store kept of it.
            (None, Some(length)) => match self.upload(actor, digest, length)? {
                Some(upload) => upload,
                None => return Ok(whole(length)),
            },
            (None, None) => return Ok(vec![]),
        };
        match upload.held() {
            held if held != whole(upload.object.length) => Ok(held),
            _ => match self.settle(&upload) {
                Err(refusal) if refusal.code == "object_digest_mismatch" => Ok(vec![]),
                settled => settled,
            },
        }
    }

    /// What uploads left unfinished in `vault_scope`, which is locked now: sent again, each starts over.
    pub(crate) fn drop_unfinished(&self, vault_scope: &str) {
        self.encrypted_partials.lock().unwrap().retain(|(scope, ..), begun| scope != vault_scope || !begun.is_over());
        self.begun.lock().unwrap().retain(|key, _| key.strip_prefix(vault_scope).is_none_or(|key| !key.starts_with(':')));
    }

    /// The upload of `digest`, `length` bytes, for this signer: joined while under way, else
    /// resumed from the ranges the store kept of the one this signer began. None once the object
    /// is stored. The store makes its room: the machine's garbage, then what it may evict.
    pub(crate) fn upload(
        &self,
        actor: &str,
        digest: &str,
        length: u64,
    ) -> Result<Option<Arc<Upload>>, Refused> {
        let key = resource_actor(actor);
        let actor = key.as_str();
        let hex = valid(digest)?;
        // Custody from the stored check through the partial's open: a settle takes the partial
        // under custody and keeps it until the object is stored and bound.
        let _custody = self.guard();
        if self.renew(actor, digest)? == Some(length) {
            return Ok(None);
        }
        let vault_scope = crate::sealed_vault::current_scope().unwrap_or_default();
        let key = (vault_scope.clone(), actor.to_string(), hex.clone());
        let mut uploads = self.uploads.lock().unwrap();
        uploads.retain(|_, upload| upload.strong_count() > 0);
        if let Some(upload) = uploads.get(&key).and_then(Weak::upgrade) {
            if upload.object.length != length {
                return Err(refused(
                    "invalid_request",
                    format!("{digest} is being written as {} bytes", upload.object.length),
                ));
            }
            return Ok(Some(upload));
        }
        let object = ObjectRef {
            sha256: hex.clone(),
            length,
        };
        let storage = self.store()?;
        let private = crate::private_io::current();

        if private.is_none() && self.engine.is_encrypted_fallback() {
            let scope = self.engine.active_scope()?;
            let partial = {
                let mut partials = self.encrypted_partials.lock().unwrap();
                if let Some(existing) = partials.get(&key).filter(|begun| !begun.is_over()) {
                    if existing.length() != length {
                        return Err(refused(
                            "invalid_request",
                            format!("{digest} is being written as {} bytes", existing.length()),
                        ));
                    }
                    Arc::clone(existing)
                } else {
                    let fresh = Arc::new(ScopeEncryptedPartial::new(scope, object.clone())?);
                    partials.insert(key.clone(), Arc::clone(&fresh));
                    fresh
                }
            };
            self.begun
                .lock()
                .unwrap()
                .insert(begun_key(&vault_scope, actor, &hex), (actor.to_string(), length));
            let landed_bytes: u64 = partial.held().iter().map(|(s, e)| e - s).sum();
            let landed = tokio::sync::watch::Sender::new(landed_bytes);
            let upload = Arc::new(Upload {
                vault_scope,
                actor: actor.to_string(),
                storage,
                private,
                object,
                backing: Mutex::new(Some(UploadBacking::Encrypted(partial))),
                landed,
                settling: Mutex::default(),
            });
            uploads.insert(key, Arc::downgrade(&upload));
            return Ok(Some(upload));
        }

        let full = |refusal: Refused| match refusal.code {
            "machine_disk_full" => refused("machine_disk_full", crate::reclaim::no_room_for_file(storage.root(), length, private.is_some())),
            _ => refusal,
        };
        let open = || {
            storage
                .partial(&object)
                .map_err(|error| full(store_refused(error.refusal())))
        };
        let mut partial = open()?;
        let mine = self
            .begun
            .lock()
            .unwrap()
            .insert(begun_key(&vault_scope, actor, &hex), (actor.to_string(), length))
            .is_some_and(|(by, was)| by == actor && was == length);
        if !mine && !partial.held().is_empty() {
            // Bytes another signer, or this machine before a restart, left of it: never this
            // signer's to take up. Their commit judges them as they stand, and drops them unless
            // they are the whole object.
            let _ = partial.commit();
            partial = open()?;
        }
        let landed =
            tokio::sync::watch::Sender::new(partial.held().iter().map(|(s, e)| e - s).sum());
        let upload = Arc::new(Upload {
            vault_scope,
            actor: actor.to_string(),
            storage,
            private,
            object,
            backing: Mutex::new(Some(UploadBacking::Plain(partial))),
            landed,
            settling: Mutex::default(),
        });
        uploads.insert(key, Arc::downgrade(&upload));
        Ok(Some(upload))
    }

    /// `data`, the whole of object `digest`, written for this signer as its PUT writes it: a batch
    /// carries a run's small inputs (cl-1172). One already stored is left as it is; bytes that
    /// differ from the digest are refused.
    pub(crate) fn carried(&self, actor: &str, digest: &str, data: &[u8]) -> Result<(), Refused> {
        let length = data.len() as u64;
        if crate::private_io::current().is_none() && self.engine.is_encrypted_fallback() {
            let Some(mut stream) = self.begin_whole_stream(actor, digest, length, false)? else {
                return Ok(());
            };
            stream.write(data)?;
            stream.finish(self)?;
            return Ok(());
        }
        let Some(upload) = self.upload(actor, digest, length)? else {
            return Ok(());
        };
        let mut writer = upload.writer();
        upload.write_at(&mut writer, 0, data)?;
        drop(writer);
        match self.settle(&upload)? == whole(length) {
            true => Ok(()),
            false => Err(refused(
                "object_digest_mismatch",
                format!("the bytes carried as {digest} are not that object"),
            )),
        }
    }

    /// Once `upload` holds every byte, the object is verified against its digest and stored for
    /// its signer; bytes that differ are dropped. Answers the ranges held.
    pub(crate) fn settle(&self, upload: &Upload) -> Result<Ranges, Refused> {
        self.settled(upload).map(|(held, _)| held)
    }

    /// `settle`, and whether this settle stored the object.
    pub(crate) fn settled(&self, upload: &Upload) -> Result<(Ranges, bool), Refused> {
        crate::private_io::within(upload.private.clone(), || self.settle_in(upload))
    }

    fn settle_in(&self, upload: &Upload) -> Result<(Ranges, bool), Refused> { self.settle_in_with_hooks(upload, || {}, || {}) }
    fn settle_in_with_hooks(&self, upload: &Upload, after_commit: impl FnOnce(), after_keep: impl FnOnce()) -> Result<(Ranges, bool), Refused> {
        let digest = format!("sha256:{}", upload.object.sha256);
        let _settling = upload.settling.lock().unwrap();
        if upload.backing.lock().unwrap().is_none() {
            return Ok((self.held(&upload.actor, &digest)?, false));
        }
        let held = upload.held();
        if held != whole(upload.object.length) {
            return Ok((held, false));
        }
        let _custody = self.guard();
        self.uploads
            .lock()
            .unwrap()
            .remove(&(upload.vault_scope.clone(), upload.actor.clone(), upload.object.sha256.clone()));
        self.encrypted_partials
            .lock()
            .unwrap()
            .remove(&(upload.vault_scope.clone(), upload.actor.clone(), upload.object.sha256.clone()));
        self.begun
            .lock()
            .unwrap()
            .remove(&begun_key(&upload.vault_scope, &upload.actor, &upload.object.sha256));
        let backing = upload
            .backing
            .lock()
            .unwrap()
            .take()
            .expect("only a settle takes it");
        let _pin = match backing {
            UploadBacking::Plain(partial) => {
                let pin = partial.commit_pinned().map_err(store_refused)?;
                after_commit();
                storage::keep(&upload.storage, &upload.object)?;
                after_keep();
                Some(pin)
            }
            UploadBacking::Encrypted(partial) => {
                partial.settle().map_err(|err| match err.kind() {
                    io::ErrorKind::InvalidData => {
                        refused("object_digest_mismatch", err.to_string())
                    }
                    _ => Refused::from(err),
                })?;
                None
            }
        };
        self.engine
            .bind_object_sealed(&upload.actor, &upload.object, false)?;
        self.engine.root_objects(std::slice::from_ref(&upload.object))?;
        Ok((held, true))
    }
}

fn resource_actor(actor: &str) -> String {
    crate::private_io::resource_key(actor)
}

fn begun_key(vault_scope: &str, actor: &str, digest: &str) -> String {
    if crate::private_io::current().is_some() {
        format!("{vault_scope}:{actor}:{digest}")
    } else {
        format!("{vault_scope}:{digest}")
    }
}

pub(crate) fn valid(digest: &str) -> Result<String, Refused> {
    hex(digest).ok_or_else(|| {
        refused(
            "invalid_request",
            "an object is named by sha256:<64 lowercase hex>",
        )
    })
}

fn hex(digest: &str) -> Option<String> {
    digest
        .strip_prefix("sha256:")
        .filter(|h| {
            h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        })
        .map(String::from)
}

/// A typed refusal of the run layer (`runs`, `objects`) as the error its code names.
pub(crate) fn refusal(code: &str, message: impl Into<String>) -> api::error::Error {
    match code {
        "output_save_forbidden" => api::error::Error::forbidden(code, message),
        "run_id_conflict" | "object_in_use" => api::error::Error::conflict(code, message),
        "machine_disk_full" => api::error::Error::capacity(code, message),
        "object_storage_failed" | "file_held" | "machine_released" | "machine_sleeps" | "machine_updating" => {
            api::error::Error::unavailable(code, message)
        }
        c if c.starts_with("invalid") || c.starts_with("object_") => {
            api::error::Error::validation(code, message)
        }
        _ => api::error::Error::conflict(code, message),
    }
}

impl From<Refused> for api::error::Error {
    fn from(refused: Refused) -> Self {
        if let Some(locked) = refused.locked {
            let mut err = api::error::Error::conflict(refused.code, refused.message)
                .with_status(Some(423));
            err.metadata = Some(serde_json::json!({
                "scope": locked.scope,
            }));
            return err;
        }
        refusal(refused.code, refused.message)
    }
}

#[cfg(test)]
mod pin_regression_tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tensorfs::store::StoreWriter;

    fn test_objects() -> (tempfile::TempDir, StoreWriter, Arc<storage::Store>, Arc<Engine>, Objects) {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = StoreWriter::open_exclusive(dir.path().join("store")).unwrap();
        writer.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let store = Arc::new(writer.store().clone());
        let engine = Engine::open(&dir.path().join("engine"), Arc::clone(&store)).unwrap();
        let objects = Objects::new(Arc::clone(&engine));
        (dir, writer, store, engine, objects)
    }

    #[test]
    fn upload_settle_survives_gc_between_commit_keep_and_rooting_then_reclaims() {
        let (_dir, _writer, store, engine, objects) = test_objects();
        let actor = "actor-upload";
        let payload = vec![0x5Au8; 32 << 10];
        let obj = ObjectRef::of(&payload);
        let digest = format!("sha256:{}", obj.sha256);

        let upload = objects.upload(actor, &digest, obj.length).unwrap().expect("new upload");
        let (mut writer, mut late) = (upload.writer(), upload.writer());
        upload.write_at(&mut writer, 0, &payload).unwrap();
        drop(writer);
        objects.settle_in_with_hooks(
            &upload,
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
        ).expect("upload settle must survive aggressive GC");
        upload.write_at(&mut late, 0, &[0; 1024]).expect("a write after the settle lands nowhere");

        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(objects.read(actor, &digest).unwrap().as_deref(), Some(payload.as_slice()));
        engine.reroot_objects(&[]).unwrap();
        assert!(store.collect_garbage(u64::MAX, Duration::ZERO).unwrap().bytes >= obj.length);
        assert!(!store.holds(&obj));
    }

    #[test]
    fn client_sealed_whole_stream_upload_survives_gc_between_put_keep_and_rooting() {
        let (_dir, _writer, store, engine, objects) = test_objects();
        let actor = "actor-sealed";
        let mut payload = Vec::with_capacity((MIN_SEALED_BYTES as usize) + 1024);
        payload.extend_from_slice(BLOB_MAGIC);
        payload.resize((MIN_SEALED_BYTES as usize) + 1024, 0xCC);
        let obj = ObjectRef::of(&payload);
        let digest = format!("sha256:{}", obj.sha256);

        let mut stream = objects.begin_whole_stream(actor, &digest, obj.length, true).unwrap().unwrap();
        stream.write(&payload).unwrap();
        stream.finish_in_with_hooks(
            &objects,
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
        ).expect("client-sealed upload must survive aggressive GC before rooting");

        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(objects.read(actor, &digest).unwrap().as_deref(), Some(payload.as_slice()));
        engine.reroot_objects(&[]).unwrap();
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(!store.holds(&obj));
    }

    #[test]
    fn adopt_and_retain_survive_gc_between_put_keep_and_rooting() {
        let (dir, _writer, store, engine, objects) = test_objects();
        let actor = "actor-adopt";
        let req_id = "req-adopt-gc";
        let req_digest = format!("sha256:{}", sha256::hex(&sha256::digest(req_id.as_bytes())));
        let exec = engine.accept_runs(actor, vec![crate::journal::Accepting {
            id: req_id, digest: &req_digest,
            invocation: crate::journal::Invocation { package: "test/pkg".into(), entrypoint: "generate".into(), ..Default::default() },
            objects: &[], spec: b"{}",
        }], false).unwrap().into_iter().next().unwrap().unwrap().0;

        let payload = vec![0x99u8; 32 << 10];
        let obj = ObjectRef::of(&payload);
        let file = dir.path().join("adopted.bin");
        fs::write(&file, &payload).unwrap();

        objects.adopt_with_hooks(
            actor, &exec.id, &file, &obj,
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
        ).expect("adopt must survive GC between put, keep, and rooting");

        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(store.read(&obj).unwrap(), payload);

        // Unroot `obj` (still on disk via `uses/`), then call `Objects::retain` with GC right
        // between `pin_if_present`/`storage::keep` and `root_objects`.
        engine.reroot_objects(&[]).unwrap();
        {
            let _custody = objects.guard();
            objects.retain_with_hook(std::slice::from_ref(&obj), || {
                let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
            }).expect("retain must survive GC before root_objects");
        }
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(store.read(&obj).unwrap(), payload);

        engine.reroot_objects(&[]).unwrap();
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(!store.holds(&obj));
    }

    #[test]
    fn concurrent_uploads_survive_aggressive_gc_storm_then_reclaim() {
        struct StopOnDrop(Arc<AtomicBool>);
        impl Drop for StopOnDrop {
            fn drop(&mut self) { self.0.store(true, Ordering::Release); }
        }
        let (_dir, _writer, store, engine, objects) = test_objects();
        let actor = "actor-upload-storm";
        let stop = Arc::new(AtomicBool::new(false));
        let mut uploaded = Vec::new();

        std::thread::scope(|s| {
            let _stop_guard = StopOnDrop(Arc::clone(&stop));
            let (st, stop_bg) = (Arc::clone(&store), Arc::clone(&stop));
            let (collects, collected) = std::sync::mpsc::channel();
            s.spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    let _ = st.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
                    let _ = collects.send(());
                    std::thread::sleep(Duration::from_micros(500));
                }
            });
            collected.recv().unwrap();

            for i in 0..12u32 {
                let payload = format!("upload-payload-{i}-{}", "u".repeat(4096)).into_bytes();
                let obj = ObjectRef::of(&payload);
                let digest = format!("sha256:{}", obj.sha256);
                objects.carried(actor, &digest, &payload)
                    .expect("carried upload must never lose bytes under concurrent GC");
                uploaded.push((obj, digest, payload));
            }
        });

        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        for (_, digest, payload) in &uploaded {
            assert_eq!(objects.read(actor, digest).unwrap().as_deref(), Some(payload.as_slice()));
        }
        engine.reroot_objects(&[]).unwrap();
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        for (obj, _, _) in &uploaded { assert!(!store.holds(obj)); }
    }
}
