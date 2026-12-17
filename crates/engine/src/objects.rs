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
    ephemeral::{EncryptedPartial, Part, PendingClientSealed, PendingSealedObject},
    execution::Engine,
    journal::{Artifact, Execution, HeldMemo, ResultRecord},
    project_objects::DeleteObjectOutcome,
    reclaim::Disk,
    storage,
};
use project_vault::blob::{BLOB_CHUNK_BYTES, BLOB_MAGIC, MIN_SEALED_BYTES};
use sha2::Digest as _;
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{self, Read as _, Write as _},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard, Weak,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tensorfs::format::ObjectRef;
use tensorfs::sha256;
use tensorfs::store::{Partial, Stretch};

/// The largest memoized result record this machine holds for reuse.
const MEMO_RESULT_BYTES: usize = 48 << 10;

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
    /// Uploads under way, by signer and digest.
    uploads: Mutex<HashMap<(String, String), Weak<Upload>>>,
    /// Resumable encrypted ranged partials across sequential HTTP PUT requests, by (actor, sha256).
    encrypted_partials: Mutex<HashMap<(String, String), Arc<EncryptedPartial>>>,
    /// Who began the last upload of each digest not yet stored, and its length: the one signer
    /// who may take up what it left.
    begun: Mutex<HashMap<String, (String, u64)>>,
}

/// Why a write was refused, as the API's typed reason.
#[derive(Debug)]
pub struct Refused {
    pub code: &'static str,
    pub message: String,
}
fn refused(code: &'static str, message: impl Into<String>) -> Refused {
    Refused {
        code,
        message: message.into(),
    }
}
impl From<io::Error> for Refused {
    fn from(error: io::Error) -> Self {
        refused("object_storage_failed", error.to_string())
    }
}

enum UploadBacking {
    Plain(Partial),
    Encrypted(Arc<EncryptedPartial>),
}

pub(crate) enum UploadWriter {
    Plain(Stretch),
    Encrypted,
}

/// One object's upload, shared by the writes that carry its ranges.
pub(crate) struct Upload {
    actor: String,
    storage: Arc<storage::Store>,
    private: Option<api::machine::LocalPrivateStorage>,
    object: ObjectRef,
    /// The backing partial (TensorFS plaintext or encrypted `CZVB1` segments), until settle takes it.
    backing: Mutex<Option<UploadBacking>>,
    /// The bytes held, for those following the upload as it lands.
    landed: tokio::sync::watch::Sender<u64>,
    /// One settle at a time.
    settling: Mutex<()>,
    /// Stored or dropped: later writes to it land nowhere, and a new upload starts afresh.
    ended: AtomicBool,
}

impl Upload {
    /// A writer for one request's bytes; None once the upload ended.
    pub(crate) fn writer(&self) -> Result<Option<UploadWriter>, Refused> {
        let backing = self.backing.lock().unwrap();
        match backing.as_ref() {
            Some(UploadBacking::Plain(partial)) => Ok(Some(UploadWriter::Plain(
                partial.writer().map_err(store_refused)?,
            ))),
            Some(UploadBacking::Encrypted(_)) => Ok(Some(UploadWriter::Encrypted)),
            None => Ok(None),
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
        let Some(writer) = writer.as_mut().filter(|_| !self.ended.load(Ordering::Acquire)) else {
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
    actor: String,
    object: ObjectRef,
    client_sealed: bool,
    private: Option<api::machine::LocalPrivateStorage>,
    written: u64,
    sink: Option<WholeStreamSink>,
}

enum WholeStreamSink {
    WorkerSealed(PendingSealedObject),
    ClientSealedEphemeral(PendingClientSealed),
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

    fn finish_in(mut self, objects: &Objects) -> Result<Ranges, Refused> {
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
                let put = storage::put(&store, src, Some(&object));
                let _ = fs::remove_file(&tmp_path);
                put?;
                storage::keep(&store, &object)?;
            }
        }
        objects
            .encrypted_partials
            .lock()
            .unwrap()
            .remove(&(actor.clone(), object.sha256.clone()));
        objects
            .engine
            .with_journal(|j| j.bind_object_sealed(&actor, &object, client_sealed))?;
        objects.root_current(std::slice::from_ref(&object))?;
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
    let mut keep = engine.with_journal(|j| j.needed_objects(since(crate::reclaim::IDLE)))?;
    let mut spare = vec![];
    for record in engine.with_journal(|j| j.native_outputs())? {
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
        let used = roots
            .iter()
            .filter_map(|root| {
                let path = if encrypted {
                    engine.ephemeral()?.sealed_path(&root.sha256)
                } else {
                    store.path(root).ok()?
                };
                fs::metadata(path).ok()?.modified().ok()
            })
            .max();
        let mut free = used.is_none_or(|at| at.elapsed().is_ok_and(|idle| idle >= unused));
        for root in &roots {
            free =
                free && engine.with_journal(|j| j.object_releasable(&root.sha256, since(unused)))?;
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
/// Caller MUST hold `engine.object_custody`.
pub(crate) fn reroot_live(engine: &Engine) -> io::Result<Vec<ObjectRef>> {
    let ttl = if engine.is_zero_trace() {
        crate::reclaim::ZERO_TRACE_TTL
    } else {
        crate::reclaim::TTL
    };
    root(engine, ttl, u64::MAX)
}

/// At the machine's start, before anything is admitted: what must not be evicted is held (`root`).
pub(crate) fn restore(engine: &Engine) -> io::Result<()> {
    let _custody = engine.object_custody.lock().unwrap();
    let ttl = if engine.is_zero_trace() {
        crate::reclaim::ZERO_TRACE_TTL
    } else {
        crate::reclaim::TTL
    };
    root(engine, ttl, u64::MAX)?;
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

    fn root_current(&self, objects: &[ObjectRef]) -> io::Result<()> {
        match crate::private_io::current() {
            Some(scope) => crate::private_io::retain(&scope, objects),
            None => self.engine.root_objects(objects),
        }
    }

    /// Excludes root release while a Write or an acceptance takes references.
    pub(crate) fn guard(&self) -> MutexGuard<'_, ()> {
        self.engine.object_custody.lock().unwrap()
    }

    /// Renews `objects`, each here, and holds them, so nothing evicts them before their run is
    /// journaled; called with `guard` held.
    pub(crate) fn retain(&self, objects: &[ObjectRef]) -> io::Result<()> {
        if crate::private_io::current().is_none() && self.engine.is_encrypted_fallback() {
            if let Some(ephemeral) = self.engine.ephemeral() {
                for object in objects {
                    if !ephemeral.has_sealed(&object.sha256) {
                        return Err(io::Error::new(
                            io::ErrorKind::NotFound,
                            format!("object {} is absent", object.id()),
                        ));
                    }
                }
                return self.root_current(objects);
            }
        }
        let store = self.store()?;
        for object in objects {
            if !store.reuse(object).map_err(storage::io_error)? {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("object {} is absent", object.id()),
                ));
            }
            storage::keep(&store, object)?;
        }
        self.root_current(objects)
    }

    /// Holds what is needed now, expires stale artifact leases, lets go of outputs nothing used
    /// for the TTL, and rotates the ephemeral key epoch when completely idle.
    pub(crate) fn sweep(&self) -> io::Result<()> {
        self.engine.purge_expired_artifact_leases()?;
        if self.engine.is_zero_trace() {
            self.engine
                .purge_expired_zero_trace(crate::reclaim::ZERO_TRACE_TTL)?;
            let keep = {
                let _custody = self.guard();
                root(&self.engine, crate::reclaim::ZERO_TRACE_TTL, u64::MAX)?
            };
            let _ = self
                .engine
                .run_store()
                .collect_garbage(u64::MAX, crate::reclaim::ZERO_TRACE_TTL);
            self.maybe_rotate_epoch(&keep)?;
            return Ok(());
        }
        let keep = {
            let _custody = self.guard();
            root(&self.engine, crate::reclaim::TTL, u64::MAX)?
        };
        self.maybe_rotate_epoch(&keep)?;
        Ok(())
    }

    /// Rotates the ephemeral key ring epoch on idle sweep when zero active runs, leases,
    /// objects, or in-flight uploads exist.
    fn maybe_rotate_epoch(&self, keep: &[ObjectRef]) -> io::Result<()> {
        if crate::private_io::current().is_some() || !self.engine.is_encrypted_fallback() {
            return Ok(());
        }
        if !keep.is_empty() {
            return Ok(());
        }
        let _custody = self.guard();
        {
            let mut uploads = self.uploads.lock().unwrap();
            uploads.retain(|_, upload| upload.strong_count() > 0);
            if !uploads.is_empty() || !self.encrypted_partials.lock().unwrap().is_empty() {
                return Ok(());
            }
        }
        if self.engine.read_journal(|j| j.has_active_runs_or_leases())? {
            return Ok(());
        }
        if let Some(ephemeral) = self.engine.ephemeral() {
            let _ = ephemeral.rotate_epoch();
        }
        Ok(())
    }

    /// A disk still low after every cache: the store evicts what it may (idle models, objects no
    /// run needs), and only then held outputs nothing used for `IDLE`, least recently used first,
    /// until it isn't. How many objects the outputs let go freed, and their bytes.
    pub(crate) fn make_room(&self) -> io::Result<(usize, u64)> {
        let Some(short) = Disk::measure(self.store()?.root())?.short() else {
            return Ok((0, 0));
        };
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

    /// Existence and plaintext length (plus `client_sealed` tag) of a stored object this signer
    /// wrote, without ever exposing raw filesystem paths.
    pub(crate) fn stat(&self, actor: &str, digest: &str) -> io::Result<Option<ObjectStat>> {
        let key = resource_actor(actor);
        let actor = key.as_str();
        let Some(hex) = hex(digest) else {
            return Ok(None);
        };
        let Some((length, client_sealed)) =
            self.engine.read_journal(|j| j.object_meta(actor, &hex))?
        else {
            return Ok(None);
        };
        let present =
            if crate::private_io::current().is_none() && self.engine.is_encrypted_fallback() {
                self.engine
                    .ephemeral()
                    .is_some_and(|ephemeral| ephemeral.has_sealed(&hex))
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
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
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

        let src = self.store()?.path(&object).map_err(storage::io_error)?;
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
            .with_journal(|j| j.delete_object(actor, &hex))?;
        if let DeleteObjectOutcome::Deleted {
            unreferenced: Some(ref obj),
        } = outcome
        {
            let keep = reroot_live(&self.engine)?;
            let keep_set: std::collections::HashSet<&str> =
                keep.iter().map(|o| o.sha256.as_str()).collect();
            if !keep_set.contains(obj.sha256.as_str()) {
                if crate::private_io::current().is_none() && self.engine.is_encrypted_fallback() {
                    if let Some(ephemeral) = self.engine.ephemeral() {
                        ephemeral.remove_sealed(&obj.sha256);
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
        let key = resource_actor(actor);
        let actor = key.as_str();
        let _custody = self.guard();
        let Some(raw) = self
            .engine
            .with_journal(|j| j.held_memo(actor, computation))?
        else {
            return Ok(None);
        };
        let Ok(mut record) = serde_json::from_slice::<ResultRecord>(&raw) else {
            return Ok(None);
        };
        let custody = self.engine.custody_root(run)?.join("results").join(run);
        for (index, artifact) in record.artifacts.iter_mut().enumerate() {
            let digest = format!("sha256:{}", artifact.sha256);
            if self
                .stat(actor, &digest)?
                .is_none_or(|st| st.length != artifact.length)
            {
                self.engine
                    .with_journal(|j| j.drop_held_memos(&artifact.sha256))?;
                return Ok(None);
            }
            fs::create_dir_all(&custody)?;
            let name = format!("{index}-{}", artifact.sha256);
            if self
                .materialize_to(actor, &digest, &custody.join(&name))?
                .is_none_or(|len| len != artifact.length)
            {
                self.engine
                    .with_journal(|j| j.drop_held_memos(&artifact.sha256))?;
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
    pub(crate) fn adopt(
        &self,
        actor: &str,
        parent: &str,
        file: &Path,
        object: &ObjectRef,
    ) -> io::Result<()> {
        let _custody = self.guard();
        let scope = self.engine.private_storage(parent)?;
        let key = crate::private_io::within(scope.clone(), || resource_actor(actor));
        if scope.is_none() && self.engine.is_encrypted_fallback() {
            self.engine
                .put_run_object(Some(parent), File::open(file)?, Some(object))?;
        } else {
            let store = self.engine.store_for(parent)?;
            if !store.reuse(object).map_err(storage::io_error)? {
                storage::put(&store, File::open(file)?, Some(object))?;
            }
            storage::keep(&store, object)?;
        }
        crate::private_io::within(scope, || {
            self.engine
                .with_journal(|j| j.adopt_object(&key, parent, object))
        })?;
        self.engine
            .root_objects_for(parent, std::slice::from_ref(object))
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
            .with_journal(|j| j.bind_object_sealed(actor, &object, stat.client_sealed))?;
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
        let object = ObjectRef {
            sha256: hex.clone(),
            length,
        };
        let sink = if private.is_none() && self.engine.is_encrypted_fallback() {
            let ephemeral = self.engine.ephemeral().ok_or_else(|| {
                refused("object_storage_failed", "ephemeral root missing for encrypted store")
            })?;
            if client_sealed {
                WholeStreamSink::ClientSealedEphemeral(ephemeral.begin_client_sealed(&hex, length)?)
            } else {
                WholeStreamSink::WorkerSealed(ephemeral.begin_object_seal(&hex)?)
            }
        } else if client_sealed {
            let store = self.store()?;
            let tmp_dir = store.root().join("tmp");
            fs::create_dir_all(&tmp_dir)?;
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
        let upload = {
            let _custody = self.guard();
            if let Some(length) = self.renew(actor, digest)? {
                return Ok(whole(length));
            }
            self.uploads
                .lock()
                .unwrap()
                .get(&(actor.to_string(), hex.clone()))
                .and_then(Weak::upgrade)
        };
        let begun = self
            .begun
            .lock()
            .unwrap()
            .get(&begun_key(actor, &hex))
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
        let key = (actor.to_string(), hex.clone());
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
            let ephemeral = self.engine.ephemeral().ok_or_else(|| {
                refused("object_storage_failed", "ephemeral root missing for encrypted store")
            })?;
            let partial = {
                let mut partials = self.encrypted_partials.lock().unwrap();
                if let Some(existing) = partials.get(&key) {
                    if existing.length() != length {
                        return Err(refused(
                            "invalid_request",
                            format!("{digest} is being written as {} bytes", existing.length()),
                        ));
                    }
                    Arc::clone(existing)
                } else {
                    let fresh = Arc::new(EncryptedPartial::new(Arc::clone(ephemeral), object.clone())?);
                    partials.insert(key.clone(), Arc::clone(&fresh));
                    fresh
                }
            };
            self.begun
                .lock()
                .unwrap()
                .insert(begun_key(actor, &hex), (actor.to_string(), length));
            let landed_bytes: u64 = partial.held().iter().map(|(s, e)| e - s).sum();
            let landed = tokio::sync::watch::Sender::new(landed_bytes);
            let upload = Arc::new(Upload {
                actor: actor.to_string(),
                storage,
                private,
                object,
                backing: Mutex::new(Some(UploadBacking::Encrypted(partial))),
                landed,
                settling: Mutex::default(),
                ended: AtomicBool::new(false),
            });
            uploads.insert(key, Arc::downgrade(&upload));
            return Ok(Some(upload));
        }

        let full = |refusal: Refused| match refusal.code {
            "machine_disk_full" => refused(
                "machine_disk_full",
                format!(
                    "This machine's disk doesn't have room for this {} file.{}",
                    crate::reclaim::size(length),
                    crate::reclaim::advice(storage.root(), length)
                ),
            ),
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
            .insert(begun_key(actor, &hex), (actor.to_string(), length))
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
            actor: actor.to_string(),
            storage,
            private,
            object,
            backing: Mutex::new(Some(UploadBacking::Plain(partial))),
            landed,
            settling: Mutex::default(),
            ended: AtomicBool::new(false),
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
        let mut writer = upload.writer()?;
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

    fn settle_in(&self, upload: &Upload) -> Result<(Ranges, bool), Refused> {
        let digest = format!("sha256:{}", upload.object.sha256);
        let _settling = upload.settling.lock().unwrap();
        if upload.ended.load(Ordering::Acquire) {
            return Ok((self.held(&upload.actor, &digest)?, false));
        }
        let held = upload.held();
        if held != whole(upload.object.length) {
            return Ok((held, false));
        }
        let _custody = self.guard();
        upload.ended.store(true, Ordering::Release);
        self.uploads
            .lock()
            .unwrap()
            .remove(&(upload.actor.clone(), upload.object.sha256.clone()));
        self.encrypted_partials
            .lock()
            .unwrap()
            .remove(&(upload.actor.clone(), upload.object.sha256.clone()));
        self.begun
            .lock()
            .unwrap()
            .remove(&begun_key(&upload.actor, &upload.object.sha256));
        let backing = upload
            .backing
            .lock()
            .unwrap()
            .take()
            .expect("an upload has its backing until it ends");
        match backing {
            UploadBacking::Plain(partial) => {
                partial.commit().map_err(store_refused)?;
                storage::keep(&upload.storage, &upload.object)?;
            }
            UploadBacking::Encrypted(partial) => {
                partial.settle().map_err(|err| match err.kind() {
                    io::ErrorKind::InvalidData => {
                        refused("object_digest_mismatch", err.to_string())
                    }
                    _ => Refused::from(err),
                })?;
            }
        }
        self.engine
            .with_journal(|j| j.bind_object(&upload.actor, &upload.object))?;
        self.root_current(std::slice::from_ref(&upload.object))?;
        Ok((held, true))
    }
}

fn resource_actor(actor: &str) -> String {
    crate::private_io::resource_key(actor)
}

fn begun_key(actor: &str, digest: &str) -> String {
    if crate::private_io::current().is_some() {
        format!("{actor}:{digest}")
    } else {
        digest.to_owned()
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
        "run_id_conflict" | "object_in_use" => api::error::Error::conflict(code, message),
        "machine_disk_full" => api::error::Error::capacity(code, message),
        "object_storage_failed" | "machine_released" | "machine_updating" => {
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
        refusal(refused.code, refused.message)
    }
}
