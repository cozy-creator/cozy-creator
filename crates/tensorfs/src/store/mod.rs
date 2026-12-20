//! The store (design §2): the local cache of cozytensors that any process reads and writes.
//!
//! `<root>/{format, blobs/<aa>/<bb>/<sha256>, refs/<org>/<name>.json, holds/, files/, uses/,
//! snapshots/<name>/, tmp/}`; derived weights live in the OS's temporary storage (`crate::derived`)
//!
//! - Objects are trees (commits), cozytensors headers, chunks, assets and repo files. A ref
//!   records a model's releases and commits. A cozytensors is opened by its header
//!   ([`Store::checkpoint`]) or its commit ([`Store::at_checkpoint`]); a plain folder enters by
//!   [`Store::admit_folder`] and leaves by [`Store::snapshot`].
//! - One door admits objects ([`Store::admit`], [`Store::put`]): streamed into `tmp/`, hashed,
//!   checked, flushed per [`Durability`] and renamed into `blobs/`. An object is verified there
//!   once and trusted after; [`Store::verify`] rehashes on demand.
//! - One retention regime (`retention.rs`): holds, header files and `local/` refs root objects;
//!   all else is cache, kept for a TTL after its last use and evicted least recently used first,
//!   one checkpoint's lane whole, when the disk runs low. GC marks and sweeps (`gc.rs`) what is older than the grace, so
//!   whatever newly references an object makes it young first: `put` and `reuse` touch it.
//! - Processes share a store with no leases, markers or boot-time rehash: a torn write never has
//!   a name, and an open descriptor outlives an unlink.
//! - A fetch's bytes keep their place in `tmp/` when it is cut or killed ([`Store::partial`]): the
//!   next fetch of the object takes them up, and the object's digest judges them with the rest.

pub mod checkpoint;
#[doc(hidden)]
pub mod file;
mod folder;
pub use folder::{copy_checked, files as folder_files};
mod gc;
pub use gc::{Collected, Evicted, RemovedModel, RetiredObjects};
mod records;
pub mod retention;
pub mod writer;
pub use writer::{
    BudgetCategory, DiskBudget, LeaseId, LeaseRecord, ReconciliationReport, StoreWriter,
    StoreWriterOptions, WriterState, OWNER_LOCK,
};

pub use checkpoint::{
    component_weights_fingerprint, wanted, wanted_components, wanted_exact, wanted_filtered,
    Checkpoint, ObjectFetcher, ReadOnlyStore, ResidencyPolicy, Selection,
};
#[doc(hidden)]
pub use cozytensors::store::records::is_name;

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use platform::durable::{self, DiskClass, FileId};

use crate::err::{Code, Refusal};
use crate::format::{self, is_digest, ObjectRef};
use crate::sha256::{hex, Sha256};

/// [`crate::STORE_FORMAT`] as the store's `format` record.
/// The store format this TensorFS reads and writes (its `format` record).
pub(crate) const FORMAT: &str = "tensorfs.store/1";
const LAYOUT: [&str; 6] = ["blobs", "refs", "holds", "files", "uses", "tmp"];

/// How long an unreferenced object outlives its last write or reuse.
pub(crate) const GRACE: Duration = Duration::from_secs(3600);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Durability {
    /// Each object and record is flushed before it is named (local machines).
    Durable,
    /// Nothing is flushed (pods; owner ruling 2026-09-27, tfs-122): such a disk doesn't outlive its host's crash, and a
    /// process's own crash loses nothing the page cache holds. A record follows its objects in the filesystem's own order; no
    /// whole-filesystem flush runs, least of all under a store lock (cl-1202: one held others' locks for the whole download's
    /// backlog). Linux only, else `Durable`.
    Ephemeral,
}

impl Durability {
    /// What the filesystem under `path` calls for: ephemeral on tmpfs and overlay, else durable.
    pub(crate) fn of(path: &Path) -> Durability {
        match DiskClass::of(path) {
            DiskClass::Ephemeral => Durability::Ephemeral.supported(),
            _ => Durability::Durable,
        }
    }

    fn supported(self) -> Durability {
        if cfg!(target_os = "linux") {
            self
        } else {
            Durability::Durable
        }
    }
}

/// Why a store operation failed: I/O, a full disk, an absent or mismatched object, a bad document.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{op} {}: {source}", path.display())]
    Io {
        op: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("{op} {}: the disk is full", path.display())]
    Full { op: &'static str, path: PathBuf },
    /// What is left to evict is in use: `incoming` bytes don't fit beside the reserve.
    #[error("admit {}: the disk is full: {} more need room, and it has {} free past its {} reserve; what's left of its models is in use until the work holding it ends", path.display(), gc::size(*incoming), gc::size(free.saturating_sub(*reserve)), gc::size(*reserve))]
    Short { path: PathBuf, incoming: u64, free: u64, reserve: u64 },
    #[error("TensorFS object {0} is absent (not downloaded locally)")]
    Absent(String),
    #[error("expected {} ({} bytes), got {got}", expected.sha256, expected.length)]
    Mismatch { expected: ObjectRef, got: String },
    #[error("{}: {why}", path.display())]
    Invalid { path: PathBuf, why: String },
    #[error("STORE_BUSY: TensorFS store {} already has an active writer", path.display())]
    StoreBusy { path: PathBuf },
    #[error("STORE_RECONCILING: TensorFS store {} is reconciling boot leases; GC is blocked", path.display())]
    Reconciling { path: PathBuf },
    /// A document, or a tensor written or read, breaks cozytensors/1.
    #[error(transparent)]
    Format(#[from] format::Error),
}

impl Error {
    /// The refusal the fetch and import layers speak.
    pub fn refusal(self) -> Refusal {
        let code = match &self {
            Error::Io { source, .. } if source.kind() == io::ErrorKind::WouldBlock => Code::STORE_BUSY,
            Error::StoreBusy { .. } | Error::Reconciling { .. } => Code::STORE_BUSY,
            Error::Io { .. } => Code::IO_FAILED,
            Error::Full { .. } | Error::Short { .. } => Code::CAPACITY_EXHAUSTED,
            Error::Absent(_) => Code::OBJECT_ABSENT,
            Error::Mismatch { .. } => Code::OBJECT_ID_MISMATCH,
            Error::Invalid { .. } => Code::UNKNOWN_FORMAT,
            Error::Format(format::Error::UnknownScheme(_)) => Code::UNKNOWN_ENCODING,
            Error::Format(format::Error::Decode(_) | format::Error::Encode(_)) => Code::ENCODING_MISMATCH,
            Error::Format(format::Error::Format { .. }) => {
                Code::UNKNOWN_FORMAT
            }
            Error::Format(format::Error::Invalid(_)) => Code::TENSOR_SCHEMA_MISMATCH,
        };
        Refusal {
            code,
            detail: self.to_string(),
        }
    }
}

impl From<cozytensors::store::Error> for Error {
    fn from(err: cozytensors::store::Error) -> Self {
        match err {
            cozytensors::store::Error::Io { op, path, source } => fail(op, path)(source),
            cozytensors::store::Error::Absent(sha) => Error::Absent(sha),
            cozytensors::store::Error::Mismatch { expected, got } => {
                Error::Mismatch { expected, got }
            }
            cozytensors::store::Error::Invalid { path, why } => Error::Invalid { path, why },
            cozytensors::store::Error::Format(err) => Error::Format(err),
        }
    }
}

/// A result that fails with a store `Error`.
pub type Result<T> = std::result::Result<T, Error>;

#[doc(hidden)]
pub fn fail(op: &'static str, path: impl Into<PathBuf>) -> impl FnOnce(io::Error) -> Error {
    let path = path.into();
    move |source| match source.kind() {
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded => Error::Full { op, path },
        _ => Error::Io { op, path, source },
    }
}

fn platform(
    op: &'static str,
    path: impl Into<PathBuf>,
) -> impl FnOnce(platform::Error) -> Error {
    let path = path.into();
    move |error| fail(op, path)(error.into())
}

pub(crate) fn invalid(path: impl Into<PathBuf>, why: impl ToString) -> Error {
    Error::Invalid {
        path: path.into(),
        why: why.to_string(),
    }
}

/// `family/major[.minor]`: the same family and major as `want`.
pub(crate) fn same_major(tag: &str, want: &str) -> bool {
    fn split(tag: &str) -> Option<(&str, &str)> {
        let (family, version) = tag.split_once('/')?;
        Some((family, version.split('.').next()?))
    }
    split(tag).is_some() && split(tag) == split(want)
}

pub(crate) fn same_family(tag: &str, want: &str) -> bool {
    tag.split_once('/').map(|t| t.0) == want.split_once('/').map(|w| w.0)
}

/// A handle on the store at one root; clones share its sync, collection and reclaim state.
#[derive(Clone, Debug)]
pub struct Store {
    root: PathBuf,
    durability: Durability,
    grace: Duration,
    /// A cache: writes run its upkeep (expiry, eviction). An origin's (an endpoint's) never do.
    cache: bool,
    /// The collections this handle ran (`maintain`), counted under the lock that serializes them.
    collections: Arc<Mutex<u64>>,
    /// What frees the machine's garbage before this store evicts a model (`on_short`).
    reclaim: Arc<OnceLock<Reclaim>>,
    /// Shared boot-reconciliation gate and pinned leases owned by [`StoreWriter`].
    leases: Arc<Mutex<writer::LeaseGate>>,
}

/// What frees disk outside a store for bytes coming in, before it evicts a model.
struct Reclaim(Box<dyn Fn(u64) -> bool + Send + Sync>);

impl std::fmt::Debug for Reclaim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Reclaim")
    }
}

impl Store {
    /// Opens the store at `root`, creating it when `root` holds none.
    pub fn open(root: impl Into<PathBuf>) -> Result<Store> {
        Self::open_with_gate(root, Arc::new(Mutex::new(writer::LeaseGate::active())))
    }

    pub(crate) fn open_with_gate(root: impl Into<PathBuf>, leases: Arc<Mutex<writer::LeaseGate>>) -> Result<Store> {
        let root = root.into();
        fs::create_dir_all(&root).map_err(fail("create", &root))?;
        let root = platform::durable::canonical(&root).map_err(|e| fail("resolve", &root)(e.into()))?;
        let record = root.join("format");
        match fs::read(&record) {
            Ok(bytes) => {
                #[derive(serde::Deserialize)]
                struct Record {
                    format: String,
                }
                match serde_json::from_slice::<Record>(&bytes) {
                    Ok(found) if same_major(&found.format, FORMAT) => {}
                    _ => {
                        let found = String::from_utf8_lossy(&bytes);
                        return Err(invalid(&record, format!("is {found:?}, not {FORMAT}")));
                    }
                }
            }
            // Other files beside it (a mounted disk's `lost+found`) are not the store's business.
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let bytes = format!("{{\"format\":\"{FORMAT}\"}}");
                durable::replace(&record, bytes.as_bytes(), 0o644)
                    .map_err(platform("write", &record))?;
            }
            Err(error) => return Err(fail("read", &record)(error)),
        }
        for dir in LAYOUT {
            let path = root.join(dir);
            fs::create_dir_all(&path).map_err(fail("create", &path))?;
        }
        let store = Store {
            durability: Durability::of(&root),
            grace: GRACE,
            root,
            cache: true,
            collections: Arc::default(),
            reclaim: Arc::default(),
            leases,
        };
        store.convert_legacy_refs()?;
        Ok(store)
    }

    pub(super) fn ensure_not_reconciling(&self) -> Result<()> {
        if self.leases.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_reconciling() {
            return Err(Error::Reconciling { path: self.root.clone() });
        }
        Ok(())
    }
    pub(super) fn leased_digests(&self) -> std::collections::BTreeSet<String> {
        self.leases.lock().unwrap_or_else(std::sync::PoisonError::into_inner).leased_digests()
    }

    /// Open an existing store root strictly read-only via [`cozytensors::store::ReadOnlyStore`]
    /// (`tfs-315`): zero writes, zero lockfiles (`holds/gc.lock`), works on `chmod 0555` dirs.
    pub fn open_read_only(root: impl Into<PathBuf>) -> Result<ReadOnlyStore> {
        ReadOnlyStore::open(root)
    }

    /// Frees the machine's own garbage before this handle (and its clones) evicts a model:
    /// `reclaim(incoming)` runs when an admit of `incoming` bytes finds the disk short; true when it let go of anything. It
    /// returns once what it let go has left this store's holds (a process it ended has exited), so the admit collects once
    /// after it, never waiting on its own. Set once.
    pub fn on_short(&self, reclaim: impl Fn(u64) -> bool + Send + Sync + 'static) {
        let _ = self.reclaim.set(Reclaim(Box::new(reclaim)));
    }

    /// This store as an origin, a directory endpoint's: nothing it holds is cache, so its writes
    /// never expire or evict anything (`maintain`).
    pub fn origin(mut self) -> Store {
        self.cache = false;
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Hold explicit object SHA-256 digests (`<hex>` or `sha256:<hex>`) against GC and LRU eviction
    /// until the returned [`retention::Hold`] drops.
    pub fn hold_digests(&self, digests: impl IntoIterator<Item = String>) -> Result<Arc<retention::Hold>> {
        let mut normalized = std::collections::BTreeSet::new();
        for raw in digests {
            let sha = normalize_digest(&raw);
            self.blob(sha)?;
            normalized.insert(sha.to_owned());
        }
        retention::Hold::new(self, normalized)
    }

    /// Hold a checkpoint manifest (header or commit tree digest) and its full closure against GC
    /// and LRU eviction until the returned [`retention::Hold`] drops.
    pub fn hold_checkpoint(&self, raw: &str) -> Result<Arc<retention::Hold>> {
        let _fence = retention::acquire(self)?;
        let sha = normalize_digest(raw);
        self.blob(sha)?;
        let mut digests = std::collections::BTreeSet::new();
        digests.insert(sha.to_owned());
        if let Ok((length, _)) = self.blob_length(sha) {
            let root = ObjectRef { sha256: sha.to_owned(), length };
            for obj in self.closure(&root)? {
                digests.insert(obj.sha256);
            }
        }
        retention::Hold::new(self, digests)
    }

    /// Hold a checkpoint manifest together with the selected components' chunks and companion assets
    /// against GC and LRU eviction until the returned [`retention::Hold`] drops.
    pub fn hold_components(&self, raw: &str, components: &[String]) -> Result<Arc<retention::Hold>> {
        let _fence = retention::acquire(self)?;
        let sha = normalize_digest(raw);
        self.blob(sha)?;
        let mut digests = std::collections::BTreeSet::new();
        digests.insert(sha.to_owned());
        if let Some((header_ref, header, tree_files)) = self.read_manifest_header(sha)? {
            digests.insert(header_ref.sha256);
            for file in tree_files {
                digests.insert(file.sha256);
            }
            let query = (!components.is_empty()).then_some(components);
            for obj in wanted(&header, query)? {
                digests.insert(obj.sha256);
            }
        }
        retention::Hold::new(self, digests)
    }

    /// Run a synchronous GC pass under the store's exclusive GC fence.
    ///
    /// Never deletes any object pinned by a live [`retention::Hold`], file root, or `local/` ref.
    pub fn collect_garbage(&self, need: u64, older_than: Duration) -> Result<Collected> {
        if !self.cache {
            return Ok(Collected::default());
        }
        let _fence = retention::exclusive(self)?;
        let mut collections = self
            .collections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let collected = self.collect_locked(need, older_than)?;
        *collections += 1;
        Ok(collected)
    }

    fn blob_length(&self, sha256: &str) -> Result<(u64, PathBuf)> {
        let path = self.blob(sha256)?;
        let file = self.open_blob(sha256)?;
        let length = file.metadata().map_err(fail("stat", &path))?.len();
        Ok((length, path))
    }

    /// Read a checkpoint header (or commit tree -> header) by digest without failing when the
    /// manifest blob itself is not yet downloaded locally (`Ok(None)` on `Error::Absent`).
    pub(crate) fn read_manifest_header(
        &self,
        sha256: &str,
    ) -> Result<Option<(ObjectRef, format::Header, Vec<ObjectRef>)>> {
        let path = self.blob(sha256)?;
        let mut file = match self.open_blob(sha256) {
            Ok(file) => file,
            Err(Error::Absent(_)) => return Ok(None),
            Err(other) => return Err(other),
        };
        let length = file.metadata().map_err(fail("stat", &path))?.len();
        if length > gc::MAX_DOCUMENT {
            return Err(invalid(
                &path,
                format!("checkpoint manifest exceeds {} bytes", gc::MAX_DOCUMENT),
            ));
        }
        let mut bytes = Vec::with_capacity(length as usize);
        file.read_to_end(&mut bytes).map_err(fail("read", &path))?;
        drop(file);
        if bytes.first() == Some(&b'{') {
            if let Ok(tree) = format::Tree::from_json(&bytes) {
                let header_ref = tree.header()?.1.clone();
                let header_bytes = match self.read(&header_ref) {
                    Ok(b) => b,
                    Err(Error::Absent(_)) => return Ok(None),
                    Err(other) => return Err(other),
                };
                let header = format::Header::from_cbor(&header_bytes)?;
                let files = tree.files.values().cloned().collect();
                return Ok(Some((header_ref, header, files)));
            }
        }
        let header = format::Header::from_cbor(&bytes)?;
        let header_ref = ObjectRef {
            sha256: sha256.to_owned(),
            length: bytes.len() as u64,
        };
        Ok(Some((header_ref, header, Vec::new())))
    }

    /// Where `object` lives. A malformed digest has no path.
    pub fn path(&self, object: &ObjectRef) -> Result<PathBuf> {
        self.blob(&object.sha256)
    }

    fn blob(&self, sha256: &str) -> Result<PathBuf> {
        if !is_digest(sha256) {
            return Err(invalid(
                &self.root,
                format!("{sha256:?} is not a sha256 digest"),
            ));
        }
        Ok(self.object_path(sha256))
    }

    /// Where the object `sha256`, a digest already checked, lives.
    #[doc(hidden)]
    pub fn object_path(&self, sha256: &str) -> PathBuf {
        (self.root.join("blobs").join(&sha256[..2]).join(&sha256[2..4])).join(sha256)
    }

    /// The one door. Bytes written to the [`Admission`] become an object at
    /// [`Admission::finish`]; with `expect`, any other bytes are refused.
    #[doc(hidden)]
    pub fn admit(&self, expect: Option<&ObjectRef>) -> Result<Admission> {
        if let Some(expect) = expect {
            self.path(expect)?;
        }
        let incoming = expect.map_or(0, |object| object.length);
        if incoming == 0 && !self.maintain(0)? {
            return Err(self.short(0));
        }
        let (temp, file) = self.temp("put")?;
        if incoming > 0 {
            if let Err(error) = self.take_room(&file, &temp, incoming, incoming) {
                let _ = fs::remove_file(&temp);
                return Err(error);
            }
        }
        platform::lock::share(&file).map_err(platform("lock", &temp))?;
        Ok(Admission {
            store: self.clone(),
            expect: expect.cloned(),
            temp,
            file: Some(file),
            hash: Sha256::new(),
            length: 0,
            over: false,
            synced: false,
            paced: durable::Paced::default(),
        })
    }

    /// `object` for a fetch, which writes each range at its offset and can be cut at any moment, a kill
    /// included ([`Partial`]). One that another fetch holds is left to it, and this one keeps nothing: a
    /// cancelled fetch's commit holds it a moment after the next run claims the object (gate 41991226171).
    pub fn partial(&self, object: &ObjectRef) -> Result<Partial> {
        self.path(object)?;
        let fallback = || -> Result<(PathBuf, File, Option<File>, bool)> {
            let (temp, file) = self.temp("put")?;
            if let Err(error) = platform::lock::share(&file) {
                drop(file);
                let _ = fs::remove_file(&temp);
                return Err(platform("lock", &temp)(error));
            }
            Ok((temp, file, None, false))
        };
        let temp = self.root.join("tmp").join(format!("partial-{}", object.sha256));
        let (temp, file, mut journal, keep) = match partial(&temp) {
            Some((file, found)) => {
                let jpath = journal_path(&temp);
                match open_journal(&jpath, !found)? {
                    Some(journal) => (temp, file, Some(journal), true),
                    None => {
                        drop(file);
                        fallback()?
                    }
                }
            }
            None => fallback()?,
        };
        let held = match journal.as_mut() {
            Some(journal) => {
                let held = read_held(journal, object.length);
                journal.seek(SeekFrom::End(0)).map_err(fail("seek", journal_path(&temp)))?;
                held
            }
            None => Vec::new(),
        };
        let incoming = object.length - held.iter().map(|(a, b)| b - a).sum::<u64>();
        // A cut fetch's own bytes stay for the next (`keep`); this one's leave nothing.
        if let Err(error) = self.take_room(&file, &temp, object.length, incoming) {
            if !keep {
                drop(file);
                let _ = fs::remove_file(&temp);
            }
            return Err(error);
        }
        file.set_len(object.length).map_err(fail("size", &temp))?;
        Ok(Partial { store: self.clone(), object: object.clone(), temp, file: Some(file), journal: journal.map(|j| Arc::new(Mutex::new(j))), held: Arc::new(Mutex::new(held)), keep })
    }

    /// `length` bytes of `file` (at `temp`), `incoming` of them new, taken on the disk now, so admissions at once never
    /// count the same free bytes. While the disk can't take them, the cache makes room (`maintain`: idle models least
    /// recently used first, never one in use) and they're asked again; refused only when nothing more can go.
    fn take_room(&self, file: &File, temp: &Path, length: u64, incoming: u64) -> Result<()> {
        for _ in 0..8 {
            if !self.maintain(incoming)? {
                return Err(self.short(incoming));
            }
            match allocate(file, length) {
                Ok(()) => return Ok(()),
                Err(error) if matches!(error.kind(), io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded) => continue,
                Err(error) => return Err(fail("allocate", temp)(error)),
            }
        }
        Err(self.short(incoming))
    }

    /// The refusal of `incoming` bytes the cache couldn't make room for, with the disk's numbers.
    fn short(&self, incoming: u64) -> Error {
        match retention::room_on(&self.root) {
            Ok((free, reserve)) => Error::Short { path: self.root.clone(), incoming, free, reserve },
            Err(_) => Error::Full { op: "admit", path: self.root.clone() },
        }
    }

    /// Admits everything `src` yields. With `expect`, an object already here is reused without
    /// reading `src`.
    pub fn put(&self, mut src: impl Read, expect: Option<&ObjectRef>) -> Result<ObjectRef> {
        if let Some(expect) = expect {
            if self.reuse(expect)? {
                return Ok(expect.clone());
            }
        }
        let mut admission = self.admit(expect)?;
        let mut buffer = vec![0; 1 << 20];
        loop {
            let n = match src.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => n,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(fail("read source for", &admission.temp)(error)),
            };
            if let Err(error) = admission.write_all(&buffer[..n]) {
                return Err(admission.refusal(error));
            }
        }
        admission.finish()
    }

    pub fn put_bytes(&self, bytes: &[u8]) -> Result<ObjectRef> {
        self.put(bytes, None)
    }

    /// Whether `object` is here whole, without touching it: a look (a listing), not a use.
    pub fn holds(&self, object: &ObjectRef) -> bool {
        self.path(object).is_ok_and(|path| fs::metadata(path).is_ok_and(|m| m.len() == object.length))
    }

    /// True when `object` is here whole, and then it is young for GC: call it before referencing
    /// an object this process did not just put. The one presence check (offline reads, the
    /// Fetcher, admission): when the on-disk length differs from `object.length`, hash the blob
    /// first. If its bytes match `object.sha256`, the caller's length is wrong — leave the valid
    /// blob untouched and return [`Error::Mismatch`]. Only remove a genuinely corrupt blob whose
    /// bytes fail their own digest and that is not currently leased.
    pub fn reuse(&self, object: &ObjectRef) -> Result<bool> {
        let Some(mut file) = self.young(&object.sha256)? else {
            return Ok(false);
        };
        let path = self.path(object)?;
        let length = file.metadata().map_err(fail("stat", &path))?.len();
        if length == object.length {
            return Ok(true);
        }
        let actual = hash_file(&mut file, &path)?;
        if actual.sha256 == object.sha256 {
            if actual.length == object.length {
                return Ok(true);
            }
            return Err(Error::Mismatch {
                expected: object.clone(),
                got: format!("{} ({} bytes)", actual.sha256, actual.length),
            });
        }
        let corrupt_id = FileId::of(&file).ok();
        drop(file);
        // Avoid failing with STORE_BUSY when called under an active shared fence
        // (such as `Store::retain`) or while another reader holds the fence.
        let Some(_fence) = retention::try_collect(self)? else {
            return Ok(false);
        };
        if self.holders_except(None, false)?.contains_key(&object.sha256) {
            return Ok(false);
        }
        // An admission can replace the damaged instance while this reader waits for GC.
        match fs::metadata(&path) {
            Ok(meta) if meta.len() == object.length => return Ok(true),
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(err) => return Err(fail("stat", &path)(err)),
        }
        if corrupt_id.is_none_or(|id| FileId::at(&path).ok() != Some(id)) {
            let mut replacement = match File::open(&path) {
                Ok(file) => file,
                Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
                Err(err) => return Err(fail("open", &path)(err)),
            };
            let got = hash_file(&mut replacement, &path)?;
            if got.sha256 == object.sha256 {
                return if got.length == object.length {
                    Ok(true)
                } else {
                    Err(Error::Mismatch {
                        expected: object.clone(),
                        got: format!("{} ({} bytes)", got.sha256, got.length),
                    })
                };
            }
        }
        match fs::remove_file(&path) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(fail("remove", &path)(error)),
            _ => self.stamp_eviction().map(|()| false),
        }
    }

    /// Opens blob `sha256` with GC trash recovery and acquires a shared lock.
    pub(super) fn open_blob(&self, sha256: &str) -> Result<File> {
        let path = self.blob(sha256)?;
        // One a sweep is moving right now still reads, from GC's trash.
        let opened = File::open(&path)
            .or_else(|_| File::open(self.trash(sha256)))
            .or_else(|_| File::open(&path));
        let file = match opened {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(Error::Absent(sha256.to_owned()))
            }
            Err(error) => return Err(fail("open", &path)(error)),
        };
        file.lock_shared().map_err(fail("lock", &path))?;
        Ok(file)
    }

    /// Opens `object` to read. Its bytes were verified when admitted.
    pub fn file(&self, object: &ObjectRef) -> Result<File> {
        let path = self.path(object)?;
        let file = self.open_blob(&object.sha256)?;
        let length = file.metadata().map_err(fail("stat", &path))?.len();
        if length != object.length {
            return Err(Error::Mismatch {
                expected: object.clone(),
                got: format!("{length} bytes on disk"),
            });
        }
        Ok(file)
    }

    pub fn read(&self, object: &ObjectRef) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(object.length as usize);
        let path = self.path(object)?;
        self.file(object)?
            .read_to_end(&mut bytes)
            .map_err(fail("read", &path))?;
        Ok(bytes)
    }

    #[doc(hidden)]
    pub fn flushes(&self) -> bool {
        self.durability == Durability::Durable
    }

    fn temp(&self, kind: &str) -> Result<(PathBuf, File)> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = self
                .root
                .join("tmp")
                .join(format!("{kind}-{}-{n}", std::process::id()));
            // Readable: a partial's commit hashes what it wrote from this file.
            match OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
                Ok(file) => return Ok((path, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(fail("create", &path)(error)),
            }
        }
    }

    /// Where a sweep moves an object before it decides (`gc.rs`).
    fn trash(&self, sha256: &str) -> PathBuf {
        self.root.join("tmp").join("gc").join(sha256)
    }

    /// Opens object `sha256` and makes it young; `None` when it is gone. One a sweep is moving
    /// right now is taken back from GC's trash. It is held only once, after the touch, its name
    /// names it again: a sweep that moves it from then on finds it young and puts it back.
    fn young(&self, sha256: &str) -> Result<Option<File>> {
        let blob = self.blob(sha256)?;
        let trash = self.trash(sha256);
        loop {
            let file = match touch(&blob)? {
                Some(file) => file,
                None => match touch(&trash)? {
                    Some(file) => match fs::rename(&trash, &blob) {
                        Err(error) if error.kind() != io::ErrorKind::NotFound => {
                            return Err(fail("restore", &blob)(error))
                        }
                        _ => file,
                    },
                    None => match touch(&blob)? {
                        Some(file) => file,
                        None => return Ok(None),
                    },
                },
            };
            let named = match FileId::at(&blob).map_err(io::Error::from) {
                Ok(id) => FileId::of(&file).map_err(platform("stat", &blob))? == id,
                Err(error) if error.kind() == io::ErrorKind::NotFound => false,
                Err(error) => return Err(fail("stat", &blob)(error)),
            };
            if named {
                return Ok(Some(file));
            }
        }
    }

    /// Names a finished temp `blob` of `object`, unless a whole copy is there already, which is
    /// kept young; a damaged one is replaced.
    fn install(&self, temp: &Path, blob: &Path, object: &ObjectRef) -> Result<()> {
        if self.reuse(object)? {
            let _ = fs::remove_file(temp);
            return Ok(());
        }
        let shard = blob.parent().expect("a blob has a shard");
        let created = !shard.is_dir();
        if created {
            fs::create_dir_all(shard).map_err(fail("create", shard))?;
        }
        fs::rename(temp, blob).map_err(fail("rename into", blob))?;
        if !self.flushes() {
            return Ok(());
        }
        if created {
            let parent = shard.parent().expect("a shard has a parent");
            sync_dir(parent.parent().expect("blobs/<aa> has a parent"))?;
            sync_dir(parent)?;
        }
        sync_dir(shard)
    }

    /// Replaces the record at `path` by a temp and a rename; `flush` makes it durable first.
    fn commit(&self, path: &Path, bytes: &[u8], flush: bool) -> Result<()> {
        let flush = flush && self.flushes();
        let (temp, mut file) = self.temp("record")?;
        platform::lock::share(&file).map_err(platform("lock", &temp))?;
        let written = file
            .write_all(bytes)
            .and_then(|()| if flush { file.sync_data() } else { Ok(()) });
        if let Err(error) = written {
            let _ = fs::remove_file(&temp);
            return Err(fail("write", &temp)(error));
        }
        let dir = path.parent().expect("a record has a directory");
        let created = !dir.is_dir();
        if created {
            fs::create_dir_all(dir).map_err(fail("create", dir))?;
        }
        if let Err(error) = fs::rename(&temp, path) {
            let _ = fs::remove_file(&temp);
            return Err(fail("rename into", path)(error));
        }
        if flush {
            if created {
                sync_dir(dir.parent().expect("a record directory has a parent"))?;
            }
            sync_dir(dir)?;
        }
        Ok(())
    }

    fn remove_record(&self, path: &Path) -> Result<bool> {
        match fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(fail("remove", path)(error)),
        }
        if self.flushes() {
            sync_dir(path.parent().expect("a record has a directory"))?;
        }
        Ok(true)
    }
}

/// `tmp/partial-<sha256>` for one fetch to write, locked until it closes, and whether it was there
/// already. None: another fetch has it, or it can't be had. It may have been finished or swept
/// between the open and the lock, so what is locked must still be what the name names.
fn partial(path: &Path) -> Option<(File, bool)> {
    loop {
        let open = |new| OpenOptions::new().read(true).write(true).create_new(new).open(path);
        let (file, found) = match open(true) {
            Ok(file) => (file, false),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => match open(false) {
                Ok(file) => (file, true),
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(_) => return None,
            },
            Err(_) => return None,
        };
        if !matches!(platform::lock::try_claim(&file), Ok(true)) {
            return None;
        }
        match (FileId::of(&file), FileId::at(path)) {
            (Ok(held), Ok(named)) if held == named => return Some((file, found)),
            (Ok(_), Ok(_)) | (_, Err(_)) => continue,
            (Err(_), _) => return None,
        }
    }
}

/// Opens and exclusively claims `path` (`tmp/partial-<sha256>.held`), verifying it still names the
/// same inode. When `fresh`, any stale journal left by a previously unlinked partial is truncated
/// to zero after the lock and inode check succeed. `Ok(None)`: another holder currently claims it.
fn open_journal(path: &Path, fresh: bool) -> Result<Option<File>> {
    for _ in 0..8 {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(fail("open", path))?;
        if !platform::lock::try_claim(&file).map_err(platform("lock", path))? {
            return Ok(None);
        }
        match (FileId::of(&file), FileId::at(path)) {
            (Ok(held), Ok(named)) if held == named => {
                if fresh {
                    file.set_len(0).map_err(fail("truncate", path))?;
                }
                return Ok(Some(file));
            }
            (Ok(_), Ok(_)) | (_, Err(_)) => continue,
            (Err(error), _) => return Err(platform("stat", path)(error)),
        }
    }
    Ok(None)
}

/// Bytes on their way into the store. Dropped unfinished, it leaves nothing behind.
#[doc(hidden)]
pub struct Admission {
    store: Store,
    expect: Option<ObjectRef>,
    temp: PathBuf,
    file: Option<File>,
    hash: Sha256,
    length: u64,
    over: bool,
    synced: bool,
    paced: durable::Paced,
}

impl Admission {
    /// Flush pending temp-file data to disk before entering a retention acquisition fence so
    /// parallel admissions overlap `fdatasync` without holding the fence across disk I/O.
    pub fn sync_data(&mut self) -> Result<()> {
        if self.store.flushes() && !self.synced {
            let file = self
                .file
                .as_ref()
                .expect("an admission has its file until it finishes");
            file.sync_data().map_err(fail("sync", &self.temp))?;
            self.synced = true;
        }
        Ok(())
    }

    /// Hashes, checks, flushes and names the bytes written. Whatever the end, they stay nowhere else.
    pub fn finish(mut self) -> Result<ObjectRef> {
        let got = ObjectRef {
            length: self.length,
            sha256: hex(&std::mem::take(&mut self.hash).finish()),
        };
        if let Some(expect) = &self.expect {
            if *expect != got {
                return Err(Error::Mismatch {
                    expected: expect.clone(),
                    got: format!("{} ({} bytes)", got.sha256, got.length),
                });
            }
        }
        let file = self
            .file
            .take()
            .expect("an admission has its file until it finishes");
        if self.store.flushes() && !self.synced {
            file.sync_data().map_err(fail("sync", &self.temp))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o444))
                .map_err(fail("protect", &self.temp))?;
        }
        drop(file);
        let blob = self.store.blob(&got.sha256)?;
        self.store.install(&self.temp, &blob, &got)?;
        Ok(got)
    }

    fn refusal(&self, error: io::Error) -> Error {
        match (&self.expect, self.over) {
            (Some(expect), true) => Error::Mismatch {
                expected: expect.clone(),
                got: "more bytes".into(),
            },
            _ => fail("write", &self.temp)(error),
        }
    }
}

impl Write for Admission {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if let Some(expect) = &self.expect {
            if self.length + bytes.len() as u64 > expect.length {
                self.over = true;
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "longer than the expected object",
                ));
            }
        }
        let file = self
            .file
            .as_mut()
            .expect("an admission has its file until it finishes");
        let n = file.write(bytes)?;
        if n > 0 {
            self.synced = false;
        }
        self.paced.wrote(file, self.length, n as u64);
        self.hash.update(&bytes[..n]);
        self.length += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        self.file.take();
        let _ = fs::remove_file(&self.temp);
    }
}

/// An object a fetch or an upload writes at its offsets (`tmp/partial-<sha256>`, as long as the object),
/// kept across a cut or a kill: `.held` beside it records each stretch once written, so the next asks
/// only for the rest. Nothing is hashed until commit, which reads the whole file back: only the object's digest
/// lets it in, and wrong bytes leave nothing kept.
pub struct Partial {
    store: Store,
    object: ObjectRef,
    temp: PathBuf,
    file: Option<File>,
    journal: Option<Arc<Mutex<File>>>,
    held: Arc<Mutex<Vec<(u64, u64)>>>,
    /// Whether what it holds outlives it.
    keep: bool,
}

/// Flush batched `.held` journal stretches every 16 MiB (or on `flush()` / `Drop`).
const JOURNAL_BATCH: u64 = 16 << 20;

/// Bytes written at their offsets, each stretch recorded once written.
pub struct Stretch {
    file: File,
    journal: Option<Arc<Mutex<File>>>,
    held: Arc<Mutex<Vec<(u64, u64)>>>,
    path: PathBuf,
    paced: durable::Paced,
    /// Unflushed contiguous stretch pending write to `.held`.
    pending: Option<(u64, u64)>,
}

impl Stretch {
    /// `bytes` at `at`, the stretch recorded once written.
    pub fn write_at(&mut self, at: u64, bytes: &[u8]) -> crate::err::Result<()> {
        write_all_at(&self.file, bytes, at).map_err(|error| fail("write", &self.path)(error).refusal())?;
        self.paced.wrote(&self.file, at, bytes.len() as u64);
        if bytes.is_empty() {
            return Ok(());
        }
        let end = at + bytes.len() as u64;
        {
            let mut held = self.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            record_stretch(&mut held, at, end);
        }
        if self.journal.is_some() {
            match self.pending {
                Some((s, e)) if at <= e && end >= s => {
                    self.pending = Some((s.min(at), e.max(end)));
                }
                Some(_) => {
                    self.flush()?;
                    self.pending = Some((at, end));
                }
                None => self.pending = Some((at, end)),
            }
            if self.pending.is_some_and(|(s, e)| e - s >= JOURNAL_BATCH) {
                self.flush()?;
            }
        }
        Ok(())
    }

    /// Writes any batched stretch to the `.held` journal.
    pub fn flush(&mut self) -> crate::err::Result<()> {
        let Some((start, end)) = self.pending.take() else {
            return Ok(());
        };
        if let Some(journal) = &self.journal {
            let mut journal = journal.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            writeln!(journal, "{start} {end}")
                .map_err(|error| fail("write", journal_path(&self.path))(error).refusal())?;
        }
        Ok(())
    }
}

impl Drop for Stretch {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

impl Partial {
    /// What it holds now, an earlier one's bytes and this one's writes: sorted, disjoint `[start, end)`
    /// stretches. `commit` judges them all.
    pub fn held(&self) -> Vec<(u64, u64)> {
        self.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// A writer of bytes at their offsets, one per request.
    pub fn writer(&self) -> crate::err::Result<Stretch> {
        let file = self.file.as_ref().expect("a partial has its file until it commits").try_clone().map_err(|error| fail("open", &self.temp)(error).refusal())?;
        Ok(Stretch { file, journal: self.journal.clone(), held: self.held.clone(), path: self.temp.clone(), paced: durable::Paced::default(), pending: None })
    }

    /// Unlinks the `.held` journal while still owning its lock (Unix) or after verifying
    /// file identity (Windows) so we never delete a concurrent fetcher's freshly created journal.
    fn remove_journal(&mut self) {
        let Some(journal) = self.journal.take() else {
            return;
        };
        let jpath = journal_path(&self.temp);
        match Arc::try_unwrap(journal) {
            Ok(mutex) => {
                let file = mutex.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
                unlink_locked(&jpath, file);
            }
            Err(arc) => {
                #[cfg(not(windows))]
                {
                    let guard = arc.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if FileId::of(&guard).ok().zip(FileId::at(&jpath).ok()).is_some_and(|(a, b)| a == b) {
                        let _ = fs::remove_file(&jpath);
                    }
                    drop(guard);
                }
                #[cfg(windows)]
                {
                    drop(arc);
                }
            }
        }
    }

    /// Hashes what was written and installs it: only the object's digest lets it in.
    pub fn commit(mut self) -> crate::err::Result<()> {
        let mut file = self.file.take().expect("a partial has its file until it commits");
        let hashed = (|| -> io::Result<ObjectRef> {
            file.seek(SeekFrom::Start(0))?;
            let (mut hash, mut length, mut buffer) = (Sha256::new(), 0u64, vec![0; 1 << 20]);
            loop {
                let n = match file.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(error),
                };
                hash.update(&buffer[..n]);
                length += n as u64;
            }
            Ok(ObjectRef { length, sha256: hex(&hash.finish()) })
        })();
        let got = match hashed {
            Ok(got) => got,
            Err(error) => {
                if !self.keep {
                    self.remove_journal();
                    unlink_locked(&self.temp, file);
                }
                return Err(fail("read", &self.temp)(error).refusal());
            }
        };
        if got != self.object {
            // Wrong bytes are as suspect as what an earlier fetch kept: nothing stays.
            // Unlink while still holding the locks so a concurrent fetcher's fresh files are safe.
            self.remove_journal();
            unlink_locked(&self.temp, file);
            let expected = self.object.clone();
            return Err(Error::Mismatch { expected, got: format!("{} ({} bytes)", got.sha256, got.length) }.refusal());
        }
        let prep = (|| -> Result<PathBuf> {
            if self.store.flushes() {
                file.sync_data().map_err(fail("sync", &self.temp))?;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                file.set_permissions(fs::Permissions::from_mode(0o444)).map_err(fail("protect", &self.temp))?;
            }
            self.store.blob(&got.sha256)
        })();
        let blob = match prep {
            Ok(blob) => blob,
            Err(error) => {
                self.remove_journal();
                unlink_locked(&self.temp, file);
                return Err(error.refusal());
            }
        };
        // Unlink `.held` before releasing `file` / installing so no concurrent fetcher can
        // observe a renamed `self.temp` beside a stale journal or lose its own fresh journal.
        self.remove_journal();
        #[cfg(not(windows))]
        let installed = {
            let res = self.store.install(&self.temp, &blob, &got);
            if res.is_err() {
                unlink_locked(&self.temp, file);
            } else {
                // `install` already renamed `self.temp` into `blobs/` (or removed it on reuse):
                // never unlink `self.temp` after unlocking.
                drop(file);
            }
            res
        };
        #[cfg(windows)]
        let installed = {
            let file_id = FileId::of(&file).ok();
            drop(file);
            let res = self.store.install(&self.temp, &blob, &got);
            if res.is_err() && file_id.is_some_and(|id| FileId::at(&self.temp).ok() == Some(id)) {
                let _ = fs::remove_file(&self.temp);
            }
            res
        };
        installed.map_err(Error::refusal)
    }
}

impl Drop for Partial {
    fn drop(&mut self) {
        if !self.keep {
            self.remove_journal();
            if let Some(file) = self.file.take() {
                unlink_locked(&self.temp, file);
            }
        } else {
            self.file.take();
            self.journal.take();
        }
    }
}

/// Unlinks `path` only if it still names `file`, while keeping `file` locked on Unix (and
/// checking `FileId` after closing on Windows where open handles cannot be unlinked).
fn unlink_locked(path: &Path, file: File) {
    #[cfg(not(windows))]
    {
        if FileId::of(&file).ok().zip(FileId::at(path).ok()).is_some_and(|(a, b)| a == b) {
            let _ = fs::remove_file(path);
        }
        drop(file);
    }
    #[cfg(windows)]
    {
        let id = FileId::of(&file).ok();
        drop(file);
        if id.is_some_and(|held| FileId::at(path).ok() == Some(held)) {
            let _ = fs::remove_file(path);
        }
    }
}

/// Where a partial records the stretches it holds.
pub(super) fn journal_path(temp: &Path) -> PathBuf {
    let mut name = temp.as_os_str().to_owned();
    name.push(".held");
    name.into()
}

/// The stretches a journal records, merged, within `length`. A torn last line is ignored.
fn read_held(mut journal: &File, length: u64) -> Vec<(u64, u64)> {
    let mut text = String::new();
    let _ = journal.read_to_string(&mut text);
    let stretches = text
        .lines()
        .filter_map(|line| {
            let (a, b) = line.split_once(' ')?;
            Some((a.parse().ok()?, b.parse::<u64>().ok()?.min(length)))
        })
        .collect();
    merged(stretches)
}

/// `stretches` sorted, those that touch as one.
fn merged(mut stretches: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    stretches.retain(|(a, b)| a < b);
    stretches.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, b) in stretches {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    merged
}

/// Inserts `[a, b)` into `held` (sorted, disjoint, touching intervals merged) without re-sorting.
fn record_stretch(held: &mut Vec<(u64, u64)>, a: u64, b: u64) {
    if a >= b {
        return;
    }
    if let Some(last) = held.last_mut() {
        if a <= last.1 && a >= last.0 {
            last.1 = last.1.max(b);
            return;
        }
        if a > last.1 {
            held.push((a, b));
            return;
        }
    }
    let i = held.partition_point(|&(_, end)| end < a);
    let (mut start, mut end, mut j) = (a, b, i);
    while j < held.len() && held[j].0 <= end {
        start = start.min(held[j].0);
        end = end.max(held[j].1);
        j += 1;
    }
    if j == i {
        held.insert(i, (start, end));
    } else {
        held[i] = (start, end);
        if j > i + 1 {
            held.drain(i + 1..j);
        }
    }
}

#[cfg(unix)]
fn write_all_at(file: &File, bytes: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, at)
}

#[cfg(windows)]
fn write_all_at(file: &File, mut bytes: &[u8], mut at: u64) -> io::Result<()> {
    while !bytes.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(file, bytes, at)?;
        if n == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        (bytes, at) = (&bytes[n..], at + n as u64);
    }
    Ok(())
}

pub(crate) fn sync_dir(dir: &Path) -> Result<()> {
    durable::sync_dir(dir).map_err(platform("sync directory", dir))
}

impl Store {
    /// Claims `object`'s download among everything sharing this store, until the claim drops. None:
    /// another holds it now. A lock on `tmp/fetching-<sha256>`, which an exit lets go. A claim that can't be made is no
    /// reason to wait: the worst of one is a second download.
    pub fn claim(&self, object: &ObjectRef) -> Option<Box<dyn Send + Sync>> {
        struct Claim(Option<File>, PathBuf);
        impl Drop for Claim {
            fn drop(&mut self) {
                #[cfg(windows)]
                self.0.take();
                let _ = fs::remove_file(&self.1);
                #[cfg(not(windows))]
                self.0.take();
            }
        }
        let path = self.root.join("tmp").join(format!("fetching-{}", object.sha256));
        for _ in 0..64 {
            let Ok(file) = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path) else {
                return Some(Box::new(()));
            };
            match platform::lock::try_claim(&file) {
                Ok(false) => return None,
                Err(_) => return Some(Box::new(())),
                Ok(true) => match (FileId::of(&file), FileId::at(&path)) {
                    (Ok(held), Ok(named)) if held == named => return Some(Box::new(Claim(Some(file), path))),
                    (Ok(_), Ok(_)) | (_, Err(_)) => continue,
                    (Err(_), _) => return Some(Box::new(Claim(Some(file), path))),
                },
            }
        }
        Some(Box::new(()))
    }

    /// Blocking counterpart to [`Store::claim`]: waits in the kernel on the `fetching-<sha256>`
    /// file lock until any other process downloading `object` finishes or exits (tfs-311: event,
    /// not a 250 ms poll).
    pub fn claim_blocking(&self, object: &ObjectRef) -> Box<dyn Send + Sync> {
        struct Claim(Option<File>, PathBuf);
        impl Drop for Claim {
            fn drop(&mut self) {
                #[cfg(windows)]
                self.0.take();
                let _ = fs::remove_file(&self.1);
                #[cfg(not(windows))]
                self.0.take();
            }
        }
        let path = self.root.join("tmp").join(format!("fetching-{}", object.sha256));
        for _ in 0..64 {
            let Ok(file) = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path) else {
                return Box::new(());
            };
            if file.lock().is_err() {
                return Box::new(());
            }
            match (FileId::of(&file), FileId::at(&path)) {
                (Ok(held), Ok(named)) if held == named => return Box::new(Claim(Some(file), path)),
                (Ok(_), Ok(_)) | (_, Err(_)) => continue,
                (Err(_), _) => return Box::new(Claim(Some(file), path)),
            }
        }
        Box::new(())
    }
}

fn normalize_digest(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed.strip_prefix("sha256:").unwrap_or(trimmed)
}

/// Hashes `file` from offset 0 to EOF, returning its actual digest and byte length.
fn hash_file(file: &mut File, path: &Path) -> Result<ObjectRef> {
    file.seek(SeekFrom::Start(0)).map_err(fail("seek", path))?;
    let mut hash = Sha256::new();
    let mut length = 0u64;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(fail("read", path)(error)),
        };
        hash.update(&buffer[..n]);
        length += n as u64;
    }
    Ok(ObjectRef {
        sha256: hex(&hash.finish()),
        length,
    })
}

/// Makes an existing file young for GC; `None` when it is absent.
fn touch(path: &Path) -> Result<Option<File>> {
    #[cfg(windows)]
    let opened = {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x100;
        OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES | 0x80000000)
            .open(path)
    };
    #[cfg(not(windows))]
    let opened = File::open(path);
    let file = match opened {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(fail("open", path)(error)),
    };
    file.set_modified(SystemTime::now())
        .map_err(fail("touch", path))?;
    Ok(Some(file))
}

/// `length` bytes of `file` taken on its disk, its size unchanged. A filesystem that can't is trusted to have room.
#[cfg(target_os = "linux")]
fn allocate(file: &File, length: u64) -> io::Result<()> {
    if length == 0 {
        return Ok(());
    }
    match rustix::fs::fallocate(file, rustix::fs::FallocateFlags::KEEP_SIZE, 0, length) {
        Err(rustix::io::Errno::OPNOTSUPP | rustix::io::Errno::NOSYS) => Ok(()),
        done => done.map_err(io::Error::from),
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn allocate(file: &File, length: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let allocated = file.metadata().map(|m| durable::allocated(&m)).unwrap_or(0);
    let needed = length.saturating_sub(allocated);
    if needed == 0 {
        return Ok(());
    }
    let Ok(len) = libc::off_t::try_from(needed) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "allocation length overflows off_t",
        ));
    };
    let mut store = libc::fstore_t {
        fst_flags: libc::F_ALLOCATECONTIG | libc::F_ALLOCATEALL,
        fst_posmode: libc::F_PEOFPOSMODE,
        fst_offset: 0,
        fst_length: len,
        fst_bytesalloc: 0,
    };
    // SAFETY: `file` is a valid open file descriptor and `store` is a properly initialized `fstore_t`.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &mut store) } == -1 {
        store.fst_flags = libc::F_ALLOCATEALL;
        // SAFETY: same valid open file descriptor and initialized `fstore_t`.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &mut store) } == -1 {
            let err = io::Error::last_os_error();
            if matches!(
                err.raw_os_error(),
                Some(libc::ENOTSUP | libc::EOPNOTSUPP | libc::EINVAL)
            ) {
                return Ok(());
            }
            return Err(err);
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn allocate(_: &File, _: u64) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn stale_held_journal_with_missing_partial_is_truncated() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let data = b"fresh-partial-payload-bytes";
        let obj = ObjectRef::of(data);

        // Leave a stale `.held` journal without a corresponding `partial-<sha256>` data file.
        let partial_path = store.root().join("tmp").join(format!("partial-{}", obj.sha256));
        let jpath = journal_path(&partial_path);
        fs::write(&jpath, format!("0 {}\n", data.len())).unwrap();
        assert!(!partial_path.exists());

        // Opening a brand-new partial must ignore/truncate the stale journal.
        let partial = store.partial(&obj).unwrap();
        assert!(partial.held().is_empty(), "stale .held journal must not be trusted");
        assert_eq!(fs::read_to_string(&jpath).unwrap(), "");

        // Writing real bytes and dropping flushes the batched journal; reopening sees them.
        let mut writer = partial.writer().unwrap();
        writer.write_at(0, data).unwrap();
        assert_eq!(partial.held(), vec![(0, data.len() as u64)]);
        drop(writer);
        drop(partial);

        let resumed = store.partial(&obj).unwrap();
        assert_eq!(resumed.held(), vec![(0, data.len() as u64)]);
        resumed.commit().unwrap();
        assert_eq!(store.read(&obj).unwrap(), data);
    }

    #[test]
    fn fallback_partial_holds_shared_lock_against_sweep() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let obj = ObjectRef::of(b"concurrent-fallback-partial");

        let first = store.partial(&obj).unwrap();
        let fallback = store.partial(&obj).unwrap();
        assert!(!fallback.keep);
        assert!(fallback.temp.exists());

        // An exclusive lock attempt (what `sweep_tmp` uses) must see the fallback file held.
        let probe = File::open(&fallback.temp).unwrap();
        assert!(matches!(probe.try_lock(), Err(std::fs::TryLockError::WouldBlock)));

        drop(probe);
        drop(fallback);
        drop(first);
    }

    #[test]
    fn drop_partials_removes_journal_and_data_leaving_active_intact() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let idle = ObjectRef::of(b"idle-partial");
        let active = ObjectRef::of(b"active-partial");

        let p_idle = store.partial(&idle).unwrap();
        let mut w = p_idle.writer().unwrap();
        w.write_at(0, b"idle").unwrap();
        drop(w);
        drop(p_idle);

        let orphan_j = store.root().join("tmp").join(format!("partial-{}.held", ObjectRef::of(b"orphan").sha256));
        fs::write(&orphan_j, "0 4\n").unwrap();

        let p_active = store.partial(&active).unwrap();
        store.drop_partials().unwrap();

        let idle_path = store.root().join("tmp").join(format!("partial-{}", idle.sha256));
        assert!(!idle_path.exists());
        assert!(!journal_path(&idle_path).exists());
        assert!(!orphan_j.exists());

        let active_path = store.root().join("tmp").join(format!("partial-{}", active.sha256));
        assert!(active_path.exists());
        assert!(journal_path(&active_path).exists());
        drop(p_active);
    }

    #[test]
    fn stretch_batches_journal_writes_and_flushes_on_threshold_and_drop() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let payload = vec![0x5au8; (JOURNAL_BATCH as usize) + 4096];
        let obj = ObjectRef::of(&payload);
        let jpath = journal_path(&store.root().join("tmp").join(format!("partial-{}", obj.sha256)));

        let partial = store.partial(&obj).unwrap();
        let mut writer = partial.writer().unwrap();
        // Write 16 MiB in 1 MiB steps: nothing written to `.held` until the 16 MiB threshold hits.
        let step = 1 << 20;
        for i in 0..15 {
            let at = (i * step) as u64;
            writer.write_at(at, &payload[i * step..(i + 1) * step]).unwrap();
        }
        assert_eq!(fs::read_to_string(&jpath).unwrap(), "");
        assert_eq!(partial.held(), vec![(0, 15 * step as u64)]);

        // Crossing 16 MiB flushes a single coalesced line.
        writer.write_at(15 * step as u64, &payload[15 * step..16 * step]).unwrap();
        assert_eq!(fs::read_to_string(&jpath).unwrap(), format!("0 {}\n", JOURNAL_BATCH));

        // Final trailing 4 KiB flushes on drop.
        writer.write_at(JOURNAL_BATCH, &payload[JOURNAL_BATCH as usize..]).unwrap();
        assert_eq!(fs::read_to_string(&jpath).unwrap(), format!("0 {}\n", JOURNAL_BATCH));
        drop(writer);
        assert_eq!(
            fs::read_to_string(&jpath).unwrap(),
            format!("0 {}\n{} {}\n", JOURNAL_BATCH, JOURNAL_BATCH, payload.len())
        );
        partial.commit().unwrap();
    }

    #[test]
    fn claim_verifies_inode_after_unlink_and_prevents_simultaneous_holders() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let obj = ObjectRef::of(b"claimed-object");
        let lock_path = store.root().join("tmp").join(format!("fetching-{}", obj.sha256));

        // Hold an exclusive lock on an already-unlinked inode at the claim path.
        let stale = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&lock_path).unwrap();
        assert!(platform::lock::try_claim(&stale).unwrap());
        let stale_id = FileId::of(&stale).unwrap();
        fs::remove_file(&lock_path).unwrap();

        // `Store::claim` creates and verifies a fresh inode; a second concurrent claim is refused.
        let c1 = store.claim(&obj).expect("first claim succeeds on new inode");
        let live_id = FileId::at(&lock_path).unwrap();
        assert_ne!(stale_id, live_id);
        assert!(store.claim(&obj).is_none(), "second claim must be rejected while first holds live inode");
        drop(c1);
        drop(stale);

        // Concurrent threads hammering `Store::claim` must never hold simultaneous claims.
        let active = Arc::new(AtomicUsize::new(0));
        let max_seen = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                let (store, obj, active, max_seen) = (store.clone(), obj.clone(), Arc::clone(&active), Arc::clone(&max_seen));
                s.spawn(move || {
                    for _ in 0..64 {
                        if let Some(_claim) = store.claim(&obj) {
                            let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                            max_seen.fetch_max(now, Ordering::AcqRel);
                            std::thread::yield_now();
                            active.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                });
            }
        });
        assert_eq!(max_seen.load(Ordering::Acquire), 1, "at most one claim may be held at once");
    }

    #[test]
    fn partial_commit_and_unlink_locked_never_delete_replaced_inode() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        // 1. Verify `unlink_locked` never unlinks a path that now points to a different inode.
        let target = store.root().join("tmp").join("race-target");
        let old_file = OpenOptions::new().read(true).write(true).create_new(true).open(&target).unwrap();
        let renamed = store.root().join("tmp").join("race-moved");
        fs::rename(&target, &renamed).unwrap();
        fs::write(&target, b"fresh-concurrent-fetcher").unwrap();
        unlink_locked(&target, old_file);
        assert_eq!(
            fs::read(&target).unwrap(),
            b"fresh-concurrent-fetcher",
            "unlink_locked must never unlink a replacement inode created by another fetcher"
        );
        let _ = fs::remove_file(&renamed);

        // 2. Successful commit removes `.held` under lock and moves `partial-<sha>` to `blobs/`.
        let good = b"verified-partial-bytes";
        let obj = ObjectRef::of(good);
        let p = store.partial(&obj).unwrap();
        let partial_path = store.root().join("tmp").join(format!("partial-{}", obj.sha256));
        let jpath = journal_path(&partial_path);
        let mut w = p.writer().unwrap();
        w.write_at(0, good).unwrap();
        drop(w);
        p.commit().unwrap();
        assert!(!partial_path.exists());
        assert!(!jpath.exists());
        assert_eq!(store.read(&obj).unwrap(), good);

        // 3. Mismatched commit cleans up both `partial-<sha>` and `.held` while still holding locks.
        let bad_obj = ObjectRef::of(b"expected-different-bytes");
        let p_bad = store.partial(&bad_obj).unwrap();
        let bad_path = store.root().join("tmp").join(format!("partial-{}", bad_obj.sha256));
        let bad_jpath = journal_path(&bad_path);
        let mut w = p_bad.writer().unwrap();
        w.write_at(0, b"corrupted-wrong-payload!").unwrap();
        drop(w);
        assert!(p_bad.commit().is_err());
        assert!(!bad_path.exists());
        assert!(!bad_jpath.exists());
    }

    #[test]
    fn admission_write_after_sync_data_clears_synced_flag_before_finish() {
        let dir = tempfile::tempdir().unwrap();
        // This test exercises fdatasync, even on an ephemeral build worker.
        let mut store = Store::open(dir.path()).unwrap();
        store.durability = Durability::Durable;
        let mut admit = store.admit(None).unwrap();
        assert!(!admit.synced);

        admit.write_all(b"first-half-").unwrap();
        admit.sync_data().unwrap();
        assert!(admit.synced, "sync_data must mark admission synced when store flushes");

        // Zero-length write keeps synced state intact; non-empty write invalidates it so `finish`
        // performs a fresh `fdatasync` for the trailing bytes.
        assert_eq!(admit.write(&[]).unwrap(), 0);
        assert!(admit.synced);
        admit.write_all(b"second-half").unwrap();
        assert!(
            !admit.synced,
            "writing bytes after sync_data must clear `synced` so `finish` flushes trailing data"
        );

        let obj = admit.finish().unwrap();
        assert_eq!(obj, ObjectRef::of(b"first-half-second-half"));
        assert_eq!(store.read(&obj).unwrap(), b"first-half-second-half");
    }

    #[test]
    fn reuse_wrong_length_preserves_valid_blob_and_corrupt_respects_leases_and_retain_fence() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        // 1. Valid blob on disk + wrong ObjectRef.length -> returns Mismatch and NEVER unlinks.
        let payload = b"valid-leased-blob-payload";
        let valid = store.put_bytes(payload).unwrap();
        let wrong_len = ObjectRef {
            sha256: valid.sha256.clone(),
            length: valid.length + 1,
        };
        let err = store.reuse(&wrong_len).unwrap_err();
        assert!(
            matches!(err, Error::Mismatch { ref expected, .. } if *expected == wrong_len),
            "expected Mismatch for wrong caller length, got {err:?}"
        );
        assert!(store.holds(&valid), "valid blob must remain intact on disk");
        assert_eq!(store.read(&valid).unwrap(), payload);

        // 2. Genuinely corrupt blob on disk while held -> returns Ok(false) and does NOT unlink.
        let expected_bytes = b"corrupt-on-disk-blob-expected";
        let expected_ref = ObjectRef::of(expected_bytes);
        let corrupt_path = store.path(&expected_ref).unwrap();
        fs::create_dir_all(corrupt_path.parent().unwrap()).unwrap();
        fs::write(&corrupt_path, b"truncated").unwrap();
        let hold = store.hold(std::slice::from_ref(&expected_ref)).unwrap();
        assert!(!store.reuse(&expected_ref).unwrap());
        assert!(corrupt_path.exists(), "held blob must not be unlinked by reuse()");
        drop(hold);

        // 3. Genuinely corrupt blob under an active shared fence (as in Store::retain) ->
        // returns Ok(false) cleanly without failing with STORE_BUSY.
        {
            let _fence = retention::acquire(&store).unwrap();
            assert!(!store.reuse(&expected_ref).unwrap());
            assert!(corrupt_path.exists());
        }

        // 4. Once unheld and uncontended, reuse() removes the genuinely corrupt blob.
        assert!(!store.reuse(&expected_ref).unwrap());
        assert!(!corrupt_path.exists());
    }
}

