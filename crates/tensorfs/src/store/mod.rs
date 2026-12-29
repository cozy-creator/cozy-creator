//! The store (design §2): the single-writer local cache of cozytensors (`tfs-315`, `tfs-316`).
//!
//! `<root>/{format, owner.lock, leases/, blobs/<aa>/<bb>/<sha256>, refs/<org>/<name>.json,
//! files/, uses/, snapshots/<name>/, tmp/}`; derived weights live in OS temp (`crate::derived`).
//!
//! - Objects are trees (commits), cozytensors headers, chunks, assets and repo files. A ref
//!   records a model's releases and commits. Workers open read-only via [`ReadOnlyStore`]; the
//!   single daemon writer owns mutations via [`StoreWriter`].
//! - One door admits objects ([`Store::admit`], [`Store::put`]): streamed into `tmp/`, hashed,
//!   checked, flushed per [`Durability`] and renamed into `blobs/`.
//! - Single-writer retention (`retention.rs`, `gc.rs`): in-process [`retention::Hold`]s, durable
//!   [`StoreWriter`] leases, header files and `local/` refs root objects; everything else is LRU
//!   cache evicted only under disk pressure. Unmarked objects unlink directly with no `GRACE`
//!   delay or `tmp/gc/` trash dance.
//! - A fetch's bytes keep their place in `tmp/partial-<sha256>` when cut or killed
//!   ([`Store::partial`]): the next fetch resumes from its stretch journal and verifies the full
//!   SHA-256 digest on commit.

pub mod checkpoint;
#[doc(hidden)]
pub mod file;
mod folder;
pub use folder::{copy_checked, files as folder_files};
mod gc;
pub use gc::{Collected, Evicted, RemovedModel, RetiredObjects};
mod pin;
pub use pin::StorePin;
mod records;
pub mod retention;
pub mod writer;
pub use writer::{
    BudgetCategory, DiskBudget, LeaseId, LeaseRecord, OwnerRelease, ReconciliationReport,
    StoreWriter, StoreWriterOptions, WriterHandle, WriterState, OWNER_LOCK,
};

pub use checkpoint::{
    component_weights_fingerprint, wanted, wanted_components, wanted_exact, wanted_filtered,
    Checkpoint, ObjectFetcher, ReadOnlyStore, ResidencyPolicy, Selection,
};
#[doc(hidden)]
pub use cozytensors::store::records::is_name;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{
    Arc, Condvar, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard,
    RwLockWriteGuard, TryLockError, Weak,
};
use std::time::Duration;

use cozytensors::store::{open_blob, stat_blob};
use platform::durable::{self, create_dir_below, DiskClass, FileId};

use crate::err::{Code, Refusal};
use crate::format::{self, is_digest, ObjectRef};
use crate::sha256::{hex, Sha256};

/// [`crate::STORE_FORMAT`] as the store's `format` record.
/// The store format this TensorFS reads and writes (its `format` record).
pub(crate) const FORMAT: &str = "tensorfs.store/1";
const LAYOUT: [&str; 5] = ["blobs", "refs", "files", "uses", "tmp"];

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
    /// A model's `incoming` bytes would leave less than `leaves` free (`Store::models_leave`).
    #[error("admit {}: {} of a model don't fit: the disk has {} free, and models leave {} of it free", path.display(), gc::size(*incoming), gc::size(*free), gc::size(*leaves))]
    Low { path: PathBuf, incoming: u64, free: u64, leaves: u64 },
    /// A file's `incoming` bytes, no model's, would leave less than `leaves` free (`room_for_files`).
    #[error("admit {}: the disk is full: {} don't fit, as it has {} free and Cozy leaves {} of it free", path.display(), gc::size(*incoming), gc::size(*free), gc::size(*leaves))]
    Filled { path: PathBuf, incoming: u64, free: u64, leaves: u64 },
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
            Error::Io { source, .. } => crate::err::io_code(source),
            Error::Full { .. } | Error::Short { .. } | Error::Low { .. } | Error::Filled { .. } => Code::CAPACITY_EXHAUSTED,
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

#[derive(Default, Debug)]
pub(crate) struct ActiveOps {
    pub(crate) temps: BTreeSet<PathBuf>,
    /// Each partial that's open, and the length its room was taken for (0: not yet).
    pub(crate) partials: BTreeMap<String, u64>,
    pub(crate) claims: HashMap<String, Arc<(Mutex<bool>, Condvar)>>,
    /// Digests currently being materialized as own files (`Store::own_objects_with`), so a
    /// failing sibling copy never reverts a blob another in-flight `own` depends on.
    pub(crate) owning: HashMap<String, usize>,
}

/// How this store's models come in (cl-1762).
#[derive(Default, Debug)]
pub(crate) struct Models {
    /// How they share a disk that isn't there for them (`share_disk`).
    sharing: OnceLock<Sharing>,
    /// The most they may take in all there (`set_budget`); 0: no limit.
    budget: AtomicU64,
    /// The disk's free bytes as last measured, and with them what the models take: together they stay the same as models come and go.
    measured: Mutex<Option<(u64, u64)>>,
    /// One at a time asks for its room and takes it, so two never count the same free bytes.
    door: Mutex<()>,
}

/// A handle on the store at one root; clones share its single-writer in-process sync, collection,
/// hold, and reclaim state.
#[derive(Clone, Debug)]
pub struct Store {
    root: PathBuf,
    durability: Durability,
    /// A cache: writes run its upkeep (eviction). An origin's (an endpoint's) never do.
    cache: bool,
    /// Shared for metadata/hold reads; exclusive for GC/eviction (value = collection count).
    gc_lock: Arc<RwLock<u64>>,
    /// In-process serialization for `refs/` and `uses/` read-modify-write.
    refs_lock: Arc<Mutex<()>>,
    uses_lock: Arc<Mutex<()>>,
    /// In-process tracking of live temp files, active partials, and download claims.
    pub(crate) active: Arc<Mutex<ActiveOps>>,
    /// What frees the machine's garbage before this store evicts a model (`on_short`).
    reclaim: Arc<OnceLock<Reclaim>>,
    models: Arc<Models>,
    /// Shared boot-reconciliation gate, durable worker leases, and in-process holds.
    leases: Arc<Mutex<writer::LeaseGate>>,
    /// Lock-free mirror of `WriterState::Reconciling` so `reclaim::sweep` and `Store` checks
    /// never acquire the outer `Mutex<StoreWriter>`.
    reconciling: Arc<AtomicBool>,
    /// Shared OS exclusive `owner.lock` guard held by this writable store and every clone until
    /// the last writable handle (`StoreWriter`, `Store`, `Admission`, `Partial`) drops.
    _owner_lock: Arc<writer::OwnerLock>,
}

/// An open store's shared parts, held weakly by [`OPEN`]: alive while any writable handle is.
pub(crate) struct Shared {
    durability: Durability,
    owner_lock: Weak<writer::OwnerLock>,
    gc_lock: Weak<RwLock<u64>>,
    refs_lock: Weak<Mutex<()>>,
    uses_lock: Weak<Mutex<()>>,
    active: Weak<Mutex<ActiveOps>>,
    reclaim: Weak<OnceLock<Reclaim>>,
    models: Weak<Models>,
    leases: Weak<Mutex<writer::LeaseGate>>,
    reconciling: Weak<AtomicBool>,
}

impl Shared {
    pub(crate) fn of(store: &Store) -> Self {
        Shared {
            durability: store.durability,
            owner_lock: Arc::downgrade(&store._owner_lock),
            gc_lock: Arc::downgrade(&store.gc_lock),
            refs_lock: Arc::downgrade(&store.refs_lock),
            uses_lock: Arc::downgrade(&store.uses_lock),
            active: Arc::downgrade(&store.active),
            reclaim: Arc::downgrade(&store.reclaim),
            models: Arc::downgrade(&store.models),
            leases: Arc::downgrade(&store.leases),
            reconciling: Arc::downgrade(&store.reconciling),
        }
    }

    pub(crate) fn is_live(&self) -> bool {
        self.gc_lock.strong_count() > 0 && self.owner_lock.strong_count() > 0
    }

    fn upgrade(&self, root: &Path) -> Option<Store> {
        Some(Store {
            root: root.to_path_buf(),
            durability: self.durability,
            cache: true,
            gc_lock: self.gc_lock.upgrade()?,
            refs_lock: self.refs_lock.upgrade()?,
            uses_lock: self.uses_lock.upgrade()?,
            active: self.active.upgrade()?,
            reclaim: self.reclaim.upgrade()?,
            models: self.models.upgrade()?,
            leases: self.leases.upgrade()?,
            reconciling: self.reconciling.upgrade()?,
            _owner_lock: self.owner_lock.upgrade()?,
        })
    }
}

pub(crate) struct OpenStore {
    pub(crate) id: u64,
    /// The folder itself. Moved or deleted, it leaves its path to another, whose store is opened beside this one and takes its entry.
    pub(crate) folder: FileId,
    pub(crate) shared: Shared,
    pub(crate) released: Arc<writer::ReleaseSignal>,
}

/// This process's open stores by canonical root. The OS `owner.lock` keeps a store to one
/// process; within it, a second open shares the first's handle, and an entry remains registered
/// until [`writer::OwnerLock::drop`] finishes unlocking and closing `<root>/owner.lock`.
static OPEN: LazyLock<Mutex<HashMap<PathBuf, OpenStore>>> = LazyLock::new(Mutex::default);

/// [`OPEN`], held across checking in-process ownership, taking `owner.lock`, and registering.
pub(crate) fn open_stores() -> MutexGuard<'static, HashMap<PathBuf, OpenStore>> {
    OPEN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Removes `real` from [`OPEN`] once `OwnerLock` `id` has unlocked and closed `<real>/owner.lock`.
pub(crate) fn unregister_owner(real: &Path, id: u64) {
    let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
    if open.get(real).is_some_and(|entry| entry.id == id) {
        open.remove(real);
    }
}

/// How the models of a store share a disk that isn't there for them alone (`Store::share_disk`).
#[derive(Debug)]
struct Sharing {
    leaves: u64,
    old: std::time::Duration,
    stays: fn(&str) -> bool,
}

/// What frees disk outside a store for bytes coming in, before it evicts a model.
struct Reclaim(Box<dyn Fn(u64) -> bool + Send + Sync>);

impl std::fmt::Debug for Reclaim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Reclaim")
    }
}

/// The free bytes of the disk under `root`, and those that no write takes that isn't a model's. The reserve is there so that models leave
/// room for these; only the last of it stays free of them too, 2% of the disk and at most 1 GiB, for the databases beside them (cl-1522).
pub fn room_for_files(root: &Path) -> Result<(u64, u64)> {
    let space = platform::durable::space(root).map_err(platform("measure space", root))?;
    Ok((space.free, kept_from_files(space.total)))
}

fn kept_from_files(total: u64) -> u64 {
    (total / 50).min(1 << 30)
}

impl Store {
    /// This process's writable handle on the store at `root`, opened (or created) on first use.
    /// A second call for the same root, or one after a [`StoreWriter`] opened it here, shares
    /// that handle. The folder `root` is in has to be there. Another process holding `<root>/owner.lock` fails it with
    /// [`Error::StoreBusy`]. Read-only callers use [`ReadOnlyStore::open`].
    pub fn shared(root: impl Into<PathBuf>) -> Result<Store> {
        let root = root.into();
        create_dir_below(root.parent().unwrap_or(&root), &root).map_err(fail("create", &root))?;
        let real = platform::durable::canonical(&root).map_err(|e| fail("resolve", &root)(e.into()))?;
        loop {
            let folder = FileId::at(&real).map_err(|e| fail("look at", &real)(e.into()))?;
            let mut open = open_stores();
            if let Some(entry) = open.get(&real).filter(|entry| entry.folder == folder) {
                if let Some(store) = entry.shared.upgrade(&real) {
                    return Ok(store);
                }
                // Last handle's refcount hit 0 and `OwnerLock::drop` is actively unlocking and
                // closing `<real>/owner.lock`. Wait for that release instead of opening a second
                // fd and racing `flock(LOCK_EX | LOCK_NB)` against ourselves.
                let released = Arc::clone(&entry.released);
                drop(open);
                released.wait();
                continue;
            }
            let owner = Arc::new(writer::OwnerLock::acquire(&real, None)?);
            let store = Self::open_initialized(
                real.clone(),
                Arc::new(RwLock::new(0)),
                Arc::new(Mutex::new(())),
                Arc::new(Mutex::new(())),
                Arc::new(Mutex::new(ActiveOps::default())),
                Arc::new(Mutex::new(writer::LeaseGate::active())),
                Arc::new(AtomicBool::new(false)),
                Arc::clone(&owner),
            )?;
            open.insert(
                real,
                OpenStore {
                    id: owner.id(),
                    folder,
                    shared: Shared::of(&store),
                    released: owner.release_signal(),
                },
            );
            owner.mark_registered();
            drop(open);
            return Ok(store);
        }
    }

    /// Non-owning release observer for this store's process-local [`writer::OwnerLock`].
    pub fn owner_release(&self) -> writer::OwnerRelease {
        writer::OwnerRelease::of(&self._owner_lock)
    }

    pub(crate) fn open_with_gate(
        root: impl Into<PathBuf>,
        leases: Arc<Mutex<writer::LeaseGate>>,
        reconciling: Arc<AtomicBool>,
        owner_lock: Arc<writer::OwnerLock>,
    ) -> Result<Store> {
        let root = root.into();
        let real = platform::durable::canonical(&root).map_err(|e| fail("resolve", &root)(e.into()))?;
        Self::open_initialized(
            real,
            Arc::new(RwLock::new(0)),
            Arc::new(Mutex::new(())),
            Arc::new(Mutex::new(())),
            Arc::new(Mutex::new(ActiveOps::default())),
            leases,
            reconciling,
            owner_lock,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_initialized(
        root: PathBuf,
        gc_lock: Arc<RwLock<u64>>,
        refs_lock: Arc<Mutex<()>>,
        uses_lock: Arc<Mutex<()>>,
        active: Arc<Mutex<ActiveOps>>,
        leases: Arc<Mutex<writer::LeaseGate>>,
        reconciling: Arc<AtomicBool>,
        _owner_lock: Arc<writer::OwnerLock>,
    ) -> Result<Store> {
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
            create_dir_below(&root, &path).map_err(fail("create", &path))?;
        }
        let store = Store {
            durability: Durability::of(&root),
            root,
            cache: true,
            gc_lock,
            refs_lock,
            uses_lock,
            active,
            reclaim: Arc::default(),
            models: Arc::default(),
            leases,
            reconciling,
            _owner_lock,
        };
        store.convert_legacy_refs()?;
        store.migrate_v029_layout()?;
        Ok(store)
    }

    /// Brief in-process shared guard excluding concurrent GC inside this single writer.
    #[doc(hidden)]
    pub fn gc_read(&self) -> RwLockReadGuard<'_, u64> {
        self.gc_lock.read().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn gc_write(&self) -> RwLockWriteGuard<'_, u64> {
        self.gc_lock.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Lock-free check of whether the owning [`StoreWriter`] is still reconciling boot leases.
    pub fn is_reconciling(&self) -> bool {
        self.reconciling.load(Ordering::Acquire)
    }

    pub(crate) fn mark_active(&self) {
        self.reconciling.store(false, Ordering::Release);
    }

    pub(super) fn ensure_not_reconciling(&self) -> Result<()> {
        if self.is_reconciling() {
            return Err(Error::Reconciling { path: self.root.clone() });
        }
        Ok(())
    }
    pub(super) fn leased_digests(&self) -> std::collections::BTreeSet<String> {
        self.leases.lock().unwrap_or_else(std::sync::PoisonError::into_inner).leased_digests()
    }

    pub(super) fn pin_scope_key(&self) -> usize {
        Arc::as_ptr(&self.leases) as usize
    }

    /// Atomically checks `reuse(object)` and pins it under `gc_read` (zero GC window).
    pub fn pin_if_present(&self, object: &ObjectRef) -> Result<Option<StorePin>> {
        let _gc = self.gc_read();
        Ok(self.reuse(object)?.then(|| StorePin::new_locked(self, [object.sha256.clone()])))
    }

    /// Acquires an RAII [`StorePin`] for `digest` (`<hex>` or `sha256:<hex>`) under `gc_read`.
    pub fn pin_digest(&self, digest: &str) -> Result<StorePin> {
        let sha = normalize_digest(digest);
        self.blob(sha)?;
        let _gc = self.gc_read();
        Ok(StorePin::new_locked(self, [sha.to_owned()]))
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

    /// This store's models share its disk with what else is there (cl-1762): each one fetched leaves `leaves` bytes free, whatever the
    /// reserve of other writes is (`Store::partial_of_model`), and none makes way for anything but at a person's word. Only
    /// what nothing used for `old` does, for another model, and what a guess brought and nothing has read yet, unless it `stays`. Set once.
    pub fn share_disk(&self, leaves: u64, old: std::time::Duration, stays: fn(&str) -> bool) {
        let _ = self.models.sharing.set(Sharing { leaves, old, stays });
    }

    /// This store's models may take `most` in all of a disk they share; none: no limit. It moves how much they leave free (`models_leave`),
    /// so what refuses one, and what makes way for it, is the same.
    pub fn set_budget(&self, most: Option<u64>) {
        self.models.budget.store(most.map_or(0, |most| most.max(1)), Ordering::Release);
    }

    /// `set_budget`'s.
    pub fn budget(&self) -> Option<u64> {
        Some(self.models.budget.load(Ordering::Acquire)).filter(|most| *most > 0)
    }

    /// What a model fetched here leaves free (`share_disk`), and more where its `budget` allows less; 0: no more than any write.
    pub fn models_leave(&self) -> u64 {
        self.models.sharing.get().map_or(0, |sharing| sharing.leaves.max(self.past_budget()))
    }

    /// What's free once this store's models have taken all of their budget. 0: they have none.
    fn past_budget(&self) -> u64 {
        const MOVED: u64 = 1 << 30;
        let Some(budget) = self.budget() else { return 0 };
        let free = || retention::room_on(&self.root).map(|(free, _)| free);
        let Ok(mut now) = free() else { return 0 };
        // What a model takes the disk has no longer free: together they move only by what others write. So it's measured again only once
        // the disk has moved, not for each object that comes.
        let mut measured = self.models.measured.lock().unwrap_or_else(PoisonError::into_inner);
        let together = match *measured {
            Some((then, together)) if then.abs_diff(now) < MOVED => together,
            _ => {
                // A file that takes its room while the others are counted would count twice: counted again, unless the disk never rests.
                let mut takes = self.takes_now();
                for _ in 0..3 {
                    let Ok(after) = free() else { return 0 };
                    if after.abs_diff(now) < 1 << 20 {
                        break;
                    }
                    (now, takes) = (after, self.takes_now());
                }
                let together = now.saturating_add(takes);
                *measured = Some((now, together));
                together
            }
        };
        together.saturating_sub(budget)
    }

    /// The disk this store's objects, downloads under way and derived pages take.
    fn takes_now(&self) -> u64 {
        let on_disk = |path: &PathBuf| fs::symlink_metadata(path).map_or(0, |metadata| durable::allocated(&metadata));
        let under = |path: PathBuf| retention::list(&path).unwrap_or_default();
        let blobs = under(self.root.join("blobs")).into_iter().flat_map(under).flat_map(under);
        blobs.chain(under(self.root.join("tmp"))).map(|path| on_disk(&path)).sum::<u64>() + crate::derived::usage_on(&self.root)
    }

    /// Whether what's called `names` (`org/name@release lane`; none: a run's files), last used at `used`, goes by itself for a model to come.
    pub fn goes_unasked(&self, names: &BTreeSet<String>, used: std::time::SystemTime) -> bool {
        self.goes(names, used, false, gc::For::Model)
    }

    /// The same for `room_for`, of a `guess` or not.
    fn goes(&self, names: &BTreeSet<String>, used: std::time::SystemTime, guess: bool, room_for: gc::For) -> bool {
        let Some(sharing) = self.models.sharing.get() else { return true };
        match room_for {
            gc::For::Person => true,
            gc::For::Model => {
                // Within a budget the longest unused goes, however lately that was.
                let old = self.budget().is_some() || used.elapsed().is_ok_and(|unused| unused >= sharing.old);
                let old = old && !names.is_empty();
                (guess || old) && !names.iter().any(|name| (sharing.stays)(name.split('@').next().unwrap_or_default()))
            }
            gc::For::Files => names.is_empty(),
        }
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
        let _gc = self.gc_read();
        let sha = normalize_digest(raw);
        self.blob(sha)?;
        let mut digests = BTreeSet::new();
        digests.insert(sha.to_owned());
        if let Ok((length, _)) = self.blob_length(sha) {
            let root = ObjectRef { sha256: sha.to_owned(), length };
            for obj in self.closure(&root)? {
                digests.insert(obj.sha256);
            }
        }
        Ok(retention::Hold::new_locked(self, digests))
    }

    /// Hold a checkpoint manifest together with the selected components' chunks and companion assets
    /// against GC and LRU eviction until the returned [`retention::Hold`] drops.
    pub fn hold_components(&self, raw: &str, components: &[String]) -> Result<Arc<retention::Hold>> {
        let _gc = self.gc_read();
        let sha = normalize_digest(raw);
        self.blob(sha)?;
        let mut digests = BTreeSet::new();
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
        Ok(retention::Hold::new_locked(self, digests))
    }

    /// Run a synchronous GC pass under exclusive single-writer GC serialization.
    ///
    /// Never deletes any object pinned by a live [`retention::Hold`], [`StoreWriter`] lease,
    /// file root, or `local/` ref.
    pub fn collect_garbage(&self, need: u64, older_than: Duration) -> Result<Collected> {
        if !self.cache {
            return Ok(Collected::default());
        }
        self.ensure_not_reconciling()?;
        let mut collections = self.gc_write();
        let collected = self.collect(need, older_than, false, gc::For::Person)?;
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
    /// [`Admission::finish`]; with `expect`, any other bytes are refused. Without, it's a part of a model made here, whose digest is known
    /// only then: it leaves the disk what any model does. A run's own bytes always come with theirs, or a small disk refuses them.
    #[doc(hidden)]
    pub fn admit(&self, expect: Option<&ObjectRef>) -> Result<Admission> {
        if let Some(expect) = expect {
            self.path(expect)?;
        }
        let incoming = expect.map_or(0, |object| object.length);
        if incoming == 0 && !self.keeps_free(0, expect.is_none())? && (expect.is_none() || !self.takes(0)?) {
            return Err(self.short(0, expect.is_none()));
        }
        let (temp, file) = self.temp("put")?;
        if incoming > 0 {
            if let Err(error) = self.take_room(&file, &temp, incoming, incoming, false) {
                drop(file);
                let _ = fs::remove_file(&temp);
                self.untrack_temp(&temp);
                return Err(error);
            }
        }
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

    /// `object` for a fetch, which writes each range at its offset and can be cut at any moment, a
    /// kill included ([`Partial`]). A second concurrent in-process request for the same digest
    /// falls back to an isolated temp file that leaves nothing behind on drop.
    pub fn partial(&self, object: &ObjectRef) -> Result<Partial> {
        self.partial_for(object, false)
    }

    /// `partial` for an object of a model, which leaves free what this store's models do (`models_leave`).
    pub fn partial_of_model(&self, object: &ObjectRef) -> Result<Partial> {
        self.partial_for(object, true)
    }

    /// `model`: it's a model's, and leaves free what those do.
    fn partial_for(&self, object: &ObjectRef, model: bool) -> Result<Partial> {
        self.path(object)?;
        let claimed = {
            let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
            let free = !active.partials.contains_key(&object.sha256);
            if free {
                active.partials.insert(object.sha256.clone(), 0);
            }
            free
        };
        let (temp, file, mut journal, keep) = if claimed {
            let temp = self.root.join("tmp").join(format!("partial-{}", object.sha256));
            let opened = match OpenOptions::new().read(true).write(true).create_new(true).open(&temp) {
                Ok(file) => Ok((file, false)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => reopen(&temp).map(|file| (file, true)),
                Err(error) => Err(error),
            };
            let (file, found) = match opened {
                Ok(pair) => pair,
                Err(error) => {
                    self.active.lock().unwrap_or_else(PoisonError::into_inner).partials.remove(&object.sha256);
                    return Err(fail("open", &temp)(error));
                }
            };
            let jpath = journal_path(&temp);
            let journal = match OpenOptions::new().read(true).write(true).create(true).truncate(!found).open(&jpath) {
                Ok(j) => j,
                Err(error) => {
                    drop(file);
                    self.active.lock().unwrap_or_else(PoisonError::into_inner).partials.remove(&object.sha256);
                    return Err(fail("open", &jpath)(error));
                }
            };
            (temp, file, Some(journal), true)
        } else {
            let (temp, file) = self.temp("put")?;
            (temp, file, None, false)
        };
        let held = match journal.as_mut() {
            Some(journal) => {
                let held = read_held(journal, object.length);
                if let Err(error) = journal.seek(SeekFrom::End(0)) {
                    self.active.lock().unwrap_or_else(PoisonError::into_inner).partials.remove(&object.sha256);
                    return Err(fail("seek", journal_path(&temp))(error));
                }
                held
            }
            None => Vec::new(),
        };
        let incoming = object.length - held.iter().map(|(a, b)| b - a).sum::<u64>();
        // Asked and taken in one step. What a cut download took is its own still.
        let door = (model && self.models.sharing.get().is_some()).then(|| self.models.door.lock().unwrap_or_else(PoisonError::into_inner));
        let leaves = if model { self.models_leave() } else { 0 };
        let has = file.metadata().map_or(0, |metadata| durable::allocated(&metadata));
        let taken = self.leaves(object.length.saturating_sub(has).min(incoming), leaves)
            .and_then(|()| self.take_room(&file, &temp, object.length, incoming, model))
            .and_then(|()| file.set_len(object.length).map_err(fail("size", &temp)));
        if let Err(error) = taken {
            drop(file);
            drop(journal);
            if keep {
                self.active.lock().unwrap_or_else(PoisonError::into_inner).partials.remove(&object.sha256);
            } else {
                let _ = fs::remove_file(&temp);
                self.untrack_temp(&temp);
            }
            return Err(error);
        }
        if keep {
            self.active.lock().unwrap_or_else(PoisonError::into_inner).partials.insert(object.sha256.clone(), object.length);
        }
        drop(door);
        Ok(Partial {
            store: self.clone(),
            object: object.clone(),
            temp,
            file: Arc::new(RwLock::new(Some(file))),
            journal: journal.map(|j| Arc::new(Mutex::new(j))),
            held: Arc::new(Mutex::new(held)),
            refused: Refused::default(),
            keep,
        })
    }

    /// How much of the disk a fetch of `object` has already, which fetching it takes less: one that has it open, be it only to end; and one
    /// that was cut, whose room may go for something else (`make_room`).
    pub fn set_aside(&self, object: &ObjectRef) -> (u64, u64) {
        let active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        let given = self.given(&object.sha256).unwrap_or(0).min(object.length);
        if active.partials.contains_key(&object.sha256) { (given, 0) } else { (0, given) }
    }

    /// The bytes the disk has set aside for the partial of `sha256`. None: it has none, or has just got its name (`install`).
    fn given(&self, sha256: &str) -> Option<u64> {
        let partial = fs::metadata(self.root.join("tmp").join(format!("partial-{sha256}")));
        partial.ok().map(|metadata| durable::allocated(&metadata))
    }

    /// What open partials still take of a disk that can't set their room aside as they begin (`allocate`).
    fn owed(&self) -> u64 {
        let open = self.active.lock().unwrap_or_else(PoisonError::into_inner).partials.clone();
        open.into_iter().filter_map(|(sha256, length)| Some(length.saturating_sub(self.given(&sha256)?))).sum()
    }

    /// Refuses `incoming` bytes that would leave less than `leaves` free, evicting nothing for them. What is here already goes on.
    fn leaves(&self, incoming: u64, leaves: u64) -> Result<()> {
        if leaves == 0 || incoming == 0 {
            return Ok(());
        }
        let free = retention::room_on(&self.root)?.0.saturating_sub(self.owed());
        match free < leaves.saturating_add(incoming) {
            true => Err(Error::Low { path: self.root.clone(), incoming, free, leaves }),
            false => Ok(()),
        }
    }

    /// `length` bytes of `file` (at `temp`), `incoming` of them new, taken on the disk now, so admissions at once never
    /// count the same free bytes. While the disk can't take them, the cache makes room (`maintain`: idle models least
    /// recently used first, never one in use) and they're asked again; refused only when nothing more can go, and a run's own file, no
    /// `model`'s, only when the disk is really full (`takes`).
    fn take_room(&self, file: &File, temp: &Path, length: u64, incoming: u64, model: bool) -> Result<()> {
        for _ in 0..8 {
            if !self.keeps_free(incoming, model)? && (model || !self.takes(incoming)?) {
                return Err(self.short(incoming, model));
            }
            match allocate(file, length) {
                Ok(()) => return Ok(()),
                Err(error) if matches!(error.kind(), io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded) => continue,
                Err(error) => return Err(fail("allocate", temp)(error)),
            }
        }
        Err(self.short(incoming, model))
    }

    /// Whether the disk has room for `incoming` bytes that are no model's (`room_for_files`).
    fn takes(&self, incoming: u64) -> Result<bool> {
        let (free, leaves) = room_for_files(&self.root)?;
        Ok(free >= leaves.saturating_add(incoming))
    }

    /// The refusal of `incoming` bytes, a `model`'s or a run's own, that the cache couldn't make room for, with the disk's numbers.
    fn short(&self, incoming: u64, model: bool) -> Error {
        let path = self.root.clone();
        match (retention::room_on(&path), room_for_files(&path)) {
            (Ok((free, reserve)), _) if model => Error::Short { path, incoming, free, reserve },
            (_, Ok((free, leaves))) if !model => Error::Filled { path, incoming, free, leaves },
            _ => Error::Full { op: "admit", path },
        }
    }

    fn admit_of_model(&self, expect: &ObjectRef) -> Result<Admission> {
        self.path(expect)?;
        let incoming = expect.length;
        let leaves = self.models_leave();
        let door = (leaves > 0).then(|| self.models.door.lock().unwrap_or_else(PoisonError::into_inner));
        let (temp, file) = self.temp("put")?;
        let taken = self.leaves(incoming, leaves)
            .and_then(|()| self.take_room(&file, &temp, incoming, incoming, true));
        if let Err(error) = taken {
            drop(file);
            let _ = fs::remove_file(&temp);
            self.untrack_temp(&temp);
            return Err(error);
        }
        drop(door);
        Ok(Admission {
            store: self.clone(),
            expect: Some(expect.clone()),
            temp,
            file: Some(file),
            hash: Sha256::new(),
            length: 0,
            over: false,
            synced: false,
            paced: durable::Paced::default(),
        })
    }

    fn check_model_room(&self, incoming: u64) -> Result<()> {
        if incoming == 0 || !self.cache {
            return Ok(());
        }
        self.leaves(incoming, self.models_leave())?;
        if !self.keeps_free(incoming, true)? {
            return Err(self.short(incoming, true));
        }
        Ok(())
    }

    fn stream_into(&self, mut admission: Admission, mut src: impl Read) -> Result<Admission> {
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
        Ok(admission)
    }

    fn admit_stream(&self, src: impl Read, expect: Option<&ObjectRef>) -> Result<Admission> {
        self.stream_into(self.admit(expect)?, src)
    }

    /// Admits everything `src` yields. With `expect`, an object already here is reused without
    /// reading `src`. What's put is this store's own: where only a link was (`link`), its bytes come in.
    pub fn put(&self, src: impl Read, expect: Option<&ObjectRef>) -> Result<ObjectRef> {
        if let Some(expect) = expect {
            if !self.is_link(&expect.sha256) && self.reuse(expect)? {
                return Ok(expect.clone());
            }
        }
        self.admit_stream(src, expect)?.finish()
    }

    /// Admits `src` and atomically pins the blob under `gc_read` (zero GC window before rooting).
    /// With `expect`, an existing object is verified and pinned without reading `src`.
    pub fn put_pinned(&self, src: impl Read, expect: Option<&ObjectRef>) -> Result<(ObjectRef, StorePin)> {
        if let Some(expect) = expect.filter(|expect| !self.is_link(&expect.sha256)) {
            if let Some(pin) = self.pin_if_present(expect)? { return Ok((expect.clone(), pin)); }
        }
        self.admit_stream(src, expect)?.finish_pinned()
    }

    pub fn put_bytes(&self, bytes: &[u8]) -> Result<ObjectRef> { self.put(bytes, None) }
    /// For a part of a model (`admit`). `WriterHandle`'s, called the same, is for a run's own bytes: it says which they are.
    pub fn put_bytes_pinned(&self, bytes: &[u8]) -> Result<(ObjectRef, StorePin)> { self.put_pinned(bytes, None) }

    /// Admits `path` and atomically pins it under `gc_read` (skips opening `path` if `expect` exists).
    pub fn put_file_pinned(&self, path: &Path, expect: Option<&ObjectRef>) -> Result<(ObjectRef, StorePin)> {
        if let Some(expect) = expect.filter(|expect| !self.is_link(&expect.sha256)) {
            if let Some(pin) = self.pin_if_present(expect)? { return Ok((expect.clone(), pin)); }
        }
        self.put_pinned(File::open(path).map_err(fail("open", path))?, expect)
    }

    /// Whether `object` is here whole, without touching it: a look (a listing), not a use.
    pub fn holds(&self, object: &ObjectRef) -> bool {
        self.path(object).is_ok_and(|path| stat_blob(&path).is_ok_and(|m| m.len() == object.length))
    }

    /// Whether `object` is a file of this store's own, whole.
    pub fn owns(&self, object: &ObjectRef) -> bool {
        self.path(object).is_ok_and(|path| fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && m.len() == object.length))
    }

    /// Whether `object` was put here, by its place alone: its file, or a link (`link`), whose folder isn't looked at. For what mustn't
    /// wait for that folder; `holds` says whether it can be read now.
    pub fn placed(&self, object: &ObjectRef) -> bool {
        self.owns(object) || self.is_link(&object.sha256)
    }

    /// Whether what's at the object `sha256`'s place is a link (`link`), and no file of this store's own.
    pub fn is_link(&self, sha256: &str) -> bool {
        self.blob(sha256).is_ok_and(|path| fs::symlink_metadata(path).is_ok_and(|m| m.is_symlink()))
    }

    /// `object` here as a link to `file`, in a folder of models that others keep and this store never writes: nothing is copied, and it
    /// takes no room. The caller hashed `file`, which had `modified` as its time of change before that; changed since, it's absent here
    /// (`cozytensors::store::stat_blob`). An error where this disk has no such links.
    #[cfg(feature = "net")]
    pub(crate) fn link(&self, object: &ObjectRef, file: &Path, modified: std::time::SystemTime) -> Result<()> {
        let path = self.path(object)?;
        let shard = path.parent().expect("a blob has a shard");
        create_dir_below(&self.root, shard).map_err(fail("create", shard))?;
        let gc = self.gc_read();
        if self.is_link(&object.sha256) {
            // Moved aside and looked at, not removed: a file of this store's own may have taken its place just now, and stays.
            let aside = self.root.join("tmp").join(format!("link-{}", object.sha256));
            fs::rename(&path, &aside).map_err(fail("move aside", &path))?;
            if !fs::symlink_metadata(&aside).map_err(fail("look at", &aside))?.is_symlink() {
                return fs::rename(&aside, &path).map_err(fail("put back", &path));
            }
            fs::remove_file(&aside).map_err(fail("remove", &aside))?;
        }
        durable::symlink_dated(file, &path, modified).map_err(|e| fail("link", &path)(e.into()))?;
        // A disk that keeps times less finely than the folder's would never find its link fitting.
        if fs::symlink_metadata(&path).and_then(|link| link.modified()).map_err(fail("look at", &path))? != modified {
            fs::remove_file(&path).map_err(fail("remove", &path))?;
            return Err(fail("link", &path)(io::ErrorKind::Unsupported.into()));
        }
        drop(gc);
        stat_blob(&path).map(drop).map_err(fail("look at", &path))
    }

    /// Where `object`'s bytes are as a file of this store's own: what's a link here (`link`) is
    /// copied in first, respecting what models leave free on the disk. For what a person keeps, or
    /// is handed as a file.
    pub fn own(&self, object: &ObjectRef) -> Result<PathBuf> {
        let (path, _pin, _replaced) = self.own_replacing(object)?;
        Ok(path)
    }

    /// Materializes every linked object in `objects` as this store's own file while holding all of
    /// `objects` against GC until [`Owned::commit`] is called. Checks total model headroom before
    /// copying any bytes; if any copy fails or the returned [`Owned`] drops uncommitted, every
    /// newly copied blob is immediately reverted to its prior link (or removed).
    pub fn own_objects(&self, objects: &[ObjectRef]) -> Result<Owned> {
        self.own_objects_with(objects, |_| Ok(()), |error| error)
    }

    /// Like [`Store::own_objects`], invoking `room(linked)` while `objects` are held against
    /// eviction (before copying any bytes) so callers can make or verify model disk room via
    /// higher-level policy (e.g. `Service::room_for`).
    pub fn own_objects_with<E>(
        &self,
        objects: &[ObjectRef],
        room: impl FnOnce(&[ObjectRef]) -> std::result::Result<(), E>,
        map_err: impl Fn(Error) -> E,
    ) -> std::result::Result<Owned, E> {
        let mut unique: Vec<ObjectRef> = objects.to_vec();
        unique.sort();
        unique.dedup();
        let (mut owned, linked) = {
            // Acquire `gc_read` across pinning, `active.owning` registration, and the `is_link`
            // snapshot (strict `gc_lock -> active` order) so a concurrent `revert_owned` under
            // `gc_write` either runs completely before us (making us see the restored link) or
            // sees our `active.owning` mark and skips reverting our blobs.
            let _gc = self.gc_read();
            let hold = retention::Hold::new_locked(self, unique.iter().map(|object| object.sha256.clone()));
            let owning: Vec<String> = unique.iter().map(|object| object.sha256.clone()).collect();
            {
                let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
                for sha in &owning {
                    *active.owning.entry(sha.clone()).or_default() += 1;
                }
            }
            let owned = Owned {
                store: self.clone(),
                hold: Some(hold),
                owning,
                replaced: Vec::new(),
                committed: false,
            };
            let linked: Vec<ObjectRef> = unique.into_iter().filter(|object| self.is_link(&object.sha256)).collect();
            (owned, linked)
        };
        let linked_bytes: u64 = linked.iter().map(|object| object.length).sum();
        if linked_bytes > 0 {
            room(&linked)?;
            self.check_model_room(linked_bytes).map_err(&map_err)?;
        }
        for object in &linked {
            let (_, _pin, replaced) = self.own_replacing(object).map_err(&map_err)?;
            if let Some(prior) = replaced {
                owned.replaced.push((object.clone(), prior));
            }
        }
        Ok(owned)
    }

    fn own_replacing(&self, object: &ObjectRef) -> Result<(PathBuf, Option<StorePin>, Option<PriorLink>)> {
        let path = self.path(object)?;
        if !self.is_link(&object.sha256) {
            return Ok((path, None, None));
        }
        let prior = link_state(&path);
        let kept_by_others = |_| invalid(&path, "its file is in the folder of shared models (machine.base_store), which isn't there now or changed");
        let src = self.file(object).map_err(kept_by_others)?;
        let mut admission = self.stream_into(self.admit_of_model(object)?, src)?;
        let (got, blob) = admission.prepare_install()?;
        let _gc = self.gc_read();
        let was_link = self.is_link(&got.sha256);
        self.install(&admission.temp, &blob, &got)?;
        let pin = StorePin::new_locked(self, [got.sha256]);
        Ok((path, Some(pin), was_link.then_some(prior)))
    }

    fn revert_owned(&self, reverted: &[(ObjectRef, PriorLink)]) {
        let _gc = self.gc_write();
        // Fail closed if refs or any `local/` closure cannot be read so we never revert a blob
        // owned by a `local/` ref.
        let Ok(models) = self.refs() else {
            return;
        };
        let mut local_owned = BTreeSet::new();
        for model in models
            .iter()
            .filter(|model| model.name.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("local/")))
        {
            for tree in model.roots() {
                let Ok(closure) = self.closure(tree) else {
                    return;
                };
                local_owned.extend(closure.into_iter().map(|object| object.sha256));
            }
        }
        let still_owning: BTreeSet<String> = self
            .active
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .owning
            .keys()
            .cloned()
            .collect();
        let mut pinned: Option<BTreeSet<String>> = None;
        let mut changed = false;
        for (object, prior) in reverted {
            if local_owned.contains(&object.sha256) || still_owning.contains(&object.sha256) {
                continue;
            }
            if !self.owns(object) {
                continue;
            }
            let Ok(blob) = self.path(object) else { continue };
            let restored = prior
                .as_ref()
                .is_some_and(|(target, modified)| self.restore_link(&blob, target, *modified));
            if restored {
                changed = true;
                continue;
            }
            // Before falling back to unlinking the own file, fail closed and never delete a blob
            // pinned by any active `Hold`, `StorePin`, durable `Lease`, or `FileRoot`.
            if pinned.is_none() {
                let Ok(holders) = self.holders_except(None, false) else {
                    break;
                };
                let mut keep: BTreeSet<String> = holders.into_keys().collect();
                keep.extend(self.leased_digests());
                pinned = Some(keep);
            }
            if !pinned.as_ref().unwrap().contains(&object.sha256)
                && self.discard(&object.sha256).ok().flatten().is_some()
            {
                changed = true;
            }
        }
        if changed {
            let _ = self.stamp_eviction();
        }
    }

    fn restore_link(&self, blob: &Path, target: &Path, modified: std::time::SystemTime) -> bool {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let temp = self
            .root
            .join("tmp")
            .join(format!("revert-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        if durable::symlink_dated(target, &temp, modified).is_err() {
            let _ = fs::remove_file(&temp);
            return false;
        }
        if fs::rename(&temp, blob).is_err() {
            let _ = fs::remove_file(&temp);
            return false;
        }
        if self.flushes() {
            if let Some(shard) = blob.parent() {
                let _ = sync_dir(shard);
            }
        }
        true
    }

    /// True when `object` is here whole. The one presence check (offline reads, the Fetcher,
    /// admission): when the on-disk length differs from `object.length`, hash the blob first. If
    /// its bytes match `object.sha256`, the caller's length is wrong — leave the valid blob
    /// untouched and return [`Error::Mismatch`]. Only remove a genuinely corrupt blob whose bytes
    /// fail their own digest and that is not currently held or leased.
    pub fn reuse(&self, object: &ObjectRef) -> Result<bool> {
        let path = self.path(object)?;
        let mut file = match open_blob(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(fail("open", &path)(error)),
        };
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
        drop(file);
        // Never block or deadlock when called under an active `gc_read` guard (e.g. `update_ref`).
        let _gc = match self.gc_lock.try_write() {
            Ok(guard) => guard,
            Err(TryLockError::WouldBlock) => return Ok(false),
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
        };
        if self.holders_except(None, false)?.contains_key(&object.sha256) {
            return Ok(false);
        }
        // Re-check after acquiring exclusive GC lock in case a concurrent admission replaced it.
        match fs::metadata(&path) {
            Ok(meta) if meta.len() == object.length => return Ok(true),
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(err) => return Err(fail("stat", &path)(err)),
        }
        match fs::remove_file(&path) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(fail("remove", &path)(error)),
            _ => self.stamp_eviction().map(|()| false),
        }
    }

    /// Opens blob `sha256` and acquires a shared lock so concurrent GC never unlinks an open
    /// `Store::file()` reader.
    pub(super) fn open_blob(&self, sha256: &str) -> Result<File> {
        let path = self.blob(sha256)?;
        let file = match open_blob(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(Error::Absent(sha256.to_owned()))
            }
            Err(error) => return Err(fail("open", &path)(error)),
        };
        // A link's file isn't this store's to lock, and goes on being read once the link is gone.
        if !self.is_link(sha256) {
            file.lock_shared().map_err(fail("lock", &path))?;
        }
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
            // Track before creating so concurrent `sweep_tmp` / `sweep_orphan_tmp` never unlink it.
            self.active.lock().unwrap_or_else(PoisonError::into_inner).temps.insert(path.clone());
            // Readable: a partial's commit hashes what it wrote from this file.
            match OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
                Ok(file) => return Ok((path, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => { self.untrack_temp(&path); continue; }
                Err(error) => { self.untrack_temp(&path); return Err(fail("create", &path)(error)); }
            }
        }
    }

    fn untrack_temp(&self, path: &Path) {
        self.active.lock().unwrap_or_else(PoisonError::into_inner).temps.remove(path);
    }

    /// Names a finished temp `blob` of `object`, unless a whole copy is there already; a damaged
    /// one is replaced, and so is a link (`link`).
    fn install(&self, temp: &Path, blob: &Path, object: &ObjectRef) -> Result<()> {
        if !self.is_link(&object.sha256) && self.reuse(object)? {
            let _ = fs::remove_file(temp);
            return Ok(());
        }
        let shard = blob.parent().expect("a blob has a shard");
        let created = !shard.is_dir();
        if created {
            create_dir_below(&self.root, shard).map_err(fail("create", shard))?;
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
        let res = (|| {
            file.write_all(bytes)
                .and_then(|()| if flush { file.sync_data() } else { Ok(()) })
                .map_err(fail("write", &temp))?;
            drop(file);
            let dir = path.parent().expect("a record has a directory");
            let created = !dir.is_dir();
            if created {
                create_dir_below(&self.root, dir).map_err(fail("create", dir))?;
            }
            fs::rename(&temp, path).map_err(fail("rename into", path))?;
            if flush {
                if created {
                    sync_dir(dir.parent().expect("a record directory has a parent"))?;
                }
                sync_dir(dir)?;
            }
            Ok(())
        })();
        if res.is_err() {
            let _ = fs::remove_file(&temp);
        }
        self.untrack_temp(&temp);
        res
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

type PriorLink = Option<(PathBuf, std::time::SystemTime)>;

#[cfg(unix)]
fn link_state(path: &Path) -> PriorLink {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.is_symlink() {
        return None;
    }
    Some((fs::read_link(path).ok()?, meta.modified().ok()?))
}

#[cfg(not(unix))]
fn link_state(_path: &Path) -> PriorLink {
    None
}

/// Linked model objects materialized as this store's own files (`Store::own_objects`), held
/// against GC until [`Owned::commit`] is called (after `update_ref`). Dropped uncommitted on any
/// error halfway, every blob this call copied is immediately reverted to its prior link or
/// removed so no orphaned copies stay on disk.
#[must_use = "dropping Owned before commit() reverts every newly copied file"]
pub struct Owned {
    store: Store,
    hold: Option<Arc<retention::Hold>>,
    owning: Vec<String>,
    replaced: Vec<(ObjectRef, PriorLink)>,
    committed: bool,
}

impl Owned {
    /// Marks the materialized files as rooted by their caller (e.g. after `update_ref`),
    /// releasing the in-flight GC hold without reverting them.
    pub fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        self.hold.take();
        {
            let mut active = self.store.active.lock().unwrap_or_else(PoisonError::into_inner);
            for sha in &self.owning {
                if let Some(count) = active.owning.get_mut(sha) {
                    *count -= 1;
                    if *count == 0 {
                        active.owning.remove(sha);
                    }
                }
            }
        }
        if !self.committed && !self.replaced.is_empty() {
            self.store.revert_owned(&self.replaced);
        }
    }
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

    fn prepare_install(&mut self) -> Result<(ObjectRef, PathBuf)> {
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
        Ok((got, blob))
    }

    /// Hashes, checks, flushes and names the bytes written. Whatever the end, they stay nowhere else.
    pub fn finish(mut self) -> Result<ObjectRef> {
        let (got, blob) = self.prepare_install()?;
        self.store.install(&self.temp, &blob, &got)?;
        Ok(got)
    }

    /// Like [`Self::finish`], atomically acquiring a [`StorePin`] under `gc_read` on install.
    pub fn finish_pinned(mut self) -> Result<(ObjectRef, StorePin)> {
        let (got, blob) = self.prepare_install()?;
        let _gc = self.store.gc_read();
        self.store.install(&self.temp, &blob, &got)?;
        Ok((got.clone(), StorePin::new_locked(&self.store, [got.sha256])))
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
        self.paced.wrote(file, self.length, n as u64)?;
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
        self.store.untrack_temp(&self.temp);
    }
}

/// An object a fetch or an upload writes at its offsets (`tmp/partial-<sha256>`, as long as the object),
/// kept across a cut or a kill: `.held` beside it records each stretch once written, so the next asks
/// only for the rest. Nothing is hashed until commit, which reads the whole file back: only the object's digest
/// lets it in, and wrong bytes leave nothing kept. Nor does a write that the disk refused.
pub struct Partial {
    store: Store,
    object: ObjectRef,
    temp: PathBuf,
    /// Shared with its writers, and gone for them too once the partial commits or drops.
    file: Arc<RwLock<Option<File>>>,
    journal: Option<Arc<Mutex<File>>>,
    held: Arc<Mutex<Vec<(u64, u64)>>>,
    refused: Refused,
    /// Whether what it holds outlives it.
    keep: bool,
}

/// The first write of a partial that the disk refused. One of its writers hears of it, once, and then the file still reads
/// whole and its flush succeeds: every later write and the commit fail with this.
type Refused = Arc<OnceLock<crate::err::Refusal>>;

/// Flush batched `.held` journal stretches every 16 MiB (or on `flush()` / `Drop`).
const JOURNAL_BATCH: u64 = 16 << 20;

/// Bytes written at their offsets, each stretch recorded once written.
pub struct Stretch {
    file: Arc<RwLock<Option<File>>>,
    journal: Option<Arc<Mutex<File>>>,
    held: Arc<Mutex<Vec<(u64, u64)>>>,
    refused: Refused,
    path: PathBuf,
    pub(crate) paced: durable::Paced,
    /// Unflushed contiguous stretch pending write to `.held`.
    pending: Option<(u64, u64)>,
}

impl Stretch {
    /// `bytes` at `at`, the stretch recorded once written. The partial's commit or drop waits for a write
    /// under way; what comes later lands nowhere.
    pub fn write_at(&mut self, at: u64, bytes: &[u8]) -> crate::err::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if let Some(refusal) = self.refused.get() {
            return Err(refusal.clone());
        }
        let end = at + bytes.len() as u64;
        {
            let open = self.file.read().unwrap_or_else(PoisonError::into_inner);
            let Some(file) = open.as_ref() else {
                return Ok(());
            };
            write_all_at(file, bytes, at).map_err(|error| fail("write", &self.path)(error).refusal())?;
            self.paced.wrote(file, at, bytes.len() as u64).map_err(|error| self.refuse(error))?;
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

    /// Returns once the disk has all that this one wrote. Its last write: another begins with nothing of it to wait behind.
    pub fn finish(&mut self) -> crate::err::Result<()> {
        let open = self.file.read().unwrap_or_else(PoisonError::into_inner);
        let Some(file) = open.as_ref() else { return Ok(()) };
        let finished = self.paced.finish(file);
        finished.map_err(|error| self.refuse(error))
    }

    /// Nothing of the partial is resumed: its files go at once, for a kill that comes before its drop.
    fn refuse(&self, error: io::Error) -> crate::err::Refusal {
        let refusal = fail("write", &self.path)(error).refusal();
        let refusal = self.refused.get_or_init(|| refusal).clone();
        let _ = fs::remove_file(journal_path(&self.path));
        let _ = fs::remove_file(&self.path);
        refusal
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
    pub fn writer(&self) -> Stretch {
        Stretch {
            file: self.file.clone(),
            journal: self.journal.clone(),
            held: self.held.clone(),
            refused: self.refused.clone(),
            path: self.temp.clone(),
            paced: durable::Paced::default(),
            pending: None,
        }
    }

    /// As `writer`, for a request of a download: they take turns at the disk.
    pub(crate) fn writer_of_many(&self) -> Stretch {
        let mut writer = self.writer();
        writer.paced = durable::Paced::one_of_many();
        writer
    }

    /// Takes the file from every writer, once the writes under way are done.
    fn end(&self) -> Option<File> {
        self.file.write().unwrap_or_else(PoisonError::into_inner).take()
    }

    /// The shared file: read-locked, it stands for a write under way.
    #[cfg(test)]
    pub(crate) fn shared_file(&self) -> Arc<RwLock<Option<File>>> {
        self.file.clone()
    }

    fn prepare_commit(&mut self) -> crate::err::Result<(ObjectRef, PathBuf)> {
        let mut file = self.end().expect("a partial has its file until it commits");
        if let Some(refusal) = self.refused.get() {
            return Err(refusal.clone());
        }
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
                // Kept, it would fail like this at every resume.
                drop(file);
                self.journal.take();
                let _ = fs::remove_file(journal_path(&self.temp));
                let _ = fs::remove_file(&self.temp);
                return Err(fail("read", &self.temp)(error).refusal());
            }
        };
        if got != self.object {
            drop(file);
            self.journal.take();
            let _ = fs::remove_file(journal_path(&self.temp));
            let _ = fs::remove_file(&self.temp);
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
                drop(file);
                self.journal.take();
                let _ = fs::remove_file(journal_path(&self.temp));
                let _ = fs::remove_file(&self.temp);
                return Err(error.refusal());
            }
        };
        drop(file);
        self.journal.take();
        let _ = fs::remove_file(journal_path(&self.temp));
        Ok((got, blob))
    }

    /// Hashes what was written and installs it: only the object's digest lets it in.
    pub fn commit(mut self) -> crate::err::Result<()> {
        let (got, blob) = self.prepare_commit()?;
        let installed = self.store.install(&self.temp, &blob, &got);
        if installed.is_err() {
            let _ = fs::remove_file(&self.temp);
        }
        installed.map_err(Error::refusal)
    }

    /// Like [`Self::commit`], atomically acquiring a [`StorePin`] under `gc_read` on install.
    pub fn commit_pinned(mut self) -> crate::err::Result<StorePin> {
        let (got, blob) = self.prepare_commit()?;
        let _gc = self.store.gc_read();
        if let Err(error) = self.store.install(&self.temp, &blob, &got) {
            let _ = fs::remove_file(&self.temp);
            return Err(error.refusal());
        }
        Ok(StorePin::new_locked(&self.store, [got.sha256]))
    }
}

impl Drop for Partial {
    fn drop(&mut self) {
        self.end();
        self.journal.take();
        if self.keep {
            self.store.active.lock().unwrap_or_else(PoisonError::into_inner).partials.remove(&self.object.sha256);
        } else {
            let _ = fs::remove_file(&self.temp);
            self.store.untrack_temp(&self.temp);
        }
    }
}

/// A cut fetch's file, to go on with. `prepare_commit` protects a whole one before `install` names it: a kill in between leaves it
/// read-only (tfs-330).
fn reopen(temp: &Path) -> io::Result<File> {
    let open = || OpenOptions::new().read(true).write(true).open(temp);
    let opened = open();
    #[cfg(unix)]
    if matches!(&opened, Err(error) if error.kind() == io::ErrorKind::PermissionDenied) {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(temp, fs::Permissions::from_mode(0o600))?;
        return open();
    }
    opened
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

struct InProcessClaim {
    sha256: String,
    active: Arc<Mutex<ActiveOps>>,
    gate: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for InProcessClaim {
    fn drop(&mut self) {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        let mut held = self.gate.0.lock().unwrap_or_else(PoisonError::into_inner);
        *held = false;
        self.gate.1.notify_one();
        if Arc::strong_count(&self.gate) == 2 {
            active.claims.remove(&self.sha256);
        }
    }
}

impl Store {
    /// Claims `object`'s download inside this single-writer process until the returned guard
    /// drops (zero `tmp/fetching-*` lockfiles on disk). Returns `None` if already claimed.
    pub fn claim(&self, object: &ObjectRef) -> Option<Box<dyn Send + Sync>> {
        let gate = {
            let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(active.claims.entry(object.sha256.clone()).or_insert_with(|| Arc::new((Mutex::new(false), Condvar::new()))))
        };
        let mut held = gate.0.lock().unwrap_or_else(PoisonError::into_inner);
        if *held {
            return None;
        }
        *held = true;
        drop(held);
        Some(Box::new(InProcessClaim { sha256: object.sha256.clone(), active: Arc::clone(&self.active), gate }))
    }

    /// Blocking counterpart to [`Store::claim`]: waits on the in-process condition variable until
    /// any concurrent download of `object` finishes (zero `tmp/fetching-*` lockfiles on disk).
    pub fn claim_blocking(&self, object: &ObjectRef) -> Box<dyn Send + Sync> {
        let gate = {
            let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(active.claims.entry(object.sha256.clone()).or_insert_with(|| Arc::new((Mutex::new(false), Condvar::new()))))
        };
        let mut held = gate.0.lock().unwrap_or_else(PoisonError::into_inner);
        while *held {
            held = gate.1.wait(held).unwrap_or_else(PoisonError::into_inner);
        }
        *held = true;
        drop(held);
        Box::new(InProcessClaim { sha256: object.sha256.clone(), active: Arc::clone(&self.active), gate })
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
pub(crate) fn test_store(root: impl Into<PathBuf>) -> (StoreWriter, Store) {
    let mut writer = StoreWriter::open_exclusive(root).unwrap();
    writer.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
    let store = writer.store().clone();
    (writer, store)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn a_store_brings_back_no_folder_that_has_gone() {
        let dir = tempfile::tempdir().unwrap();
        let place = dir.path().join("place");
        assert!(Store::shared(place.join("store")).is_err());
        assert!(!place.exists());
        fs::create_dir(&place).unwrap();
        let store = Store::shared(place.join("store")).unwrap();
        store.put(&b"before"[..], None).unwrap();
        fs::remove_dir_all(&place).unwrap();
        assert!(store.put(&b"after"[..], None).is_err());
        assert!(!place.exists());
    }

    #[test]
    fn stale_held_journal_with_missing_partial_is_truncated() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());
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
        let mut writer = partial.writer();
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
    fn fallback_partial_is_protected_against_gc_sweep_while_active() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());
        let obj = ObjectRef::of(b"concurrent-fallback-partial");

        let first = store.partial(&obj).unwrap();
        let fallback = store.partial(&obj).unwrap();
        assert!(!fallback.keep);
        assert!(fallback.temp.exists());

        // Running GC sweep while the fallback partial is live must leave its temp file intact.
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(fallback.temp.exists(), "active fallback partial must survive GC sweep");

        let temp_path = fallback.temp.clone();
        drop(fallback);
        assert!(!temp_path.exists(), "dropping fallback partial must remove its temp file");
        drop(first);
    }

    #[test]
    fn drop_partials_removes_journal_and_data_leaving_active_intact() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());
        let idle = ObjectRef::of(b"idle-partial");
        let active = ObjectRef::of(b"active-partial");

        let p_idle = store.partial(&idle).unwrap();
        let mut w = p_idle.writer();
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
        let (_w, store) = test_store(dir.path());
        let payload = vec![0x5au8; (JOURNAL_BATCH as usize) + 4096];
        let obj = ObjectRef::of(&payload);
        let jpath = journal_path(&store.root().join("tmp").join(format!("partial-{}", obj.sha256)));

        let partial = store.partial(&obj).unwrap();
        let mut writer = partial.writer();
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
    fn in_process_claim_prevents_simultaneous_holders_with_zero_lockfiles() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());
        let obj = ObjectRef::of(b"claimed-object");
        let lock_path = store.root().join("tmp").join(format!("fetching-{}", obj.sha256));

        let c1 = store.claim(&obj).expect("first claim succeeds");
        assert!(!lock_path.exists(), "single-writer claim must never create tmp/fetching-* lockfiles");
        assert!(store.claim(&obj).is_none(), "second claim must be rejected while first holds");
        drop(c1);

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
        assert!(!lock_path.exists());
    }

    #[test]
    fn partial_commit_cleans_up_journal_on_success_and_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());

        let good = b"verified-partial-bytes";
        let obj = ObjectRef::of(good);
        let p = store.partial(&obj).unwrap();
        let partial_path = store.root().join("tmp").join(format!("partial-{}", obj.sha256));
        let jpath = journal_path(&partial_path);
        let mut w = p.writer();
        w.write_at(0, good).unwrap();
        drop(w);
        p.commit().unwrap();
        assert!(!partial_path.exists());
        assert!(!jpath.exists());
        assert_eq!(store.read(&obj).unwrap(), good);

        let bad_obj = ObjectRef::of(b"expected-different-bytes");
        let p_bad = store.partial(&bad_obj).unwrap();
        let bad_path = store.root().join("tmp").join(format!("partial-{}", bad_obj.sha256));
        let bad_jpath = journal_path(&bad_path);
        let mut w = p_bad.writer();
        w.write_at(0, b"corrupted-wrong-payload!").unwrap();
        drop(w);
        assert!(p_bad.commit().is_err());
        assert!(!bad_path.exists());
        assert!(!bad_jpath.exists());
    }

    /// Killed after `prepare_commit` protected the file: with its journal still there, and with it just removed. The next process
    /// finishes both, the first without fetching a byte again.
    #[cfg(unix)]
    #[test]
    fn a_whole_partial_left_read_only_by_a_kill_is_finished_by_the_next_process() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let (journaled, bare) = (&b"protected, its journal still there"[..], &b"protected, its journal gone"[..]);
        let path = |store: &Store, data: &[u8]| store.root().join("tmp").join(format!("partial-{}", ObjectRef::of(data).sha256));
        {
            let (_w, store) = test_store(dir.path());
            for data in [journaled, bare] {
                store.partial(&ObjectRef::of(data)).unwrap().writer().write_at(0, data).unwrap();
                fs::set_permissions(path(&store, data), fs::Permissions::from_mode(0o444)).unwrap();
            }
            fs::remove_file(journal_path(&path(&store, bare))).unwrap();
        }
        let (_w, store) = test_store(dir.path());
        assert!(path(&store, journaled).exists() && !path(&store, bare).exists(), "the start keeps what can go on, and only that");
        for (data, held) in [(journaled, vec![(0, journaled.len() as u64)]), (bare, vec![])] {
            let partial = store.partial(&ObjectRef::of(data)).unwrap();
            assert_eq!(partial.held(), held);
            if held.is_empty() {
                partial.writer().write_at(0, data).unwrap();
            }
            partial.commit().unwrap();
            assert_eq!(store.read(&ObjectRef::of(data)).unwrap(), data);
        }
    }

    /// The disk's refusal is told to one writer, once: after it the bytes still read whole, and a flush succeeds.
    #[test]
    fn a_partial_the_disk_refused_a_write_of_is_neither_named_nor_resumed() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());
        let good = [1u8; 8192];
        let obj = ObjectRef::of(&good);
        let partial = store.partial(&obj).unwrap();
        let (mut told, mut other) = (partial.writer(), partial.writer());
        told.write_at(0, &good[..4096]).unwrap();
        told.flush().unwrap();
        other.write_at(4096, &good[4096..]).unwrap();

        let refusal = told.refuse(io::Error::from_raw_os_error(5));
        assert_eq!(refusal.code, Code::DISK_FAILED);
        assert_eq!(other.write_at(0, &good).unwrap_err().detail, refusal.detail);
        drop((told, other));
        assert_eq!(partial.commit().unwrap_err().detail, refusal.detail);
        assert!(!store.holds(&obj));

        let again = store.partial(&obj).unwrap();
        assert!(again.held().is_empty());
        again.writer().write_at(0, &good).unwrap();
        again.commit().unwrap();
        assert_eq!(store.read(&obj).unwrap(), good);
    }

    #[test]
    fn a_write_after_the_commit_does_not_change_the_object() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());
        let good = [1u8; 4096];
        let obj = ObjectRef::of(&good);
        let partial = store.partial(&obj).unwrap();
        let mut late = partial.writer();
        partial.writer().write_at(0, &good).unwrap();
        partial.commit().unwrap();
        late.write_at(0, &[2; 4096]).unwrap();
        assert!(fs::read(store.path(&obj).unwrap()).unwrap() == good);
    }

    #[test]
    fn a_dropped_partials_writer_does_not_reach_the_next_partial_of_the_object() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());
        let good = [1u8; 4096];
        let obj = ObjectRef::of(&good);
        let cut = store.partial(&obj).unwrap();
        let mut late = cut.writer();
        drop(cut);
        let partial = store.partial(&obj).unwrap();
        partial.writer().write_at(0, &good).unwrap();
        late.write_at(0, &[2; 4096]).unwrap();
        partial.commit().unwrap();
    }

    /// On Windows a write moves the position the commit reads by.
    #[test]
    fn a_commit_is_not_disturbed_by_parts_sent_twice() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());
        let good: Vec<u8> = (0..8u32 << 20).map(|at| (at / 4096) as u8).collect();
        let obj = ObjectRef::of(&good);
        let partial = store.partial(&obj).unwrap();
        partial.writer().write_at(0, &good).unwrap();

        let done = AtomicBool::new(false);
        std::thread::scope(|threads| {
            for _ in 0..2 {
                let mut again = partial.writer();
                let (good, done) = (&good, &done);
                threads.spawn(move || {
                    for _ in (0..20_000).take_while(|_| !done.load(Ordering::Acquire)) {
                        again.write_at(0, &good[..4096]).unwrap();
                    }
                });
            }
            let committed = partial.commit();
            done.store(true, Ordering::Release);
            committed.unwrap();
        });
        assert_eq!(store.read(&obj).unwrap(), good);
    }

    #[test]
    fn admission_write_after_sync_data_clears_synced_flag_before_finish() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, mut store) = test_store(dir.path());
        store.durability = Durability::Durable;
        let mut admit = store.admit(None).unwrap();
        assert!(!admit.synced);

        admit.write_all(b"first-half-").unwrap();
        admit.sync_data().unwrap();
        assert!(admit.synced, "sync_data must mark admission synced when store flushes");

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
    fn reuse_wrong_length_preserves_valid_blob_and_corrupt_respects_leases_and_gc_guard() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = test_store(dir.path());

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

        let expected_bytes = b"corrupt-on-disk-blob-expected";
        let expected_ref = ObjectRef::of(expected_bytes);
        let corrupt_path = store.path(&expected_ref).unwrap();
        fs::create_dir_all(corrupt_path.parent().unwrap()).unwrap();
        fs::write(&corrupt_path, b"truncated").unwrap();
        let hold = store.hold(std::slice::from_ref(&expected_ref)).unwrap();
        assert!(!store.reuse(&expected_ref).unwrap());
        assert!(corrupt_path.exists(), "held blob must not be unlinked by reuse()");
        drop(hold);

        {
            let _gc = store.gc_read();
            assert!(!store.reuse(&expected_ref).unwrap());
            assert!(corrupt_path.exists());
        }

        assert!(!store.reuse(&expected_ref).unwrap());
        assert!(!corrupt_path.exists());
    }
}

