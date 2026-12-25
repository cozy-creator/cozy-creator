//! Single-writer TensorFS store authority (`tfs-315`, `tfs-316`):
//! `!Clone` [`StoreWriter`] holding exclusive `<root>/owner.lock` (`STORE_BUSY`), unified
//! [`DiskBudget`] (`Model | Partial | Staging | Derived`), fail-closed
//! [`crate::ExecLayout::validate_header`] on publish/ingest, durable pinned `leases/<id>.json`
//! (in-memory under `zero_trace`), and `WriterState::Reconciling -> Active` boot safety gate.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::gc::Collected;
use super::retention::list;
use super::{fail, invalid, normalize_digest, platform, Error, Partial, Result, Store, StorePin};
use crate::format::{is_digest, is_header, Header, ObjectRef, Tree};

pub const OWNER_LOCK: &str = "owner.lock";
const LEASES_DIR: &str = "leases";
pub type LeaseId = String;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriterState { Reconciling, Active }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BudgetCategory { Model, Partial, Staging, Derived }
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskBudget {
    pub model_bytes: u64, pub partial_bytes: u64, pub staging_bytes: u64, pub derived_bytes: u64,
    pub limit_bytes: Option<u64>,
}
impl DiskBudget {
    pub fn category(&self, cat: BudgetCategory) -> u64 {
        match cat {
            BudgetCategory::Model => self.model_bytes, BudgetCategory::Partial => self.partial_bytes,
            BudgetCategory::Staging => self.staging_bytes, BudgetCategory::Derived => self.derived_bytes,
        }
    }
    pub fn total_bytes(&self) -> u64 {
        self.model_bytes.saturating_add(self.partial_bytes).saturating_add(self.staging_bytes).saturating_add(self.derived_bytes)
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseRecord {
    pub lease_id: LeaseId, pub worker_id: String, pub digests: BTreeSet<String>, pub created_at_ms: u64,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReconciliationReport {
    pub retained_leases: Vec<LeaseId>, pub released_leases: Vec<LeaseId>,
    pub preserved_resumable_partials: usize,
    pub swept_orphan_partials: usize, pub swept_orphan_staging: usize,
}
#[derive(Clone, Debug, Default)]
pub struct StoreWriterOptions {
    pub zero_trace: bool, pub budget_limit_bytes: Option<u64>,
    pub derived_dir: Option<PathBuf>,
    /// Diagnostic label for a prior holder reported by the caller (e.g. a recorded stuck daemon).
    /// Acquisition still requires obtaining the real OS exclusive lock on `owner.lock`; a
    /// contended lock always fails with [`Error::StoreBusy`].
    pub take_over_holder: Option<String>,
}
#[derive(Debug)]
pub(crate) struct ReleaseSignal {
    done: Mutex<bool>,
    cv: Condvar,
}

impl ReleaseSignal {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            done: Mutex::new(false),
            cv: Condvar::new(),
        })
    }

    fn mark_released(&self) {
        *self.done.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.cv.notify_all();
    }

    pub(crate) fn is_released(&self) -> bool {
        *self.done.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn wait(&self) {
        let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        while !*done {
            done = self.cv.wait(done).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Non-owning observer for an in-process [`OwnerLock`] on `<root>/owner.lock`.
///
/// Coordinates same-process shutdown draining via a process-local condvar instead of opening a
/// second OS `flock(2)` file description on `<root>/owner.lock` (which deadlocks on Linux when
/// this process still holds the exclusive lock on another open file description).
#[derive(Clone, Debug)]
pub struct OwnerRelease {
    real: PathBuf,
    owner: Weak<OwnerLock>,
    signal: Arc<ReleaseSignal>,
}

impl OwnerRelease {
    pub(crate) fn of(owner: &Arc<OwnerLock>) -> Self {
        Self {
            real: owner.real.clone(),
            owner: Arc::downgrade(owner),
            signal: Arc::clone(&owner.released),
        }
    }

    /// Canonical store root protected by this owner lock.
    pub fn root(&self) -> &Path {
        &self.real
    }

    /// True once the owning [`OwnerLock`] has unlocked and closed `<root>/owner.lock` and
    /// unregistered from the process-local open-store table.
    pub fn is_released(&self) -> bool {
        self.signal.is_released()
    }

    /// Number of live in-process strong handles (`StoreWriter`, `Store`, `WriterHandle`,
    /// `Partial`, `Admission`) still retaining this owner lock.
    pub fn active_holders(&self) -> usize {
        self.owner.strong_count()
    }

    /// Waits on the process-local condvar until this [`OwnerLock`] drops and releases the OS lock.
    pub fn wait(&self) {
        self.signal.wait();
    }

    /// Waits on the process-local condvar up to `timeout` until this [`OwnerLock`] drops and
    /// releases the OS lock. Returns `true` if released, `false` if timed out while handles in
    /// this process remain alive.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        let done = self.signal.done.lock().unwrap_or_else(PoisonError::into_inner);
        let (done, _) = self
            .signal
            .cv
            .wait_timeout_while(done, timeout, |released| !*released)
            .unwrap_or_else(PoisonError::into_inner);
        *done
    }
}

#[derive(Debug)]
pub(crate) struct OwnerLock {
    id: u64,
    real: PathBuf,
    file: Option<File>,
    registered: AtomicBool,
    released: Arc<ReleaseSignal>,
}

impl OwnerLock {
    pub(crate) fn acquire(real: &Path, take_over_holder: Option<&str>) -> Result<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let lock_path = real.join(OWNER_LOCK);
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false)
            .open(&lock_path).map_err(fail("open", &lock_path))?;
        if !platform::lock::try_claim(&file).map_err(platform("lock", &lock_path))? {
            if let Some(h) = take_over_holder {
                tracing::warn!(
                    "tensorfs: {} owner.lock is still exclusively held ({h}); refusing unlocked takeover",
                    real.display()
                );
            }
            return Err(Error::StoreBusy { path: real.to_path_buf() });
        }
        Ok(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            real: real.to_path_buf(),
            file: Some(file),
            registered: AtomicBool::new(false),
            released: ReleaseSignal::new(),
        })
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn mark_registered(&self) {
        self.registered.store(true, Ordering::Release);
    }

    pub(crate) fn release_signal(&self) -> Arc<ReleaseSignal> {
        Arc::clone(&self.released)
    }
}

impl Drop for OwnerLock {
    fn drop(&mut self) {
        // Release the OS lock and close the descriptor BEFORE unregistering from `OPEN` and
        // waking waiting same-process openers so a concurrent open never observes `EWOULDBLOCK`
        // against this process's own still-closing descriptor.
        if let Some(file) = self.file.take() {
            let _ = file.unlock();
            drop(file);
        }
        if self.registered.load(Ordering::Acquire) {
            super::unregister_owner(&self.real, self.id);
        }
        self.released.mark_released();
    }
}

#[derive(Debug)]
pub(crate) struct LeaseGate {
    state: WriterState,
    leases: BTreeMap<LeaseId, LeaseRecord>,
    boot_leases: BTreeSet<LeaseId>,
    in_process_holds: BTreeMap<u64, BTreeSet<String>>,
}
impl LeaseGate {
    pub(crate) fn active() -> Self {
        Self { state: WriterState::Active, leases: BTreeMap::new(), boot_leases: BTreeSet::new(), in_process_holds: BTreeMap::new() }
    }
    fn reconciling(leases: BTreeMap<LeaseId, LeaseRecord>) -> Self {
        Self { state: WriterState::Reconciling, boot_leases: leases.keys().cloned().collect(), leases, in_process_holds: BTreeMap::new() }
    }
    pub(crate) fn leased_digests(&self) -> BTreeSet<String> { self.leases.values().flat_map(|r| r.digests.iter().cloned()).collect() }
    pub(crate) fn insert_hold(&mut self, digests: BTreeSet<String>) -> u64 {
        static NEXT_HOLD: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_HOLD.fetch_add(1, Ordering::Relaxed);
        self.in_process_holds.insert(id, digests);
        id
    }
    pub(crate) fn extend_hold(&mut self, id: u64, digests: impl IntoIterator<Item = String>) {
        if let Some(entry) = self.in_process_holds.get_mut(&id) { entry.extend(digests); }
    }
    pub(crate) fn remove_hold(&mut self, id: u64) { self.in_process_holds.remove(&id); }
    pub(crate) fn holders(&self) -> HashMap<String, BTreeSet<u32>> {
        let mut out: HashMap<String, BTreeSet<u32>> = HashMap::new();
        let pid = std::process::id();
        for digests in self.in_process_holds.values() {
            for d in digests { out.entry(d.clone()).or_default().insert(pid); }
        }
        for rec in self.leases.values() {
            let holder_pid = rec.worker_id.rsplit_once("-pid-").and_then(|(_, p)| p.parse().ok()).unwrap_or(0);
            for d in &rec.digests { out.entry(d.clone()).or_default().insert(holder_pid); }
        }
        out
    }
}

/// Clonable, lock-free-to-use I/O and disk-budget handle cloned from a [`StoreWriter`].
///
/// Shares the owning [`StoreWriter`]'s OS `owner.lock` guard (`Arc<OwnerLock>`), atomic
/// boot-reconciliation flag, `LeaseGate`, and staging directory list. Callers that wrap
/// [`StoreWriter`] in a `Mutex` MUST clone a [`WriterHandle`] (or [`Store`]) and drop the
/// `StoreWriter` mutex before invoking `Store` I/O (`put_bytes`, `put_bytes_pinned`, `partial`,
/// `used`, `make_room`, `disk_budget`, `publish_header`, `publish_tree`, `admit_folder`,
/// `admit_file`) so `on_short` callbacks (`Service::reclaim_for`) and worker lease operations
/// can never deadlock or stall behind disk walks or GC.
#[derive(Clone, Debug)]
pub struct WriterHandle {
    store: Store,
    budget_limit_bytes: Option<u64>,
    derived_dir: Option<PathBuf>,
    staging_dirs: Arc<Mutex<Vec<PathBuf>>>,
}

impl WriterHandle {
    pub fn root(&self) -> &Path { self.store.root() }
    pub fn store(&self) -> &Store { &self.store }
    pub fn is_reconciling(&self) -> bool { self.store.is_reconciling() }

    pub fn disk_budget(&self) -> Result<DiskBudget> {
        let model_bytes = self.store.objects()?.values().map(|(len, _)| *len).sum();
        let (mut partial_bytes, mut staging_bytes) = (0u64, 0u64);
        for entry in list(&self.root().join("tmp"))? {
            if entry.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("partial-")) {
                if let Ok(m) = fs::symlink_metadata(&entry) { if m.is_file() { partial_bytes = partial_bytes.saturating_add(m.len()); } }
            } else { staging_bytes = staging_bytes.saturating_add(tree_bytes(&entry)); }
        }
        let staging_dirs = self.staging_dirs.lock().unwrap_or_else(PoisonError::into_inner).clone();
        for dir in &staging_dirs { staging_bytes = staging_bytes.saturating_add(tree_bytes(dir)); }
        let derived_bytes = self.derived_dir.as_deref().map_or_else(|| crate::derived::usage_on(self.root()), crate::derived::dir_bytes);
        Ok(DiskBudget { model_bytes, partial_bytes, staging_bytes, derived_bytes, limit_bytes: self.budget_limit_bytes })
    }

    pub fn make_room(&self, incoming: u64) -> Result<Collected> {
        self.store.ensure_not_reconciling()?;
        let mut all = self.store.make_room(incoming)?;
        if self.budget_shortfall(incoming)? > 0 { self.store.sweep_tmp()?; }
        if self.budget_shortfall(incoming)? > 0 { self.store.drop_partials()?; }
        let need = self.budget_shortfall(incoming)?;
        if need > 0 { if let Some(d) = &self.derived_dir { crate::derived::give_back_dir(d, need); } else { crate::derived::give_back(self.root(), need); } }
        let need = self.budget_shortfall(incoming)?;
        if need > 0 { all.add(self.store.collect_garbage(need, Duration::ZERO)?); }
        Ok(all)
    }

    fn budget_shortfall(&self, incoming: u64) -> Result<u64> {
        match self.budget_limit_bytes {
            None => Ok(0),
            Some(cap) => Ok(self.disk_budget()?.total_bytes().saturating_add(incoming).saturating_sub(cap)),
        }
    }

    fn enforce_budget(&self, incoming: u64) -> Result<()> {
        if self.budget_shortfall(incoming)? == 0 { return Ok(()); }
        if !self.is_reconciling() { let _ = self.make_room(incoming)?; }
        if self.budget_shortfall(incoming)? > 0 { return Err(Error::Full { op: "budget", path: self.root().to_path_buf() }); }
        Ok(())
    }

    pub fn put_bytes(&self, bytes: &[u8]) -> Result<ObjectRef> {
        let obj = ObjectRef::of(bytes);
        if !self.store.holds(&obj) { self.enforce_budget(obj.length)?; }
        self.store.put_bytes(bytes)
    }

    pub fn put_bytes_pinned(&self, bytes: &[u8]) -> Result<(ObjectRef, StorePin)> {
        let obj = ObjectRef::of(bytes);
        if let Some(pin) = self.store.pin_if_present(&obj)? {
            return Ok((obj, pin));
        }
        self.enforce_budget(obj.length)?;
        self.store.put_pinned(bytes, Some(&obj))
    }

    pub fn partial(&self, object: &ObjectRef) -> Result<Partial> {
        let existing = self.root().join("tmp").join(format!("partial-{}", object.sha256));
        let already = fs::symlink_metadata(&existing).ok().filter(|m| m.is_file()).map_or(0, |m| m.len());
        self.enforce_budget(object.length.saturating_sub(already))?;
        self.store.partial(object)
    }

    pub fn used<'a>(&self, name: &str, objects: impl IntoIterator<Item = &'a ObjectRef>) -> Result<()> {
        self.store.used(name, objects)
    }

    pub fn publish_header(&self, header_bytes: &[u8]) -> Result<ObjectRef> {
        crate::ExecLayout::validate_header(&Header::from_cbor(header_bytes)?)?;
        self.put_bytes(header_bytes)
    }

    pub fn publish_tree(&self, tree: &Tree) -> Result<ObjectRef> {
        let (_, href) = tree.header()?;
        if self.store.holds(href) {
            crate::ExecLayout::validate_header(&Header::from_cbor(&self.store.read(href)?)?)?;
        }
        self.put_bytes(&tree.to_json()?)
    }

    pub fn admit_folder(&self, dir: &Path, lane: &str) -> Result<(ObjectRef, Vec<ObjectRef>)> {
        for p in super::folder_files(dir, "")?.into_iter().filter(|p| is_header(p)) {
            let at = dir.join(&p);
            crate::ExecLayout::validate_header(&Header::from_cbor(&fs::read(&at).map_err(fail("read", &at))?)?)?;
        }
        self.store.admit_folder(dir, lane)
    }

    pub fn admit_file(&self, path: &Path, lane: &str) -> Result<ObjectRef> {
        crate::ExecLayout::validate_header(&super::file::header(path)?.2)?;
        self.store.admit_file(path, lane)
    }
}

/// Single-writer authority for a TensorFS store root (`!Clone`; wrap in `Arc<Mutex<_>>` only at
/// the single daemon owner). Shares its exclusive OS `owner.lock` guard (`Arc<OwnerLock>`) with
/// its [`Store`] and [`WriterHandle`] handles so no cloned writable handle can ever outlive OS
/// lock exclusivity. All `Store` I/O and budget-enforcing writes live exclusively on
/// [`WriterHandle`] so callers sharing a `Mutex<StoreWriter>` cannot invoke `maintain()` /
/// `on_short` while holding the writer mutex.
#[derive(Debug)]
pub struct StoreWriter {
    store: Store, gate: Arc<Mutex<LeaseGate>>, zero_trace: bool,
    budget_limit_bytes: Option<u64>, derived_dir: Option<PathBuf>, staging_dirs: Arc<Mutex<Vec<PathBuf>>>,
    _owner_lock: Arc<OwnerLock>,
}

impl StoreWriter {
    pub fn open_exclusive(root: impl Into<PathBuf>) -> Result<Self> { Self::open_with_options(root, StoreWriterOptions::default()) }

    pub fn open_with_options(root: impl Into<PathBuf>, options: StoreWriterOptions) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root).map_err(fail("create", &root))?;
        let real = platform::durable::canonical(&root).map_err(platform("resolve", &root))?;
        loop {
            // Held across checking in-process ownership, taking `owner.lock`, and registering,
            // so `Store::shared` here finds this store and we never open a competing `flock(2)`
            // file description on a path this process already owns.
            let mut open = super::open_stores();
            if let Some(entry) = open.get(&real) {
                if entry.shared.is_live() {
                    if let Some(h) = options.take_over_holder.as_deref() {
                        tracing::warn!(
                            "tensorfs: {} owner.lock is still exclusively held in this process ({h}); refusing unlocked takeover",
                            real.display()
                        );
                    }
                    return Err(Error::StoreBusy { path: real });
                }
                // Previous handle's refcount hit 0 and `OwnerLock::drop` is actively unlocking
                // and closing `<real>/owner.lock`. Wait for that release before taking the OS lock.
                let released = Arc::clone(&entry.released);
                drop(open);
                released.wait();
                continue;
            }
            let owner_lock = Arc::new(OwnerLock::acquire(&real, options.take_over_holder.as_deref())?);
            let persisted = if options.zero_trace { BTreeMap::new() } else {
                let dir = real.join(LEASES_DIR);
                fs::create_dir_all(&dir).map_err(fail("create", &dir))?;
                load_persisted_leases(&dir)?
            };
            let gate = Arc::new(Mutex::new(LeaseGate::reconciling(persisted)));
            let reconciling = Arc::new(AtomicBool::new(true));
            let store = Store::open_with_gate(&real, Arc::clone(&gate), reconciling, Arc::clone(&owner_lock))?;
            open.insert(
                real,
                super::OpenStore {
                    id: owner_lock.id(),
                    shared: super::Shared::of(&store),
                    released: owner_lock.release_signal(),
                },
            );
            owner_lock.mark_registered();
            drop(open);
            return Ok(Self { store, gate, zero_trace: options.zero_trace, budget_limit_bytes: options.budget_limit_bytes, derived_dir: options.derived_dir, staging_dirs: Arc::new(Mutex::new(Vec::new())), _owner_lock: owner_lock });
        }
    }

    fn gate(&self) -> MutexGuard<'_, LeaseGate> { self.gate.lock().unwrap_or_else(PoisonError::into_inner) }
    pub fn root(&self) -> &Path { self.store.root() }
    pub fn store(&self) -> &Store { &self.store }
    pub fn owner_release(&self) -> OwnerRelease { self.store.owner_release() }
    pub fn handle(&self) -> WriterHandle {
        WriterHandle {
            store: self.store.clone(),
            budget_limit_bytes: self.budget_limit_bytes,
            derived_dir: self.derived_dir.clone(),
            staging_dirs: Arc::clone(&self.staging_dirs),
        }
    }
    pub fn state(&self) -> WriterState { self.gate().state }
    pub fn is_reconciling(&self) -> bool { self.store.is_reconciling() }
    pub fn active_lease_ids(&self) -> BTreeSet<LeaseId> { self.gate().leases.keys().cloned().collect() }
    pub fn leased_digests(&self) -> BTreeSet<String> { self.gate().leased_digests() }
    pub fn add_staging_dir(&mut self, dir: PathBuf) {
        let mut dirs = self.staging_dirs.lock().unwrap_or_else(PoisonError::into_inner);
        if !dirs.contains(&dir) { dirs.push(dir); }
    }

    pub fn disk_budget(&self) -> Result<DiskBudget> { self.handle().disk_budget() }

    pub fn acquire_lease(&mut self, digests: impl IntoIterator<Item = String>, worker_id: impl Into<String>) -> Result<LeaseId> {
        let mut normalized = BTreeSet::new();
        for raw in digests {
            let sha = normalize_digest(&raw);
            if !is_digest(sha) { return Err(invalid(self.root(), format!("{raw:?} is not a sha256 digest"))); }
            normalized.insert(sha.to_owned());
        }
        let lease_id = next_lease_id();
        let rec = LeaseRecord { lease_id: lease_id.clone(), worker_id: worker_id.into(), digests: normalized, created_at_ms: now_ms() };
        let persisted = if self.zero_trace {
            None
        } else {
            let path = self.lease_path(&lease_id)?;
            let bytes = serde_json::to_vec(&rec).map_err(|e| invalid(&path, e))?;
            Some((path, bytes))
        };
        // Hold the GC read fence across lease persistence and registration so an active GC sweep
        // holding `gc_write` cannot snapshot `marked` without this lease and unlink its blobs
        // after `acquire_lease` returns. Lock order: `Mutex<StoreWriter> -> gc_lock -> leases`
        // (acyclic: `gc_write` paths never acquire `Mutex<StoreWriter>` or invoke `on_short`).
        let _gc = self.store.gc_read();
        if let Some((path, bytes)) = persisted {
            self.store.commit(&path, &bytes, true)?;
        }
        self.gate().leases.insert(lease_id.clone(), rec);
        Ok(lease_id)
    }

    pub fn release_lease(&mut self, lease_id: &str) -> Result<bool> {
        let existed = self.gate().leases.remove(lease_id).is_some();
        if !self.zero_trace { let _ = self.store.remove_record(&self.lease_path(lease_id)?)?; }
        Ok(existed)
    }

    fn complete_reconciliation_cleanup(&mut self, orphaned: Vec<LeaseId>, live_partials: &BTreeSet<String>, retained: Vec<LeaseId>) -> Result<ReconciliationReport> {
        for id in &orphaned { if !self.zero_trace { if let Ok(p) = self.lease_path(id) { let _ = self.store.remove_record(&p)?; } } }
        let (preserved_resumable_partials, swept_orphan_partials, swept_orphan_staging) = self.store.sweep_orphan_tmp(live_partials)?;
        Ok(ReconciliationReport { retained_leases: retained, released_leases: orphaned, preserved_resumable_partials, swept_orphan_partials, swept_orphan_staging })
    }

    pub fn complete_reconciliation(&mut self, live_leases: &BTreeSet<LeaseId>, live_partials: &BTreeSet<String>) -> Result<ReconciliationReport> {
        let (orphaned, retained) = {
            let mut gate = self.gate();
            let (mut o, mut r) = (Vec::new(), Vec::new());
            for id in gate.leases.keys() { if gate.boot_leases.contains(id) && !live_leases.contains(id) { o.push(id.clone()); } else { r.push(id.clone()); } }
            for id in &o { gate.leases.remove(id); }
            gate.boot_leases.clear(); gate.state = WriterState::Active;
            self.store.mark_active();
            (o, r)
        };
        self.complete_reconciliation_cleanup(orphaned, live_partials, retained)
    }

    pub fn gc(&mut self, need: u64, older_than: Duration) -> Result<Collected> { self.store.ensure_not_reconciling()?; self.store.collect_garbage(need, older_than) }

    fn lease_path(&self, lease_id: &str) -> Result<PathBuf> {
        if !is_valid_lease_id(lease_id) {
            return Err(invalid(self.root(), format!("invalid lease id {lease_id:?}")));
        }
        Ok(self.root().join(LEASES_DIR).join(format!("{lease_id}.json")))
    }
}

fn is_valid_lease_id(lease_id: &str) -> bool {
    !lease_id.is_empty()
        && lease_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn remove_malformed_lease(path: &Path) -> bool {
    match fs::remove_file(path) {
        Ok(()) => true,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(err) => {
            tracing::warn!(
                "tensorfs: failed to remove malformed lease file {}: {err}",
                path.display()
            );
            false
        }
    }
}

fn load_persisted_leases(dir: &Path) -> Result<BTreeMap<LeaseId, LeaseRecord>> {
    let mut leases = BTreeMap::new();
    let mut removed_any = false;
    for path in list(dir)?.into_iter().filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json")) {
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => {
                tracing::warn!(
                    "tensorfs: ignoring unreadable lease file {}: {err}",
                    path.display()
                );
                removed_any |= remove_malformed_lease(&path);
                continue;
            }
        };
        let rec: LeaseRecord = match serde_json::from_slice(&bytes) {
            Ok(rec) => rec,
            Err(err) => {
                tracing::warn!(
                    "tensorfs: removing malformed lease file {}: {err}",
                    path.display()
                );
                removed_any |= remove_malformed_lease(&path);
                continue;
            }
        };
        if !is_valid_lease_id(&rec.lease_id) || rec.digests.iter().any(|d| !is_digest(d)) {
            tracing::warn!(
                "tensorfs: removing invalid lease record {} (lease_id={:?})",
                path.display(),
                rec.lease_id
            );
            removed_any |= remove_malformed_lease(&path);
            continue;
        }
        leases.insert(rec.lease_id.clone(), rec);
    }
    if removed_any && super::Durability::of(dir) == super::Durability::Durable {
        let _ = super::sync_dir(dir);
    }
    Ok(leases)
}
fn tree_bytes(path: &Path) -> u64 {
    let Ok(m) = fs::symlink_metadata(path) else { return 0 };
    if m.file_type().is_symlink() { 0 } else if m.is_file() { m.len() } else if m.is_dir() { list(path).unwrap_or_default().iter().map(|p| tree_bytes(p)).sum() } else { 0 }
}
fn next_lease_id() -> LeaseId {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    format!("lease-{}-{}-{}", std::process::id(), now_ms(), NEXT.fetch_add(1, Ordering::Relaxed))
}
fn now_ms() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64) }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::err::Code;
    use crate::format::{Body, ClassRef, Component, Dtype, Encoding, Location, Part, Tensor, Value};
    use crate::store::ReadOnlyStore;
    use std::io::{Read as _, Seek as _, SeekFrom};

    fn backdate_uses(root: &Path) {
        let ts = SystemTime::now() - Duration::from_secs(300);
        for p in list(&root.join("uses")).unwrap().into_iter().filter(|p| p.is_file()) {
            OpenOptions::new().write(true).open(&p).unwrap().set_modified(ts).unwrap();
        }
    }

    #[test]
    fn second_concurrent_writer_fails_loudly_with_store_busy() {
        let dir = tempfile::tempdir().unwrap();
        let w1 = StoreWriter::open_exclusive(dir.path()).unwrap();
        assert!(!dir.path().join("holds").exists(), "single-writer store must never create holds/");
        let err = StoreWriter::open_exclusive(dir.path()).unwrap_err();
        assert!(matches!(err, Error::StoreBusy { .. }) && err.to_string().contains("STORE_BUSY") && err.refusal().code == Code::STORE_BUSY);
        // In this process a second open shares the writer's handle instead of taking another.
        let shared = Store::shared(dir.path()).unwrap();
        assert!(Arc::ptr_eq(&shared._owner_lock, &w1.store()._owner_lock));
        drop((w1, shared));
        assert_eq!(StoreWriter::open_exclusive(dir.path()).unwrap().state(), WriterState::Reconciling);
    }

    #[test]
    fn multi_worker_restart_reconciliation_protects_64mib_group_across_windows() {
        let dir = tempfile::tempdir().unwrap();
        let mut w1 = StoreWriter::open_exclusive(dir.path()).unwrap();
        w1.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let h1 = w1.handle();

        let chunk_len = 17usize << 20; // 4 × 17 MiB = 68 MiB (>64 MiB logical group)
        let payloads: Vec<Vec<u8>> = (0..4u8).map(|i| { let mut b = vec![0x30u8.wrapping_add(i); chunk_len]; (b[0], b[chunk_len - 1]) = (i, !i); b }).collect();
        let chunks: Vec<ObjectRef> = payloads.iter().map(|b| h1.put_bytes(b).unwrap()).collect();
        let tensors = chunks.iter().enumerate().map(|(i, c)| Tensor {
            key: format!("b.{i}.w"), dtype: Dtype::U8, shape: vec![c.length], body: Body::Data(Location { chunk: i as u64, offset: 0, length: c.length }),
        }).collect();
        let hdr = Header::new(chunks.clone(), None, vec![Component { name: "model".into(), class: ClassRef::new("f", "1", "G"), config: Default::default(), tensors, assets: BTreeMap::new(), config_file: None }], BTreeMap::new()).unwrap();
        let href = h1.publish_header(&hdr.to_cbor().unwrap()).unwrap();
        let group: Vec<ObjectRef> = std::iter::once(href.clone()).chain(chunks).collect();
        h1.used(&href.sha256, &group).unwrap();

        let (unleased, dead) = (h1.put_bytes(&vec![0xAA; 1 << 20]).unwrap(), h1.put_bytes(&vec![0xBB; 1 << 20]).unwrap());
        h1.used(&unleased.sha256, [&unleased]).unwrap();
        h1.used(&dead.sha256, [&dead]).unwrap();
        let orphan_tmp = w1.root().join("tmp").join("put-orphan-9999");
        fs::write(&orphan_tmp, vec![0xCC; 64 << 10]).unwrap();

        let digests: Vec<String> = group.iter().map(|o| o.sha256.clone()).collect();
        let (l1, l2, ldead) = (w1.acquire_lease(digests.clone(), "w1").unwrap(), w1.acquire_lease(digests, "w2").unwrap(), w1.acquire_lease([dead.sha256.clone()], "dead").unwrap());
        let (ck1, ck2) = (ReadOnlyStore::open(dir.path()).unwrap().checkpoint(&href).unwrap(), ReadOnlyStore::open(dir.path()).unwrap().checkpoint(&href).unwrap());
        let mut win = vec![0u8; 4096];
        ck1.chunk(0).unwrap().read_exact(&mut win).unwrap(); assert_eq!(win, payloads[0][..4096]);
        ck2.chunk(1).unwrap().read_exact(&mut win).unwrap(); assert_eq!(win, payloads[1][..4096]);

        drop(h1);
        drop(w1); // Restart -> Reconciling blocks ALL GC/orphan sweeps.
        let mut w2 = StoreWriter::open_exclusive(dir.path()).unwrap();
        assert_eq!((w2.state(), w2.active_lease_ids()), (WriterState::Reconciling, BTreeSet::from([l1.clone(), l2.clone(), ldead.clone()])));
        backdate_uses(dir.path());
        assert!(matches!(w2.gc(u64::MAX, Duration::ZERO), Err(Error::Reconciling { .. })));
        assert!(matches!(w2.handle().make_room(128 << 20), Err(Error::Reconciling { .. })));
        assert!(w2.store().holds(&unleased) && w2.store().holds(&dead) && orphan_tmp.exists());

        let rep = w2.complete_reconciliation(&BTreeSet::from([l1.clone(), l2.clone()]), &BTreeSet::new()).unwrap();
        assert_eq!((w2.state(), rep.released_leases, rep.swept_orphan_staging, orphan_tmp.exists()), (WriterState::Active, vec![ldead], 1, false));

        backdate_uses(dir.path());
        assert!(w2.gc(u64::MAX, Duration::ZERO).unwrap().bytes >= 2 << 20);
        assert!(!w2.store().holds(&unleased) && !w2.store().holds(&dead) && group.iter().all(|o| w2.store().holds(o)));

        assert!(w2.release_lease(&l1).unwrap());
        backdate_uses(dir.path());
        let _ = w2.gc(u64::MAX, Duration::ZERO).unwrap();
        assert!(group.iter().all(|o| w2.store().holds(o)));
        for (i, expected) in payloads.iter().enumerate() {
            let mut f = ck2.chunk(i).unwrap();
            f.seek(SeekFrom::Start((chunk_len - 4096) as u64)).unwrap();
            f.read_exact(&mut win).unwrap();
            assert_eq!(win, expected[chunk_len - 4096..]);
        }

        assert!(w2.release_lease(&l2).unwrap());
        backdate_uses(dir.path());
        assert!(w2.gc(u64::MAX, Duration::ZERO).unwrap().bytes >= 68 << 20 && w2.disk_budget().unwrap().model_bytes == 0);
        assert!(!dir.path().join("holds").exists() && !dir.path().join("tmp").join("gc").exists());
    }

    #[test]
    fn disk_budget_accounts_four_categories_and_refuses_non_canonical_exec_layout() {
        let dir = tempfile::tempdir().unwrap();
        let (derived_dir, ext_staging) = (dir.path().join("derived"), dir.path().join("staging"));
        fs::create_dir_all(&ext_staging).unwrap();
        let mut w = StoreWriter::open_with_options(dir.path().join("store"), StoreWriterOptions {
            zero_trace: true, budget_limit_bytes: Some(2 << 20), derived_dir: Some(derived_dir.clone()), take_over_holder: None,
        }).unwrap();
        w.add_staging_dir(ext_staging.clone());
        w.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();

        let lid = w.acquire_lease([ObjectRef::of(b"pin").sha256], "zt").unwrap();
        assert!(!w.root().join(LEASES_DIR).exists() && w.release_lease(&lid).unwrap());

        let h = w.handle();
        let m = h.put_bytes(&vec![1u8; 64 << 10]).unwrap();
        let p = ObjectRef::of(&vec![2u8; 32 << 10]);
        let _partial = h.partial(&p).unwrap();
        fs::write(ext_staging.join("spool.bin"), vec![3u8; 16 << 10]).unwrap();
        let (slot, page) = (ObjectRef::of(b"s").sha256, ObjectRef::of(b"p").sha256);
        fs::create_dir_all(derived_dir.join(&slot)).unwrap();
        fs::write(derived_dir.join(&slot).join(&page), vec![4u8; 48 << 10]).unwrap();

        let b = w.disk_budget().unwrap();
        assert_eq!((b.category(BudgetCategory::Model), b.category(BudgetCategory::Partial),
            b.category(BudgetCategory::Staging), b.category(BudgetCategory::Derived), b.total_bytes()),
            (m.length, p.length, 16 << 10, 48 << 10, (64 + 32 + 16 + 48) << 10));

        let chunk = ObjectRef::of(&vec![0u8; 16384]);
        for (nibble, layout, scale) in [("high_first", "cublas_128x4", "multiply"), ("low_first", "row_major", "divide")] {
            let params = BTreeMap::from([
                ("block_size".into(), Value::Int(16)), ("nibble_order".into(), Value::Str(nibble.into())),
                ("scale_layout".into(), Value::Str(layout.into())), ("global_scale".into(), Value::Str(scale.into())),
            ]);
            let bad = Header::new(vec![chunk.clone()], None, vec![Component {
                name: "m".into(), class: ClassRef::new("f", "1", "L"), config: Default::default(),
                tensors: vec![Tensor {
                    key: "w".into(), dtype: Dtype::BF16, shape: vec![64, 64],
                    body: Body::Encoded { encoding: Encoding { scheme: "nvfp4".into(), params }, parts: vec![
                        Part { role: "weight".into(), dtype: Dtype::F4, shape: vec![64, 64], chunk: 0, offset: 0, length: 2048 },
                        Part { role: "scale".into(), dtype: Dtype::F8_E4M3, shape: vec![64, 4], chunk: 0, offset: 4096, length: 256 },
                        Part { role: "scale_2".into(), dtype: Dtype::F32, shape: vec![1], chunk: 0, offset: 8192, length: 4 },
                    ] },
                }], assets: BTreeMap::new(), config_file: None,
            }], BTreeMap::new()).unwrap().to_cbor().unwrap();
            assert!(matches!(h.publish_header(&bad), Err(Error::Format(_))) && !w.store().holds(&ObjectRef::of(&bad)));
        }
    }

    #[test]
    fn contended_takeover_refuses_while_held_and_holds_real_lock_after_release() {
        let dir = tempfile::tempdir().unwrap();
        let w_a = StoreWriter::open_exclusive(dir.path()).unwrap();

        // Attempt takeover B while A still holds owner.lock -> MUST fail with StoreBusy.
        let takeover_opts = StoreWriterOptions {
            take_over_holder: Some("stuck earlier engine (pid 4242)".into()),
            ..Default::default()
        };
        let err = StoreWriter::open_with_options(dir.path(), takeover_opts.clone()).unwrap_err();
        assert!(
            matches!(err, Error::StoreBusy { .. }),
            "contended takeover must fail with StoreBusy while writer A holds owner.lock, got {err:?}"
        );

        // Release A -> takeover B now genuinely acquires the OS exclusive lock.
        drop(w_a);
        let mut w_b = StoreWriter::open_with_options(dir.path(), takeover_opts.clone()).unwrap();
        w_b.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let written = w_b.handle().put_bytes(b"written-by-b").unwrap();
        assert_eq!(w_b.store().read(&written).unwrap(), b"written-by-b");

        // While B is active, a third opener C (normal or takeover) MUST fail with StoreBusy.
        assert!(matches!(StoreWriter::open_exclusive(dir.path()), Err(Error::StoreBusy { .. })));
        assert!(matches!(
            StoreWriter::open_with_options(dir.path(), takeover_opts),
            Err(Error::StoreBusy { .. })
        ));

        // Releasing B releases owner.lock so C can now acquire it cleanly.
        drop(w_b);
        let w_c = StoreWriter::open_exclusive(dir.path()).unwrap();
        assert_eq!(w_c.store().read(&written).unwrap(), b"written-by-b");
    }

    #[test]
    fn cloned_writable_store_keeps_owner_lock_until_last_handle_drops() {
        let dir = tempfile::tempdir().unwrap();
        let mut w_a = StoreWriter::open_exclusive(dir.path()).unwrap();
        w_a.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();

        // Clone writable Store handle out of writer A, then drop StoreWriter A while clone lives.
        let store_clone = w_a.store().clone();
        drop(w_a);

        // Because `store_clone` can still mutate the store, OS exclusive `owner.lock` MUST stay
        // held: a second StoreWriter fails with StoreBusy, and `Store::shared` shares the clone.
        let err = StoreWriter::open_exclusive(dir.path()).unwrap_err();
        assert!(
            matches!(err, Error::StoreBusy { .. }),
            "second StoreWriter must fail with StoreBusy while writable Store clone is alive, got {err:?}"
        );
        let shared = Store::shared(dir.path()).unwrap();
        assert!(Arc::ptr_eq(&shared.gc_lock, &store_clone.gc_lock));

        // Retained clone stays the sole writer; ReadOnlyStore can still read concurrently.
        let obj = store_clone.put_bytes(b"written-via-retained-clone").unwrap();
        assert_eq!(
            ReadOnlyStore::open(dir.path()).unwrap().inner().read_document(&obj).unwrap(),
            b"written-via-retained-clone"
        );

        // Once the last writable handle drops, owner.lock is released and writer B succeeds.
        drop((store_clone, shared));
        let w_b = StoreWriter::open_exclusive(dir.path()).unwrap();
        assert_eq!(w_b.store().read(&obj).unwrap(), b"written-via-retained-clone");
    }

    #[test]
    fn a_second_open_in_this_process_shares_the_handle_and_other_processes_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let a = Store::shared(dir.path()).unwrap();
        // Keyed by canonical root: another spelling of the same directory shares too.
        let b = Store::shared(dir.path().join(".")).unwrap();
        assert!(Arc::ptr_eq(&a._owner_lock, &b._owner_lock) && Arc::ptr_eq(&a.gc_lock, &b.gc_lock));
        let obj = a.put_bytes(b"one handle").unwrap();
        assert_eq!(b.read(&obj).unwrap(), b"one handle");
        // A second lock holder, even in this process, is refused.
        assert!(matches!(StoreWriter::open_exclusive(dir.path()), Err(Error::StoreBusy { .. })));
        #[cfg(target_os = "linux")]
        {
            use std::io::BufRead as _;
            use std::process::{Command, Stdio};
            let lock = dir.path().join(OWNER_LOCK);
            let other_process_takes_it =
                || Command::new("flock").arg("-n").arg(&lock).arg("true").status().unwrap().success();
            assert!(!other_process_takes_it(), "another process must be refused while this one holds the store");
            drop((a, b));
            assert!(other_process_takes_it(), "the last handle dropping releases owner.lock");
            let mut holder = Command::new("flock")
                .arg("-n")
                .arg(&lock)
                .args(["sh", "-c", "echo held; cat >/dev/null"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut said = String::new();
            std::io::BufReader::new(holder.stdout.take().unwrap()).read_line(&mut said).unwrap();
            assert_eq!(said.trim(), "held");
            assert!(matches!(Store::shared(dir.path()), Err(Error::StoreBusy { .. })));
            drop(holder.stdin.take());
            assert!(holder.wait().unwrap().success());
            assert_eq!(Store::shared(dir.path()).unwrap().read(&obj).unwrap(), b"one handle");
        }
    }

    #[test]
    fn boot_reconciliation_preserves_valid_resumable_partial_for_range_resume() {
        let dir = tempfile::tempdir().unwrap();
        let payload: Vec<u8> = (0..(64 << 10)).map(|i| (i % 251) as u8).collect();
        let obj = ObjectRef::of(&payload);
        let split = payload.len() / 2;

        // Session 1: write the first half into a resumable partial, flush its .held journal on
        // Stretch drop, then simulate a clean restart by dropping the writer.
        let mut w1 = StoreWriter::open_exclusive(dir.path()).unwrap();
        w1.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        {
            let partial = w1.handle().partial(&obj).unwrap();
            let mut stretch = partial.writer().unwrap();
            stretch.write_at(0, &payload[..split]).unwrap();
            drop(stretch);
            assert_eq!(partial.held(), vec![(0, split as u64)]);
        }
        let partial_path = w1.root().join("tmp").join(format!("partial-{}", obj.sha256));
        let journal_path = super::super::journal_path(&partial_path);
        assert!(partial_path.exists() && journal_path.exists());
        drop(w1);

        // Session 2: boot reconciliation with empty active sets (as engine/service.rs calls).
        let mut w2 = StoreWriter::open_exclusive(dir.path()).unwrap();
        let rep = w2.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        assert_eq!(rep.preserved_resumable_partials, 1, "valid resumable partial must be preserved on boot");
        assert_eq!(rep.swept_orphan_partials, 0, "valid resumable partial must not be swept on boot");
        assert!(partial_path.exists(), "resumable partial data file must survive boot reconciliation");
        assert!(journal_path.exists(), "resumable partial .held journal must survive boot reconciliation");

        // Range resume: previously downloaded stretch is still recorded; write only the tail.
        let resumed = w2.handle().partial(&obj).unwrap();
        assert_eq!(
            resumed.held(),
            vec![(0, split as u64)],
            "reopened partial must preserve previously downloaded byte range"
        );
        let mut stretch = resumed.writer().unwrap();
        stretch.write_at(split as u64, &payload[split..]).unwrap();
        drop(stretch);
        resumed.commit().unwrap();

        assert!(!partial_path.exists() && !journal_path.exists());
        assert_eq!(w2.store().read(&obj).unwrap(), payload);
    }

    #[test]
    fn boot_reconciliation_sweeps_corrupt_unjournaled_partials_and_orphan_staging() {
        let dir = tempfile::tempdir().unwrap();
        let mut w1 = StoreWriter::open_exclusive(dir.path()).unwrap();
        w1.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();

        // 1. Valid resumable partial (must survive!)
        let valid_payload = vec![0x42u8; 32 << 10];
        let valid_obj = ObjectRef::of(&valid_payload);
        {
            let p = w1.handle().partial(&valid_obj).unwrap();
            p.writer().unwrap().write_at(0, &valid_payload[..16 << 10]).unwrap();
        }
        let tmp = w1.root().join("tmp");
        let valid_data = tmp.join(format!("partial-{}", valid_obj.sha256));
        let valid_journal = super::super::journal_path(&valid_data);

        // 2. Unjournaled orphan partial (no .held file)
        let unjournaled_sha = ObjectRef::of(b"unjournaled-orphan").sha256;
        let unjournaled_data = tmp.join(format!("partial-{unjournaled_sha}"));
        fs::write(&unjournaled_data, vec![0x11u8; 4096]).unwrap();

        // 3. Corrupt journal partial (invalid stretch lines)
        let corrupt_sha = ObjectRef::of(b"corrupt-journal").sha256;
        let corrupt_data = tmp.join(format!("partial-{corrupt_sha}"));
        let corrupt_journal = super::super::journal_path(&corrupt_data);
        fs::write(&corrupt_data, vec![0x22u8; 4096]).unwrap();
        fs::write(&corrupt_journal, "not-a-valid-stretch\n").unwrap();

        // 4. Out-of-bounds journal partial (stretch exceeds data length)
        let oob_sha = ObjectRef::of(b"oob-journal").sha256;
        let oob_data = tmp.join(format!("partial-{oob_sha}"));
        let oob_journal = super::super::journal_path(&oob_data);
        fs::write(&oob_data, vec![0x33u8; 1024]).unwrap();
        fs::write(&oob_journal, "0 999999\n").unwrap();

        // 5. Orphan .held journal with no data file
        let orphan_j_sha = ObjectRef::of(b"orphan-journal-only").sha256;
        let orphan_journal = tmp.join(format!("partial-{orphan_j_sha}.held"));
        fs::write(&orphan_journal, "0 1024\n").unwrap();

        // 6. Abandoned staging files (`put-*`, `record-*`, `*.tmp`)
        let orphan_put = tmp.join("put-99999-0");
        let orphan_record = tmp.join("record-99999-1");
        let orphan_dot_tmp = tmp.join("staging-abandoned.tmp");
        fs::write(&orphan_put, b"abandoned-put").unwrap();
        fs::write(&orphan_record, b"abandoned-record").unwrap();
        fs::write(&orphan_dot_tmp, b"abandoned-tmp").unwrap();

        drop(w1);

        let mut w2 = StoreWriter::open_exclusive(dir.path()).unwrap();
        let rep = w2.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();

        assert!(valid_data.exists() && valid_journal.exists(), "valid partial must survive");
        assert!(!unjournaled_data.exists(), "unjournaled partial must be swept");
        assert!(!corrupt_data.exists() && !corrupt_journal.exists(), "corrupt-journal partial must be swept");
        assert!(!oob_data.exists() && !oob_journal.exists(), "out-of-bounds-journal partial must be swept");
        assert!(!orphan_journal.exists(), "orphan .held journal without data file must be swept");
        assert!(!orphan_put.exists() && !orphan_record.exists() && !orphan_dot_tmp.exists(), "orphan staging files must be swept");
        assert_eq!(rep.preserved_resumable_partials, 1);
        assert_eq!(rep.swept_orphan_partials, 4);
        assert_eq!(rep.swept_orphan_staging, 3);
    }

    #[test]
    fn enforce_budget_evicts_resumable_partials_before_derived_and_models_in_priority_order() {
        let dir = tempfile::tempdir().unwrap();
        let derived_dir = dir.path().join("derived");
        let store_dir = dir.path().join("store");

        let cap = 224u64 << 10;
        let model_bytes = vec![0x11u8; 64 << 10];
        let partial_payload = vec![0x22u8; 64 << 10];
        let partial_obj = ObjectRef::of(&partial_payload);

        let mut w1 = StoreWriter::open_with_options(&store_dir, StoreWriterOptions {
            budget_limit_bytes: Some(cap),
            derived_dir: Some(derived_dir.clone()),
            ..Default::default()
        }).unwrap();
        w1.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();

        let h1 = w1.handle();
        let model_obj = h1.put_bytes(&model_bytes).unwrap();
        h1.used(&model_obj.sha256, [&model_obj]).unwrap();
        backdate_uses(&store_dir);

        let (slot, page) = (ObjectRef::of(b"slot").sha256, ObjectRef::of(b"page").sha256);
        let derived_page = derived_dir.join(&slot).join(&page);
        fs::create_dir_all(derived_page.parent().unwrap()).unwrap();
        fs::write(&derived_page, vec![0x33u8; 48 << 10]).unwrap();

        {
            let p = h1.partial(&partial_obj).unwrap();
            p.writer().unwrap().write_at(0, &partial_payload[..32 << 10]).unwrap();
        }
        let partial_data = w1.root().join("tmp").join(format!("partial-{}", partial_obj.sha256));
        let partial_journal = super::super::journal_path(&partial_data);
        drop(h1);
        drop(w1);

        // Clean restart + boot reconciliation: resumable partial MUST survive with no pressure yet.
        let mut w2 = StoreWriter::open_with_options(&store_dir, StoreWriterOptions {
            budget_limit_bytes: Some(cap),
            derived_dir: Some(derived_dir.clone()),
            ..Default::default()
        }).unwrap();
        let rep = w2.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        assert_eq!(rep.swept_orphan_partials, 0);
        assert!(partial_data.exists() && partial_journal.exists());

        // Add an abandoned 32 KiB staging file in tmp/ -> total ~ 208 KiB (< 224 KiB cap).
        let staging_file = w2.root().join("tmp").join("put-stale-staging");
        fs::write(&staging_file, vec![0x44u8; 32 << 10]).unwrap();

        // Step 1: Admit 24 KiB -> exceeds cap -> evicts Staging first, keeping Partial/Derived/Model.
        let h2 = w2.handle();
        let n1 = h2.put_bytes(&vec![0x51u8; 24 << 10]).unwrap();
        h2.used(&n1.sha256, [&n1]).unwrap();
        assert!(!staging_file.exists(), "category 1 (Staging) must be evicted first");
        assert!(partial_data.exists() && partial_journal.exists(), "Partial must survive while Staging covered pressure");
        assert!(derived_page.exists(), "Derived must survive");
        assert!(w2.store().holds(&model_obj), "Model must survive");

        // Step 2: Admit 32 KiB -> exceeds cap -> evicts resumable Partial second, keeping Derived/Model.
        let n2 = h2.put_bytes(&vec![0x52u8; 32 << 10]).unwrap();
        h2.used(&n2.sha256, [&n2]).unwrap();
        assert!(!partial_data.exists() && !partial_journal.exists(), "category 2 (Partial) must be evicted before Derived/Model");
        assert!(derived_page.exists(), "Derived must survive while Partial covered pressure");
        assert!(w2.store().holds(&model_obj), "Model must survive");

        // Step 3: Admit 64 KiB -> exceeds cap -> evicts Derived third, keeping Model.
        let n3 = h2.put_bytes(&vec![0x53u8; 64 << 10]).unwrap();
        h2.used(&n3.sha256, [&n3]).unwrap();
        assert!(!derived_page.exists(), "category 3 (Derived) must be evicted before Model");
        assert!(w2.store().holds(&model_obj), "Model must survive while Derived covered pressure");

        // Step 4: Admit 64 KiB -> exceeds cap -> evicts LRU Model fourth.
        let _n4 = h2.put_bytes(&vec![0x54u8; 64 << 10]).unwrap();
        assert!(!w2.store().holds(&model_obj), "category 4 (LRU Model) must be evicted last");
        assert!(w2.disk_budget().unwrap().total_bytes() <= cap);
    }

    #[test]
    fn writer_handle_runs_io_and_budget_outside_writer_mutex_and_survives_reentrant_on_short() {
        use std::sync::atomic::AtomicUsize;

        let dir = tempfile::tempdir().unwrap();
        let writer = Arc::new(Mutex::new(StoreWriter::open_exclusive(dir.path()).unwrap()));
        let handle = writer.lock().unwrap().handle();

        // Atomic reconciling state mirrors StoreWriter without acquiring writer mutex.
        {
            let _held_writer = writer.lock().unwrap();
            assert!(handle.is_reconciling());
            assert!(handle.store().is_reconciling());
        }
        writer
            .lock()
            .unwrap()
            .complete_reconciliation(&BTreeSet::new(), &BTreeSet::new())
            .unwrap();

        // Hold writer mutex continuously while WriterHandle runs disk_budget(), make_room(),
        // put_bytes(), and used(): none may block on Mutex<StoreWriter>.
        {
            let _held_writer = writer.lock().unwrap();
            assert!(!handle.is_reconciling());
            let obj = handle.put_bytes(b"written-outside-writer-mutex").unwrap();
            handle.used(&obj.sha256, [&obj]).unwrap();
            let budget = handle.disk_budget().unwrap();
            assert_eq!(budget.model_bytes, obj.length);
            let _ = handle.make_room(0).unwrap();
        }

        // Install an `on_short` callback that re-locks the SAME `Mutex<StoreWriter>` to acquire
        // and release a lease (modeling `Service::reclaim_for` -> `free_executor_holds` ->
        // `release_store_leases`). Calling `handle.partial()` with length > disk free triggers
        // `on_short` synchronously and must complete without deadlocking.
        let on_short_calls = Arc::new(AtomicUsize::new(0));
        let on_short_calls_cb = Arc::clone(&on_short_calls);
        let writer_cb = Arc::clone(&writer);
        let pin_sha = ObjectRef::of(b"on-short-lease-pin").sha256;
        handle.store().on_short(move |_incoming| {
            on_short_calls_cb.fetch_add(1, Ordering::AcqRel);
            let mut w = writer_cb.lock().unwrap();
            let id = w.acquire_lease([pin_sha.clone()], "reclaim-worker-pid-1").unwrap();
            assert!(w.release_lease(&id).unwrap());
            false
        });

        let space = platform::durable::space(handle.root()).unwrap();
        let oversized = ObjectRef {
            sha256: ObjectRef::of(b"oversized-partial-trigger").sha256,
            length: space.free.saturating_add(1 << 20),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let handle_bg = handle.clone();
        let thread = std::thread::spawn(move || {
            let err = handle_bg.partial(&oversized).err();
            let _ = tx.send(err);
        });
        let err = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("DEADLOCK: WriterHandle::partial -> on_short -> Mutex<StoreWriter> hung")
            .expect("oversized partial must fail with Error::Short");
        thread.join().unwrap();
        assert!(matches!(err, Error::Short { .. }), "expected Error::Short, got {err:?}");
        assert!(on_short_calls.load(Ordering::Acquire) >= 1, "on_short callback must have run");
    }

    #[test]
    fn malformed_lease_json_is_warned_and_cleaned_up_without_bricking_open() {
        let dir = tempfile::tempdir().unwrap();
        let mut w1 = StoreWriter::open_exclusive(dir.path()).unwrap();
        w1.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();

        let h1 = w1.handle();
        let kept = h1.put_bytes(b"pinned-by-valid-lease").unwrap();
        h1.used(&kept.sha256, [&kept]).unwrap();
        let valid_lease = w1.acquire_lease([kept.sha256.clone()], "worker-valid-pid-100").unwrap();
        drop(h1);
        drop(w1);

        let leases_dir = dir.path().join(LEASES_DIR);
        let bad_json = leases_dir.join("bad.json");
        let empty_json = leases_dir.join("empty.json");
        let invalid_id_json = leases_dir.join("traversal.json");
        fs::write(&bad_json, b"{corrupt-not-json").unwrap();
        fs::write(&empty_json, b"").unwrap();
        fs::write(
            &invalid_id_json,
            br#"{"lease_id":"../escape","worker_id":"w","digests":[],"created_at_ms":1}"#,
        )
        .unwrap();

        let mut w2 = StoreWriter::open_exclusive(dir.path())
            .expect("StoreWriter::open must not be bricked by malformed leases/*.json");
        assert!(!bad_json.exists(), "corrupt leases/bad.json must be cleaned up");
        assert!(!empty_json.exists(), "empty leases/empty.json must be cleaned up");
        assert!(!invalid_id_json.exists(), "invalid lease_id record must be cleaned up");
        assert_eq!(w2.active_lease_ids(), BTreeSet::from([valid_lease.clone()]));
        assert!(w2.leased_digests().contains(&kept.sha256));

        let rep = w2
            .complete_reconciliation(&BTreeSet::from([valid_lease.clone()]), &BTreeSet::new())
            .unwrap();
        assert_eq!(rep.retained_leases, vec![valid_lease]);
        backdate_uses(dir.path());
        let _ = w2.gc(u64::MAX, Duration::ZERO).unwrap();
        assert!(w2.store().holds(&kept), "valid lease must continue protecting its blob");
    }

    #[test]
    fn v029_upgrade_migration_restores_tmp_gc_blobs_and_removes_legacy_holds() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        // Construct a synthetic v0.29.0 store layout with stranded mid-sweep tmp/gc/ blobs and
        // legacy holds/<pid>-<n> + holds/gc.lock files.
        fs::write(root.join("format"), format!("{{\"format\":\"{}\"}}", super::super::FORMAT)).unwrap();
        for d in ["blobs", "refs", "files", "uses", "tmp/gc", "holds"] {
            fs::create_dir_all(root.join(d)).unwrap();
        }
        fs::write(root.join("holds").join("gc.lock"), b"").unwrap();
        fs::write(root.join("holds").join("99999-0"), b"stale-hold-entry\n").unwrap();

        let stranded_ref_bytes = b"v029-stranded-referenced-blob-bytes".to_vec();
        let stranded_ref_obj = ObjectRef::of(&stranded_ref_bytes);
        fs::write(root.join("tmp").join("gc").join(&stranded_ref_obj.sha256), &stranded_ref_bytes).unwrap();
        fs::write(
            root.join("uses").join(&stranded_ref_obj.sha256),
            format!("{}\n", stranded_ref_obj.sha256),
        )
        .unwrap();

        let stranded_unref_bytes = b"v029-stranded-unreferenced-blob-bytes".to_vec();
        let stranded_unref_obj = ObjectRef::of(&stranded_unref_bytes);
        fs::write(root.join("tmp").join("gc").join(&stranded_unref_obj.sha256), &stranded_unref_bytes).unwrap();

        let dup_bytes = b"v029-already-present-in-blobs".to_vec();
        let dup_obj = ObjectRef::of(&dup_bytes);
        let dup_blob_path = root
            .join("blobs")
            .join(&dup_obj.sha256[..2])
            .join(&dup_obj.sha256[2..4])
            .join(&dup_obj.sha256);
        fs::create_dir_all(dup_blob_path.parent().unwrap()).unwrap();
        fs::write(&dup_blob_path, &dup_bytes).unwrap();
        fs::write(root.join("tmp").join("gc").join(&dup_obj.sha256), &dup_bytes).unwrap();

        let corrupt_expected = ObjectRef::of(b"expected-content-not-on-disk");
        fs::write(
            root.join("tmp").join("gc").join(&corrupt_expected.sha256),
            b"corrupt-bytes-mismatched-digest",
        )
        .unwrap();

        let mut w = StoreWriter::open_exclusive(root).unwrap();
        assert!(w.store().holds(&stranded_ref_obj), "stranded referenced blob must be restored to blobs/");
        assert_eq!(w.store().read(&stranded_ref_obj).unwrap(), stranded_ref_bytes);
        assert!(w.store().holds(&stranded_unref_obj), "stranded unreferenced blob must be restored to blobs/");
        assert_eq!(w.store().read(&stranded_unref_obj).unwrap(), stranded_unref_bytes);
        assert!(w.store().holds(&dup_obj), "existing blob in blobs/ must stay intact");
        assert_eq!(w.store().read(&dup_obj).unwrap(), dup_bytes);
        assert!(!w.store().holds(&corrupt_expected), "corrupt tmp/gc blob must not be installed into blobs/");
        assert!(!root.join("tmp").join("gc").exists(), "legacy tmp/gc/ directory must be removed");
        assert!(!root.join("holds").exists(), "legacy holds/ directory must be removed");

        // After boot reconciliation, normal GC decides normally on restored blobs:
        // unreferenced restored blob is reclaimed while uses-referenced blob stays.
        w.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let collected = w.gc(0, Duration::ZERO).unwrap();
        assert!(collected.objects >= 1);
        assert!(w.store().holds(&stranded_ref_obj));
        assert!(!w.store().holds(&stranded_unref_obj));
    }

    #[test]
    fn acquire_lease_respects_gc_write_fence_and_survives_concurrent_gc_storm() {
        use std::sync::mpsc::RecvTimeoutError;

        struct StopOnDrop(Arc<AtomicBool>);
        impl Drop for StopOnDrop {
            fn drop(&mut self) { self.0.store(true, Ordering::Release); }
        }

        let dir = tempfile::tempdir().unwrap();
        let mut raw = StoreWriter::open_exclusive(dir.path()).unwrap();
        raw.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let writer = Arc::new(Mutex::new(raw));
        let handle = writer.lock().unwrap().handle();
        let store = handle.store().clone();

        // Part 1: Active `gc_write` fence MUST block `acquire_lease` until GC finishes so a lease
        // cannot be registered after `collect()` snapshotted `marked` and before `discard()`.
        let payload = vec![0xABu8; 8192];
        let blob = handle.put_bytes(&payload).unwrap();
        let gc_guard = store.gc_write();

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let writer_bg = Arc::clone(&writer);
        let sha_bg = blob.sha256.clone();
        let acquirer = std::thread::spawn(move || {
            let _ = entered_tx.send(());
            let id = writer_bg
                .lock()
                .unwrap()
                .acquire_lease([sha_bg], "worker-gc-fence-pid-1")
                .unwrap();
            let _ = done_tx.send(id);
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(
            matches!(done_rx.recv_timeout(Duration::from_millis(100)), Err(RecvTimeoutError::Timeout)),
            "acquire_lease must block while gc_write fence is held"
        );

        drop(gc_guard);
        let lease_id = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("acquire_lease must unblock once gc_write releases");
        acquirer.join().unwrap();

        assert!(store.leased_digests().contains(&blob.sha256));
        assert_eq!(store.collect_garbage(u64::MAX, Duration::ZERO).unwrap().objects, 0);
        assert_eq!(store.read(&blob).unwrap(), payload);
        assert!(writer.lock().unwrap().release_lease(&lease_id).unwrap());
        let freed = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(freed.objects, 1);
        assert!(!store.holds(&blob));

        // Part 2: Concurrent `put_bytes_pinned` -> `acquire_lease` vs aggressive GC storm has zero
        // deadlocks, zero lost leased blobs, and 100% reclamation once leases release.
        let stop = Arc::new(AtomicBool::new(false));
        let gc_runs = Arc::new(AtomicU64::new(0));
        let mut leased: Vec<(LeaseId, ObjectRef, Vec<u8>)> = Vec::new();
        std::thread::scope(|s| {
            let _stop_guard = StopOnDrop(Arc::clone(&stop));
            let (st_bg, stop_bg, runs_bg) = (store.clone(), Arc::clone(&stop), Arc::clone(&gc_runs));
            s.spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    let _ = st_bg.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
                    runs_bg.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
            for i in 0..16u32 {
                let data = format!("leased-blob-{i:02}-{}", "z".repeat(4096)).into_bytes();
                let (obj, pin) = handle.put_bytes_pinned(&data).unwrap();
                let id = writer
                    .lock()
                    .unwrap()
                    .acquire_lease([obj.sha256.clone()], format!("worker-storm-pid-{i}"))
                    .unwrap();
                drop(pin);
                assert_eq!(store.read(&obj).unwrap(), data);
                leased.push((id, obj, data));
            }
        });

        assert!(gc_runs.load(Ordering::Relaxed) > 0, "GC thread must have run");
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        for (id, obj, data) in leased {
            assert_eq!(store.read(&obj).unwrap(), data, "leased blob must survive GC storm");
            assert!(writer.lock().unwrap().release_lease(&id).unwrap());
        }
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(handle.disk_budget().unwrap().model_bytes, 0);
    }

    #[test]
    fn same_process_concurrent_and_nested_open_drop_reopen_never_deadlocks_and_blocks_other_processes() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("store");
        fs::create_dir_all(&root).unwrap();
        #[cfg(unix)]
        let alias = {
            let link = dir.path().join("store-symlink");
            std::os::unix::fs::symlink(&root, &link).unwrap();
            link
        };
        #[cfg(not(unix))]
        let alias = root.join(".");

        // 1. Nested same-process opens via canonical path, `.` spelling, and symlink all share
        //    the single process-local OwnerLock without opening competing flock fds.
        let mut writer = StoreWriter::open_exclusive(&root).unwrap();
        writer.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let release = writer.owner_release();
        let nested_a = Store::shared(&root).unwrap();
        let nested_b = Store::shared(root.join(".")).unwrap();
        let nested_c = Store::shared(&alias).unwrap();
        assert!(Arc::ptr_eq(&writer.store()._owner_lock, &nested_a._owner_lock));
        assert!(Arc::ptr_eq(&nested_a._owner_lock, &nested_b._owner_lock));
        assert!(Arc::ptr_eq(&nested_b._owner_lock, &nested_c._owner_lock));
        assert!(!release.is_released());
        assert!(release.active_holders() >= 4);

        // Second StoreWriter on any path alias fails loudly from process-local state without deadlocking.
        assert!(matches!(StoreWriter::open_exclusive(&alias), Err(Error::StoreBusy { .. })));

        // Same-thread bounded wait on OwnerRelease never deadlocks even while this thread holds handles.
        assert!(!release.wait_timeout(Duration::from_millis(20)));

        // Cross-process exclusion remains enforced via OS flock while in-process handles live.
        #[cfg(target_os = "linux")]
        {
            use std::process::Command;
            let lock = root.join(OWNER_LOCK);
            let other_takes_it = || {
                Command::new("flock").arg("-n").arg(&lock).arg("true").status().unwrap().success()
            };
            assert!(
                !other_takes_it(),
                "external process must be refused while same-process nested handles live"
            );
        }

        // Dropping the remaining handles on another thread immediately wakes OwnerRelease::wait().
        let release_bg = release.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            release_bg.wait();
            let _ = tx.send(release_bg.is_released());
        });
        drop((writer, nested_a, nested_b, nested_c));
        assert!(
            rx.recv_timeout(Duration::from_secs(5)).expect("OwnerRelease::wait must wake immediately"),
            "OwnerRelease must report released once the last handle drops"
        );
        waiter.join().unwrap();
        assert!(release.is_released());
        assert_eq!(release.active_holders(), 0);

        // 2. High-concurrency same-process open/drop/reopen stress across 8 threads must NEVER
        //    hit a spurious StoreBusy race between Arc::drop and OwnerLock::drop's unlock().
        std::thread::scope(|scope| {
            for t in 0..8usize {
                let path = if t % 2 == 0 { root.clone() } else { alias.clone() };
                scope.spawn(move || {
                    for i in 0..40usize {
                        let s = Store::shared(&path).unwrap_or_else(|e| {
                            panic!("thread {t} iter {i}: spurious same-process Store::shared failure: {e}")
                        });
                        if i % 10 == 0 {
                            let obj = s.put_bytes(format!("t{t}-i{i}").as_bytes()).unwrap();
                            assert_eq!(s.read(&obj).unwrap(), format!("t{t}-i{i}").as_bytes());
                        }
                        drop(s);
                    }
                });
            }
        });

        // 3. After all same-process threads drop their handles, OS owner.lock is immediately free
        //    for another process, and while another process holds it, this process is refused.
        #[cfg(target_os = "linux")]
        {
            use std::io::BufRead as _;
            use std::process::{Command, Stdio};
            let lock = root.join(OWNER_LOCK);
            assert!(
                Command::new("flock").arg("-n").arg(&lock).arg("true").status().unwrap().success(),
                "owner.lock must be unlocked after all same-process handles drop"
            );
            let mut holder = Command::new("flock")
                .arg("-n")
                .arg(&lock)
                .args(["sh", "-c", "echo held; cat >/dev/null"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut line = String::new();
            std::io::BufReader::new(holder.stdout.take().unwrap()).read_line(&mut line).unwrap();
            assert_eq!(line.trim(), "held");
            assert!(matches!(Store::shared(&root), Err(Error::StoreBusy { .. })));
            assert!(matches!(StoreWriter::open_exclusive(&alias), Err(Error::StoreBusy { .. })));
            drop(holder.stdin.take());
            assert!(holder.wait().unwrap().success());
            let w = StoreWriter::open_exclusive(&root).unwrap();
            drop(w);
        }
    }
}
